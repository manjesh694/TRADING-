"""Upstox API v2/v3 read-only market data client for BSE SENSEX & Option Chain.

Safety: Market-data & paper-trading only. Never places real-money orders.
Reads credentials from environment variables or a local `.env` file.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import os
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd
import requests

from data_loader import IST

SENSEX_INSTRUMENT_KEY = "BSE_INDEX|SENSEX"
UPSTOX_BASE = "https://api.upstox.com"
DEFAULT_ENV_PATH = Path(__file__).resolve().parent / ".env"


def load_env_file(env_path: Path = DEFAULT_ENV_PATH) -> dict[str, str]:
    """Load key=value pairs from a local .env file without external dependencies."""
    values: dict[str, str] = {}
    if not env_path.exists():
        return values
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key:
            values[key] = val
    return values


def get_upstox_token(env_path: Path = DEFAULT_ENV_PATH) -> str | None:
    """Return UPSTOX_ACCESS_TOKEN from OS environment or local .env file."""
    env_tok = os.environ.get("UPSTOX_ACCESS_TOKEN", "").strip()
    if env_tok and not env_tok.startswith("paste_"):
        return env_tok
    file_vals = load_env_file(env_path)
    tok = file_vals.get("UPSTOX_ACCESS_TOKEN", "").strip()
    if tok and not tok.startswith("paste_"):
        return tok
    return None


def save_upstox_token(access_token: str, env_path: Path = DEFAULT_ENV_PATH) -> None:
    """Persist UPSTOX_ACCESS_TOKEN into local .env file."""
    lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    updated = False
    new_lines: list[str] = []
    for line in lines:
        if line.strip().startswith("UPSTOX_ACCESS_TOKEN="):
            new_lines.append(f"UPSTOX_ACCESS_TOKEN={access_token}")
            updated = True
        else:
            new_lines.append(line)
    if not updated:
        new_lines.append(f"UPSTOX_ACCESS_TOKEN={access_token}")
    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def parse_upstox_candles(payload: dict[str, Any]) -> pd.DataFrame:
    """Parse Upstox v2/v3 candle response into IST OHLCV DataFrame."""
    candles = (payload.get("data") or {}).get("candles") or []
    if not candles:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    rows = []
    for bar in candles:
        if len(bar) < 6:
            continue
        rows.append(
            {
                "Timestamp": bar[0],
                "Open": bar[1],
                "High": bar[2],
                "Low": bar[3],
                "Close": bar[4],
                "Volume": bar[5],
            }
        )
    if not rows:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    df = pd.DataFrame(rows)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], utc=True).dt.tz_convert(IST)
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df.drop_duplicates(subset=["Timestamp"]).sort_values("Timestamp").set_index("Timestamp")

    hhmm = df.index.hour * 60 + df.index.minute
    return df[(hhmm >= 9 * 60 + 15) & (hhmm < 15 * 60 + 30)]


def parse_option_chain_snapshot(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract live spot price, Total OI PCR, Change-in-OI PCR, and strike LTP/Delta."""
    items = payload.get("data") or []
    if not items:
        return {
            "expiry": None,
            "spot_price": None,
            "total_pcr": None,
            "change_oi_pcr": None,
            "strikes": {},
        }

    total_call_oi = 0.0
    total_put_oi = 0.0
    chg_call_oi = 0.0
    chg_put_oi = 0.0
    strikes: dict[tuple[int, str], dict[str, Any]] = {}
    spot_price: float | None = None
    expiry: str | None = None
    api_pcr: float | None = None

    for row in items:
        if spot_price is None and row.get("underlying_spot_price") is not None:
            spot_price = float(row["underlying_spot_price"])
        if expiry is None and row.get("expiry"):
            expiry = str(row["expiry"])
        if api_pcr is None and row.get("pcr") is not None:
            api_pcr = float(row["pcr"])

        strike = int(round(float(row["strike_price"])))
        for opt_field, opt_type in (("call_options", "CE"), ("put_options", "PE")):
            opt = row.get(opt_field) or {}
            md = opt.get("market_data") or {}
            greeks = opt.get("option_greeks") or {}
            oi = float(md.get("oi") or 0.0)
            prev_oi = float(md.get("prev_oi") or 0.0)
            ltp = float(md.get("ltp") or 0.0)
            delta = float(greeks.get("delta") or (0.5 if opt_type == "CE" else -0.5))

            if opt_type == "CE":
                total_call_oi += oi
                chg_call_oi += oi - prev_oi
            else:
                total_put_oi += oi
                chg_put_oi += oi - prev_oi

            strikes[(strike, opt_type)] = {
                "ltp": ltp,
                "delta": delta,
                "oi": int(oi),
                "prev_oi": int(prev_oi),
                "iv": float(greeks.get("iv") or 0.0),
                "instrument_key": opt.get("instrument_key", ""),
            }

    total_pcr = round(total_put_oi / total_call_oi, 3) if total_call_oi > 0 else api_pcr
    change_oi_pcr = round(chg_put_oi / chg_call_oi, 3) if chg_call_oi > 0 else None

    return {
        "expiry": expiry,
        "spot_price": spot_price,
        "total_pcr": total_pcr,
        "change_oi_pcr": change_oi_pcr,
        "strikes": strikes,
    }


class UpstoxClient:
    """Authenticated read-only Upstox API client for SENSEX candles and option chain."""

    def __init__(self, access_token: str, timeout: int = 10) -> None:
        self.access_token = access_token
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Accept": "application/json",
                "Authorization": f"Bearer {access_token}",
            }
        )
        self._cached_expiry: str | None = None

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self.session.get(f"{UPSTOX_BASE}{path}", params=params, timeout=self.timeout)
        if resp.status_code == 401:
            raise PermissionError("Upstox access token expired or invalid. Generate a fresh daily token.")
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("status") != "success":
            raise RuntimeError(f"Upstox API error on {path}: {payload}")
        return payload

    def get_sensex_candles(self, minutes: int = 5, days: int = 25) -> pd.DataFrame:
        """Fetch historical + live intraday SENSEX candles in parallel."""
        encoded_key = quote(SENSEX_INSTRUMENT_KEY, safe="")
        today = datetime.now(IST).date()
        from_date = (today - timedelta(days=days)).isoformat()
        to_date = today.isoformat()

        hist_path = f"/v3/historical-candle/{encoded_key}/minutes/{minutes}/{to_date}/{from_date}"
        intra_path = f"/v3/historical-candle/intraday/{encoded_key}/minutes/{minutes}"

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_hist = pool.submit(self._get, hist_path)
            f_intra = pool.submit(self._get, intra_path)
            hist_payload = f_hist.result()
            try:
                intra_payload = f_intra.result()
            except Exception:
                # Intraday endpoint may return empty outside market hours.
                intra_payload = {"data": {"candles": []}}

        df_hist = parse_upstox_candles(hist_payload)
        df_intra = parse_upstox_candles(intra_payload)
        combined = pd.concat([df_hist, df_intra])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        return combined

    def get_nearest_expiry(self) -> str:
        """Fetch nearest upcoming weekly/monthly expiry date for SENSEX options."""
        if self._cached_expiry:
            return self._cached_expiry

        payload = self._get("/v2/option/contract", params={"instrument_key": SENSEX_INSTRUMENT_KEY})
        today_str = datetime.now(IST).date().isoformat()
        expiries = sorted(
            {
                str(item["expiry"])
                for item in (payload.get("data") or [])
                if item.get("expiry") and str(item["expiry"]) >= today_str
            }
        )
        if not expiries:
            raise ValueError("No upcoming SENSEX option expiry found in Upstox contracts.")
        self._cached_expiry = expiries[0]
        return self._cached_expiry

    def get_option_chain_snapshot(self, expiry_date: str | None = None) -> dict[str, Any]:
        """Fetch live SENSEX Option Chain (LTP, Delta, Total PCR, Change-in-OI PCR)."""
        expiry = expiry_date or self.get_nearest_expiry()
        payload = self._get(
            "/v2/option/chain",
            params={"instrument_key": SENSEX_INSTRUMENT_KEY, "expiry_date": expiry},
        )
        return parse_option_chain_snapshot(payload)


def exchange_auth_code_for_token(
    api_key: str,
    api_secret: str,
    redirect_uri: str,
    auth_code: str,
) -> str:
    """Exchange Upstox OAuth authorization code for a daily access token."""
    resp = requests.post(
        f"{UPSTOX_BASE}/v2/login/authorization/token",
        headers={"Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"},
        data={
            "code": auth_code.strip(),
            "client_id": api_key.strip(),
            "client_secret": api_secret.strip(),
            "redirect_uri": redirect_uri.strip(),
            "grant_type": "authorization_code",
        },
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    token = data.get("access_token")
    if not token:
        raise RuntimeError(f"Upstox token exchange failed: {data}")
    return str(token)


def main() -> None:
    """Interactive CLI helper to generate and save today's UPSTOX_ACCESS_TOKEN into .env."""
    env_vals = load_env_file()
    api_key = os.environ.get("UPSTOX_API_KEY") or env_vals.get("UPSTOX_API_KEY", "")
    api_secret = os.environ.get("UPSTOX_API_SECRET") or env_vals.get("UPSTOX_API_SECRET", "")
    redirect_uri = os.environ.get("UPSTOX_REDIRECT_URI") or env_vals.get(
        "UPSTOX_REDIRECT_URI", "http://127.0.0.1:8000/callback"
    )

    if not api_key or api_key.startswith("your_") or not api_secret or api_secret.startswith("your_"):
        print(f"First open {DEFAULT_ENV_PATH} and fill in UPSTOX_API_KEY and UPSTOX_API_SECRET.")
        return

    login_url = (
        f"{UPSTOX_BASE}/v2/login/authorization/dialog"
        f"?response_type=code&client_id={quote(api_key, safe='')}"
        f"&redirect_uri={quote(redirect_uri, safe='')}"
    )
    print("\n1. Open this URL in your browser and log in to Upstox:")
    print(login_url)
    print("\n2. After login, copy the `code=...` part from the browser address bar.")
    code = input("Paste the auth code here: ").strip()
    token = exchange_auth_code_for_token(api_key, api_secret, redirect_uri, code)
    save_upstox_token(token)
    print(f"\nSaved UPSTOX_ACCESS_TOKEN cleanly to {DEFAULT_ENV_PATH}!")


if __name__ == "__main__":
    main()
