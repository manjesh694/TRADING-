"""Market data loader for BTCUSD (Delta Exchange India/Global, CSV, or offline sample)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import requests

IST = timezone(timedelta(hours=5, minutes=30))

DELTA_ENDPOINTS = (
    "https://api.india.delta.exchange/v2/history/candles",
    "https://api.delta.exchange/v2/history/candles",
)

# Native Delta resolutions mapped to pandas resample rules when resampling is needed.
RESAMPLE_MAP: dict[str, tuple[str, str | None]] = {
    "3m": ("3m", None),
    "5m": ("5m", None),
    "10m": ("5m", "10min"),
    "15m": ("15m", None),
    "30m": ("30m", None),
    "45m": ("15m", "45min"),
    "1h": ("1h", None),
}


def _resample_ohlcv(df: pd.DataFrame, rule: str, offset: str | None = None) -> pd.DataFrame:
    """Resample OHLCV dataframe cleanly without partial-candle leakage."""
    agg = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    kwargs = {"label": "left", "closed": "left"}
    if offset:
        kwargs["offset"] = offset
    resampled = df.resample(rule, **kwargs).agg(agg).dropna()
    return resampled


_YAHOO_SESSION = requests.Session()
_YAHOO_SESSION.headers.update({"User-Agent": "Mozilla/5.0"})


def fetch_yahoo_candles(
    symbol: str = "^BSESN",
    interval: Literal["1m", "5m", "15m", "1h"] = "5m",
    range_str: str = "60d",
    timeout: int = 10,
) -> pd.DataFrame:
    """Fetch intraday OHLCV candles from Yahoo Finance public chart API in IST."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    params = {"interval": interval, "range": range_str, "includePrePost": "false"}

    resp = _YAHOO_SESSION.get(url, params=params, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()

    chart = payload.get("chart", {})
    if chart.get("error"):
        raise ValueError(f"Yahoo Finance error for {symbol}: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise ValueError(f"No Yahoo Finance data returned for {symbol} ({interval}, {range_str}).")

    res0 = results[0]
    timestamps = res0.get("timestamp") or []
    quote = (res0.get("indicators", {}).get("quote") or [{}])[0]

    df = pd.DataFrame(
        {
            "Timestamp": pd.to_datetime(timestamps, unit="s", utc=True).tz_convert(IST),
            "Open": quote.get("open"),
            "High": quote.get("high"),
            "Low": quote.get("low"),
            "Close": quote.get("close"),
            "Volume": quote.get("volume"),
        }
    )
    for col in ("Open", "High", "Low", "Close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df.drop_duplicates(subset=["Timestamp"]).sort_values("Timestamp").set_index("Timestamp")

    # Keep regular Indian market hours (09:15 to 15:29 IST) for Indian symbols.
    if symbol.startswith("^BSE") or symbol.startswith("^NSE") or symbol.endswith((".NS", ".BO")):
        hhmm = df.index.hour * 60 + df.index.minute
        df = df[(hhmm >= 9 * 60 + 15) & (hhmm < 15 * 60 + 30)]

    return df


def fetch_delta_candles(
    symbol: str = "BTCUSD",
    timeframe: Literal["3m", "5m", "10m", "15m", "30m", "45m", "1h"] = "10m",
    days: int = 14,
    timeout: int = 10,
) -> pd.DataFrame:
    """Fetch historical OHLCV candles from Delta Exchange public API in IST."""
    if timeframe not in RESAMPLE_MAP:
        raise ValueError(f"Unsupported timeframe '{timeframe}'. Use one of {list(RESAMPLE_MAP)}.")

    api_res, resample_rule = RESAMPLE_MAP[timeframe]
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days)

    # 5 days of 5m = 1,440 candles; 3 days of 3m = 1,440 candles (under Delta's 2,000 limit).
    chunk_days = 3 if api_res == "3m" else 5
    chunk_seconds = chunk_days * 24 * 3600
    all_rows: list[dict] = []
    start_ts = int(start_dt.timestamp())
    end_ts = int(end_dt.timestamp())

    working_url: str | None = None
    with requests.Session() as session:
        for cur_start in range(start_ts, end_ts, chunk_seconds):
            cur_end = min(cur_start + chunk_seconds, end_ts)
            params = {
                "resolution": api_res,
                "symbol": symbol,
                "start": cur_start,
                "end": cur_end,
            }
            urls_to_try = [working_url] if working_url else list(DELTA_ENDPOINTS)
            resp_data = None
            for url in urls_to_try:
                try:
                    resp = session.get(url, params=params, timeout=timeout)
                    resp.raise_for_status()
                    payload = resp.json()
                    if payload.get("success") and isinstance(payload.get("result"), list):
                        working_url = url
                        resp_data = payload["result"]
                        break
                except requests.RequestException:
                    continue

            if resp_data is None:
                raise ConnectionError("Could not reach Delta Exchange candle API.")
            all_rows.extend(resp_data)

    if not all_rows:
        raise ValueError(f"No candles returned for {symbol} ({timeframe}).")

    df = pd.DataFrame(all_rows)
    df["Timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert(IST)
    df = df.rename(
        columns={
            "open": "Open",
            "high": "High",
            "low": "Low",
            "close": "Close",
            "volume": "Volume",
        }
    )
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[["Timestamp", "Open", "High", "Low", "Close", "Volume"]].dropna()
    df = df.drop_duplicates(subset=["Timestamp"]).sort_values("Timestamp").set_index("Timestamp")

    if resample_rule:
        df = _resample_ohlcv(df, resample_rule)

    return df


def load_csv_candles(csv_path: str | Path) -> pd.DataFrame:
    """Load OHLCV data from a CSV with Timestamp, Open, High, Low, Close, Volume."""
    df = pd.read_csv(csv_path)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    if df["Timestamp"].dt.tz is None:
        df["Timestamp"] = df["Timestamp"].dt.tz_localize(IST)
    else:
        df["Timestamp"] = df["Timestamp"].dt.tz_convert(IST)
    df = df.sort_values("Timestamp").set_index("Timestamp")
    return df[["Open", "High", "Low", "Close", "Volume"]]


def generate_sample_btcusd(
    timeframe: Literal["3m", "5m", "10m", "15m", "30m", "45m", "1h"] = "10m",
    days: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic offline BTCUSD OHLCV data for testing without internet."""
    freq_map = {
        "3m": "3min",
        "5m": "5min",
        "10m": "10min",
        "15m": "15min",
        "30m": "30min",
        "45m": "45min",
        "1h": "1h",
    }
    if timeframe not in freq_map:
        raise ValueError(f"Unsupported timeframe '{timeframe}'.")

    rng = np.random.default_rng(seed)
    end_dt = datetime.now(IST).replace(second=0, microsecond=0)
    start_dt = end_dt - timedelta(days=days)
    index = pd.date_range(start=start_dt, end=end_dt, freq=freq_map[timeframe], tz=IST)

    n = len(index)
    # Regime-switching drift + volatility to produce clean trends, channels, and inside bars.
    regimes = np.sin(np.linspace(0, 8 * np.pi, n)) * 0.00025
    scale = {
        "3m": 0.0018,
        "5m": 0.0023,
        "10m": 0.0032,
        "15m": 0.0040,
        "30m": 0.0055,
        "45m": 0.0068,
        "1h": 0.0078,
    }[timeframe]
    returns = regimes + rng.normal(0.0, scale, size=n)

    closes = 46800.0 * np.exp(np.cumsum(returns))
    opens = np.roll(closes, 1)
    opens[0] = closes[0] * (1.0 - rng.normal(0.0, scale * 0.5))

    wick_up = np.abs(rng.normal(0.0, scale * 0.7, size=n)) * np.maximum(opens, closes)
    wick_dn = np.abs(rng.normal(0.0, scale * 0.7, size=n)) * np.minimum(opens, closes)

    highs = np.maximum(opens, closes) + wick_up
    lows = np.minimum(opens, closes) - wick_dn
    volumes = rng.uniform(150.0, 950.0, size=n)

    return pd.DataFrame(
        {
            "Open": np.round(opens, 1),
            "High": np.round(highs, 1),
            "Low": np.round(lows, 1),
            "Close": np.round(closes, 1),
            "Volume": np.round(volumes, 2),
        },
        index=index,
    )


def generate_sample_sensex(
    timeframe: Literal["3m", "5m", "10m", "15m", "30m", "45m", "1h"] = "10m",
    days: int = 30,
    seed: int = 101,
) -> pd.DataFrame:
    """Generate realistic offline SENSEX intraday OHLCV bars (09:15-15:25 IST, Mon-Fri)."""
    freq_map = {
        "3m": "3min",
        "5m": "5min",
        "10m": "10min",
        "15m": "15min",
        "30m": "30min",
        "45m": "45min",
        "1h": "1h",
    }
    if timeframe not in freq_map:
        raise ValueError(f"Unsupported timeframe '{timeframe}'.")

    rng = np.random.default_rng(seed)
    end_day = datetime.now(IST).date()
    start_day = end_day - timedelta(days=days)
    biz_days = pd.bdate_range(start=start_day, end=end_day, tz=IST)

    day_indices = []
    for d in biz_days:
        s_dt = d.replace(hour=9, minute=15, second=0, microsecond=0)
        e_dt = d.replace(hour=15, minute=25, second=0, microsecond=0)
        day_indices.append(pd.date_range(start=s_dt, end=e_dt, freq=freq_map[timeframe]))
    index = day_indices[0].append(day_indices[1:]) if len(day_indices) > 1 else day_indices[0]

    n = len(index)
    scale = {
        "3m": 0.0008,
        "5m": 0.0010,
        "10m": 0.0014,
        "15m": 0.0017,
        "30m": 0.0024,
        "45m": 0.0029,
        "1h": 0.0034,
    }[timeframe]
    returns = np.sin(np.linspace(0, 6 * np.pi, n)) * 0.0001 + rng.normal(0.0, scale, size=n)
    closes = 81500.0 * np.exp(np.cumsum(returns))
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    highs = np.maximum(opens, closes) + np.abs(rng.normal(0.0, scale * 0.6, size=n)) * closes
    lows = np.minimum(opens, closes) - np.abs(rng.normal(0.0, scale * 0.6, size=n)) * closes

    return pd.DataFrame(
        {
            "Open": np.round(opens, 2),
            "High": np.round(highs, 2),
            "Low": np.round(lows, 2),
            "Close": np.round(closes, 2),
            "Volume": np.zeros(n, dtype=float),
        },
        index=index,
    )
