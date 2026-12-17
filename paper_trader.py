"""Live Paper Trading scanner for BTCUSD (Delta Exchange) across 15m, 30m, and 45m.

Upgraded strong live engine:
- Strategies 1, 2 & 3 with body-strength filter (min_body_ratio=0.35)
- Live stale-signal guard (blocks alerts if SL/TP already hit or price drifted)
- Active trade monitor: live R-progress, +1R breakeven alert, TP/SL exit beep & log
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import time
from pathlib import Path

import pandas as pd

from data_loader import _resample_ohlcv, fetch_delta_candles, generate_sample_btcusd
from live_trade_manager import ActiveTradeTracker, count_strategy_consensus, is_signal_still_valid
from strategy1_ma54 import compute_htf_trend, generate_strategy1_signals
from strategy2_inside_candle import generate_strategy2_signals
from strategy3_liquidity_sweep import generate_liquidity_sweep_signals

RESULTS_DIR = Path(__file__).resolve().parent / "results"
PAPER_LOG_PATH = RESULTS_DIR / "paper_trades.csv"
CLOSED_LOG_PATH = RESULTS_DIR / "btc_closed_trades.csv"
ALL_BTC_TIMEFRAMES = ("15m", "30m", "45m")


def scan_btc_signals(
    df_5m: pd.DataFrame,
    df_15m: pd.DataFrame,
    timeframes: tuple[str, ...] | list[str] = ALL_BTC_TIMEFRAMES,
    ma_type: str = "auto",
    lookback_bars: int = 1,
    strict_1h: bool = True,
    min_body_ratio: float = 0.0,
    max_drift_pct: float = 0.45,
    min_agree: int = 1,
) -> list[dict]:
    """Scan closed 15m, 30m, and 45m (plus optional 10m) BTCUSD candles and validate against live price."""
    live_bar = df_5m.iloc[-1]
    df_1h = _resample_ohlcv(df_15m, "60min").iloc[:-1]
    tf_frames = {
        "10m": _resample_ohlcv(df_5m, "10min").iloc[:-1],
        "15m": df_15m.iloc[:-1],
        "30m": _resample_ohlcv(df_15m, "30min").iloc[:-1],
        "45m": _resample_ohlcv(df_15m, "45min").iloc[:-1],
    }

    raw_alerts: list[dict] = []
    for tf in timeframes:
        closed_df = tf_frames.get(tf)
        if closed_df is None or len(closed_df) < 60:
            continue

        htf_series = compute_htf_trend(df_1h, closed_df.index, ema_period=50)
        htf_filter = htf_series if strict_1h else None

        min_r = 0.25 if tf in ("10m", "15m") else 0.35
        vol_mult = 1.2 if tf in ("10m", "15m", "30m") else 0.0
        effective_ma = (
            "sma" if tf in ("10m", "15m", "30m") and ma_type == "auto" else ("ema" if ma_type == "auto" else ma_type)
        )
        sweep_rr = 2.5 if tf in ("30m", "45m") else 2.0

        s1 = generate_strategy1_signals(
            closed_df,
            ma_period=54,
            max_wait_candles=3,
            rr_ratio=2.0,
            trend_slope_lookback=5,
            min_risk_pct=min_r,
            volume_multiplier=vol_mult,
            htf_trend=htf_filter,
            ma_type=effective_ma,  # type: ignore[arg-type]
            min_body_ratio=min_body_ratio,
        )
        s1_sweep = generate_strategy1_signals(
            closed_df,
            ma_period=54,
            max_wait_candles=3,
            rr_ratio=2.0,
            trend_slope_lookback=5,
            min_risk_pct=min_r,
            htf_trend=htf_filter,
            ma_type="ema",
            sweep_lookback=15,
            min_body_ratio=min_body_ratio,
        )
        s2 = generate_strategy2_signals(
            closed_df,
            session_mode="all",
            range_mode="mother",
            max_wait_candles=1,
            rr_ratio=2.0,
            min_risk_pct=min_r,
        )
        s3 = generate_liquidity_sweep_signals(
            closed_df,
            swing_lookback=15,
            rr_ratio=sweep_rr,
            min_risk_pct=min_r,
            htf_trend=htf_filter,
            min_body_ratio=min_body_ratio,
        )

        min_idx = max(0, len(closed_df) - lookback_bars)
        consensus_win = 12 if tf == "10m" else 6
        s1_group = s1 + s1_sweep
        for sig in s1_group + s2 + s3:
            if sig.entry_idx < min_idx:
                continue
            agree_count = count_strategy_consensus(
                sig.entry_idx, sig.side, s1_group, s2, s3, window_bars=consensus_win
            )
            if agree_count < min_agree:
                continue
            valid, validity_msg = is_signal_still_valid(
                sig.side,
                sig.entry_price,
                sig.sl_price,
                sig.tp_price,
                live_bar=live_bar,
                max_drift_pct=max_drift_pct,
            )
            htf_val = int(htf_series.iloc[sig.entry_idx])
            htf_label = "BULL" if htf_val == 1 else ("BEAR" if htf_val == -1 else "FLAT")
            raw_alerts.append(
                {
                    "timeframe": tf,
                    "entry_time": str(sig.entry_time),
                    "reason": sig.reason,
                    "side": sig.side,
                    "1h_trend": htf_label,
                    "agree": f"{agree_count}/3",
                    "entry_price": round(sig.entry_price, 2),
                    "sl_price": round(sig.sl_price, 2),
                    "tp_price": round(sig.tp_price, 2),
                    "valid": valid,
                    "status": validity_msg,
                }
            )

    for a in raw_alerts:
        a["grade"] = "STRONG" if (a["agree"] in ("2/3", "3/3") or a["timeframe"] in ("30m", "45m")) else "NORMAL"
    return raw_alerts


def append_paper_alerts(alerts: list[dict]) -> None:
    """Persist valid paper trade alerts to CSV."""
    valid_alerts = [a for a in alerts if a["valid"]]
    if not valid_alerts:
        return
    PAPER_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(valid_alerts)
    if PAPER_LOG_PATH.exists():
        old_df = pd.read_csv(PAPER_LOG_PATH)
        combined = pd.concat([old_df, new_df], ignore_index=True).drop_duplicates(
            subset=["timeframe", "entry_time", "reason", "side"]
        )
    else:
        combined = new_df
    combined.to_csv(PAPER_LOG_PATH, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Strong BTCUSD live paper-trading scanner.")
    parser.add_argument("--timeframes", nargs="+", default=list(ALL_BTC_TIMEFRAMES))
    parser.add_argument("--ma-type", choices=["auto", "ema", "sma"], default="auto")
    parser.add_argument("--lookback-bars", type=int, default=1)
    parser.add_argument("--allow-counter-1h", action="store_true")
    parser.add_argument("--min-agree", type=int, choices=[1, 2, 3], default=2, help="Min strategies agreeing (1, 2, or 3).")
    parser.add_argument("--max-open", type=int, default=1, help="Max simultaneous open paper trades.")
    parser.add_argument("--poll-seconds", type=int, default=15)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    print(f"Starting Fast BTCUSD Scanner ({', '.join(args.timeframes)} | Poll={args.poll_seconds}s | BE@+1R | Stale-SL Guard)...")
    seen_keys: set[tuple[str, str, str, str]] = set()
    tracker = ActiveTradeTracker(closed_log_path=CLOSED_LOG_PATH, max_open_trades=args.max_open)

    while True:
        try:
            if args.offline:
                df_5m = generate_sample_btcusd("5m", days=4)
                df_15m = generate_sample_btcusd("15m", days=4)
            else:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fut_5m = pool.submit(fetch_delta_candles, "BTCUSD", "5m", 4)
                    fut_15m = pool.submit(fetch_delta_candles, "BTCUSD", "15m", 4)
                    df_5m = fut_5m.result()
                    df_15m = fut_15m.result()

            live_bar = df_5m.iloc[-1]
            for msg in tracker.update_on_bar(live_bar, ring_bell=not args.offline):
                print(msg)

            alerts = scan_btc_signals(
                df_5m,
                df_15m,
                timeframes=args.timeframes,
                ma_type=args.ma_type,
                lookback_bars=args.lookback_bars,
                strict_1h=not args.allow_counter_1h,
                min_agree=args.min_agree,
            )

            fresh = []
            for a in alerts:
                key = (a["timeframe"], a["entry_time"], a["reason"], a["side"])
                if key not in seen_keys:
                    seen_keys.add(key)
                    fresh.append(a)

            if fresh:
                append_paper_alerts(fresh)
                for a in fresh:
                    if not a["valid"]:
                        print(
                            f"[SKIPPED-{a['status']}] {a['timeframe']} | {a['reason']} | {a['side']} "
                            f"@ {a['entry_price']} | {a['entry_time']}"
                        )
                        continue
                    opened = tracker.open_trade(
                        timeframe=a["timeframe"],
                        strategy=a["reason"],
                        side=a["side"],
                        label=f"{a['reason']} {a['side']}",
                        entry_time=a["entry_time"],
                        entry_price=a["entry_price"],
                        sl_price=a["sl_price"],
                        tp_price=a["tp_price"],
                    )
                    tag = "OPENED" if opened else "ALERT_SLOT_FULL"
                    bell = "\a" if (opened and not args.offline) else ""
                    print(
                        f"{bell}[{tag} | {a['grade']} | {a['agree']}] {a['timeframe']} | {a['reason']} | {a['side']} "
                        f"| 1h={a['1h_trend']} @ {a['entry_price']} | SL={a['sl_price']} | TP={a['tp_price']} | {a['entry_time']}"
                    )
            elif not tracker.positions:
                print(f"[SCAN] BTCUSD ({', '.join(args.timeframes)}): No new valid signal (Now={float(live_bar['Close']):.1f}).")
        except Exception as exc:
            print(f"[WARN] BTCUSD scan failed: {exc}")

        if args.once:
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
