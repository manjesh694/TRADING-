"""Backtest Indian SENSEX (^BSESN) specifically for October & November 2026."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from backtester import compute_metrics, simulate_trades
from data_loader import _resample_ohlcv, fetch_yahoo_candles, generate_sample_sensex
from strategy1_ma54 import compute_htf_trend, generate_strategy1_signals
from strategy2_inside_candle import generate_strategy2_signals
from strategy3_liquidity_sweep import generate_liquidity_sweep_signals

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _evaluate_window(
    df_tf: pd.DataFrame,
    df_1h: pd.DataFrame,
    tf: str,
    month_mask: pd.Series,
    period_label: str,
    capital: float,
) -> list[dict]:
    """Generate signals on full frame (full warmup) and simulate only signals in month_mask."""
    if not month_mask.any():
        return []

    htf = compute_htf_trend(df_1h, df_tf.index, ema_period=50)
    min_r = 0.04 if tf in ("5m", "10m") else 0.08
    sweep_rr = 2.5 if tf == "30m" else 2.0

    allowed_times = set(df_tf.index[month_mask])
    start_date = str(df_tf.index[month_mask][0].date())
    end_date = str(df_tf.index[month_mask][-1].date())
    candle_count = int(month_mask.sum())

    experiments = [
        (
            "S1_SMA54_1hTrend",
            generate_strategy1_signals(
                df_tf,
                ma_period=54,
                max_wait_candles=3,
                rr_ratio=2.0,
                trend_slope_lookback=5,
                min_risk_pct=min_r,
                htf_trend=htf,
                ma_type="sma",
            ),
        ),
        (
            "S1_EMA54_1hTrend+Sweep",
            generate_strategy1_signals(
                df_tf,
                ma_period=54,
                max_wait_candles=3,
                rr_ratio=2.0,
                trend_slope_lookback=5,
                min_risk_pct=min_r,
                htf_trend=htf,
                ma_type="ema",
                sweep_lookback=15,
            ),
        ),
        (
            "S2_Inside_Mother_AllDay",
            generate_strategy2_signals(
                df_tf,
                session_mode="all",
                range_mode="mother",
                max_wait_candles=1,
                rr_ratio=2.0,
                min_risk_pct=min_r,
            ),
        ),
        (
            "S3_Sweep_1hTrend",
            generate_liquidity_sweep_signals(
                df_tf,
                swing_lookback=15,
                rr_ratio=sweep_rr,
                min_risk_pct=min_r,
                htf_trend=htf,
            ),
        ),
    ]

    rows: list[dict] = []
    for label, signals in experiments:
        month_signals = [s for s in signals if s.entry_time in allowed_times]
        trades, eq = simulate_trades(
            df_tf,
            month_signals,
            initial_capital=capital,
            risk_per_trade_pct=1.0,
            fee_pct_per_side=0.02,
            intraday_squareoff_hhmm=(15, 20),
        )
        metrics = compute_metrics(trades, eq.loc[month_mask], initial_capital=capital)
        rows.append(
            {
                "period": period_label,
                "date_range": f"{start_date}..{end_date}",
                "tf": tf,
                "strategy": label,
                "candles": candle_count,
                **metrics,
            }
        )
    return rows


def run_oct_nov(offline: bool = False, capital: float = 100000.0) -> pd.DataFrame:
    """Evaluate SENSEX intraday for October 2026, November 2026, and Oct+Nov combined."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if offline:
        df_5m = generate_sample_sensex("5m", days=60, seed=101)
        df_15m = generate_sample_sensex("15m", days=60, seed=101)
    else:
        print("[INFO] Fetching 60d SENSEX (^BSESN) 5m & 15m data from Yahoo Finance...", flush=True)
        df_5m = fetch_yahoo_candles("^BSESN", interval="5m", range_str="60d")
        df_15m = fetch_yahoo_candles("^BSESN", interval="15m", range_str="60d")

    df_1h = _resample_ohlcv(df_15m, "60min", offset="15min")
    tf_frames = {
        "5m": df_5m,
        "10m": _resample_ohlcv(df_5m, "10min", offset="15min"),
        "30m": _resample_ohlcv(df_15m, "30min", offset="15min"),
        "45m": _resample_ohlcv(df_15m, "45min", offset="15min"),
    }

    rows: list[dict] = []
    for tf, df_tf in tf_frames.items():
        oct_mask = (df_tf.index.year == 2026) & (df_tf.index.month == 10)
        nov_mask = (df_tf.index.year == 2026) & (df_tf.index.month == 11)
        oct_nov_mask = oct_mask | nov_mask

        rows.extend(_evaluate_window(df_tf, df_1h, tf, oct_mask, "Oct_2026", capital))
        rows.extend(_evaluate_window(df_tf, df_1h, tf, nov_mask, "Nov_2026", capital))
        rows.extend(_evaluate_window(df_tf, df_1h, tf, oct_nov_mask, "Oct+Nov_2026", capital))

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RESULTS_DIR / "sensex_oct_nov_results.csv", index=False)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest SENSEX for October & November 2026.")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--capital", type=float, default=100000.0)
    args = parser.parse_args()

    df = run_oct_nov(offline=args.offline, capital=args.capital)
    print("\n=== SENSEX (^BSESN) October & November 2026 Intraday Results ===")
    print(df.to_string(index=False))
    print(f"\nSaved to: {RESULTS_DIR / 'sensex_oct_nov_results.csv'}")


if __name__ == "__main__":
    main()
