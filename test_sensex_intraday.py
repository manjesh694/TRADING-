"""Backtest Indian SENSEX (^BSESN) intraday across 3m, 5m, 10m, 15m, 30m, and 45m."""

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


def run_sensex_suite(offline: bool = False, capital: float = 100000.0) -> pd.DataFrame:
    """Run all strategies on SENSEX intraday with 15:20 IST MIS square-off."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if offline:
        tf_data = {
            "3m": (generate_sample_sensex("3m", days=7), "7d_offline"),
            "5m": (generate_sample_sensex("5m", days=60), "60d_offline"),
            "10m": (generate_sample_sensex("10m", days=60), "60d_offline"),
            "15m": (generate_sample_sensex("15m", days=60), "60d_offline"),
            "30m": (generate_sample_sensex("30m", days=60), "60d_offline"),
            "45m": (generate_sample_sensex("45m", days=60), "60d_offline"),
        }
        df_1h = generate_sample_sensex("1h", days=60)
    else:
        print("[INFO] Fetching SENSEX (^BSESN) intraday candles from Yahoo Finance...", flush=True)
        df_1m = fetch_yahoo_candles("^BSESN", interval="1m", range_str="7d")
        df_5m = fetch_yahoo_candles("^BSESN", interval="5m", range_str="60d")
        df_15m = fetch_yahoo_candles("^BSESN", interval="15m", range_str="60d")

        # Align resampled candles to 09:15 IST Indian market open.
        df_3m = _resample_ohlcv(df_1m, "3min", offset="15min")
        df_10m = _resample_ohlcv(df_5m, "10min", offset="15min")
        df_30m = _resample_ohlcv(df_15m, "30min", offset="15min")
        df_45m = _resample_ohlcv(df_15m, "45min", offset="15min")
        df_1h = _resample_ohlcv(df_15m, "60min", offset="15min")

        tf_data = {
            "3m": (df_3m, "7d_yahoo"),
            "5m": (df_5m, "60d_yahoo"),
            "10m": (df_10m, "60d_yahoo"),
            "15m": (df_15m, "60d_yahoo"),
            "30m": (df_30m, "60d_yahoo"),
            "45m": (df_45m, "60d_yahoo"),
        }

    rows: list[dict] = []
    for tf, (df, window_src) in tf_data.items():
        htf = compute_htf_trend(df_1h, df.index, ema_period=50)
        # Index moves are tighter than BTC; use realistic 0.08% min risk for 30m/45m, 0.04% for 3m/5m/10m.
        min_r = 0.04 if tf in ("3m", "5m", "10m") else 0.08

        experiments = [
            (
                "S1_SMA54_Trend+MinRisk",
                generate_strategy1_signals(
                    df, ma_period=54, max_wait_candles=3, rr_ratio=2.0, trend_slope_lookback=5, min_risk_pct=min_r, ma_type="sma"
                ),
                2.0,
            ),
            (
                "S1_EMA54_1hTrend+MinRisk",
                generate_strategy1_signals(
                    df,
                    ma_period=54,
                    max_wait_candles=3,
                    rr_ratio=2.0,
                    trend_slope_lookback=5,
                    min_risk_pct=min_r,
                    htf_trend=htf,
                    ma_type="ema",
                ),
                2.0,
            ),
            (
                "S1_SMA54_1hTrend+MinRisk",
                generate_strategy1_signals(
                    df,
                    ma_period=54,
                    max_wait_candles=3,
                    rr_ratio=2.0,
                    trend_slope_lookback=5,
                    min_risk_pct=min_r,
                    htf_trend=htf,
                    ma_type="sma",
                ),
                2.0,
            ),
            (
                "S2_120_PM_Inside_1to2",
                generate_strategy2_signals(
                    df, session_mode="pm", range_mode="mother", max_wait_candles=1, rr_ratio=2.0, min_risk_pct=0.0
                ),
                2.0,
            ),
            (
                "S2_AllSession_Inside_1to2",
                generate_strategy2_signals(
                    df, session_mode="all", range_mode="mother", max_wait_candles=1, rr_ratio=2.0, min_risk_pct=min_r
                ),
                2.0,
            ),
            (
                "S3_Sweep_1hTrend_1to2",
                generate_liquidity_sweep_signals(
                    df, swing_lookback=15, rr_ratio=2.0, min_risk_pct=min_r, htf_trend=htf
                ),
                2.0,
            ),
            (
                "S3_Sweep_1hTrend_1to2.5",
                generate_liquidity_sweep_signals(
                    df, swing_lookback=15, rr_ratio=2.5, min_risk_pct=min_r, htf_trend=htf
                ),
                2.5,
            ),
            (
                "S1_EMA54_1hTrend+Sweep15",
                generate_strategy1_signals(
                    df,
                    ma_period=54,
                    max_wait_candles=3,
                    rr_ratio=2.0,
                    trend_slope_lookback=5,
                    min_risk_pct=min_r,
                    htf_trend=htf,
                    ma_type="ema",
                    sweep_lookback=15,
                ),
                2.0,
            ),
        ]

        for label, signals, rr in experiments:
            trades, eq = simulate_trades(
                df,
                signals,
                initial_capital=capital,
                risk_per_trade_pct=1.0,
                fee_pct_per_side=0.02,
                intraday_squareoff_hhmm=(15, 20),
            )
            metrics = compute_metrics(trades, eq, initial_capital=capital)
            mis_exits = sum(1 for t in trades if t.outcome == "MIS")
            rows.append(
                {
                    "strategy": label,
                    "tf": tf,
                    "window": window_src,
                    "candles": len(df),
                    "rr": rr,
                    "mis_exits": mis_exits,
                    **metrics,
                }
            )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS_DIR / "sensex_intraday_results.csv", index=False)
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest Indian SENSEX intraday across 3m, 5m, 10m, 15m, 30m, 45m.")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--capital", type=float, default=100000.0)
    args = parser.parse_args()

    df = run_sensex_suite(offline=args.offline, capital=args.capital)
    print("\n=== SENSEX (^BSESN) Intraday Results (15:20 IST MIS Square-Off, 1% Risk/Trade) ===")
    print(df.to_string(index=False))
    print(f"\nSaved to: {RESULTS_DIR / 'sensex_intraday_results.csv'}")


if __name__ == "__main__":
    main()
