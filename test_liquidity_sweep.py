"""Test Liquidity Sweep strategy and MA54 + Liquidity Sweep across 45m, 30m, 10m."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from backtester import compute_metrics, simulate_trades
from data_loader import _resample_ohlcv, fetch_delta_candles, generate_sample_btcusd
from strategy1_ma54 import compute_htf_trend, generate_strategy1_signals
from strategy3_liquidity_sweep import generate_liquidity_sweep_signals

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def run_sweep_tests(days: int = 60, offline: bool = False, capital: float = 1000.0) -> pd.DataFrame:
    """Evaluate standalone Liquidity Sweep and MA54 + Liquidity Sweep on 45m, 30m, 10m."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if offline:
        df_10m = generate_sample_btcusd("10m", days=days, seed=42)
        df_30m = generate_sample_btcusd("30m", days=days, seed=43)
        df_45m = generate_sample_btcusd("45m", days=days, seed=44)
        df_1h = generate_sample_btcusd("1h", days=days, seed=45)
        source = "offline_sample"
    else:
        print(f"[INFO] Fetching {days}d of 5m & 15m BTCUSD candles from Delta Exchange...", flush=True)
        df_5m = fetch_delta_candles("BTCUSD", timeframe="5m", days=days)
        df_15m = fetch_delta_candles("BTCUSD", timeframe="15m", days=days)
        df_10m = _resample_ohlcv(df_5m, "10min")
        df_30m = _resample_ohlcv(df_15m, "30min")
        df_45m = _resample_ohlcv(df_15m, "45min")
        df_1h = _resample_ohlcv(df_15m, "60min")
        source = "delta_live_history"

    tf_map = {"45m": df_45m, "30m": df_30m, "10m": df_10m}
    rows: list[dict] = []

    for tf, df in tf_map.items():
        htf = compute_htf_trend(df_1h, df.index, ema_period=50)
        min_r = 0.25 if tf == "10m" else 0.35

        experiments = [
            (
                "Sweep_Pure_LB15_1to2",
                generate_liquidity_sweep_signals(df, swing_lookback=15, rr_ratio=2.0, min_risk_pct=min_r),
            ),
            (
                "Sweep_Pure_LB15_1hTrend_1to2",
                generate_liquidity_sweep_signals(
                    df, swing_lookback=15, rr_ratio=2.0, min_risk_pct=min_r, htf_trend=htf
                ),
            ),
            (
                "Sweep_Pure_LB15_1hTrend_1to2.5",
                generate_liquidity_sweep_signals(
                    df, swing_lookback=15, rr_ratio=2.5, min_risk_pct=min_r, htf_trend=htf
                ),
            ),
            (
                "EMA54_1hTrend+Sweep15_1to2",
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
            ),
            (
                "SMA54_1hTrend+Sweep15_1to2",
                generate_strategy1_signals(
                    df,
                    ma_period=54,
                    max_wait_candles=3,
                    rr_ratio=2.0,
                    trend_slope_lookback=5,
                    min_risk_pct=min_r,
                    htf_trend=htf,
                    ma_type="sma",
                    sweep_lookback=15,
                ),
            ),
            (
                "EMA54_No1h+Sweep15_1to2",
                generate_strategy1_signals(
                    df,
                    ma_period=54,
                    max_wait_candles=3,
                    rr_ratio=2.0,
                    trend_slope_lookback=5,
                    min_risk_pct=min_r,
                    ma_type="ema",
                    sweep_lookback=15,
                ),
            ),
        ]

        for label, signals in experiments:
            trades, eq = simulate_trades(
                df,
                signals,
                initial_capital=capital,
                risk_per_trade_pct=1.0,
                fee_pct_per_side=0.02,
            )
            metrics = compute_metrics(trades, eq, initial_capital=capital)
            rows.append({"variant": label, "tf": tf, "source": source, **metrics})

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RESULTS_DIR / "liquidity_sweep_results.csv", index=False)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest Liquidity Sweep setups.")
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    df = run_sweep_tests(days=args.days, offline=args.offline)
    print(f"\n=== Liquidity Sweep Results ({args.days} Days, Maker 0.02%) ===")
    print(df.to_string(index=False))
    print(f"\nSaved to: {RESULTS_DIR / 'liquidity_sweep_results.csv'}")


if __name__ == "__main__":
    main()
