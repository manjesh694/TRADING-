"""Compare SMA 54 vs EMA 54 High/Low with Trend + MinRisk 0.35% across 45m, 30m, 10m."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from backtester import compute_metrics, simulate_trades
from data_loader import _resample_ohlcv, fetch_delta_candles, generate_sample_btcusd
from strategy1_ma54 import compute_htf_trend, generate_strategy1_signals

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def run_ma_type_test(days: int = 60, offline: bool = False, capital: float = 1000.0) -> pd.DataFrame:
    """Test SMA 54 vs EMA 54 High/Low on 45m, 30m, and 10m."""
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

        for ma_type in ("sma", "ema"):
            variants = [
                (
                    f"{ma_type.upper()}54_Trend+MinRisk{min_r}%",
                    generate_strategy1_signals(
                        df,
                        ma_period=54,
                        max_wait_candles=3,
                        rr_ratio=2.0,
                        trend_slope_lookback=5,
                        min_risk_pct=min_r,
                        ma_type=ma_type,  # type: ignore[arg-type]
                    ),
                ),
                (
                    f"{ma_type.upper()}54_Trend+MinRisk+1hTrend",
                    generate_strategy1_signals(
                        df,
                        ma_period=54,
                        max_wait_candles=3,
                        rr_ratio=2.0,
                        trend_slope_lookback=5,
                        min_risk_pct=min_r,
                        htf_trend=htf,
                        ma_type=ma_type,  # type: ignore[arg-type]
                    ),
                ),
                (
                    f"{ma_type.upper()}54_Trend+MinRisk+Vol1.2x",
                    generate_strategy1_signals(
                        df,
                        ma_period=54,
                        max_wait_candles=3,
                        rr_ratio=2.0,
                        trend_slope_lookback=5,
                        min_risk_pct=min_r,
                        volume_multiplier=1.2,
                        ma_type=ma_type,  # type: ignore[arg-type]
                    ),
                ),
                (
                    f"{ma_type.upper()}54_Trend+MinRisk+1h+Vol1.2x",
                    generate_strategy1_signals(
                        df,
                        ma_period=54,
                        max_wait_candles=3,
                        rr_ratio=2.0,
                        trend_slope_lookback=5,
                        min_risk_pct=min_r,
                        volume_multiplier=1.2,
                        htf_trend=htf,
                        ma_type=ma_type,  # type: ignore[arg-type]
                    ),
                ),
            ]
            for label, signals in variants:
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
    out_df.to_csv(RESULTS_DIR / "ema54_vs_sma54.csv", index=False)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare SMA 54 vs EMA 54 High/Low.")
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    df = run_ma_type_test(days=args.days, offline=args.offline)
    print(f"\n=== SMA 54 vs EMA 54 High/Low ({args.days} Days, 1:2 Maker) ===")
    print(df.to_string(index=False))
    print(f"\nSaved to: {RESULTS_DIR / 'ema54_vs_sma54.csv'}")


if __name__ == "__main__":
    main()
