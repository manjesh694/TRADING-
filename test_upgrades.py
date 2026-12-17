"""Test Strategy 1 & 2 upgrades across 10m, 30m, and 45m timeframes on Delta Exchange data."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from backtester import compute_metrics, simulate_trades
from data_loader import _resample_ohlcv, fetch_delta_candles, generate_sample_btcusd
from strategy1_ma54 import compute_htf_trend, generate_strategy1_signals
from strategy2_inside_candle import generate_strategy2_signals

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def run_upgrades(days: int = 60, offline: bool = False, capital: float = 1000.0) -> pd.DataFrame:
    """Fetch 5m & 15m once, build 10m/30m/45m/1h bars, and test all upgrades."""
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

    tf_map = {"10m": df_10m, "30m": df_30m, "45m": df_45m}
    rows: list[dict] = []

    for tf, df in tf_map.items():
        htf = compute_htf_trend(df_1h, df.index, ema_period=50)
        # Scale min_risk_pct reasonably for larger timeframes.
        min_r = 0.25 if tf == "10m" else 0.35

        experiments = [
            (
                "S1_Baseline_1to2_Taker",
                generate_strategy1_signals(df, ma_period=54, max_wait_candles=3, rr_ratio=2.0),
                0.05,
                None,
            ),
            (
                "S1_Trend+MinRisk_1to2_Maker",
                generate_strategy1_signals(
                    df, ma_period=54, max_wait_candles=3, rr_ratio=2.0, trend_slope_lookback=5, min_risk_pct=min_r
                ),
                0.02,
                None,
            ),
            (
                "S1_+Vol1.2x_1to2_Maker",
                generate_strategy1_signals(
                    df,
                    ma_period=54,
                    max_wait_candles=3,
                    rr_ratio=2.0,
                    trend_slope_lookback=5,
                    min_risk_pct=min_r,
                    volume_multiplier=1.2,
                ),
                0.02,
                None,
            ),
            (
                "S1_+1hTrend_1to2_Maker",
                generate_strategy1_signals(
                    df,
                    ma_period=54,
                    max_wait_candles=3,
                    rr_ratio=2.0,
                    trend_slope_lookback=5,
                    min_risk_pct=min_r,
                    htf_trend=htf,
                ),
                0.02,
                None,
            ),
            (
                "S1_+1hTrend+Vol1.2x_1to2",
                generate_strategy1_signals(
                    df,
                    ma_period=54,
                    max_wait_candles=3,
                    rr_ratio=2.0,
                    trend_slope_lookback=5,
                    min_risk_pct=min_r,
                    volume_multiplier=1.2,
                    htf_trend=htf,
                ),
                0.02,
                None,
            ),
            (
                "S1_Full_BE1R_1to2.5",
                generate_strategy1_signals(
                    df,
                    ma_period=54,
                    max_wait_candles=3,
                    rr_ratio=2.5,
                    trend_slope_lookback=5,
                    min_risk_pct=min_r,
                    volume_multiplier=1.2,
                    htf_trend=htf,
                ),
                0.02,
                1.0,
            ),
            (
                "S1_Full_BE1R_1to3.0",
                generate_strategy1_signals(
                    df,
                    ma_period=54,
                    max_wait_candles=3,
                    rr_ratio=3.0,
                    trend_slope_lookback=5,
                    min_risk_pct=min_r,
                    volume_multiplier=1.2,
                    htf_trend=htf,
                ),
                0.02,
                1.0,
            ),
            (
                "S1_Full_NoBE_1to3.0",
                generate_strategy1_signals(
                    df,
                    ma_period=54,
                    max_wait_candles=3,
                    rr_ratio=3.0,
                    trend_slope_lookback=5,
                    min_risk_pct=min_r,
                    volume_multiplier=1.2,
                    htf_trend=htf,
                ),
                0.02,
                None,
            ),
            (
                "S1_1hTrend_BE1R_1to2.5",
                generate_strategy1_signals(
                    df,
                    ma_period=54,
                    max_wait_candles=3,
                    rr_ratio=2.5,
                    trend_slope_lookback=5,
                    min_risk_pct=min_r,
                    htf_trend=htf,
                ),
                0.02,
                1.0,
            ),
            (
                "S1_1hTrend_NoBE_1to3.0",
                generate_strategy1_signals(
                    df,
                    ma_period=54,
                    max_wait_candles=3,
                    rr_ratio=3.0,
                    trend_slope_lookback=5,
                    min_risk_pct=min_r,
                    htf_trend=htf,
                ),
                0.02,
                None,
            ),
            (
                "S2_120_PM_only_1to2",
                generate_strategy2_signals(df, session_mode="pm", range_mode="mother", max_wait_candles=1, rr_ratio=2.0),
                0.02,
                None,
            ),
            (
                "S2_120_AM_only_1to2",
                generate_strategy2_signals(df, session_mode="am", range_mode="mother", max_wait_candles=1, rr_ratio=2.0),
                0.02,
                None,
            ),
            (
                "S2_24x7_MinRisk_1to2",
                generate_strategy2_signals(
                    df, session_mode="all", range_mode="mother", max_wait_candles=1, rr_ratio=2.0, min_risk_pct=min_r
                ),
                0.02,
                None,
            ),
        ]

        for label, signals, fee_pct, be_r in experiments:
            trades, eq = simulate_trades(
                df,
                signals,
                initial_capital=capital,
                risk_per_trade_pct=1.0,
                fee_pct_per_side=fee_pct,
                breakeven_trigger_r=be_r,
            )
            metrics = compute_metrics(trades, eq, initial_capital=capital)
            be_hits = sum(1 for t in trades if t.outcome == "BE")
            rows.append(
                {
                    "variant": label,
                    "tf": tf,
                    "source": source,
                    "candles": len(df),
                    "be_exits": be_hits,
                    **metrics,
                }
            )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(RESULTS_DIR / "upgrades_comparison.csv", index=False)
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Test upgraded strategies across 10m, 30m, 45m.")
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--capital", type=float, default=1000.0)
    args = parser.parse_args()

    df = run_upgrades(days=args.days, offline=args.offline, capital=args.capital)
    print(f"\n=== Upgraded Results ({args.days} Days: 10m, 30m, 45m) ===")
    print(df.to_string(index=False))
    print(f"\nSaved to: {RESULTS_DIR / 'upgrades_comparison.csv'}")


if __name__ == "__main__":
    main()
