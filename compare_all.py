"""Compare Strategy 2 (1:20 PM vs 1:20 AM vs All Times 24/7) and Strategy 1 variants."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from backtester import compute_metrics, simulate_trades
from data_loader import fetch_delta_candles, generate_sample_btcusd
from strategy1_ma54 import generate_strategy1_signals
from strategy2_inside_candle import generate_strategy2_signals

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def run_comparison(timeframes: list[str], days: int, offline: bool, capital: float) -> pd.DataFrame:
    """Run all Strategy 1 & 2 comparisons across requested timeframes."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    cached_5m: pd.DataFrame | None = None
    for tf in timeframes:
        print(f"[INFO] Preparing {tf} data ({days} days)...", flush=True)
        if offline:
            df = generate_sample_btcusd(timeframe=tf, days=days)  # type: ignore[arg-type]
            source = "offline_sample"
        else:
            if tf in ("5m", "10m") and cached_5m is None:
                cached_5m = fetch_delta_candles(symbol="BTCUSD", timeframe="5m", days=days)
            if tf == "5m" and cached_5m is not None:
                df = cached_5m
            elif tf == "10m" and cached_5m is not None:
                from data_loader import _resample_ohlcv

                df = _resample_ohlcv(cached_5m, "10min")
            else:
                df = fetch_delta_candles(symbol="BTCUSD", timeframe=tf, days=days)  # type: ignore[arg-type]
            source = "delta_live_history"
        print(f"[INFO] Running strategies on {tf} ({len(df)} candles)...", flush=True)

        variants = [
            (
                "S2_120_PM_only",
                generate_strategy2_signals(df, session_mode="pm", range_mode="mother", max_wait_candles=1),
                0.05,
            ),
            (
                "S2_120_AM_only",
                generate_strategy2_signals(df, session_mode="am", range_mode="mother", max_wait_candles=1),
                0.05,
            ),
            (
                "S2_120_PM_and_AM",
                generate_strategy2_signals(df, session_mode="both", range_mode="mother", max_wait_candles=1),
                0.05,
            ),
            (
                "S2_All_Times_24x7",
                generate_strategy2_signals(df, session_mode="all", range_mode="mother", max_wait_candles=1),
                0.05,
            ),
            (
                "S2_All_Times_MinRisk0.25%",
                generate_strategy2_signals(
                    df, session_mode="all", range_mode="mother", max_wait_candles=1, min_risk_pct=0.25
                ),
                0.05,
            ),
            (
                "S1_MA54_Baseline",
                generate_strategy1_signals(df, ma_period=54, max_wait_candles=3),
                0.05,
            ),
            (
                "S1_MA54_Trend+MinRisk0.25%",
                generate_strategy1_signals(
                    df, ma_period=54, max_wait_candles=3, trend_slope_lookback=5, min_risk_pct=0.25
                ),
                0.05,
            ),
            (
                "S1_MA54_Trend+MakerFee",
                generate_strategy1_signals(
                    df, ma_period=54, max_wait_candles=3, trend_slope_lookback=5, min_risk_pct=0.25
                ),
                0.02,
            ),
        ]

        for label, signals, fee_pct in variants:
            trades, eq = simulate_trades(
                df,
                signals,
                initial_capital=capital,
                risk_per_trade_pct=1.0,
                fee_pct_per_side=fee_pct,
            )
            metrics = compute_metrics(trades, eq, initial_capital=capital)
            rows.append(
                {
                    "variant": label,
                    "timeframe": tf,
                    "source": source,
                    "candles": len(df),
                    "fee_side%": fee_pct,
                    **metrics,
                }
            )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RESULTS_DIR / "comparison.csv", index=False)
    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare PM vs AM vs 24/7 and filtered strategies.")
    parser.add_argument("--timeframes", nargs="+", default=["10m", "5m", "3m"])
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--capital", type=float, default=1000.0)
    args = parser.parse_args()

    df = run_comparison(args.timeframes, args.days, args.offline, args.capital)
    print(f"\n=== BTCUSD Comparison ({args.days} Days, 1:2 RR) ===")
    print(df.to_string(index=False))
    print(f"\nSaved full comparison CSV to: {RESULTS_DIR / 'comparison.csv'}")


if __name__ == "__main__":
    main()
