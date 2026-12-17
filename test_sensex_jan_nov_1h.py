"""Backtest Indian SENSEX (^BSESN) 1h intraday from January to November 2026.

Note: Free Yahoo Finance data retains only 60 trading days for 5m/15m/30m bars,
while 1h intraday bars are available for 1+ year (using Daily EMA as HTF filter).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from backtester import compute_metrics, simulate_trades
from data_loader import fetch_yahoo_candles, generate_sample_sensex
from strategy1_ma54 import compute_htf_trend, generate_strategy1_signals
from strategy2_inside_candle import generate_strategy2_signals
from strategy3_liquidity_sweep import generate_liquidity_sweep_signals

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _build_daily_from_1h(df_1h: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 1h SENSEX bars into daily OHLCV bars for higher-timeframe trend."""
    return (
        df_1h.resample("1D")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        .dropna()
    )


def run_jan_nov_1h(offline: bool = False, capital: float = 100000.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Strategies 1, 2, and 3 on 1h SENSEX intraday across Jan-Nov 2026."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if offline:
        df_1h = generate_sample_sensex("1h", days=365, seed=202)
    else:
        print("[INFO] Fetching 1y+ of 1h SENSEX (^BSESN) candles from Yahoo Finance...", flush=True)
        df_1h = fetch_yahoo_candles("^BSESN", interval="1h", range_str="2y")

    df_1d = _build_daily_from_1h(df_1h)
    htf_daily = compute_htf_trend(df_1d, df_1h.index, ema_period=20)

    all_experiments = [
        (
            "S1_SMA54_DailyTrend",
            generate_strategy1_signals(
                df_1h,
                ma_period=54,
                max_wait_candles=3,
                rr_ratio=2.0,
                trend_slope_lookback=5,
                min_risk_pct=0.10,
                htf_trend=htf_daily,
                ma_type="sma",
            ),
        ),
        (
            "S1_EMA54_DailyTrend+Sweep",
            generate_strategy1_signals(
                df_1h,
                ma_period=54,
                max_wait_candles=3,
                rr_ratio=2.0,
                trend_slope_lookback=5,
                min_risk_pct=0.10,
                htf_trend=htf_daily,
                ma_type="ema",
                sweep_lookback=15,
            ),
        ),
        (
            "S2_Inside_Mother_AllDay",
            generate_strategy2_signals(
                df_1h,
                session_mode="all",
                range_mode="mother",
                max_wait_candles=1,
                rr_ratio=2.0,
                min_risk_pct=0.10,
            ),
        ),
        (
            "S3_Sweep_DailyTrend_1to2",
            generate_liquidity_sweep_signals(
                df_1h,
                swing_lookback=15,
                rr_ratio=2.0,
                min_risk_pct=0.10,
                htf_trend=htf_daily,
            ),
        ),
        (
            "S3_Sweep_DailyTrend_1to2.5",
            generate_liquidity_sweep_signals(
                df_1h,
                swing_lookback=15,
                rr_ratio=2.5,
                min_risk_pct=0.10,
                htf_trend=htf_daily,
            ),
        ),
    ]

    # Full 11-month Jan..Nov 2026 summary + per-month breakdown.
    jan_nov_mask = (df_1h.index.year == 2026) & (df_1h.index.month >= 1) & (df_1h.index.month <= 11)
    summary_rows: list[dict] = []
    monthly_rows: list[dict] = []

    jan_nov_times = set(df_1h.index[jan_nov_mask])
    for label, signals in all_experiments:
        sigs_11m = [s for s in signals if s.entry_time in jan_nov_times]
        trades, eq = simulate_trades(
            df_1h,
            sigs_11m,
            initial_capital=capital,
            risk_per_trade_pct=1.0,
            fee_pct_per_side=0.02,
            intraday_squareoff_hhmm=(15, 20),
        )
        metrics = compute_metrics(trades, eq.loc[jan_nov_mask], initial_capital=capital)
        summary_rows.append(
            {
                "strategy": label,
                "tf": "1h",
                "period": "Jan-Nov_2026",
                "candles": int(jan_nov_mask.sum()),
                **metrics,
            }
        )

        # Monthly breakdown for each strategy
        for m in range(1, 12):
            m_mask = (df_1h.index.year == 2026) & (df_1h.index.month == m)
            if not m_mask.any():
                continue
            m_times = set(df_1h.index[m_mask])
            m_sigs = [s for s in signals if s.entry_time in m_times]
            m_trades, m_eq = simulate_trades(
                df_1h,
                m_sigs,
                initial_capital=capital,
                risk_per_trade_pct=1.0,
                fee_pct_per_side=0.02,
                intraday_squareoff_hhmm=(15, 20),
            )
            m_metrics = compute_metrics(m_trades, m_eq.loc[m_mask], initial_capital=capital)
            monthly_rows.append(
                {
                    "month": f"2026-{m:02d}",
                    "strategy": label,
                    **m_metrics,
                }
            )

    sum_df = pd.DataFrame(summary_rows)
    mon_df = pd.DataFrame(monthly_rows)
    sum_df.to_csv(RESULTS_DIR / "sensex_jan_nov_1h_summary.csv", index=False)
    mon_df.to_csv(RESULTS_DIR / "sensex_jan_nov_1h_monthly.csv", index=False)
    return sum_df, mon_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest SENSEX 1h intraday across Jan-Nov 2026.")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--capital", type=float, default=100000.0)
    args = parser.parse_args()

    sum_df, mon_df = run_jan_nov_1h(offline=args.offline, capital=args.capital)
    print("\n=== SENSEX (^BSESN) 1h Intraday Summary (Jan–Nov 2026, MIS 15:20 Square-Off) ===")
    print(sum_df.to_string(index=False))
    print("\n=== Monthly Breakdown (Best Winning Months) ===")
    print(mon_df[mon_df["total_trades"] > 0].to_string(index=False))


if __name__ == "__main__":
    main()
