"""Run backtests for Strategy 1 & Strategy 2 across 10m, 5m, and 3m timeframes."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backtester import compute_metrics, simulate_trades, trades_to_dataframe
from data_loader import fetch_delta_candles, generate_sample_btcusd, load_csv_candles
from strategy1_ma54 import generate_strategy1_signals
from strategy2_inside_candle import generate_strategy2_signals

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _save_equity_chart(
    equity_s1: pd.Series,
    equity_s2: pd.Series,
    timeframe: str,
    out_path: Path,
) -> None:
    """Save a comparison equity curve chart for Strategy 1 and Strategy 2."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(equity_s1.index, equity_s1.values, label="Strategy 1 (MA54 Channel)", linewidth=1.6)
    ax.plot(equity_s2.index, equity_s2.values, label="Strategy 2 (1:20-1:30 Inside)", linewidth=1.6)
    ax.set_title(f"BTCUSD Backtest Equity Curve ({timeframe})")
    ax.set_xlabel("Time (IST)")
    ax.set_ylabel("Account Equity (USD)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def run_suite(
    timeframes: list[str],
    days: int,
    offline: bool,
    csv_path: str | None,
    capital: float,
    risk_pct: float,
    s2_session: str,
    s2_range_mode: str,
) -> pd.DataFrame:
    """Execute both strategies on each requested timeframe and save logs/charts."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []

    for tf in timeframes:
        if csv_path:
            df = load_csv_candles(csv_path)
            source = "csv"
        elif offline:
            df = generate_sample_btcusd(timeframe=tf, days=days)
            source = "offline_sample"
        else:
            try:
                df = fetch_delta_candles(symbol="BTCUSD", timeframe=tf, days=days)
                source = "delta_live_history"
            except Exception as exc:
                print(f"[WARN] Live Delta fetch failed for {tf} ({exc}); using offline sample data.")
                df = generate_sample_btcusd(timeframe=tf, days=days)
                source = "offline_sample"

        s1_signals = generate_strategy1_signals(df, ma_period=54, max_wait_candles=3, rr_ratio=2.0)
        s1_trades, s1_eq = simulate_trades(df, s1_signals, initial_capital=capital, risk_per_trade_pct=risk_pct)
        s1_metrics = compute_metrics(s1_trades, s1_eq, initial_capital=capital)

        s2_signals = generate_strategy2_signals(
            df,
            session_mode=s2_session,  # type: ignore[arg-type]
            range_mode=s2_range_mode,  # type: ignore[arg-type]
            max_wait_candles=1,
            rr_ratio=2.0,
        )
        s2_trades, s2_eq = simulate_trades(df, s2_signals, initial_capital=capital, risk_per_trade_pct=risk_pct)
        s2_metrics = compute_metrics(s2_trades, s2_eq, initial_capital=capital)

        for name, metrics, trades in (
            ("Strategy_1_MA54", s1_metrics, s1_trades),
            ("Strategy_2_Inside_120_130", s2_metrics, s2_trades),
        ):
            summary_rows.append(
                {
                    "strategy": name,
                    "timeframe": tf,
                    "data_source": source,
                    "candles": len(df),
                    **metrics,
                }
            )
            trade_df = trades_to_dataframe(trades)
            if not trade_df.empty:
                trade_df.to_csv(RESULTS_DIR / f"{name}_{tf}_trades.csv", index=False)

        _save_equity_chart(s1_eq, s2_eq, tf, RESULTS_DIR / f"equity_{tf}.png")

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RESULTS_DIR / "summary.csv", index=False)
    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest Strategy 1 & Strategy 2 on BTCUSD.")
    parser.add_argument("--timeframes", nargs="+", default=["10m", "5m", "3m"])
    parser.add_argument("--days", type=int, default=21)
    parser.add_argument("--offline", action="store_true", help="Use offline sample data.")
    parser.add_argument("--csv", type=str, default=None, help="Optional CSV file path.")
    parser.add_argument("--capital", type=float, default=1000.0)
    parser.add_argument("--risk-pct", type=float, default=1.0)
    parser.add_argument("--s2-session", choices=["pm", "am", "both", "all"], default="both")
    parser.add_argument("--s2-range", choices=["inside", "mother"], default="mother")
    args = parser.parse_args()

    summary = run_suite(
        timeframes=args.timeframes,
        days=args.days,
        offline=args.offline,
        csv_path=args.csv,
        capital=args.capital,
        risk_pct=args.risk_pct,
        s2_session=args.s2_session,
        s2_range_mode=args.s2_range,
    )
    print("\n=== Backtest Summary (1:2 Risk-Reward) ===")
    print(summary.to_string(index=False))
    print(f"\nSaved trade logs and equity charts to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
