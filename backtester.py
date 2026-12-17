"""Shared backtesting engine with 1:2 RR trade simulation and conservative SL-first logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TradeSignal:
    """Entry signal generated on candle close (zero look-ahead)."""

    entry_idx: int
    entry_time: pd.Timestamp
    side: Literal["BUY", "SELL"]
    entry_price: float
    sl_price: float
    tp_price: float
    setup_time: pd.Timestamp
    reason: str


@dataclass
class TradeResult:
    """Completed trade outcome after SL, TP, or end-of-data exit."""

    setup_time: pd.Timestamp
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    side: Literal["BUY", "SELL"]
    entry_price: float
    sl_price: float
    tp_price: float
    exit_price: float
    risk_points: float
    gross_pnl_pct: float
    net_pnl_pct: float
    pnl_usd: float
    outcome: Literal["TP", "SL", "BE", "MIS", "EOD"]
    reason: str


def build_rr_levels(
    side: Literal["BUY", "SELL"],
    entry_price: float,
    sl_price: float,
    rr_ratio: float = 2.0,
) -> tuple[float, float] | None:
    """Compute risk points and Take Profit price for a given Stop Loss and RR ratio."""
    if side == "SELL":
        risk = sl_price - entry_price
        if risk <= 0:
            return None
        tp_price = entry_price - (rr_ratio * risk)
        return risk, tp_price

    risk = entry_price - sl_price
    if risk <= 0:
        return None
    tp_price = entry_price + (rr_ratio * risk)
    return risk, tp_price


def simulate_trades(
    df: pd.DataFrame,
    signals: list[TradeSignal],
    initial_capital: float = 1000.0,
    risk_per_trade_pct: float = 1.0,
    fee_pct_per_side: float = 0.05,
    breakeven_trigger_r: float | None = None,
    intraday_squareoff_hhmm: tuple[int, int] | None = None,
) -> tuple[list[TradeResult], pd.Series]:
    """Simulate non-overlapping trades sequentially across OHLC bars.

    Conservative rule: if both SL and TP occur inside the same candle, SL hits first.
    If ``breakeven_trigger_r`` is set (e.g., 1.0), once a bar reaches +1R without
    hitting SL/TP, SL moves to ``entry_price`` starting on the next candle.
    If ``intraday_squareoff_hhmm`` is set (e.g., ``(15, 20)``), skips late entries and
    closes open trades on the same trading day before overnight carry.
    """
    if df.empty:
        return [], pd.Series(dtype=float)

    highs = df["High"].to_numpy()
    lows = df["Low"].to_numpy()
    closes = df["Close"].to_numpy()
    times = df.index
    sq_minutes = (
        intraday_squareoff_hhmm[0] * 60 + intraday_squareoff_hhmm[1]
        if intraday_squareoff_hhmm is not None
        else None
    )

    trades: list[TradeResult] = []
    equity = initial_capital
    equity_curve = np.full(len(df), initial_capital, dtype=float)
    last_exit_idx = -1

    for sig in sorted(signals, key=lambda s: s.entry_idx):
        if sig.entry_idx <= last_exit_idx or sig.entry_idx >= len(df) - 1:
            continue

        entry_ts = times[sig.entry_idx]
        if sq_minutes is not None:
            entry_mins = entry_ts.hour * 60 + entry_ts.minute
            if entry_mins >= sq_minutes:
                continue

        risk_points = abs(sig.entry_price - sig.sl_price)
        if risk_points <= 0:
            continue

        exit_idx = len(df) - 1
        exit_price = float(closes[-1])
        outcome: Literal["TP", "SL", "BE", "MIS", "EOD"] = "EOD"
        active_sl = sig.sl_price
        be_armed = False

        for j in range(sig.entry_idx + 1, len(df)):
            bar_ts = times[j]
            if sq_minutes is not None and bar_ts.date() != entry_ts.date():
                exit_idx = j - 1
                exit_price = float(closes[j - 1])
                outcome = "MIS"
                break

            bar_low = float(lows[j])
            bar_high = float(highs[j])

            if sig.side == "SELL":
                sl_hit = bar_high >= active_sl
                tp_hit = bar_low <= sig.tp_price
                be_hit = (
                    breakeven_trigger_r is not None
                    and not be_armed
                    and bar_low <= (sig.entry_price - breakeven_trigger_r * risk_points)
                )
            else:
                sl_hit = bar_low <= active_sl
                tp_hit = bar_high >= sig.tp_price
                be_hit = (
                    breakeven_trigger_r is not None
                    and not be_armed
                    and bar_high >= (sig.entry_price + breakeven_trigger_r * risk_points)
                )

            if sl_hit:
                exit_idx = j
                exit_price = active_sl
                outcome = "BE" if be_armed else "SL"
                break
            if tp_hit:
                exit_idx = j
                exit_price = sig.tp_price
                outcome = "TP"
                break
            if sq_minutes is not None and (bar_ts.hour * 60 + bar_ts.minute) >= sq_minutes:
                exit_idx = j
                exit_price = float(closes[j])
                outcome = "MIS"
                break
            if be_hit:
                active_sl = sig.entry_price
                be_armed = True

        if sig.side == "SELL":
            gross_move_pct = ((sig.entry_price - exit_price) / sig.entry_price) * 100.0
        else:
            gross_move_pct = ((exit_price - sig.entry_price) / sig.entry_price) * 100.0

        # Position size so hitting SL loses exactly risk_per_trade_pct of equity (before fees).
        sl_distance_pct = (risk_points / sig.entry_price) * 100.0
        position_value = (equity * (risk_per_trade_pct / 100.0)) / (sl_distance_pct / 100.0)
        # Cap leverage at 10x to keep risk realistic.
        position_value = min(position_value, equity * 10.0)

        round_trip_fee_pct = 2.0 * fee_pct_per_side
        net_move_pct = gross_move_pct - round_trip_fee_pct
        pnl_usd = position_value * (net_move_pct / 100.0)

        equity = max(0.0, equity + pnl_usd)
        equity_curve[exit_idx:] = equity
        last_exit_idx = exit_idx

        trades.append(
            TradeResult(
                setup_time=sig.setup_time,
                entry_time=sig.entry_time,
                exit_time=times[exit_idx],
                side=sig.side,
                entry_price=round(sig.entry_price, 2),
                sl_price=round(sig.sl_price, 2),
                tp_price=round(sig.tp_price, 2),
                exit_price=round(exit_price, 2),
                risk_points=round(risk_points, 2),
                gross_pnl_pct=round(gross_move_pct, 3),
                net_pnl_pct=round(net_move_pct, 3),
                pnl_usd=round(pnl_usd, 2),
                outcome=outcome,
                reason=sig.reason,
            )
        )

    return trades, pd.Series(equity_curve, index=df.index, name="Equity")


def compute_metrics(
    trades: list[TradeResult],
    equity_series: pd.Series,
    initial_capital: float = 1000.0,
) -> dict[str, float | int]:
    """Summarize backtest performance metrics."""
    if not trades:
        return {
            "total_trades": 0,
            "wins": 0,
            "losses": 0,
            "win_rate_pct": 0.0,
            "net_return_pct": 0.0,
            "final_equity": initial_capital,
            "profit_factor": 0.0,
            "max_drawdown_pct": 0.0,
        }

    wins = sum(1 for t in trades if t.pnl_usd > 0)
    losses = sum(1 for t in trades if t.pnl_usd <= 0)
    gross_profit = sum(t.pnl_usd for t in trades if t.pnl_usd > 0)
    gross_loss = abs(sum(t.pnl_usd for t in trades if t.pnl_usd < 0))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else float("inf")

    final_equity = float(equity_series.iloc[-1])
    net_return_pct = ((final_equity - initial_capital) / initial_capital) * 100.0

    running_peak = equity_series.cummax()
    drawdown = ((equity_series - running_peak) / running_peak) * 100.0
    max_drawdown_pct = float(drawdown.min())

    return {
        "total_trades": len(trades),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round((wins / len(trades)) * 100.0, 2),
        "net_return_pct": round(net_return_pct, 2),
        "final_equity": round(final_equity, 2),
        "profit_factor": round(profit_factor, 2),
        "max_drawdown_pct": round(max_drawdown_pct, 2),
    }


def trades_to_dataframe(trades: list[TradeResult]) -> pd.DataFrame:
    """Convert TradeResult list into a DataFrame for CSV export or inspection."""
    if not trades:
        return pd.DataFrame()
    return pd.DataFrame([t.__dict__ for t in trades])
