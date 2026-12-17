"""Strategy 2: 1:20-1:30 Time-Window Inside Candle Breakout (1:2 RR)."""

from __future__ import annotations

from typing import Literal

import pandas as pd

from backtester import TradeSignal, build_rr_levels


def _in_session_window(
    ts: pd.Timestamp,
    session_mode: Literal["pm", "am", "both", "all"] = "both",
) -> bool:
    """Check if candle timestamp falls in 1:20-1:30 PM/AM IST or all hours."""
    if session_mode == "all":
        return True

    hhmm = ts.hour * 60 + ts.minute
    in_pm = (13 * 60 + 20) <= hhmm <= (13 * 60 + 30)
    in_am = (1 * 60 + 20) <= hhmm <= (1 * 60 + 30)

    if session_mode == "pm":
        return in_pm
    if session_mode == "am":
        return in_am
    return in_pm or in_am


def generate_strategy2_signals(
    df: pd.DataFrame,
    session_mode: Literal["pm", "am", "both", "all"] = "both",
    range_mode: Literal["inside", "mother"] = "mother",
    max_wait_candles: int = 1,
    rr_ratio: float = 2.0,
    min_risk_pct: float = 0.0,
) -> list[TradeSignal]:
    """Detect Inside Candles in the 1:20-1:30 window and enter on strict breakout.

    Rules:
    1. In the 1:20-1:30 window, find an Inside Candle (High <= prev High and Low >= prev Low).
    2. Mark High/Low from either the Inside Candle (`range_mode='inside'`) or Mother Candle.
    3. Wait at most `max_wait_candles` (default 1 = very next candle) for a breakout close:
       - If no breakout happens within `max_wait_candles`, skip the setup!
       - Close > Range High -> BUY (SL = Range Low, TP = Entry + 2 * Risk)
       - Close < Range Low -> SELL (SL = Range High, TP = Entry - 2 * Risk)
    """
    signals: list[TradeSignal] = []
    n = len(df)
    if n < 3:
        return signals

    i = 1
    while i < n - 1:
        ts = df.index[i]
        if not _in_session_window(ts, session_mode=session_mode):
            i += 1
            continue

        mother = df.iloc[i - 1]
        inside = df.iloc[i]

        is_inside = (float(inside["High"]) <= float(mother["High"])) and (
            float(inside["Low"]) >= float(mother["Low"])
        )
        if not is_inside:
            i += 1
            continue

        ref = inside if range_mode == "inside" else mother
        marked_high = float(ref["High"])
        marked_low = float(ref["Low"])
        setup_time = ts

        triggered = False
        limit = min(i + max_wait_candles, n - 1)
        for k in range(i + 1, limit + 1):
            cand = df.iloc[k]
            c_open = float(cand["Open"])
            c_close = float(cand["Close"])

            if c_close > marked_high and c_close > c_open:
                levels = build_rr_levels("BUY", c_close, marked_low, rr_ratio=rr_ratio)
                if levels:
                    risk_pts, tp_price = levels
                    if (risk_pts / c_close) * 100.0 < min_risk_pct:
                        continue
                    signals.append(
                        TradeSignal(
                            entry_idx=k,
                            entry_time=df.index[k],
                            side="BUY",
                            entry_price=c_close,
                            sl_price=marked_low,
                            tp_price=tp_price,
                            setup_time=setup_time,
                            reason=f"S2_Inside_{range_mode}_Breakout",
                        )
                    )
                    i = k + 1
                    triggered = True
                    break

            if c_close < marked_low and c_close < c_open:
                levels = build_rr_levels("SELL", c_close, marked_high, rr_ratio=rr_ratio)
                if levels:
                    risk_pts, tp_price = levels
                    if (risk_pts / c_close) * 100.0 < min_risk_pct:
                        continue
                    signals.append(
                        TradeSignal(
                            entry_idx=k,
                            entry_time=df.index[k],
                            side="SELL",
                            entry_price=c_close,
                            sl_price=marked_high,
                            tp_price=tp_price,
                            setup_time=setup_time,
                            reason=f"S2_Inside_{range_mode}_Breakdown",
                        )
                    )
                    i = k + 1
                    triggered = True
                    break

        if not triggered:
            i += 1

    return signals
