"""Strategy 3: Liquidity Sweep + Range Confirmation (1:2+ RR)."""

from __future__ import annotations

import pandas as pd

from backtester import TradeSignal, build_rr_levels


def detect_sweep_flags(df: pd.DataFrame, swing_lookback: int = 15) -> tuple[pd.Series, pd.Series]:
    """Detect bullish (sweep of prior low) and bearish (sweep of prior high) candles.

    Zero look-ahead: compares bar `i` strictly against bars `[i - swing_lookback, i - 1]`.
    - Bearish sweep: High[i] > prior Swing High AND Close[i] < prior Swing High.
    - Bullish sweep: Low[i] < prior Swing Low AND Close[i] > prior Swing Low.
    """
    prior_high = df["High"].shift(1).rolling(window=swing_lookback, min_periods=swing_lookback).max()
    prior_low = df["Low"].shift(1).rolling(window=swing_lookback, min_periods=swing_lookback).min()

    bearish_sweep = (df["High"] > prior_high) & (df["Close"] < prior_high)
    bullish_sweep = (df["Low"] < prior_low) & (df["Close"] > prior_low)
    return bullish_sweep.fillna(False), bearish_sweep.fillna(False)


def generate_liquidity_sweep_signals(
    df: pd.DataFrame,
    swing_lookback: int = 15,
    max_wait_candles: int = 3,
    rr_ratio: float = 2.0,
    min_risk_pct: float = 0.25,
    htf_trend: pd.Series | None = None,
    min_body_ratio: float = 0.0,
) -> list[TradeSignal]:
    """Enter after a liquidity sweep candle confirms reversal past the sweep candle's range.

    Rules:
    1. Bearish Sweep (High > prior Swing High, Close < prior Swing High):
       Mark Sweep Candle High & Low. Wait up to `max_wait_candles` for a red candle closing
       below Sweep Candle Low -> SELL (SL = Sweep High, TP = Entry - RR * Risk).
    2. Bullish Sweep (Low < prior Swing Low, Close > prior Swing Low):
       Mark Sweep Candle High & Low. Wait up to `max_wait_candles` for a green candle closing
       above Sweep Candle High -> BUY (SL = Sweep Low, TP = Entry + RR * Risk).
    """
    bull_sweep, bear_sweep = detect_sweep_flags(df, swing_lookback=swing_lookback)
    signals: list[TradeSignal] = []

    i = swing_lookback
    n = len(df)
    while i < n - 1:
        is_bull = bool(bull_sweep.iloc[i])
        is_bear = bool(bear_sweep.iloc[i])
        if not (is_bull or is_bear):
            i += 1
            continue

        sweep_bar = df.iloc[i]
        marked_high = float(sweep_bar["High"])
        marked_low = float(sweep_bar["Low"])
        setup_time = df.index[i]

        triggered = False
        limit = min(i + max_wait_candles, n - 1)
        for k in range(i + 1, limit + 1):
            cand = df.iloc[k]
            c_open = float(cand["Open"])
            c_close = float(cand["Close"])

            htf_dir = int(htf_trend.iloc[k]) if htf_trend is not None else 0
            if min_body_ratio > 0:
                c_range = float(cand["High"]) - float(cand["Low"])
                if c_range <= 0 or (abs(c_close - c_open) / c_range) < min_body_ratio:
                    continue

            if is_bear and c_close < c_open and c_close < marked_low:
                if htf_trend is not None and htf_dir != -1:
                    continue
                levels = build_rr_levels("SELL", c_close, marked_high, rr_ratio=rr_ratio)
                if levels:
                    risk_pts, tp_price = levels
                    if (risk_pts / c_close) * 100.0 >= min_risk_pct:
                        signals.append(
                            TradeSignal(
                                entry_idx=k,
                                entry_time=df.index[k],
                                side="SELL",
                                entry_price=c_close,
                                sl_price=marked_high,
                                tp_price=tp_price,
                                setup_time=setup_time,
                                reason="S3_LiquiditySweep_SELL",
                            )
                        )
                        i = k + 1
                        triggered = True
                        break

            if is_bull and c_close > c_open and c_close > marked_high:
                if htf_trend is not None and htf_dir != 1:
                    continue
                levels = build_rr_levels("BUY", c_close, marked_low, rr_ratio=rr_ratio)
                if levels:
                    risk_pts, tp_price = levels
                    if (risk_pts / c_close) * 100.0 >= min_risk_pct:
                        signals.append(
                            TradeSignal(
                                entry_idx=k,
                                entry_time=df.index[k],
                                side="BUY",
                                entry_price=c_close,
                                sl_price=marked_low,
                                tp_price=tp_price,
                                setup_time=setup_time,
                                reason="S3_LiquiditySweep_BUY",
                            )
                        )
                        i = k + 1
                        triggered = True
                        break

        if not triggered:
            i += 1

    return signals
