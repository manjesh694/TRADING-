"""Strategy 1: MA 54 High/Low Channel + Setup Candle Range Breakout (1:2 RR)."""

from __future__ import annotations

from typing import Iterable, Literal

import pandas as pd

from backtester import TradeSignal, build_rr_levels
from strategy3_liquidity_sweep import detect_sweep_flags


def add_ma54_indicators(
    df: pd.DataFrame,
    ma_period: int = 54,
    vol_period: int = 20,
    ma_type: Literal["sma", "ema"] = "sma",
) -> pd.DataFrame:
    """Add SMA or EMA 54 High/Low channel and rolling Volume average indicators."""
    out = df.copy()
    if ma_type == "ema":
        out["MA_High"] = out["High"].ewm(span=ma_period, adjust=False).mean()
        out["MA_Low"] = out["Low"].ewm(span=ma_period, adjust=False).mean()
        # Mask initial warmup bars so behavior matches rolling min_periods=ma_period.
        out.iloc[: ma_period - 1, out.columns.get_loc("MA_High")] = float("nan")
        out.iloc[: ma_period - 1, out.columns.get_loc("MA_Low")] = float("nan")
    else:
        out["MA_High"] = out["High"].rolling(window=ma_period, min_periods=ma_period).mean()
        out["MA_Low"] = out["Low"].rolling(window=ma_period, min_periods=ma_period).mean()
    out["Vol_SMA"] = out["Volume"].rolling(window=vol_period, min_periods=1).mean()
    return out


def compute_htf_trend(df_htf: pd.DataFrame, target_index: pd.DatetimeIndex, ema_period: int = 50) -> pd.Series:
    """Compute higher-timeframe trend (+1 bullish, -1 bearish) using closed HTF bars only."""
    ema = df_htf["Close"].ewm(span=ema_period, adjust=False).mean()
    closed_trend = pd.Series(0, index=df_htf.index, dtype=int)
    closed_trend[df_htf["Close"] > ema] = 1
    closed_trend[df_htf["Close"] < ema] = -1
    # Shift by 1 HTF bar so current forming 1h candle never leaks future info.
    shifted = closed_trend.shift(1).fillna(0).astype(int)
    return shifted.reindex(target_index, method="ffill").fillna(0).astype(int)


def aggregate_macro_ohlcv(df_1h: pd.DataFrame, rule: str = "1D") -> pd.DataFrame:
    """Aggregate 1h OHLCV into Daily ('1D') or 4h ('4h') bars without partial leakage."""
    return (
        df_1h.resample(rule)
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
        .dropna()
    )


def filter_signals_by_context(
    df: pd.DataFrame,
    signals: Iterable[TradeSignal],
    htf_series: pd.Series | None = None,
    macro_series: pd.Series | None = None,
    min_body_ratio: float = 0.0,
    max_entry_hhmm: tuple[int, int] | None = None,
) -> list[TradeSignal]:
    """Apply zero-lookahead trend, candle-body, and cutoff-time filters to signals."""
    max_mins = max_entry_hhmm[0] * 60 + max_entry_hhmm[1] if max_entry_hhmm else None
    out: list[TradeSignal] = []
    for sig in signals:
        idx = sig.entry_idx
        if max_mins is not None:
            ts = sig.entry_time
            if (ts.hour * 60 + ts.minute) > max_mins:
                continue
        if min_body_ratio > 0:
            bar = df.iloc[idx]
            rng = float(bar["High"]) - float(bar["Low"])
            if rng <= 0 or (abs(float(bar["Close"]) - float(bar["Open"])) / rng) < min_body_ratio:
                continue
        if htf_series is not None:
            expected = 1 if sig.side == "BUY" else -1
            if int(htf_series.iloc[idx]) != expected:
                continue
        if macro_series is not None:
            expected = 1 if sig.side == "BUY" else -1
            if int(macro_series.iloc[idx]) != expected:
                continue
        out.append(sig)
    return out


def generate_strategy1_signals(
    df: pd.DataFrame,
    ma_period: int = 54,
    max_wait_candles: int = 3,
    rr_ratio: float = 2.0,
    require_channel_alignment: bool = True,
    trend_slope_lookback: int = 0,
    min_risk_pct: float = 0.0,
    volume_multiplier: float = 0.0,
    htf_trend: pd.Series | None = None,
    ma_type: Literal["sma", "ema"] = "sma",
    sweep_lookback: int = 0,
    min_body_ratio: float = 0.0,
) -> list[TradeSignal]:
    """Detect setup candles touching MA54 High/Low and generate RR breakout entries.

    Rules:
    1. Setup candle: a candle whose High-Low range touches/overlaps the MA54 High-Low band.
    2. Mark that setup candle's High and Low.
    3. Within `max_wait_candles`, wait for a confirmation candle to close outside the range:
       - Red candle closing < Marked Low -> SELL (SL = Marked High, TP = Entry - RR * Risk)
       - Green candle closing > Marked High -> BUY (SL = Marked Low, TP = Entry + RR * Risk)
    """
    data = add_ma54_indicators(df, ma_period=ma_period, ma_type=ma_type)
    bull_sweep = bear_sweep = None
    if sweep_lookback > 0:
        bull_sweep, bear_sweep = detect_sweep_flags(data, swing_lookback=sweep_lookback)
    signals: list[TradeSignal] = []

    i = ma_period
    n = len(data)
    while i < n - 1:
        row = data.iloc[i]
        ma_high = float(row["MA_High"])
        ma_low = float(row["MA_Low"])
        bar_high = float(row["High"])
        bar_low = float(row["Low"])

        # Option A: Setup candle touches or enters the [MA54_Low, MA54_High] channel.
        touches_channel = (bar_low <= ma_high) and (bar_high >= ma_low)
        if not touches_channel:
            i += 1
            continue

        marked_high = bar_high
        marked_low = bar_low
        setup_time = data.index[i]

        triggered = False
        limit = min(i + max_wait_candles, n - 1)
        for k in range(i + 1, limit + 1):
            cand = data.iloc[k]
            c_open = float(cand["Open"])
            c_close = float(cand["Close"])
            c_ma_high = float(cand["MA_High"])
            c_ma_low = float(cand["MA_Low"])

            is_red_breakdown = (c_close < c_open) and (c_close < marked_low)
            is_green_breakout = (c_close > c_open) and (c_close > marked_high)

            if min_body_ratio > 0:
                c_range = float(cand["High"]) - float(cand["Low"])
                body_ok = c_range > 0 and (abs(c_close - c_open) / c_range) >= min_body_ratio
                is_red_breakdown = is_red_breakdown and body_ok
                is_green_breakout = is_green_breakout and body_ok

            if require_channel_alignment:
                is_red_breakdown = is_red_breakdown and (c_close < c_ma_low)
                is_green_breakout = is_green_breakout and (c_close > c_ma_high)

            if trend_slope_lookback > 0 and (k - trend_slope_lookback) >= ma_period:
                prev_ma_high = float(data.iloc[k - trend_slope_lookback]["MA_High"])
                prev_ma_low = float(data.iloc[k - trend_slope_lookback]["MA_Low"])
                is_red_breakdown = is_red_breakdown and (c_ma_low < prev_ma_low)
                is_green_breakout = is_green_breakout and (c_ma_high > prev_ma_high)

            if volume_multiplier > 0:
                vol_ok = float(cand["Volume"]) >= (volume_multiplier * float(cand["Vol_SMA"]))
                is_red_breakdown = is_red_breakdown and vol_ok
                is_green_breakout = is_green_breakout and vol_ok

            if htf_trend is not None:
                htf_dir = int(htf_trend.iloc[k])
                is_red_breakdown = is_red_breakdown and (htf_dir == -1)
                is_green_breakout = is_green_breakout and (htf_dir == 1)

            if sweep_lookback > 0 and bull_sweep is not None and bear_sweep is not None:
                # Require a matching liquidity sweep on the setup candle or within recent 5 bars.
                win_start = max(0, i - 4)
                recent_bear_sweep = bool(bear_sweep.iloc[win_start : k + 1].any())
                recent_bull_sweep = bool(bull_sweep.iloc[win_start : k + 1].any())
                is_red_breakdown = is_red_breakdown and recent_bear_sweep
                is_green_breakout = is_green_breakout and recent_bull_sweep

            if is_red_breakdown:
                levels = build_rr_levels("SELL", c_close, marked_high, rr_ratio=rr_ratio)
                if levels:
                    risk_pts, tp_price = levels
                    if (risk_pts / c_close) * 100.0 >= min_risk_pct:
                        signals.append(
                            TradeSignal(
                                entry_idx=k,
                                entry_time=data.index[k],
                                side="SELL",
                                entry_price=c_close,
                                sl_price=marked_high,
                                tp_price=tp_price,
                                setup_time=setup_time,
                                reason="S1_MA54_Breakdown",
                            )
                        )
                        i = k + 1
                        triggered = True
                        break

            if is_green_breakout:
                levels = build_rr_levels("BUY", c_close, marked_low, rr_ratio=rr_ratio)
                if levels:
                    risk_pts, tp_price = levels
                    if (risk_pts / c_close) * 100.0 >= min_risk_pct:
                        signals.append(
                            TradeSignal(
                                entry_idx=k,
                                entry_time=data.index[k],
                                side="BUY",
                                entry_price=c_close,
                                sl_price=marked_low,
                                tp_price=tp_price,
                                setup_time=setup_time,
                                reason="S1_MA54_Breakout",
                            )
                        )
                        i = k + 1
                        triggered = True
                        break

        if not triggered:
            i += 1

    return signals
