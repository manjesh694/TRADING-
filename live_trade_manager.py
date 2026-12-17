"""Shared live signal validator & active trade monitor (BE@1R, TP/SL exits, stale guard)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


def is_signal_still_valid(
    side: str,
    entry_price: float,
    sl_price: float,
    tp_price: float,
    live_bar: pd.Series,
    max_drift_pct: float = 0.45,
) -> tuple[bool, str]:
    """Verify a closed-candle signal has NOT already hit SL/TP or drifted too far."""
    live_high = float(live_bar["High"])
    live_low = float(live_bar["Low"])
    live_close = float(live_bar["Close"])

    if side == "BUY":
        if live_low <= sl_price:
            return False, "SL_ALREADY_HIT"
        if live_high >= tp_price:
            return False, "TP_ALREADY_HIT"
    else:
        if live_high >= sl_price:
            return False, "SL_ALREADY_HIT"
        if live_low <= tp_price:
            return False, "TP_ALREADY_HIT"

    drift_pct = abs(live_close - entry_price) / entry_price * 100.0
    if drift_pct > max_drift_pct:
        return False, f"PRICE_DRIFTED_{drift_pct:.2f}%"

    return True, "VALID"


def count_strategy_consensus(
    target_idx: int,
    target_side: str,
    s1_signals: list,
    s2_signals: list,
    s3_signals: list,
    window_bars: int = 12,
) -> int:
    """Count how many of the 3 strategies fired in `target_side` within past `window_bars`."""
    groups = (s1_signals, s2_signals, s3_signals)
    return sum(
        1
        for grp in groups
        if any(sig.side == target_side and 0 <= (target_idx - sig.entry_idx) <= window_bars for sig in grp)
    )


@dataclass
class OpenPosition:
    """Active paper trade tracked until SL, TP, or manual/MIS exit."""

    trade_id: str
    timeframe: str
    strategy: str
    side: str
    label: str
    entry_time: str
    entry_price: float
    sl_price: float
    initial_sl: float
    tp_price: float
    be_armed: bool = False


class ActiveTradeTracker:
    """Monitors open paper trades: arms breakeven at +1R and rings exit alerts."""

    def __init__(self, closed_log_path: Path, max_open_trades: int = 1) -> None:
        self.closed_log_path = closed_log_path
        self.max_open_trades = max_open_trades
        self.positions: dict[str, OpenPosition] = {}

    def can_open(self) -> bool:
        return len(self.positions) < self.max_open_trades

    def open_trade(
        self,
        timeframe: str,
        strategy: str,
        side: str,
        label: str,
        entry_time: str,
        entry_price: float,
        sl_price: float,
        tp_price: float,
    ) -> OpenPosition | None:
        """Register a new open paper trade if capacity allows."""
        trade_id = f"{timeframe}|{entry_time}|{strategy}|{side}"
        if trade_id in self.positions or not self.can_open():
            return None
        pos = OpenPosition(
            trade_id=trade_id,
            timeframe=timeframe,
            strategy=strategy,
            side=side,
            label=label,
            entry_time=entry_time,
            entry_price=entry_price,
            sl_price=sl_price,
            initial_sl=sl_price,
            tp_price=tp_price,
        )
        self.positions[trade_id] = pos
        return pos

    def _record_closed(self, pos: OpenPosition, exit_price: float, outcome: str, r_mult: float) -> None:
        self.closed_log_path.parent.mkdir(parents=True, exist_ok=True)
        row = pd.DataFrame(
            [
                {
                    "timeframe": pos.timeframe,
                    "strategy": pos.strategy,
                    "side": pos.side,
                    "label": pos.label,
                    "entry_time": pos.entry_time,
                    "entry_price": round(pos.entry_price, 2),
                    "initial_sl": round(pos.initial_sl, 2),
                    "tp_price": round(pos.tp_price, 2),
                    "exit_price": round(exit_price, 2),
                    "outcome": outcome,
                    "r_multiple": round(r_mult, 2),
                }
            ]
        )
        if self.closed_log_path.exists():
            old = pd.read_csv(self.closed_log_path)
            out = pd.concat([old, row], ignore_index=True)
        else:
            out = row
        out.to_csv(self.closed_log_path, index=False)

    def update_on_bar(
        self,
        live_bar: pd.Series,
        ring_bell: bool = True,
        squareoff_hhmm: tuple[int, int] | None = None,
        now_dt: pd.Timestamp | None = None,
        option_ltps: dict[str, float] | None = None,
    ) -> list[str]:
        """Evaluate open positions against current market price and emit status/exit events."""
        live_high = float(live_bar["High"])
        live_low = float(live_bar["Low"])
        live_close = float(live_bar["Close"])
        bell = "\a" if ring_bell else ""

        is_mis_time = False
        if squareoff_hhmm is not None and now_dt is not None:
            is_mis_time = (now_dt.hour * 60 + now_dt.minute) >= (squareoff_hhmm[0] * 60 + squareoff_hhmm[1])

        messages: list[str] = []
        to_close: list[str] = []

        for tid, pos in self.positions.items():
            risk = abs(pos.entry_price - pos.initial_sl)
            if risk <= 0:
                to_close.append(tid)
                continue

            if pos.side == "BUY":
                cur_r = (live_close - pos.entry_price) / risk
                sl_hit = live_low <= pos.sl_price
                tp_hit = live_high >= pos.tp_price
                be_hit = (not pos.be_armed) and (live_high >= pos.entry_price + risk)
            else:
                cur_r = (pos.entry_price - live_close) / risk
                sl_hit = live_high >= pos.sl_price
                tp_hit = live_low <= pos.tp_price
                be_hit = (not pos.be_armed) and (live_low <= pos.entry_price - risk)

            if sl_hit:
                outcome = "BREAKEVEN_EXIT" if pos.be_armed else "SL_HIT"
                r_mult = 0.0 if pos.be_armed else -1.0
                self._record_closed(pos, pos.sl_price, outcome, r_mult)
                messages.append(
                    f"{bell}[EXIT NOW - {outcome}] {pos.timeframe} | {pos.label} | Exit @ {pos.sl_price:.2f} ({r_mult:+.1f}R)"
                )
                to_close.append(tid)
            elif tp_hit:
                r_mult = abs(pos.tp_price - pos.entry_price) / risk
                self._record_closed(pos, pos.tp_price, "TP_HIT", r_mult)
                messages.append(
                    f"{bell}[EXIT NOW - TP HIT!] {pos.timeframe} | {pos.label} | Exit @ {pos.tp_price:.2f} ({r_mult:+.1f}R)"
                )
                to_close.append(tid)
            elif is_mis_time:
                self._record_closed(pos, live_close, "MIS_SQUAREOFF", cur_r)
                messages.append(
                    f"{bell}[EXIT NOW - 03:20 PM MIS] {pos.timeframe} | {pos.label} | Exit @ {live_close:.2f} ({cur_r:+.2f}R)"
                )
                to_close.append(tid)
            else:
                if be_hit:
                    pos.sl_price = pos.entry_price
                    pos.be_armed = True
                    messages.append(
                        f"{bell}[MOVE SL TO BREAKEVEN] {pos.timeframe} | {pos.label} reached +1.0R! New SL={pos.entry_price:.2f}"
                    )
                opt_str = ""
                if option_ltps and pos.label in option_ltps:
                    opt_str = f" | OptLTP=₹{option_ltps[pos.label]:.2f}"
                messages.append(
                    f"[OPEN] {pos.timeframe} | {pos.label} | Entry={pos.entry_price:.2f} | "
                    f"Now={live_close:.2f} ({cur_r:+.2f}R){opt_str} | SL={pos.sl_price:.2f} | TP={pos.tp_price:.2f}"
                )

        for tid in to_close:
            self.positions.pop(tid, None)

        return messages
