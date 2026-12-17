"""SENSEX-only Intraday Option-Buyer Scanner for 5m, 10m, 15m, 30m, and 45m + PCR filter.

Upgraded strong live engine:
- Strategies 1, 2 & 3 with body-strength filter (min_body_ratio=0.35)
- 1h trend alignment by default for Strategy 1 & Strategy 3
- Live stale-signal guard (blocks alerts if SL/TP already hit or drifted)
- Active trade monitor: live R-progress, +1R breakeven alert, TP/SL exit beep & log
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import time
from pathlib import Path

import pandas as pd

from data_loader import IST, _resample_ohlcv, fetch_yahoo_candles, generate_sample_sensex
from live_trade_manager import ActiveTradeTracker, count_strategy_consensus, is_signal_still_valid
from strategy1_ma54 import (
    aggregate_macro_ohlcv,
    compute_htf_trend,
    filter_signals_by_context,
    generate_strategy1_signals,
)
from strategy2_inside_candle import generate_strategy2_signals
from strategy3_liquidity_sweep import generate_liquidity_sweep_signals
from upstox_client import UpstoxClient, get_upstox_token

RESULTS_DIR = Path(__file__).resolve().parent / "results"
PAPER_LOG_PATH = RESULTS_DIR / "sensex_paper_trades.csv"
CLOSED_LOG_PATH = RESULTS_DIR / "sensex_closed_trades.csv"
ALL_SENSEX_TIMEFRAMES = ("5m", "10m", "15m", "30m", "45m")


def nearest_sensex_strike(spot_price: float, step: int = 100) -> int:
    """Round SENSEX spot price to the nearest ATM option strike (100-pt intervals)."""
    return int(round(spot_price / step) * step)


def passes_pcr_filter(
    side: str,
    pcr_value: float | None,
    ce_pcr_min: float = 3.33,
    pe_pcr_max: float = 0.66,
) -> bool:
    """Apply user's PCR rule: CE needs PCR >= 3.33, PE needs PCR <= 0.66."""
    if pcr_value is None:
        return True
    if side == "BUY":
        return pcr_value >= ce_pcr_min
    if side == "SELL":
        return pcr_value <= pe_pcr_max
    return False


def _signals_for_timeframe(
    tf: str,
    df_tf: pd.DataFrame,
    df_1h: pd.DataFrame,
    strict_1h: bool = True,
    min_body_ratio: float = 0.0,
    high_accuracy: bool = True,
) -> tuple[list, list, list, pd.Series]:
    """Generate Strategy 1, 2, and 3 signal groups for a closed SENSEX DataFrame."""
    htf_series = compute_htf_trend(df_1h, df_tf.index, ema_period=50)
    htf_filter = htf_series if strict_1h else None
    min_r = 0.04 if tf in ("5m", "10m") else 0.08

    if high_accuracy:
        eff_body = max(min_body_ratio, 0.45)
        df_daily = aggregate_macro_ohlcv(df_1h, "1D")
        macro_filter = (
            compute_htf_trend(df_daily, df_tf.index, ema_period=20)
            if (strict_1h and len(df_daily) >= 20)
            else None
        )
        cutoff = (14, 30)
        s1_ema_sweep = filter_signals_by_context(
            df_tf,
            generate_strategy1_signals(
                df_tf,
                ma_period=54,
                max_wait_candles=3,
                rr_ratio=1.0,
                trend_slope_lookback=5,
                min_risk_pct=min_r,
                htf_trend=htf_filter,
                ma_type="ema",
                sweep_lookback=15,
                min_body_ratio=eff_body,
            ),
            macro_series=macro_filter,
            max_entry_hhmm=cutoff,
        )
        s2 = filter_signals_by_context(
            df_tf,
            generate_strategy2_signals(
                df_tf,
                session_mode="all",
                range_mode="mother",
                max_wait_candles=1,
                rr_ratio=1.0,
                min_risk_pct=min_r,
            ),
            htf_series=htf_filter,
            macro_series=macro_filter,
            min_body_ratio=eff_body,
            max_entry_hhmm=cutoff,
        )
        s3 = filter_signals_by_context(
            df_tf,
            generate_liquidity_sweep_signals(
                df_tf,
                swing_lookback=15,
                rr_ratio=1.0,
                min_risk_pct=min_r,
                htf_trend=htf_filter,
                min_body_ratio=eff_body,
            ),
            macro_series=macro_filter,
            max_entry_hhmm=cutoff,
        )
        return s1_ema_sweep, s2, s3, htf_series

    sweep_rr = 2.5 if tf == "30m" else 2.0
    s1_sma = generate_strategy1_signals(
        df_tf,
        ma_period=54,
        max_wait_candles=3,
        rr_ratio=2.0,
        trend_slope_lookback=5,
        min_risk_pct=min_r,
        htf_trend=htf_filter,
        ma_type="sma",
        min_body_ratio=min_body_ratio,
    )
    s1_ema_sweep = generate_strategy1_signals(
        df_tf,
        ma_period=54,
        max_wait_candles=3,
        rr_ratio=2.0,
        trend_slope_lookback=5,
        min_risk_pct=min_r,
        htf_trend=htf_filter,
        ma_type="ema",
        sweep_lookback=15,
        min_body_ratio=min_body_ratio,
    )
    s2 = generate_strategy2_signals(
        df_tf,
        session_mode="all",
        range_mode="mother",
        max_wait_candles=1,
        rr_ratio=2.0,
        min_risk_pct=min_r,
    )
    s3 = generate_liquidity_sweep_signals(
        df_tf,
        swing_lookback=15,
        rr_ratio=sweep_rr,
        min_risk_pct=min_r,
        htf_trend=htf_filter,
        min_body_ratio=min_body_ratio,
    )
    return s1_sma + s1_ema_sweep, s2, s3, htf_series


def compute_option_levels(
    opt_entry: float,
    est_opt_sl_pts: float,
    est_opt_tp_pts: float,
) -> tuple[float, float]:
    """Compute Option Premium SL and TP prices from current ATM option entry price."""
    opt_sl = max(1.0, round(opt_entry - est_opt_sl_pts, 1))
    opt_tp = round(opt_entry + est_opt_tp_pts, 1)
    return opt_sl, opt_tp


def _resolve_live_pcr(
    manual_pcr: float | None,
    option_chain: dict | None,
    pcr_mode: str,
    ce_pcr_min: float,
) -> tuple[float | None, float | None, float | None]:
    """Return (active_pcr_for_gate, total_pcr, change_oi_pcr)."""
    if pcr_mode == "off":
        return None, None, None
    if manual_pcr is not None:
        return manual_pcr, manual_pcr, None
    if not option_chain:
        return None, None, None

    tot_pcr = option_chain.get("total_pcr")
    chg_pcr = option_chain.get("change_oi_pcr")
    if pcr_mode == "total":
        return tot_pcr, tot_pcr, chg_pcr
    if pcr_mode == "change":
        return (chg_pcr if chg_pcr is not None else tot_pcr), tot_pcr, chg_pcr

    # auto: use Change-in-OI PCR when CE threshold >= 2.0 (e.g. 3.33), else Total OI PCR.
    active = (chg_pcr if chg_pcr is not None else tot_pcr) if ce_pcr_min >= 2.0 else tot_pcr
    return active, tot_pcr, chg_pcr


def scan_sensex_signals(
    df_5m: pd.DataFrame,
    df_15m: pd.DataFrame,
    timeframes: tuple[str, ...] | list[str] = ALL_SENSEX_TIMEFRAMES,
    pcr_value: float | None = None,
    ce_pcr_min: float = 3.33,
    pe_pcr_max: float = 0.66,
    lookback_bars: int = 2,
    strict_1h: bool = True,
    min_body_ratio: float = 0.0,
    max_drift_pct: float = 0.30,
    min_agree: int = 1,
    max_sl_pts: float | None = None,
    max_tp_pts: float | None = None,
    max_opt_sl: float = 150.0,
    option_chain: dict | None = None,
    pcr_mode: str = "auto",
    high_accuracy: bool = True,
) -> list[dict]:
    """Scan closed SENSEX candles and enrich with live Upstox Option LTP, Delta, and PCR."""
    live_bar = df_5m.iloc[-1]
    df_1h = _resample_ohlcv(df_15m, "60min", offset="15min").iloc[:-1]
    tf_frames = {
        "5m": df_5m.iloc[:-1],
        "10m": _resample_ohlcv(df_5m, "10min", offset="15min").iloc[:-1],
        "15m": df_15m.iloc[:-1],
        "30m": _resample_ohlcv(df_15m, "30min", offset="15min").iloc[:-1],
        "45m": _resample_ohlcv(df_15m, "45min", offset="15min").iloc[:-1],
    }

    active_pcr, tot_pcr, chg_pcr = _resolve_live_pcr(pcr_value, option_chain, pcr_mode, ce_pcr_min)
    strikes_map = (option_chain or {}).get("strikes") or {}

    alerts: list[dict] = []
    for tf in timeframes:
        df_tf = tf_frames.get(tf)
        if df_tf is None or len(df_tf) < 60:
            continue
        s1_grp, s2_grp, s3_grp, htf_series = _signals_for_timeframe(
            tf,
            df_tf,
            df_1h,
            strict_1h=strict_1h,
            min_body_ratio=min_body_ratio,
            high_accuracy=high_accuracy,
        )
        consensus_win = 12 if tf in ("5m", "10m") else 6
        min_idx = max(0, len(df_tf) - lookback_bars)

        spot_cap_from_opt = max_opt_sl * 2.0
        tf_max_sl = max_sl_pts if max_sl_pts is not None else spot_cap_from_opt
        tf_max_tp = max_tp_pts if max_tp_pts is not None else (350.0 if tf in ("5m", "10m") else 600.0)

        for sig in s1_grp + s2_grp + s3_grp:
            if sig.entry_idx < min_idx:
                continue
            agree_count = count_strategy_consensus(
                sig.entry_idx, sig.side, s1_grp, s2_grp, s3_grp, window_bars=consensus_win
            )
            if agree_count < min_agree:
                continue

            spot_risk = abs(sig.entry_price - sig.sl_price)
            if spot_risk > tf_max_sl:
                continue

            capped_tp = sig.tp_price
            if abs(capped_tp - sig.entry_price) > tf_max_tp:
                capped_tp = (
                    sig.entry_price + tf_max_tp if sig.side == "BUY" else sig.entry_price - tf_max_tp
                )

            valid, validity_msg = is_signal_still_valid(
                sig.side,
                sig.entry_price,
                sig.sl_price,
                capped_tp,
                live_bar=live_bar,
                max_drift_pct=max_drift_pct,
            )
            pcr_ok = passes_pcr_filter(sig.side, active_pcr, ce_pcr_min=ce_pcr_min, pe_pcr_max=pe_pcr_max)
            option_type = "CE" if sig.side == "BUY" else "PE"
            strike = nearest_sensex_strike(sig.entry_price)
            opt_info = strikes_map.get((strike, option_type), {})
            opt_ltp = opt_info.get("ltp")
            delta_abs = abs(float(opt_info.get("delta") or 0.5))
            if delta_abs < 0.2 or delta_abs > 0.9:
                delta_abs = 0.5

            spot_reward = abs(capped_tp - sig.entry_price)
            est_opt_sl = round(spot_risk * delta_abs, 1)
            est_opt_tp = round(spot_reward * delta_abs, 1)
            opt_sl_price = opt_tp_price = None
            if opt_ltp and float(opt_ltp) > 0:
                opt_sl_price, opt_tp_price = compute_option_levels(float(opt_ltp), est_opt_sl, est_opt_tp)

            htf_val = int(htf_series.iloc[sig.entry_idx])
            htf_label = "BULL" if htf_val == 1 else ("BEAR" if htf_val == -1 else "FLAT")
            grade = "STRONG" if (agree_count >= 2 or tf in ("30m", "45m")) else "LOWER_TF"
            alerts.append(
                {
                    "timeframe": tf,
                    "entry_time": str(sig.entry_time),
                    "strategy": sig.reason,
                    "spot_side": sig.side,
                    "option_buy": f"SENSEX {strike} {option_type}",
                    "1h_trend": htf_label,
                    "agree": f"{agree_count}/3",
                    "grade": grade,
                    "spot_entry": round(sig.entry_price, 2),
                    "spot_sl": round(sig.sl_price, 2),
                    "spot_tp": round(capped_tp, 2),
                    "est_opt_sl": round(est_opt_sl, 0),
                    "est_opt_tp": round(est_opt_tp, 0),
                    "opt_ltp": round(float(opt_ltp), 2) if opt_ltp else None,
                    "opt_sl_price": opt_sl_price,
                    "opt_tp_price": opt_tp_price,
                    "pcr_input": active_pcr if active_pcr is not None else "N/A",
                    "tot_pcr": tot_pcr if tot_pcr is not None else "N/A",
                    "chg_pcr": chg_pcr if chg_pcr is not None else "N/A",
                    "pcr_passed": pcr_ok,
                    "valid": valid,
                    "status": validity_msg,
                }
            )
    return alerts


def log_sensex_alerts(alerts: list[dict]) -> None:
    """Save valid, PCR-approved SENSEX paper signals to CSV."""
    approved = [a for a in alerts if a["pcr_passed"] and a["valid"]]
    if not approved:
        return
    PAPER_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(approved)
    if PAPER_LOG_PATH.exists():
        old_df = pd.read_csv(PAPER_LOG_PATH)
        combined = pd.concat([old_df, new_df], ignore_index=True).drop_duplicates(
            subset=["timeframe", "entry_time", "strategy", "spot_side"]
        )
    else:
        combined = new_df
    combined.to_csv(PAPER_LOG_PATH, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Strong SENSEX Option-Buyer Scanner (15m, 30m & 45m + Upstox/Yahoo).")
    parser.add_argument("--broker", choices=["auto", "upstox", "yahoo"], default="auto")
    parser.add_argument("--mode", choices=["high-acc", "standard"], default="high-acc")
    parser.add_argument("--timeframes", nargs="+", default=["15m", "30m", "45m"])
    parser.add_argument("--pcr", type=float, default=None, help="Optional manual PCR override.")
    parser.add_argument("--pcr-mode", choices=["auto", "total", "change", "off"], default="auto")
    parser.add_argument("--ce-pcr-min", type=float, default=3.33, help="Min PCR required for CE buy.")
    parser.add_argument("--pe-pcr-max", type=float, default=0.66, help="Max PCR allowed for PE buy.")
    parser.add_argument("--lookback-bars", type=int, default=1, help="Check last N closed candles.")
    parser.add_argument("--allow-counter-1h", action="store_true", help="Also show S1/S3 trades against 1h trend.")
    parser.add_argument("--min-agree", type=int, choices=[1, 2, 3], default=1, help="Min strategies agreeing (1, 2, or 3).")
    parser.add_argument("--max-opt-sl", type=float, default=150.0, help="Max Option Premium SL pts (e.g. 100, 150, 200).")
    parser.add_argument("--ask-opt", action="store_true", help="Prompt for Option LTP when using Yahoo feed.")
    parser.add_argument("--max-sl-pts", type=float, default=None, help="Override max Spot SL points.")
    parser.add_argument("--max-tp-pts", type=float, default=None, help="Max Spot TP points target (e.g. 300).")
    parser.add_argument("--max-open", type=int, default=1, help="Max simultaneous open paper trades.")
    parser.add_argument("--poll-seconds", type=int, default=15)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    upstox_token = None if args.offline else get_upstox_token()
    if args.broker == "upstox":
        if not upstox_token:
            raise SystemExit("UPSTOX_ACCESS_TOKEN not found. Fill .env or run `python upstox_client.py` first.")
        feed_mode = "upstox"
    elif args.broker == "yahoo":
        feed_mode = "yahoo"
    else:
        feed_mode = "upstox" if upstox_token else "yahoo"

    upstox_client = UpstoxClient(upstox_token) if (feed_mode == "upstox" and upstox_token) else None
    high_acc = args.mode == "high-acc"
    mode_txt = "HIGH-ACC (60-70% Target | RR=1:1 | DualTrend+Body45+14:30Cutoff)" if high_acc else "STANDARD (RR=1:2)"
    print(
        f"Starting Fast SENSEX Scanner ({', '.join(args.timeframes)} | {mode_txt} | Feed={feed_mode.upper()} "
        f"| Poll={args.poll_seconds}s | MaxOptSL={int(args.max_opt_sl)}pts | BE@+1R | MIS@15:20 | Stale-SL Guard)..."
    )
    print(f"PCR Rule ({args.pcr_mode}): CE requires PCR >= {args.ce_pcr_min} | PE requires PCR <= {args.pe_pcr_max}")
    seen_keys: set[tuple[str, str, str, str]] = set()
    tracker = ActiveTradeTracker(closed_log_path=CLOSED_LOG_PATH, max_open_trades=args.max_open)

    while True:
        try:
            option_chain = None
            if args.offline:
                df_5m = generate_sample_sensex("5m", days=15)
                df_15m = generate_sample_sensex("15m", days=45)
            elif upstox_client is not None:
                with ThreadPoolExecutor(max_workers=3) as pool:
                    fut_5m = pool.submit(upstox_client.get_sensex_candles, 5, 25)
                    fut_15m = pool.submit(upstox_client.get_sensex_candles, 15, 28)
                    fut_oc = pool.submit(upstox_client.get_option_chain_snapshot)
                    df_5m = fut_5m.result()
                    df_15m = fut_15m.result()
                    try:
                        option_chain = fut_oc.result()
                    except Exception as oc_exc:
                        print(f"[WARN] Upstox Option Chain unavailable ({oc_exc}); running candles only.")
            else:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    fut_5m = pool.submit(fetch_yahoo_candles, "^BSESN", "5m", "1mo")
                    fut_15m = pool.submit(fetch_yahoo_candles, "^BSESN", "15m", "60d")
                    df_5m = fut_5m.result()
                    df_15m = fut_15m.result()

            live_bar = df_5m.iloc[-1]
            option_ltps: dict[str, float] = {}
            if option_chain and option_chain.get("strikes"):
                for pos in tracker.positions.values():
                    parts = pos.label.split()
                    if len(parts) == 3 and parts[1].isdigit():
                        info = option_chain["strikes"].get((int(parts[1]), parts[2]))
                        if info and info.get("ltp"):
                            option_ltps[pos.label] = float(info["ltp"])

            now_ist = None if args.offline else datetime.now(IST)
            for msg in tracker.update_on_bar(
                live_bar,
                ring_bell=not args.offline,
                squareoff_hhmm=(15, 20),
                now_dt=now_ist,
                option_ltps=option_ltps,
            ):
                print(msg)

            alerts = scan_sensex_signals(
                df_5m,
                df_15m,
                timeframes=args.timeframes,
                pcr_value=args.pcr,
                ce_pcr_min=args.ce_pcr_min,
                pe_pcr_max=args.pe_pcr_max,
                lookback_bars=args.lookback_bars,
                strict_1h=not args.allow_counter_1h,
                min_agree=args.min_agree,
                max_sl_pts=args.max_sl_pts,
                max_tp_pts=args.max_tp_pts,
                max_opt_sl=args.max_opt_sl,
                option_chain=option_chain,
                pcr_mode=args.pcr_mode,
                high_accuracy=high_acc,
            )
            fresh = []
            for a in alerts:
                key = (a["timeframe"], a["entry_time"], a["strategy"], a["spot_side"])
                if key not in seen_keys:
                    seen_keys.add(key)
                    fresh.append(a)

            if fresh:
                log_sensex_alerts(fresh)
                for a in fresh:
                    if not a["valid"]:
                        print(
                            f"[SKIPPED-{a['status']}] {a['timeframe']} | {a['strategy']} | {a['option_buy']} "
                            f"| {a['entry_time']}"
                        )
                        continue
                    if not a["pcr_passed"]:
                        print(
                            f"[BLOCKED_BY_PCR] {a['timeframe']} | {a['strategy']} | Buy {a['option_buy']} "
                            f"| 1h={a['1h_trend']} | PCR={a['pcr_input']} (Tot={a['tot_pcr']} Chg={a['chg_pcr']}) | {a['entry_time']}"
                        )
                        continue
                    opened = tracker.open_trade(
                        timeframe=a["timeframe"],
                        strategy=a["strategy"],
                        side=a["spot_side"],
                        label=a["option_buy"],
                        entry_time=a["entry_time"],
                        entry_price=a["spot_entry"],
                        sl_price=a["spot_sl"],
                        tp_price=a["spot_tp"],
                    )
                    tag = "APPROVED" if opened else "APPROVED_SLOT_FULL"
                    bell = "\a" if (opened and not args.offline) else ""
                    opt_sl_pts = int(a["est_opt_sl"])
                    opt_tp_pts = int(a["est_opt_tp"])
                    if a["opt_ltp"] is not None:
                        prem_txt = (
                            f"Opt LTP=₹{a['opt_ltp']:.1f} SL=₹{a['opt_sl_price']:.1f} (-{opt_sl_pts} pts) "
                            f"TP=₹{a['opt_tp_price']:.1f} (+{opt_tp_pts} pts)"
                        )
                    else:
                        prem_txt = f"Premium: SL -{opt_sl_pts} pts / TP +{opt_tp_pts} pts"
                    print(
                        f"{bell}[{tag} | {a['grade']} | {a['agree']}] {a['timeframe']} | {a['strategy']} | Buy {a['option_buy']} "
                        f"| 1h={a['1h_trend']} | Spot Entry={a['spot_entry']} SL={a['spot_sl']} TP={a['spot_tp']} "
                        f"| {prem_txt} | PCR={a['pcr_input']} (Tot={a['tot_pcr']} Chg={a['chg_pcr']}) | {a['entry_time']}"
                    )
                    if opened and args.ask_opt and a["opt_ltp"] is None:
                        raw_ltp = input(f"  -> Enter live {a['option_buy']} premium LTP (or Enter to skip): ").strip()
                        if raw_ltp:
                            try:
                                opt_entry = float(raw_ltp)
                                opt_sl, opt_tp = compute_option_levels(opt_entry, opt_sl_pts, opt_tp_pts)
                                print(
                                    f"     [OPTION PLAN] {a['option_buy']} | Buy @ {opt_entry:.1f} | "
                                    f"SL @ {opt_sl:.1f} (-{opt_sl_pts} pts) | TP @ {opt_tp:.1f} (+{opt_tp_pts} pts)"
                                )
                            except ValueError:
                                print("     [WARN] Invalid number entered; skipping option level calculation.")
            elif not tracker.positions:
                pcr_info = ""
                if option_chain:
                    pcr_info = f" | TotPCR={option_chain['total_pcr']} ChgPCR={option_chain['change_oi_pcr']}"
                print(
                    f"[SCAN] No new valid setup on {', '.join(args.timeframes)} SENSEX "
                    f"(Spot={float(live_bar['Close']):.2f}{pcr_info})."
                )
        except Exception as exc:
            print(f"[WARN] SENSEX scan error: {exc}")

        if args.once:
            break
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
