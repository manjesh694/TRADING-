"""High-Accuracy (~70% Win-Rate Target) Strategy Tester for SENSEX & BTCUSD.

Tests honest, zero-lookahead ways to raise win rate (no curve-fitting):
1. Tighter Profit Targets: 0.8:1 and 1:1 RR instead of 1:2 RR (captures impulse moves faster).
2. Strong Momentum Candles: min_body_ratio >= 0.45 to skip weak/wicky breakouts.
3. Higher-Timeframe Alignment: 1h EMA50 + Macro (Daily for SENSEX / 4h for BTC) EMA20.
4. Clean Intraday Window (SENSEX): Skip late entries after 14:30 IST before 15:20 MIS exit.
5. A+ Consensus Pool: Signals where 2+ strategies agree within 6 bars in the same direction.

Usage:
    python test_high_accuracy.py --market sensex
    python test_high_accuracy.py --market btc
    python test_high_accuracy.py --market sensex --offline
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from backtester import TradeSignal, compute_metrics, simulate_trades
from data_loader import (
    _resample_ohlcv,
    fetch_delta_candles,
    fetch_yahoo_candles,
    generate_sample_btcusd,
    generate_sample_sensex,
)
from live_trade_manager import count_strategy_consensus
from strategy1_ma54 import (
    aggregate_macro_ohlcv,
    compute_htf_trend,
    filter_signals_by_context,
    generate_strategy1_signals,
)
from strategy2_inside_candle import generate_strategy2_signals
from strategy3_liquidity_sweep import generate_liquidity_sweep_signals

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _consensus_signals(
    s1: list[TradeSignal],
    s2: list[TradeSignal],
    s3: list[TradeSignal],
    min_agree: int = 2,
    window_bars: int = 6,
) -> list[TradeSignal]:
    """Keep only signals where at least `min_agree` strategies align in same direction."""
    out: list[TradeSignal] = []
    for sig in s1 + s2 + s3:
        if count_strategy_consensus(sig.entry_idx, sig.side, s1, s2, s3, window_bars=window_bars) >= min_agree:
            out.append(sig)
    return sorted(out, key=lambda s: s.entry_idx)


def evaluate_high_accuracy_frame(
    df_tf: pd.DataFrame,
    df_1h: pd.DataFrame,
    df_macro: pd.DataFrame,
    tf_label: str,
    window_label: str,
    min_risk_pct: float,
    capital: float,
    fee_pct_per_side: float,
    squareoff_hhmm: tuple[int, int] | None,
    max_entry_hhmm: tuple[int, int] | None,
) -> list[dict]:
    """Run high-accuracy variants (0.8R, 1.0R, dual-trend, consensus) on one DataFrame."""
    htf_1h = compute_htf_trend(df_1h, df_tf.index, ema_period=50)
    htf_macro = compute_htf_trend(df_macro, df_tf.index, ema_period=20)
    rows: list[dict] = []

    for rr in (0.8, 1.0, 1.2):
        s1_sma = filter_signals_by_context(
            df_tf,
            generate_strategy1_signals(
                df_tf,
                ma_period=54,
                max_wait_candles=3,
                rr_ratio=rr,
                trend_slope_lookback=5,
                min_risk_pct=min_risk_pct,
                htf_trend=htf_1h,
                ma_type="sma",
                min_body_ratio=0.45,
            ),
            max_entry_hhmm=max_entry_hhmm,
        )
        s1_ema_sw = filter_signals_by_context(
            df_tf,
            generate_strategy1_signals(
                df_tf,
                ma_period=54,
                max_wait_candles=3,
                rr_ratio=rr,
                trend_slope_lookback=5,
                min_risk_pct=min_risk_pct,
                htf_trend=htf_1h,
                ma_type="ema",
                sweep_lookback=15,
                min_body_ratio=0.45,
            ),
            max_entry_hhmm=max_entry_hhmm,
        )
        s2_1h = filter_signals_by_context(
            df_tf,
            generate_strategy2_signals(
                df_tf,
                session_mode="all",
                range_mode="mother",
                max_wait_candles=1,
                rr_ratio=rr,
                min_risk_pct=min_risk_pct,
            ),
            htf_series=htf_1h,
            min_body_ratio=0.45,
            max_entry_hhmm=max_entry_hhmm,
        )
        s3_1h = filter_signals_by_context(
            df_tf,
            generate_liquidity_sweep_signals(
                df_tf,
                swing_lookback=15,
                rr_ratio=rr,
                min_risk_pct=min_risk_pct,
                htf_trend=htf_1h,
                min_body_ratio=0.45,
            ),
            max_entry_hhmm=max_entry_hhmm,
        )

        s1_group = s1_sma + s1_ema_sw
        dual_ema_sw = filter_signals_by_context(df_tf, s1_ema_sw, macro_series=htf_macro)
        dual_s2 = filter_signals_by_context(df_tf, s2_1h, macro_series=htf_macro)
        dual_s3 = filter_signals_by_context(df_tf, s3_1h, macro_series=htf_macro)
        consensus_2of3 = _consensus_signals(s1_group, s2_1h, s3_1h, min_agree=2, window_bars=6)

        configs = [
            (f"HA_S1_SMA54_1h_Body45_RR{rr}", s1_sma, None),
            (f"HA_S1_EMA54_Sweep15_1h_RR{rr}", s1_ema_sw, None),
            (f"HA_S2_Inside_1h_Body45_RR{rr}", s2_1h, None),
            (f"HA_S3_Sweep_1h_Body45_RR{rr}", s3_1h, None),
            (f"HA_DualTrend_S1_EMA_Sw_RR{rr}", dual_ema_sw, None),
            (f"HA_DualTrend_S2_Inside_RR{rr}", dual_s2, None),
            (f"HA_DualTrend_S3_Sweep_RR{rr}", dual_s3, None),
            (f"HA_Consensus_2of3_1h_RR{rr}", consensus_2of3, None),
        ]

        for label, signals, be_r in configs:
            trades, eq = simulate_trades(
                df_tf,
                signals,
                initial_capital=capital,
                risk_per_trade_pct=1.0,
                fee_pct_per_side=fee_pct_per_side,
                breakeven_trigger_r=be_r,
                intraday_squareoff_hhmm=squareoff_hhmm,
            )
            metrics = compute_metrics(trades, eq, initial_capital=capital)
            rows.append(
                {
                    "variant": label,
                    "tf": tf_label,
                    "window": window_label,
                    "rr": rr,
                    **metrics,
                }
            )
    return rows


def run_high_accuracy_suite(
    market: str = "sensex",
    offline: bool = False,
) -> pd.DataFrame:
    """Run honest high-accuracy tests across 15m/30m/45m (plus 1y 1h on SENSEX)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []

    if market == "sensex":
        capital = 100000.0
        fee = 0.02
        sq = (15, 20)
        cutoff = (14, 30)
        if offline:
            df_15m = generate_sample_sensex("15m", days=60, seed=101)
            df_30m = _resample_ohlcv(df_15m, "30min", offset="15min")
            df_45m = _resample_ohlcv(df_15m, "45min", offset="15min")
            df_1h = _resample_ohlcv(df_15m, "60min", offset="15min")
            df_1h_long = generate_sample_sensex("1h", days=365, seed=202)
            src_60d = "60d_offline"
            src_long = "1y_offline"
        else:
            print("[INFO] Fetching 60d 15m + 2y 1h SENSEX (^BSESN) from Yahoo Finance...", flush=True)
            df_15m = fetch_yahoo_candles("^BSESN", interval="15m", range_str="60d")
            df_30m = _resample_ohlcv(df_15m, "30min", offset="15min")
            df_45m = _resample_ohlcv(df_15m, "45min", offset="15min")
            df_1h = _resample_ohlcv(df_15m, "60min", offset="15min")
            df_1h_long = fetch_yahoo_candles("^BSESN", interval="1h", range_str="2y")
            src_60d = "60d_yahoo"
            src_long = "2y_yahoo"

        df_daily_60d = aggregate_macro_ohlcv(df_1h, "1D")
        df_daily_long = aggregate_macro_ohlcv(df_1h_long, "1D")
        for tf_name, df_tf in (("15m", df_15m), ("30m", df_30m), ("45m", df_45m)):
            all_rows.extend(
                evaluate_high_accuracy_frame(
                    df_tf, df_1h, df_daily_60d, tf_name, src_60d, 0.08, capital, fee, sq, cutoff
                )
            )
        all_rows.extend(
            evaluate_high_accuracy_frame(
                df_1h_long, df_1h_long, df_daily_long, "1h", src_long, 0.10, capital, fee, sq, cutoff
            )
        )
    else:
        capital = 1000.0
        fee = 0.02
        if offline:
            df_15m = generate_sample_btcusd("15m", days=60, seed=42)
            src = "60d_offline"
        else:
            print("[INFO] Fetching 60d 15m BTCUSD from Delta Exchange...", flush=True)
            df_15m = fetch_delta_candles("BTCUSD", timeframe="15m", days=60)
            src = "60d_delta"
        df_30m = _resample_ohlcv(df_15m, "30min")
        df_45m = _resample_ohlcv(df_15m, "45min")
        df_1h = _resample_ohlcv(df_15m, "60min")
        df_4h = aggregate_macro_ohlcv(df_1h, "4h")
        for tf_name, df_tf in (("15m", df_15m), ("30m", df_30m), ("45m", df_45m)):
            all_rows.extend(
                evaluate_high_accuracy_frame(
                    df_tf, df_1h, df_4h, tf_name, src, 0.35, capital, fee, None, None
                )
            )

    res_df = pd.DataFrame(all_rows)
    out_path = RESULTS_DIR / f"high_accuracy_{market}_results.csv"
    res_df.to_csv(out_path, index=False)
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Test high-accuracy (~70% target) variants cleanly.")
    parser.add_argument("--market", choices=["sensex", "btc"], default="sensex")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--min-trades", type=int, default=8, help="Minimum trades filter for leaderboard.")
    args = parser.parse_args()

    df = run_high_accuracy_suite(market=args.market, offline=args.offline)
    qualified = df[df["total_trades"] >= args.min_trades].sort_values(
        ["win_rate_pct", "profit_factor"], ascending=[False, False]
    )
    print(f"\n=== Top High-Accuracy {args.market.upper()} Setups (>= {args.min_trades} Trades) ===")
    if qualified.empty:
        print(df.to_string(index=False))
    else:
        print(qualified.head(20).to_string(index=False))
    print(f"\nSaved full results to: {RESULTS_DIR / f'high_accuracy_{args.market}_results.csv'}")


if __name__ == "__main__":
    main()
