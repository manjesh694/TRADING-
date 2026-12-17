"""Unit tests verifying exact 1:2 RR math, inside-bar rules, and zero look-ahead."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from backtester import TradeSignal, build_rr_levels, simulate_trades
from data_loader import IST, generate_sample_btcusd, generate_sample_sensex
from live_trade_manager import ActiveTradeTracker, count_strategy_consensus, is_signal_still_valid
from paper_trader import scan_btc_signals
from sensex_scanner import compute_option_levels, nearest_sensex_strike, passes_pcr_filter, scan_sensex_signals
from strategy1_ma54 import compute_htf_trend, filter_signals_by_context, generate_strategy1_signals
from strategy2_inside_candle import generate_strategy2_signals
from strategy3_liquidity_sweep import generate_liquidity_sweep_signals
from test_high_accuracy import run_high_accuracy_suite
from upstox_client import parse_option_chain_snapshot, parse_upstox_candles


class TestAlgoStrategies(unittest.TestCase):
    def test_user_chart_exact_short_math(self) -> None:
        # Matches Manjesh's Delta chart example: High=46875, Entry=46569 -> Risk=306, TP=45957.
        levels = build_rr_levels(side="SELL", entry_price=46569.0, sl_price=46875.0, rr_ratio=2.0)
        self.assertIsNotNone(levels)
        risk, tp = levels  # type: ignore[misc]
        self.assertEqual(risk, 306.0)
        self.assertEqual(tp, 45957.0)

    def test_conservative_sl_first_when_both_hit_same_candle(self) -> None:
        idx = pd.date_range("2026-12-15 13:00", periods=3, freq="10min", tz=IST)
        df = pd.DataFrame(
            {
                "Open": [46600.0, 46569.0, 46600.0],
                "High": [46700.0, 46900.0, 46700.0],
                "Low": [46550.0, 45900.0, 46500.0],
                "Close": [46569.0, 46200.0, 46550.0],
                "Volume": [100.0, 200.0, 100.0],
            },
            index=idx,
        )
        sig = TradeSignal(
            entry_idx=0,
            entry_time=idx[0],
            side="SELL",
            entry_price=46569.0,
            sl_price=46875.0,
            tp_price=45957.0,
            setup_time=idx[0],
            reason="Test",
        )
        trades, _ = simulate_trades(df, [sig])
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0].outcome, "SL")

    def test_strategy1_runs_across_timeframes(self) -> None:
        for tf in ("10m", "5m", "3m"):
            df = generate_sample_btcusd(timeframe=tf, days=5, seed=7)
            for ma_type in ("sma", "ema"):
                signals = generate_strategy1_signals(df, ma_type=ma_type)  # type: ignore[arg-type]
                trades, eq = simulate_trades(df, signals)
                self.assertEqual(len(eq), len(df))
                for t in trades:
                    self.assertEqual(t.tp_price, round(build_rr_levels(t.side, t.entry_price, t.sl_price, 2.0)[1], 2))

    def test_strategy2_strict_one_candle_breakout_rule(self) -> None:
        # 13:10 mother, 13:20 inside candle, 13:30 wicks 94 (not inside, no breakout close),
        # 13:40 closes 114 -> must be skipped because breakout didn't happen on 13:30!
        idx = pd.date_range("2026-12-15 13:10", periods=4, freq="10min", tz=IST)
        df = pd.DataFrame(
            {
                "Open": [100.0, 102.0, 103.0, 104.0],
                "High": [110.0, 108.0, 107.0, 115.0],
                "Low": [90.0, 95.0, 94.0, 103.0],
                "Close": [105.0, 103.0, 104.0, 114.0],
                "Volume": [10.0, 10.0, 10.0, 10.0],
            },
            index=idx,
        )
        signals_1 = generate_strategy2_signals(df, session_mode="pm", range_mode="mother", max_wait_candles=1)
        self.assertEqual(len(signals_1), 0)

        # If 13:30 DOES break out above Mother Candle High (110), SL = Mother Low (90).
        df_break = df.copy()
        df_break.iloc[2, df_break.columns.get_loc("Close")] = 112.0
        signals_2 = generate_strategy2_signals(df_break, session_mode="pm", range_mode="mother", max_wait_candles=1)
        self.assertEqual(len(signals_2), 1)
        self.assertEqual(signals_2[0].side, "BUY")
        self.assertEqual(signals_2[0].sl_price, 90.0)
        self.assertEqual(signals_2[0].tp_price, 156.0)  # 112 + 2*(112-90) = 156

        # Test session_mode="all" also captures outside 1:20-1:30 window.
        idx_other = pd.date_range("2026-12-15 16:00", periods=3, freq="10min", tz=IST)
        df_other = df_break.iloc[:3].copy()
        df_other.index = idx_other
        self.assertEqual(len(generate_strategy2_signals(df_other, session_mode="pm")), 0)
        self.assertEqual(len(generate_strategy2_signals(df_other, session_mode="all")), 1)

    def test_breakeven_stop_and_30m_45m_htf_trend(self) -> None:
        idx = pd.date_range("2026-12-15 10:00", periods=4, freq="30min", tz=IST)
        df = pd.DataFrame(
            {
                "Open": [100.0, 102.0, 112.0, 101.0],
                "High": [101.0, 113.0, 114.0, 105.0],
                "Low": [99.0, 101.0, 99.5, 99.0],
                "Close": [100.0, 112.0, 100.0, 104.0],
                "Volume": [50.0, 50.0, 50.0, 50.0],
            },
            index=idx,
        )
        # Entry=100, SL=90, TP=130 (1:3). Bar 1 reaches 113 (>= +1R=110) -> arms BE for bar 2.
        # Bar 2 hits 99.5 <= 100 (BE) -> exits as BE instead of holding to SL 90.
        sig = TradeSignal(
            entry_idx=0,
            entry_time=idx[0],
            side="BUY",
            entry_price=100.0,
            sl_price=90.0,
            tp_price=130.0,
            setup_time=idx[0],
            reason="TestBE",
        )
        trades, _ = simulate_trades(df, [sig], breakeven_trigger_r=1.0)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0].outcome, "BE")
        self.assertEqual(trades[0].exit_price, 100.0)

        df_45 = generate_sample_btcusd("45m", days=5, seed=9)
        df_1h = generate_sample_btcusd("1h", days=5, seed=9)
        htf = compute_htf_trend(df_1h, df_45.index)
        self.assertEqual(len(htf), len(df_45))

    def test_liquidity_sweep_detection_and_confirmation(self) -> None:
        # Prior bars high=110, bar 5 sweeps up to 114 and closes back at 108 (<110),
        # bar 6 red candle closes at 101 (< bar 5 low 103) -> SELL with SL=114, TP=75.
        idx = pd.date_range("2026-12-15 09:00", periods=7, freq="45min", tz=IST)
        df = pd.DataFrame(
            {
                "Open": [100.0, 102.0, 104.0, 105.0, 106.0, 109.0, 107.0],
                "High": [105.0, 107.0, 110.0, 109.0, 108.0, 114.0, 107.5],
                "Low": [98.0, 100.0, 102.0, 103.0, 104.0, 103.0, 100.0],
                "Close": [102.0, 104.0, 105.0, 106.0, 107.0, 108.0, 101.0],
                "Volume": [100.0] * 7,
            },
            index=idx,
        )
        sigs = generate_liquidity_sweep_signals(df, swing_lookback=5, max_wait_candles=2, rr_ratio=2.0, min_risk_pct=0.0)
        self.assertEqual(len(sigs), 1)
        self.assertEqual(sigs[0].side, "SELL")
        self.assertEqual(sigs[0].entry_price, 101.0)
        self.assertEqual(sigs[0].sl_price, 114.0)
        self.assertEqual(sigs[0].tp_price, 75.0)

    def test_intraday_mis_squareoff_prevents_overnight_hold(self) -> None:
        # Day 1 entry at 14:45 -> must square off on Day 1 at 15:20, never Day 2.
        idx = pd.to_datetime(
            [
                "2026-12-14 14:45+05:30",
                "2026-12-14 15:15+05:30",
                "2026-12-14 15:20+05:30",
                "2026-12-15 09:15+05:30",
            ]
        )
        df = pd.DataFrame(
            {
                "Open": [81000.0, 81020.0, 81030.0, 80000.0],
                "High": [81050.0, 81060.0, 81070.0, 80100.0],
                "Low": [80980.0, 81000.0, 81010.0, 79900.0],
                "Close": [81010.0, 81030.0, 81050.0, 80000.0],
                "Volume": [0.0] * 4,
            },
            index=idx,
        )
        sig = TradeSignal(
            entry_idx=0,
            entry_time=idx[0],
            side="BUY",
            entry_price=81010.0,
            sl_price=80800.0,
            tp_price=81430.0,
            setup_time=idx[0],
            reason="TestMIS",
        )
        trades, _ = simulate_trades(df, [sig], intraday_squareoff_hhmm=(15, 20))
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0].outcome, "MIS")
        self.assertEqual(trades[0].exit_time.date(), idx[0].date())
        self.assertEqual(trades[0].exit_price, 81050.0)

    def test_sensex_pcr_filter_and_atm_strike(self) -> None:
        self.assertEqual(nearest_sensex_strike(81460.0), 81500)
        self.assertEqual(nearest_sensex_strike(81440.0), 81400)
        # CE requires PCR >= 3.33; PE requires PCR <= 0.60
        self.assertTrue(passes_pcr_filter("BUY", 3.50, ce_pcr_min=3.33, pe_pcr_max=0.60))
        self.assertFalse(passes_pcr_filter("BUY", 1.20, ce_pcr_min=3.33, pe_pcr_max=0.60))
        self.assertTrue(passes_pcr_filter("SELL", 0.55, ce_pcr_min=3.33, pe_pcr_max=0.60))
        self.assertFalse(passes_pcr_filter("SELL", 1.10, ce_pcr_min=3.33, pe_pcr_max=0.60))

        df_5m = generate_sample_sensex("5m", days=30, seed=101)
        df_15m = generate_sample_sensex("15m", days=30, seed=101)
        alerts = scan_sensex_signals(
            df_5m,
            df_15m,
            timeframes=("5m", "10m", "15m", "30m", "45m"),
            pcr_value=None,
            lookback_bars=80,
            max_drift_pct=50.0,
            max_sl_pts=2000.0,
            high_accuracy=False,
        )
        sides = {a["spot_side"] for a in alerts}
        self.assertIn("BUY", sides)
        self.assertIn("SELL", sides)
        self.assertIn("15m", {a["timeframe"] for a in alerts})

        # Verify high-accuracy intraday mode (RR=1:1, 14:30 IST cutoff) runs cleanly.
        ha_alerts = scan_sensex_signals(
            df_5m,
            df_15m,
            timeframes=("15m", "30m", "45m"),
            pcr_value=None,
            lookback_bars=120,
            max_drift_pct=50.0,
            max_sl_pts=2000.0,
            max_tp_pts=2000.0,
            high_accuracy=True,
        )
        for a in ha_alerts:
            self.assertAlmostEqual(
                abs(a["spot_tp"] - a["spot_entry"]),
                abs(a["spot_entry"] - a["spot_sl"]),
                delta=0.05,
            )
            ts = pd.Timestamp(a["entry_time"])
            self.assertLessEqual(ts.hour * 60 + ts.minute, 14 * 60 + 30)

        # Verify max_sl_pts & max_tp_pts cap huge targets cleanly.
        capped = scan_sensex_signals(
            df_5m,
            df_15m,
            timeframes=("5m", "10m", "15m", "30m", "45m"),
            pcr_value=None,
            lookback_bars=80,
            max_drift_pct=50.0,
            max_sl_pts=300.0,
            max_tp_pts=300.0,
        )
        for a in capped:
            self.assertLessEqual(abs(a["spot_entry"] - a["spot_sl"]), 300.01)
            self.assertLessEqual(abs(a["spot_tp"] - a["spot_entry"]), 300.01)

        # Verify max_opt_sl=150 caps Spot SL at 300 and compute_option_levels works.
        opt_capped = scan_sensex_signals(
            df_5m,
            df_15m,
            timeframes=("5m", "10m", "15m", "30m", "45m"),
            pcr_value=None,
            lookback_bars=80,
            max_drift_pct=50.0,
            max_opt_sl=150.0,
        )
        for a in opt_capped:
            self.assertLessEqual(a["est_opt_sl"], 150.0)
        self.assertEqual(compute_option_levels(380.0, 120.0, 240.0), (260.0, 620.0))

    def test_btc_paper_scanner_runs_all_three_strategies(self) -> None:
        df_5m = generate_sample_btcusd("5m", days=7, seed=42)
        df_15m = generate_sample_btcusd("15m", days=7, seed=42)
        alerts = scan_btc_signals(df_5m, df_15m, lookback_bars=80, strict_1h=False, max_drift_pct=50.0)
        self.assertGreater(len(alerts), 0)
        self.assertTrue({"15m", "30m", "45m"}.issuperset({a["timeframe"] for a in alerts}))
        alerts_15m = scan_btc_signals(
            df_5m, df_15m, timeframes=("15m",), lookback_bars=120, strict_1h=False, max_drift_pct=50.0
        )
        self.assertTrue(all(a["timeframe"] == "15m" for a in alerts_15m))

    def test_live_trade_manager_stale_guard_breakeven_and_exit(self) -> None:
        # Stale guard catches SELL when live candle already broke SL (44814 >= 44782).
        stale_bar = pd.Series({"High": 44814.0, "Low": 44540.0, "Close": 44814.0})
        ok, msg = is_signal_still_valid("SELL", 44551.0, 44782.0, 44089.0, stale_bar)
        self.assertFalse(ok)
        self.assertEqual(msg, "SL_ALREADY_HIT")

        # Valid fresh entry -> +1R breakeven -> TP exit.
        with tempfile.TemporaryDirectory() as tmp:
            tracker = ActiveTradeTracker(closed_log_path=Path(tmp) / "closed.csv", max_open_trades=1)
            tracker.open_trade("10m", "S1", "SELL", "BTC SELL", "t0", 44551.0, 44782.0, 44089.0)
            msgs_be = tracker.update_on_bar(pd.Series({"High": 44560.0, "Low": 44310.0, "Close": 44320.0}), ring_bell=False)
            self.assertTrue(any("MOVE SL TO BREAKEVEN" in m for m in msgs_be))
            msgs_tp = tracker.update_on_bar(pd.Series({"High": 44330.0, "Low": 44050.0, "Close": 44080.0}), ring_bell=False)
            self.assertTrue(any("TP HIT!" in m for m in msgs_tp))
            self.assertEqual(len(tracker.positions), 0)

        # Consensus counter: 3/3 strategies agreeing in same direction within past window.
        t0 = pd.Timestamp("2026-12-16 09:30+05:30")
        s1 = [TradeSignal(10, t0, "BUY", 100.0, 95.0, 110.0, t0, "S1")]
        s2 = [TradeSignal(12, t0, "BUY", 101.0, 96.0, 111.0, t0, "S2")]
        s3 = [TradeSignal(14, t0, "BUY", 102.0, 97.0, 112.0, t0, "S3")]
        self.assertEqual(count_strategy_consensus(14, "BUY", s1, s2, s3, window_bars=6), 3)
        self.assertEqual(count_strategy_consensus(14, "SELL", s1, s2, s3, window_bars=6), 0)

    def test_upstox_candle_and_option_chain_parsers(self) -> None:
        candle_payload = {
            "status": "success",
            "data": {
                "candles": [
                    ["2026-12-16T09:15:00+05:30", 83900.0, 84000.0, 83850.0, 83950.0, 1000, 0],
                    ["2026-12-16T09:20:00+05:30", 83950.0, 84050.0, 83920.0, 84020.0, 1200, 0],
                ]
            },
        }
        df = parse_upstox_candles(candle_payload)
        self.assertEqual(len(df), 2)
        self.assertEqual(float(df["Close"].iloc[-1]), 84020.0)

        oc_payload = {
            "status": "success",
            "data": [
                {
                    "expiry": "2026-12-18",
                    "pcr": 1.25,
                    "strike_price": 84000.0,
                    "underlying_spot_price": 84010.0,
                    "call_options": {
                        "instrument_key": "BSE_FO|111",
                        "market_data": {"ltp": 380.0, "oi": 2000, "prev_oi": 1900},
                        "option_greeks": {"delta": 0.52, "iv": 14.5},
                    },
                    "put_options": {
                        "instrument_key": "BSE_FO|222",
                        "market_data": {"ltp": 340.0, "oi": 2500, "prev_oi": 2150},
                        "option_greeks": {"delta": -0.48, "iv": 15.1},
                    },
                }
            ],
        }
        snap = parse_option_chain_snapshot(oc_payload)
        self.assertEqual(snap["total_pcr"], 1.25)
        self.assertEqual(snap["change_oi_pcr"], 3.5)
        self.assertEqual(snap["strikes"][(84000, "CE")]["ltp"], 380.0)
        self.assertEqual(snap["strikes"][(84000, "CE")]["delta"], 0.52)

    def test_high_accuracy_filters_and_runner(self) -> None:
        idx = pd.to_datetime(["2026-12-16 10:00+05:30", "2026-12-16 14:45+05:30"])
        df = pd.DataFrame(
            {"Open": [100.0, 100.0], "High": [110.0, 110.0], "Low": [99.0, 99.0], "Close": [108.0, 108.0]},
            index=idx,
        )
        htf = pd.Series([1, 1], index=idx)
        macro = pd.Series([1, 1], index=idx)
        sigs = [
            TradeSignal(0, idx[0], "BUY", 108.0, 99.0, 117.0, idx[0], "EarlyStrong"),
            TradeSignal(1, idx[1], "BUY", 108.0, 99.0, 117.0, idx[1], "LateEntry"),
        ]
        filtered = filter_signals_by_context(
            df, sigs, htf_series=htf, macro_series=macro, min_body_ratio=0.45, max_entry_hhmm=(14, 30)
        )
        self.assertEqual([s.reason for s in filtered], ["EarlyStrong"])

        res_sensex = run_high_accuracy_suite(market="sensex", offline=True)
        self.assertGreater(len(res_sensex), 0)
        self.assertTrue({"15m", "30m", "45m", "1h"}.issubset(set(res_sensex["tf"])))


if __name__ == "__main__":
    unittest.main()
