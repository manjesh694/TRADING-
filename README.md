# Intraday Algo-Trading Bot & Backtester (SENSEX & BTCUSD)

Python quantitative strategy suite, backtester, and live paper-trading scanners for **BSE SENSEX Intraday Options** (Upstox API / Yahoo Finance) and **BTCUSD** (Delta Exchange).

> **Safety Notice:** Strictly **read-only market data and paper-trading alerts**. Never places real-money orders. Never commit your `.env` file or API credentials.

---

## Core Strategies Implemented
1. **Strategy 1 (`strategy1_ma54.py`) — MA 54 High/Low Channel + Sweep Breakout**
   - Uses a `54`-period High/Low channel (`SMA` or `EMA`) with `1h` EMA50 (and Daily/4h EMA20 in high-accuracy mode) trend alignment.
2. **Strategy 2 (`strategy2_inside_candle.py`) — Mother/Inside Candle Breakout**
   - Detects Inside Candles (`High <= Mother High` and `Low >= Mother Low`) and requires breakout within the very next candle (`max_wait_candles=1`).
3. **Strategy 3 (`strategy3_liquidity_sweep.py`) — Liquidity Sweep Reversal**
   - Detects stop-hunts past `15`-bar swing highs/lows that close back inside the range, entering on confirmation past the sweep candle.

---

## Live Paper-Trading Scanners

### 1. BSE SENSEX Intraday Scanner (`sensex_scanner.py`)
- **Timeframes:** `15m`, `30m`, `45m`
- **Modes:**
  - `--mode high-acc` *(default — targets `60%–70%` intraday win rate)*: `1:1` RR, `1h` + `Daily` Dual-Trend alignment, strong candle body (`>= 0.45`), `14:30 IST` entry cutoff, and `S1 EMA54+Sweep` + `S2` + `S3`.
  - `--mode standard`: `1:2` / `1:2.5` RR with `S1 SMA54` + `S1 EMA54+Sweep` + `S2` + `S3`.
- **Upstox Integration (`upstox_client.py`):** 0-second live `BSE_INDEX|SENSEX` candles, automatic `TotPCR` / `ChgPCR` gating (`CE >= 3.33`, `PE <= 0.66`), and live Option `LTP` / `SL` / `TP` in `₹` (`MaxOptSL=150` pts default).
- **Risk Guards:** `BE@+1R` alert, Stale-SL guard, and automatic `03:20 PM IST` MIS intraday square-off.

### 2. BTCUSD Live Scanner (`paper_trader.py`)
- **Timeframes:** `15m`, `30m`, `45m` (plus optional `10m`) via Delta Exchange public API.

---

## Setup & Installation
1. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. *(Optional — for Upstox live candles & option chain on SENSEX)*:
   Copy `.env.example` to `.env`, add your Upstox app credentials locally, and generate your daily token before `09:15 AM IST`:
   ```powershell
   python upstox_client.py
   ```
   *(If `.env` is not configured, `sensex_scanner.py` automatically falls back to Yahoo Finance `^BSESN` candles.)*

---

## Commands

### Run Unit Tests
```powershell
python -m unittest test_strategies.py -v
```

### Run Live Paper-Trading Scanners
```powershell
# SENSEX (default 60-70% intraday high-acc mode, 15m/30m/45m)
python sensex_scanner.py --lookback-bars 1

# SENSEX (optional 1:2 RR standard mode)
python sensex_scanner.py --mode standard --lookback-bars 1

# BTCUSD (Delta Exchange, 15m/30m/45m)
python paper_trader.py --lookback-bars 1
```
*(Pass `--offline --once` to test offline without internet access.)*

### Run Backtests
```powershell
python test_high_accuracy.py --market sensex
python test_high_accuracy.py --market btc
python test_sensex_intraday.py
python test_sensex_jan_nov_1h.py
```

---

## Disclaimer
For educational, research, backtesting, and paper-trading purposes only. Past backtest performance does not guarantee future live trading results.
