# Roulette Statistical Analyzer & Live Adaptive ML System

A modern **European Roulette (0–36)** statistical analyzer, pattern detector, and live adaptive machine learning system with both a sleek **localhost web dashboard** and a **modular Python backend**.

> **Important Reality Check / هشدار مهم:**
> This tool **only works if the wheel or game RNG actually has a real bias or weak/time-seeded PRNG**. On a fair wheel or standard CSPRNG server, **no pattern exists to find** — chasing predictions on a fair table will only waste your time and lose money to the `-2.70%` house edge.
>
> **فقط در صورتی بایاس و الگو پیدا می‌شود که بازی یا چرخ واقعاً بایاس‌دار یا دارای PRNG ضعیف باشد؛ روی چرخ سالم و RNG استاندارد هیچ الگویی پیدا نمی‌شود و اگر دنبال برد تضمینی باشید فقط وقت و پولتان را از دست می‌دهید!**

---

## Features

### 1. Interactive Web Dashboard (`index.html` + `server.py`)
- **Fast Keyboard & Table Input:** Auto-focused number input (`0–36` + `Enter`) plus a full interactive European roulette felt (`0`, `1–36`, `2 to 1` columns, Dozens, `1–18`, `Even`, `Red`, `Black`, `Odd`, `19–36`) with live probability overlays.
- **Equal-Chip Bankroll Sizing:** Prompts for your starting equal-value chip count and calculates exact chip allocations (`Put X chips`) per bet using **R:R**, **Expected Value (`EV`)**, and **Fractional Kelly (`0.25x`)**.
- **Confidence & Stop-Loss Gates:** Outputs `WAIT / NO BET` below `30` spins and `SKIP / NO BET` whenever `EV < +1.5%` or statistical significance `Z < 2.0`, plus an automatic `-15%` session stop-loss pause.
- **Inside Combos & Wheel Zones:** Evaluates all 57 `Splits` (`17:1`), 12 `Streets` (`11:1`), 22 `Corners` (`8:1`), and 5-neighbor physical wheel zones (`6.2:1`).
- **Live Bankroll & Win Rate Tracker:** Tracks remaining chips, `ROI%`, `Bets Won/Placed (WinRate%)`, and `Max Drawdown%` with full `Undo` (`Ctrl+Z`) and `Clear` support.

### 2. 5-Model Ensemble + Online Machine Learning (`roulette_bot/`)
1. **Online ML (`SGDClassifier` with `partial_fit`):** Incremental 37-pocket classifier paired with auxiliary `Color`, `Dozen`, and `Parity` heads, engineered gap/delta/wheel features, and a **Page-Hinkley Drift Detector** for RNG regime shifts.
2. **Multi-Order Markov Chain:** 1st, 2nd, and 3rd-order Laplace-smoothed transitions.
3. **EWMA Time-Decay:** Exponentially weighted moving frequencies prioritizing recent spins.
4. **LCG & Modulo Cycle Detector:** Tracks `(current - prev) mod 37` step deltas and `(a * X + c) mod 37` linear congruential fits.
5. **Physical Wheel Sector Mapping:** Uses the real European wheel sequence (`Voisins du Zéro`, `Tiers`, `Orphelins`) and neighbor heat kernels.
6. **Meta-Learner:** Backtests models over the last 10 spins and dynamically updates weights (`Active Leader`).

### 3. PRNG Hunter, Session Logger & Backtester
- **`PRNGHunter`:** Tests outcomes against time-seeded `LCG`, `Mersenne Twister`, `XorShift64`, `XorShift128+`, and `SHA256_mod37` across cycle timestamps (`min_confirmations = 3`).
- **`SessionAuditLogger`:** Persists every spin/cycle with millisecond timestamps to SQLite (`roulette_sessions.db`) and CSV (`logs/<session_id>.csv`).
- **`SessionBacktester`:** Replays recorded CSV/SQLite logs to compare all 5 models (`AvgLogLoss`, `Top-4 Hit%`) and simulate `Z`-score thresholds (`1.5`, `2.0`, `2.5`).

---

## Project Structure

```text
├── main.py                    # Main CLI & localhost Web UI launcher
├── server.py                  # ThreadingHTTPServer + REST/Webhook API
├── index.html                 # Single-file interactive Roulette dashboard
├── requirements.txt           # Python dependencies (numpy, scikit-learn)
└── roulette_bot/
    ├── __init__.py
    ├── models.py              # European wheel rules & dataclasses
    ├── data_source.py         # DataSource ABC, SimulatedDataSource, WebSocketDataSource
    ├── online_learner.py      # Online SGDClassifier + auxiliary heads + Drift Detector
    ├── prng_hunter.py         # Time-seeded PRNG scanner
    ├── audit_logger.py        # SQLite + CSV session audit logger
    ├── cycle_engine.py        # 35s cycle engine (20s bet / 10s spin / 5s result)
    ├── interactive.py         # Interactive advisor, R:R/EV/Kelly, Inside Combos & Bankroll
    └── backtester.py          # Historical CSV/SQLite session backtester
```

---

## Quick Start

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Launch the Web Dashboard (Recommended)
```powershell
python main.py
```
Starts the Python ML server on `http://127.0.0.1:8000` and automatically opens your browser.

### Other Modes
- **Resume learning from SQLite history:** `python main.py --resume`
- **Terminal interactive mode:** `python main.py --cli`
- **Backtest recorded logs (`logs/*.csv`):** `python main.py --backtest`
- **Automated 35s cycle simulation:** `python main.py --simulate --cycles 5 --time-scale 0.02`

### Live Feed Webhook (`POST /api/live_event`)
External scripts or WebSocket bridges can stream live events directly to the running server:
- **User bet:** `{"type": "bet", "user_id": "u1", "number": 17, "timestamp_ms": 1700000000000}`
- **Spin result:** `{"type": "result", "number": 17, "timestamp_ms": 1700000020000}`
