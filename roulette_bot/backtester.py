"""Offline backtester for evaluating models and Z-score thresholds on real session logs."""

import csv
import math
from pathlib import Path
import sqlite3
from typing import Dict, List, Optional, Tuple

import numpy as np

from .audit_logger import SessionAuditLogger
from .interactive import InteractiveRouletteAdvisor
from .online_learner import OnlineRouletteLearner
from .prng_hunter import PRNGHunter


def load_spins_from_csv_dir(log_dir: str = "logs", csv_file: Optional[str] = None) -> List[Tuple[int, int]]:
    """Load (actual_number, result_ts_ms) pairs from CSV log(s)."""
    files: List[Path] = []
    if csv_file:
        p = Path(csv_file)
        if p.exists():
            files.append(p)
    else:
        d = Path(log_dir)
        if d.exists():
            files.extend(sorted(d.glob("*.csv")))

    spins: List[Tuple[int, int]] = []
    for fpath in files:
        with fpath.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                num_str = row.get("actual_number", "").strip()
                ts_str = row.get("result_ts_ms", "").strip()
                if num_str.isdigit():
                    num = int(num_str)
                    if 0 <= num <= 36:
                        ts = int(ts_str) if ts_str.isdigit() else 0
                        spins.append((num, ts))
    return spins


def load_spins_from_db(db_path: str = "roulette_sessions.db") -> List[Tuple[int, int]]:
    """Load (actual_number, result_ts_ms) pairs from SQLite cycle_logs."""
    p = Path(db_path)
    if not p.exists():
        return []
    conn = sqlite3.connect(str(p))
    try:
        rows = conn.execute(
            "SELECT actual_number, result_ts_ms FROM cycle_logs ORDER BY id ASC"
        ).fetchall()
        return [(int(n), int(ts)) for n, ts in rows if 0 <= int(n) <= 36]
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


class SessionBacktester:
    """Evaluates all 5 models and Z-threshold strategies on recorded historical spins."""

    def __init__(self, spins: List[Tuple[int, int]], starting_chips: int = 100) -> None:
        self.spins = spins
        self.starting_chips = starting_chips

    def run(self) -> Dict[str, object]:
        if len(self.spins) < 5:
            return {"error": f"Need at least 5 spins to backtest (found {len(self.spins)})."}

        # 1. Model-by-model log-loss & top-4 accuracy evaluation
        learner = OnlineRouletteLearner()
        dummy_logger = SessionAuditLogger(db_path=":memory:", log_dir="logs")
        # Remove empty CSV created by dummy logger
        try:
            dummy_logger.csv_path.unlink(missing_ok=True)
        except OSError:
            pass

        advisor = InteractiveRouletteAdvisor(
            learner=learner,
            prng_hunter=PRNGHunter(min_confirmations=3),
            logger=dummy_logger,
            total_chips=self.starting_chips,
        )

        model_names = [
            "Online ML (SGD)",
            "Multi-Order Markov",
            "EWMA Time-Decay",
            "Modulo Cycle",
            "Wheel Sector",
        ]
        loss_sums = {m: 0.0 for m in model_names}
        top4_hits = {m: 0 for m in model_names}
        eval_steps = 0

        for idx, (num, ts_ms) in enumerate(self.spins):
            feats = learner.build_features(timestamp_ms=ts_ms or 1700000000000 + idx * 35000, cycle_elapsed_sec=0.0, user_bets=[])
            _, ml_probs = learner.predict_top3(feats)

            if idx >= 5:
                eval_steps += 1
                preds = {
                    "Online ML (SGD)": ml_probs,
                    "Multi-Order Markov": advisor._prob_markov(advisor.history),
                    "EWMA Time-Decay": advisor._prob_ewma(advisor.history),
                    "Modulo Cycle": advisor._prob_modulo_cycle(advisor.history),
                    "Wheel Sector": advisor._prob_wheel_sector(advisor.history),
                }
                for m, p_arr in preds.items():
                    loss_sums[m] += -math.log(max(1e-6, float(p_arr[num])))
                    if num in set(np.argsort(p_arr)[::-1][:4].tolist()):
                        top4_hits[m] += 1

            learner.learn_from_outcome(feats, num, ml_probs)
            advisor.history.append(num)

        dummy_logger.close()

        model_report = []
        for m in model_names:
            avg_loss = loss_sums[m] / max(1, eval_steps)
            hit_pct = (top4_hits[m] / max(1, eval_steps)) * 100.0
            model_report.append({
                "model": m,
                "avgLogLoss": round(avg_loss, 4),
                "top4HitPct": round(hit_pct, 2),
            })
        model_report.sort(key=lambda x: x["avgLogLoss"])

        # 2. Strategy comparison across Z-score thresholds (1.5, 2.0, 2.5)
        z_reports = []
        for z_thresh in (1.5, 2.0, 2.5):
            l_tmp = OnlineRouletteLearner()
            d_log = SessionAuditLogger(db_path=":memory:", log_dir="logs")
            try:
                d_log.csv_path.unlink(missing_ok=True)
            except OSError:
                pass
            adv = InteractiveRouletteAdvisor(
                learner=l_tmp,
                prng_hunter=PRNGHunter(min_confirmations=3),
                logger=d_log,
                total_chips=self.starting_chips,
            )
            adv.MIN_Z_SCORE = z_thresh

            for step, (num, ts_ms) in enumerate(self.spins, start=1):
                pred = adv.predict_next(now_ms=ts_ms or None)
                adv.record_outcome(num, pred, step)
            br = adv.get_bankroll_stats()
            d_log.close()

            win_rate = (br["betsWon"] / br["betsPlaced"] * 100.0) if br["betsPlaced"] > 0 else 0.0
            z_reports.append({
                "zThreshold": z_thresh,
                "betsPlaced": br["betsPlaced"],
                "betsWon": br["betsWon"],
                "winRatePct": round(win_rate, 1),
                "finalChips": br["chips"],
                "roiPct": br["roiPct"],
                "maxDrawdownPct": br["maxDrawdownPct"],
            })

        return {
            "totalSpins": len(self.spins),
            "evaluatedSteps": eval_steps,
            "baselineLogLoss": round(math.log(37.0), 4),
            "baselineTop4Pct": round((4.0 / 37.0) * 100.0, 2),
            "models": model_report,
            "strategies": z_reports,
        }


def print_backtest_report(report: Dict[str, object]) -> None:
    if "error" in report:
        print(f"[Backtest] {report['error']}")
        return

    print("\n" + "=" * 72)
    print(f"SESSION BACKTEST REPORT | Total Spins: {report['totalSpins']} | Evaluated: {report['evaluatedSteps']}")
    print(f"Fair Baseline -> LogLoss: {report['baselineLogLoss']} | Top-4 Hit: {report['baselineTop4Pct']}%")
    print("-" * 72)
    print("MODEL COMPARISON (Lower LogLoss = Better):")
    for m in report["models"]:
        print(f"  * {m['model']:<20} AvgLogLoss: {m['avgLogLoss']:<7} | Top-4 Hit: {m['top4HitPct']:5.2f}%")
    print("-" * 72)
    print("Z-SCORE STRATEGY SIMULATION:")
    for s in report["strategies"]:
        print(
            f"  * Z >= {s['zThreshold']:.1f} -> Bets: {s['betsWon']}/{s['betsPlaced']} ({s['winRatePct']:4.1f}%) | "
            f"Chips: {s['finalChips']} ({s['roiPct']:+.1f}%) | MaxDD: {s['maxDrawdownPct']:.1f}%"
        )
    print("=" * 72)
