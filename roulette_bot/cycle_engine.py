"""35-second Live Cycle Timing Engine (20s Bet -> 10s Spin -> 5s Result/Learn)."""

import time
from typing import List, Optional

from .audit_logger import SessionAuditLogger
from .data_source import DataSource
from .models import CycleRecord, UserBet
from .online_learner import OnlineRouletteLearner
from .prng_hunter import PRNGHunter


class LiveCycleEngine:
    """Orchestrates the 35-second roulette cycle with millisecond timestamping."""

    BETTING_DURATION_SEC = 20.0
    SPIN_DURATION_SEC = 10.0
    RESULT_DURATION_SEC = 5.0

    def __init__(
        self,
        data_source: DataSource,
        learner: OnlineRouletteLearner,
        prng_hunter: PRNGHunter,
        logger: SessionAuditLogger,
        time_scale: float = 1.0,
        poll_interval_sec: float = 0.5,
    ) -> None:
        self.data_source = data_source
        self.learner = learner
        self.prng_hunter = prng_hunter
        self.logger = logger
        self.time_scale = max(0.001, time_scale)
        self.poll_interval_sec = poll_interval_sec

    @staticmethod
    def _now_ms() -> int:
        return int(time.time() * 1000)

    def _sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds * self.time_scale)

    def run_cycle(self, cycle_number: int) -> CycleRecord:
        """Execute one full 35s cycle: 20s betting, 10s spin, 5s result & online learning."""
        bet_start_ms = self._now_ms()
        user_bets: List[UserBet] = []

        # ---------------------------------------------------------------------
        # PHASE 1: BETTING PHASE (20s) - Predict & listen for user bets
        # ---------------------------------------------------------------------
        init_features = self.learner.build_features(
            timestamp_ms=bet_start_ms,
            cycle_elapsed_sec=0.0,
            user_bets=[],
        )
        pred_result, pred_probs = self.learner.predict_top3(init_features)
        pred_str = ", ".join(f"{p.number} ({p.confidence_pct:.1f}%)" for p in pred_result.top_predictions)
        print(f"[Cycle {cycle_number:03d}] BETTING (20s) | Top-3 Prediction: {pred_str}")

        elapsed = 0.0
        while elapsed < self.BETTING_DURATION_SEC:
            step = min(self.poll_interval_sec, self.BETTING_DURATION_SEC - elapsed)
            self._sleep(step)
            elapsed += step
            new_bets = self.data_source.poll_user_bets(bet_start_ms, self._now_ms())
            if new_bets:
                user_bets.extend(new_bets)

        # Refine feature vector at end of betting window using observed user bets
        final_features = self.learner.build_features(
            timestamp_ms=bet_start_ms,
            cycle_elapsed_sec=self.BETTING_DURATION_SEC,
            user_bets=user_bets,
        )
        pred_result, pred_probs = self.learner.predict_top3(final_features)

        # ---------------------------------------------------------------------
        # PHASE 2: SPIN PHASE (10s) - Close bets & record spin_start_timestamp
        # ---------------------------------------------------------------------
        spin_start_ms = self._now_ms()
        self.data_source.notify_spin_started(cycle_number, spin_start_ms)
        print(
            f"[Cycle {cycle_number:03d}] SPINNING (10s) | Bets locked: {len(user_bets)} | spin_start_ts={spin_start_ms}"
        )
        self._sleep(self.SPIN_DURATION_SEC)

        # ---------------------------------------------------------------------
        # PHASE 3: RESULT PHASE (5s) - Receive result, PRNG hunt, online fit, log
        # ---------------------------------------------------------------------
        result_ts_ms = self._now_ms()
        actual_number = self.data_source.fetch_winning_number(
            cycle_number=cycle_number,
            bet_start_ms=bet_start_ms,
            spin_start_ms=spin_start_ms,
            result_ts_ms=result_ts_ms,
        )

        prng_match = self.prng_hunter.inspect_cycle(
            actual_number=actual_number,
            bet_start_ts_ms=bet_start_ms,
            spin_start_ts_ms=spin_start_ms,
            result_ts_ms=result_ts_ms,
        )

        loss = self.learner.learn_from_outcome(
            features=final_features,
            actual_number=actual_number,
            predicted_probs=pred_probs,
        )

        predicted_nums = {p.number for p in pred_result.top_predictions}
        is_hit = actual_number in predicted_nums

        record = CycleRecord(
            session_id=self.logger.session_id,
            cycle_number=cycle_number,
            bet_start_ts_ms=bet_start_ms,
            spin_start_ts_ms=spin_start_ms,
            result_ts_ms=result_ts_ms,
            user_bets=user_bets,
            predicted_numbers=pred_result.top_predictions,
            actual_number=actual_number,
            is_hit=is_hit,
            prng_match=prng_match,
            model_loss=loss,
        )
        self.logger.log_cycle(record)

        prng_info = (
            f"PRNG={prng_match.algorithm} ({prng_match.anchor_name} {prng_match.offset_ms:+d}ms)"
            if prng_match
            else "PRNG=None"
        )
        print(
            f"[Cycle {cycle_number:03d}] RESULT (5s)   | Actual={actual_number:2d} | "
            f"{'HIT' if is_hit else 'MISS'} | Loss={loss:.3f} | {prng_info}"
        )

        self._sleep(self.RESULT_DURATION_SEC)
        return record

    def run(self, max_cycles: Optional[int] = None) -> None:
        """Run the live cycle loop until max_cycles is reached or interrupted."""
        cycle = 1
        try:
            while max_cycles is None or cycle <= max_cycles:
                self.run_cycle(cycle)
                cycle += 1
        except KeyboardInterrupt:
            print("\nStopped by user.")
        finally:
            self.logger.close()
