"""Online Machine Learning engine with auxiliary category heads and drift detection."""

from collections import deque
from datetime import datetime, timezone
import math
from typing import Deque, List, Tuple

import numpy as np
from sklearn.linear_model import SGDClassifier

from .models import (
    EUROPEAN_WHEEL_ORDER,
    PredictionItem,
    PredictionResult,
    UserBet,
    get_color,
    get_dozen,
    get_parity,
)


class OnlineRouletteLearner:
    """Incremental 37-class + auxiliary category classifiers with Page-Hinkley drift detection."""

    ALL_CLASSES = np.arange(37, dtype=np.int64)
    COLOR_CLASSES = np.array([0, 1, 2], dtype=np.int64)   # 0=green, 1=red, 2=black
    DOZEN_CLASSES = np.array([0, 1, 2, 3], dtype=np.int64)
    PARITY_CLASSES = np.array([0, 1], dtype=np.int64)     # 0=even, 1=odd

    @staticmethod
    def _make_sgd(eta0: float = 0.05) -> SGDClassifier:
        return SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=1e-4,
            learning_rate="adaptive",
            eta0=eta0,
            random_state=42,
        )

    def __init__(self, history_window: int = 35) -> None:
        self.history_window = history_window
        self.model = self._make_sgd(0.05)
        self.color_model = self._make_sgd(0.06)
        self.dozen_model = self._make_sgd(0.06)
        self.parity_model = self._make_sgd(0.06)

        self._is_fitted = False
        self._color_fitted = False
        self._dozen_fitted = False
        self._parity_fitted = False

        self._history: Deque[int] = deque(maxlen=history_window)
        self._last_seen = np.full(37, -1, dtype=np.int64)
        self._step_count = 0
        self._wheel_pos = {num: idx for idx, num in enumerate(EUROPEAN_WHEEL_ORDER)}

        # Loss & Page-Hinkley drift detector state
        self.loss_history: List[float] = []
        self._ph_mean = 0.0
        self._ph_sum = 0.0
        self._ph_min = 0.0
        self.drift_detected = False
        self.drift_count = 0

    @staticmethod
    def _color_idx(num: int) -> int:
        c = get_color(num)
        return 0 if c == "green" else (1 if c == "red" else 2)

    def build_features(
        self,
        timestamp_ms: int,
        cycle_elapsed_sec: float,
        user_bets: List[UserBet],
    ) -> np.ndarray:
        """Build feature vector: time, wheel angle, modular deltas, stats, gaps, and user bets."""
        dt = datetime.fromtimestamp(timestamp_ms / 1000.0, tz=timezone.utc)
        minute_norm = dt.minute / 59.0
        second_norm = dt.second / 59.0
        ms_norm = (timestamp_ms % 1000) / 999.0

        cycle_phase = (cycle_elapsed_sec % 35.0) / 35.0
        cycle_sin = math.sin(2.0 * math.pi * cycle_phase)
        cycle_cos = math.cos(2.0 * math.pi * cycle_phase)

        h_list = list(self._history)
        prev1 = h_list[-1] / 36.0 if len(h_list) >= 1 else 0.5
        prev2 = h_list[-2] / 36.0 if len(h_list) >= 2 else 0.5
        prev3 = h_list[-3] / 36.0 if len(h_list) >= 3 else 0.5

        # Last 3 modular deltas normalized
        d1 = ((h_list[-1] - h_list[-2]) % 37) / 36.0 if len(h_list) >= 2 else 0.5
        d2 = ((h_list[-2] - h_list[-3]) % 37) / 36.0 if len(h_list) >= 3 else 0.5
        d3 = ((h_list[-3] - h_list[-4]) % 37) / 36.0 if len(h_list) >= 4 else 0.5

        if len(h_list) >= 1:
            w_angle = 2.0 * math.pi * (self._wheel_pos[h_list[-1]] / 37.0)
            wheel_sin, wheel_cos = math.sin(w_angle), math.cos(w_angle)
        else:
            wheel_sin, wheel_cos = 0.0, 1.0

        n_hist = len(h_list)
        if n_hist > 0:
            red_ratio = sum(1 for x in h_list if get_color(x) == "red") / n_hist
            even_ratio = sum(1 for x in h_list if get_parity(x) == "even") / n_hist
            d1_ratio = sum(1 for x in h_list if get_dozen(x) == 1) / n_hist
            d2_ratio = sum(1 for x in h_list if get_dozen(x) == 2) / n_hist
            d3_ratio = sum(1 for x in h_list if get_dozen(x) == 3) / n_hist
        else:
            red_ratio = 18.0 / 37.0
            even_ratio = 18.0 / 37.0
            d1_ratio = d2_ratio = d3_ratio = 12.0 / 37.0

        # Pocket absence gaps (normalized)
        gaps = np.zeros(37, dtype=np.float64)
        if self._step_count > 0:
            for i in range(37):
                miss = self._step_count if self._last_seen[i] < 0 else (self._step_count - 1 - int(self._last_seen[i]))
                gaps[i] = min(1.0, miss / 60.0)

        # User betting pattern across 37 pockets
        bet_dist = np.zeros(37, dtype=np.float64)
        for b in user_bets:
            if 0 <= b.number <= 36:
                bet_dist[b.number] += 1.0
        total_bets = float(bet_dist.sum())
        if total_bets > 0:
            bet_dist /= total_bets
        bet_volume = min(1.0, total_bets / 50.0)
        max_bet_conc = float(bet_dist.max()) if total_bets > 0 else 0.0

        base_feats = np.array(
            [
                minute_norm,
                second_norm,
                ms_norm,
                cycle_sin,
                cycle_cos,
                prev1,
                prev2,
                prev3,
                d1,
                d2,
                d3,
                wheel_sin,
                wheel_cos,
                red_ratio,
                even_ratio,
                d1_ratio,
                d2_ratio,
                d3_ratio,
                bet_volume,
                max_bet_conc,
            ],
            dtype=np.float64,
        )
        return np.concatenate([base_feats, gaps, bet_dist]).reshape(1, -1)

    def predict_top3(self, features: np.ndarray) -> Tuple[PredictionResult, np.ndarray]:
        """Combine 37-pocket SGD probabilities with auxiliary Color/Dozen/Parity heads."""
        if not self._is_fitted:
            probs = np.full(37, 1.0 / 37.0, dtype=np.float64)
        else:
            raw_probs = np.clip(self.model.predict_proba(features)[0], 1e-6, 1.0)
            raw_probs /= raw_probs.sum()

            # Auxiliary category probability multipliers
            c_probs = (
                self.color_model.predict_proba(features)[0]
                if self._color_fitted
                else np.array([1.0 / 37.0, 18.0 / 37.0, 18.0 / 37.0])
            )
            d_probs = (
                self.dozen_model.predict_proba(features)[0]
                if self._dozen_fitted
                else np.array([1.0 / 37.0, 12.0 / 37.0, 12.0 / 37.0, 12.0 / 37.0])
            )
            p_probs = (
                self.parity_model.predict_proba(features)[0]
                if self._parity_fitted
                else np.array([0.5, 0.5])
            )

            c_priors = (1.0 / 37.0, 18.0 / 37.0, 18.0 / 37.0)
            d_priors = (1.0 / 37.0, 12.0 / 37.0, 12.0 / 37.0, 12.0 / 37.0)

            probs = np.zeros(37, dtype=np.float64)
            for i in range(37):
                c_mult = float(np.clip(c_probs[self._color_idx(i)] / c_priors[self._color_idx(i)], 0.5, 2.0))
                d_idx = get_dozen(i)
                d_mult = float(np.clip(d_probs[d_idx] / d_priors[d_idx], 0.5, 2.0))
                if i == 0:
                    par_mult = 1.0
                else:
                    par_idx = 0 if get_parity(i) == "even" else 1
                    par_mult = float(np.clip(p_probs[par_idx] / 0.5, 0.5, 2.0))
                probs[i] = raw_probs[i] * math.pow(c_mult * d_mult * par_mult, 0.45)

            probs = np.clip(probs, 1e-6, 1.0)
            probs /= probs.sum()

        top_indices = np.argsort(probs)[::-1][:3]
        top_items = [
            PredictionItem(number=int(idx), confidence_pct=round(float(probs[idx]) * 100.0, 2))
            for idx in top_indices
        ]
        return PredictionResult(top_predictions=top_items), probs

    def _update_drift(self, loss: float) -> bool:
        """Page-Hinkley test on cross-entropy loss to detect RNG regime shifts."""
        n = len(self.loss_history)
        self._ph_mean += (loss - self._ph_mean) / n
        delta = 0.08
        threshold = 2.8
        self._ph_sum += loss - self._ph_mean - delta
        if self._ph_sum < self._ph_min:
            self._ph_min = self._ph_sum

        if n >= 12 and (self._ph_sum - self._ph_min) > threshold:
            self.drift_detected = True
            self.drift_count += 1
            self._ph_sum = 0.0
            self._ph_min = 0.0
            # Trim stale history to adapt rapidly to new RNG regime
            recent_keep = list(self._history)[-8:]
            self._history.clear()
            self._history.extend(recent_keep)
            return True

        self.drift_detected = False
        return False

    def learn_from_outcome(
        self,
        features: np.ndarray,
        actual_number: int,
        predicted_probs: np.ndarray,
    ) -> float:
        """Compute cross-entropy loss, update all online heads, and check drift."""
        p_actual = float(np.clip(predicted_probs[actual_number], 1e-6, 1.0))
        loss = -math.log(p_actual)
        self.loss_history.append(loss)

        y = np.array([actual_number], dtype=np.int64)
        if not self._is_fitted:
            self.model.partial_fit(features, y, classes=self.ALL_CLASSES)
            self._is_fitted = True
        else:
            self.model.partial_fit(features, y)

        y_col = np.array([self._color_idx(actual_number)], dtype=np.int64)
        if not self._color_fitted:
            self.color_model.partial_fit(features, y_col, classes=self.COLOR_CLASSES)
            self._color_fitted = True
        else:
            self.color_model.partial_fit(features, y_col)

        y_doz = np.array([get_dozen(actual_number)], dtype=np.int64)
        if not self._dozen_fitted:
            self.dozen_model.partial_fit(features, y_doz, classes=self.DOZEN_CLASSES)
            self._dozen_fitted = True
        else:
            self.dozen_model.partial_fit(features, y_doz)

        if actual_number != 0:
            y_par = np.array([0 if get_parity(actual_number) == "even" else 1], dtype=np.int64)
            if not self._parity_fitted:
                self.parity_model.partial_fit(features, y_par, classes=self.PARITY_CLASSES)
                self._parity_fitted = True
            else:
                self.parity_model.partial_fit(features, y_par)

        self._last_seen[actual_number] = self._step_count
        self._step_count += 1
        self._history.append(actual_number)
        self._update_drift(loss)
        return loss
