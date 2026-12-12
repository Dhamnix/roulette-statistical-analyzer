"""Interactive Live Roulette Advisor combining Online ML, 4-Model Ensemble, R:R/EV/Kelly, and Bankroll Tracker."""

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .audit_logger import SessionAuditLogger
from .models import (
    EUROPEAN_WHEEL_ORDER,
    CycleRecord,
    PredictionItem,
    get_color,
    get_dozen,
    get_parity,
)
from .online_learner import OnlineRouletteLearner
from .prng_hunter import PRNGHunter


WHEEL_POS: Dict[int, int] = {num: idx for idx, num in enumerate(EUROPEAN_WHEEL_ORDER)}
VOISINS = frozenset({22, 18, 29, 7, 28, 12, 35, 3, 26, 0, 32, 15, 19, 4, 21, 2, 25})
TIERS = frozenset({27, 13, 36, 11, 30, 8, 23, 10, 5, 24, 16, 33})

MOD37_INV = [0] * 37
for _a in range(1, 37):
    for _b in range(1, 37):
        if (_a * _b) % 37 == 1:
            MOD37_INV[_a] = _b
            break


def _wheel_sector(n: int) -> str:
    if n in VOISINS:
        return "voisins"
    if n in TIERS:
        return "tiers"
    return "orphelins"


def _normalize(arr: np.ndarray) -> np.ndarray:
    arr = np.clip(arr, 1e-6, None)
    s = float(arr.sum())
    return arr / s if s > 0 else np.full(37, 1.0 / 37.0)


def _build_inside_combos() -> List[Tuple[str, Tuple[int, ...], float]]:
    """Build all valid European table Splits (17:1), Streets (11:1), and Corners (8:1)."""
    combos: List[Tuple[str, Tuple[int, ...], float]] = []
    # Streets (12 rows of 3)
    for c in range(12):
        n1, n2, n3 = 3 * c + 1, 3 * c + 2, 3 * c + 3
        combos.append(("Street", (n1, n2, n3), 11.0))
        combos.append(("Split", (n1, n2), 17.0))
        combos.append(("Split", (n2, n3), 17.0))
    # Horizontal splits
    for n in range(1, 34):
        combos.append(("Split", (n, n + 3), 17.0))
    # Corners (22 squares of 4)
    for c in range(11):
        a = 3 * c + 1
        combos.append(("Corner", (a, a + 1, a + 3, a + 4), 8.0))
        combos.append(("Corner", (a + 1, a + 2, a + 4, a + 5), 8.0))
    return combos


INSIDE_COMBOS = _build_inside_combos()


def _check_outside_hit(bet_key: str, num: int) -> bool:
    if num == 0:
        return False
    if bet_key == "red":
        return get_color(num) == "red"
    if bet_key == "black":
        return get_color(num) == "black"
    if bet_key == "even":
        return get_parity(num) == "even"
    if bet_key == "odd":
        return get_parity(num) == "odd"
    if bet_key == "low":
        return 1 <= num <= 18
    if bet_key == "high":
        return 19 <= num <= 36
    if bet_key == "d1":
        return 1 <= num <= 12
    if bet_key == "d2":
        return 13 <= num <= 24
    if bet_key == "d3":
        return 25 <= num <= 36
    if bet_key == "c1":
        return num % 3 == 1
    if bet_key == "c2":
        return num % 3 == 2
    if bet_key == "c3":
        return num % 3 == 0
    return False


class InteractiveRouletteAdvisor:
    """Interactive advisor with Online ML, Ensemble, R:R + EV + Kelly sizing, and Bankroll tracking."""

    INITIAL_BANKROLL = 100.0
    MIN_SPINS_FOR_BET = 5
    MIN_EV_EDGE = 0.005  # +0.5% EV minimum
    MIN_Z_SCORE = 1.0    # >= 1.0 sigma statistical edge
    MIN_CONSENSUS = 3    # At least 3 out of 5 models must agree
    MAX_SESSION_LOSS_PCT = -15.0  # Pause betting if live backtest ROI drops below -15%

    def __init__(
        self,
        learner: OnlineRouletteLearner,
        prng_hunter: PRNGHunter,
        logger: SessionAuditLogger,
        total_chips: int = 100,
    ) -> None:
        self.learner = learner
        self.prng_hunter = prng_hunter
        self.logger = logger
        self.total_chips = max(1, int(total_chips))
        self.history: List[int] = []
        self.hits = 0
        self.total_evaluated = 0
        self._last_bet_start_ms = int(time.time() * 1000)

        # Virtual bankroll stack in chips (supports exact Undo)
        self._bankroll_stack: List[Dict[str, Any]] = [
            {
                "bankroll": float(self.total_chips),
                "peak": float(self.total_chips),
                "max_dd_pct": 0.0,
                "bets_placed": 0,
                "bets_won": 0,
            }
        ]
        self.last_prng_match_str: Optional[str] = None

    def set_total_chips(self, chips: int) -> None:
        """Update starting chip count and reset virtual chip stack."""
        self.total_chips = max(1, int(chips))
        self._bankroll_stack = [
            {
                "bankroll": float(self.total_chips),
                "peak": float(self.total_chips),
                "max_dd_pct": 0.0,
                "bets_placed": 0,
                "bets_won": 0,
            }
        ]

    def get_bankroll_stats(self) -> Dict[str, Any]:
        top = self._bankroll_stack[-1]
        base = float(self.total_chips)
        roi_pct = ((top["bankroll"] - base) / base) * 100.0 if base > 0 else 0.0
        return {
            "startingChips": self.total_chips,
            "chips": int(round(top["bankroll"])),
            "bankroll": round(top["bankroll"], 1),
            "roiPct": round(roi_pct, 2),
            "maxDrawdownPct": round(top["max_dd_pct"], 2),
            "betsPlaced": top["bets_placed"],
            "betsWon": top["bets_won"],
        }

    # -------------------------------------------------------------------------
    # 4 Statistical/Pattern Models + Online SGDClassifier
    # -------------------------------------------------------------------------
    def _prob_markov(self, hist: List[int]) -> np.ndarray:
        n = len(hist)
        if n < 2:
            return np.full(37, 1.0 / 37.0)

        pocket_probs = np.zeros(37, dtype=np.float64)
        total_w = 0.0
        for order, alpha, weight in ((1, 45.0, 0.55), (2, 35.0, 0.30), (3, 30.0, 0.15)):
            if n <= order:
                continue
            counts = np.zeros(37, dtype=np.float64)
            matches = 0
            tail = hist[-order:]
            for i in range(n - order):
                if hist[i : i + order] == tail:
                    counts[hist[i + order]] += 1.0
                    matches += 1
            eff_w = weight if order == 1 else (weight * (matches / (matches + 4.0)) if matches > 0 else 0.0)
            if eff_w <= 0:
                continue
            total_w += eff_w
            pocket_probs += eff_w * ((counts + alpha / 37.0) / (matches + alpha))

        if total_w > 0:
            pocket_probs /= total_w
        else:
            pocket_probs.fill(1.0 / 37.0)

        last_color = get_color(hist[-1])
        c_counts = {"red": 0.0, "black": 0.0, "green": 0.0}
        c_matches = 0
        for i in range(n - 1):
            if get_color(hist[i]) == last_color:
                c_counts[get_color(hist[i + 1])] += 1.0
                c_matches += 1
        c_prior = {"red": 18.0 / 37.0, "black": 18.0 / 37.0, "green": 1.0 / 37.0}
        c_prob = {k: (c_counts[k] + 24.0 * c_prior[k]) / (c_matches + 24.0) for k in c_prior}

        out = np.zeros(37, dtype=np.float64)
        for i in range(37):
            col = get_color(i)
            out[i] = pocket_probs[i] * math.pow(max(0.5, c_prob[col] / c_prior[col]), 0.45)
        return _normalize(out)

    def _prob_ewma(self, hist: List[int]) -> np.ndarray:
        n = len(hist)
        if n == 0:
            return np.full(37, 1.0 / 37.0)
        decay = 0.94
        ewma_p = np.zeros(37, dtype=np.float64)
        total_w = 0.0
        for i, num in enumerate(hist):
            w = decay ** (n - 1 - i)
            ewma_p[num] += w
            total_w += w
        return _normalize((ewma_p + 55.0 / 37.0) / (total_w + 55.0))

    def _prob_modulo_cycle(self, hist: List[int]) -> np.ndarray:
        n = len(hist)
        if n < 5:
            return np.full(37, 1.0 / 37.0)
        last = hist[-1]
        delta_w = np.zeros(37, dtype=np.float64)
        total_dw = 0.0
        for i in range(1, n):
            d = (hist[i] - hist[i - 1]) % 37
            w = 0.95 ** (n - 1 - i)
            delta_w[d] += w
            total_dw += w

        probs = np.zeros(37, dtype=np.float64)
        for d in range(37):
            probs[(last + d) % 37] += (delta_w[d] + 45.0 / 37.0) / (total_dw + 45.0)

        lcg_hits: Dict[Tuple[int, int], int] = {}
        start = max(0, n - 26)
        for i in range(start, n - 2):
            x0, x1, x2 = hist[i], hist[i + 1], hist[i + 2]
            dx = (x1 - x0) % 37
            dy = (x2 - x1) % 37
            if dx == 0:
                continue
            a = (dy * MOD37_INV[dx]) % 37
            c = (x1 - (a * x0) % 37) % 37
            lcg_hits[(a, c)] = lcg_hits.get((a, c), 0) + 1

        if lcg_hits:
            best_pair, best_cnt = max(lcg_hits.items(), key=lambda kv: kv[1])
            if best_cnt >= 3:
                pred = (best_pair[0] * last + best_pair[1]) % 37
                boost = min(0.14, best_cnt * 0.03)
                probs *= 1.0 - boost
                probs[pred] += boost

        return _normalize(probs)

    def _prob_wheel_sector(self, hist: List[int]) -> np.ndarray:
        """Physical European wheel sector heat + Dealer Signature pocket-jump (+/-2) model."""
        n = len(hist)
        if n == 0:
            return np.full(37, 1.0 / 37.0)

        sector_w = {"voisins": 0.0, "tiers": 0.0, "orphelins": 0.0}
        heat = np.zeros(37, dtype=np.float64)
        jump_heat = np.zeros(37, dtype=np.float64)
        total_w = 0.0
        jump_total = 0.0
        kernel = ((0, 1.0), (1, 0.45), (-1, 0.45), (2, 0.15), (-2, 0.15))
        jump_kernel = ((0, 1.0), (1, 0.50), (-1, 0.50), (2, 0.20), (-2, 0.20))

        for i, num in enumerate(hist):
            w = 0.94 ** (n - 1 - i)
            total_w += w
            sector_w[_wheel_sector(num)] += w
            pos = WHEEL_POS[num]
            for off, kw in kernel:
                heat[EUROPEAN_WHEEL_ORDER[(pos + off) % 37]] += w * kw

            if i > 0:
                prev_pos = WHEEL_POS[hist[i - 1]]
                base_jump = (pos - prev_pos) % 37
                for off, kw in jump_kernel:
                    jump_heat[(base_jump + off) % 37] += w * kw
                jump_total += w * 2.4

        priors = {"voisins": 17.0 / 37.0, "tiers": 12.0 / 37.0, "orphelins": 8.0 / 37.0}
        mult = {s: ((sector_w[s] + 35.0 * priors[s]) / (total_w + 35.0)) / priors[s] for s in priors}

        heat_sum = float(heat.sum())
        last_pos = WHEEL_POS[hist[-1]]
        out = np.zeros(37, dtype=np.float64)
        for i in range(37):
            p_heat = (heat[i] + 50.0 / 37.0) / (heat_sum + 50.0)
            jump_dist = (WHEEL_POS[i] - last_pos) % 37
            p_jump = (jump_heat[jump_dist] + 45.0 / 37.0) / (jump_total + 45.0) if jump_total > 0 else (1.0 / 37.0)
            out[i] = (0.55 * p_heat + 0.45 * p_jump) * (mult[_wheel_sector(i)] ** 0.45)
        return _normalize(out)

    def _compute_outside_ev(
        self,
        final_probs: np.ndarray,
        model_preds: Optional[List[np.ndarray]] = None,
        prng_cracked: bool = False,
    ) -> List[Dict[str, Any]]:
        """Evaluate all 12 outside bets using R:R, EV, Fractional Kelly, and 5-Model Consensus."""
        defs = [
            ("red", "RED", sum(float(final_probs[i]) for i in range(1, 37) if get_color(i) == "red"), 1.0),
            ("black", "BLACK", sum(float(final_probs[i]) for i in range(1, 37) if get_color(i) == "black"), 1.0),
            ("even", "EVEN", sum(float(final_probs[i]) for i in range(1, 37) if get_parity(i) == "even"), 1.0),
            ("odd", "ODD", sum(float(final_probs[i]) for i in range(1, 37) if get_parity(i) == "odd"), 1.0),
            ("low", "LOW (1–18)", sum(float(final_probs[i]) for i in range(1, 19)), 1.0),
            ("high", "HIGH (19–36)", sum(float(final_probs[i]) for i in range(19, 37)), 1.0),
            ("d1", "1st Dozen (1–12)", sum(float(final_probs[i]) for i in range(1, 13)), 2.0),
            ("d2", "2nd Dozen (13–24)", sum(float(final_probs[i]) for i in range(13, 25)), 2.0),
            ("d3", "3rd Dozen (25–36)", sum(float(final_probs[i]) for i in range(25, 37)), 2.0),
            ("c1", "Col 1 (2 to 1)", sum(float(final_probs[i]) for i in range(1, 37) if i % 3 == 1), 2.0),
            ("c2", "Col 2 (2 to 1)", sum(float(final_probs[i]) for i in range(1, 37) if i % 3 == 2), 2.0),
            ("c3", "Col 3 (2 to 1)", sum(float(final_probs[i]) for i in range(1, 37) if i % 3 == 0), 2.0),
        ]

        current_chips = max(0, int(round(self._bankroll_stack[-1]["bankroll"])))
        n_hist = len(self.history)
        br_stats = self.get_bankroll_stats()
        stop_loss_hit = br_stats["betsPlaced"] >= 5 and br_stats["roiPct"] <= self.MAX_SESSION_LOSS_PCT

        bets = []
        for key, label, prob, b in defs:
            p0 = 18.0 / 37.0 if b == 1.0 else 12.0 / 37.0
            se = math.sqrt((p0 * (1.0 - p0)) / max(1, n_hist))
            obs_hits = sum(1 for x in self.history if _check_outside_hit(key, x))
            p_obs = (obs_hits / n_hist) if n_hist > 0 else p0
            z_score = (p_obs - p0) / se if n_hist > 0 and se > 0 else 0.0
            ev = prob * (b + 1.0) - 1.0
            kelly_full = max(0.0, ev / b)
            kelly_quarter_pct = min(8.0, kelly_full * 0.25 * 100.0)

            # Count independent model consensus votes (probability > p0 + 0.002)
            consensus = 0
            if model_preds:
                for mp in model_preds:
                    p_m = sum(float(mp[i]) for i in range(1, 37) if _check_outside_hit(key, i))
                    if p_m > p0 + 0.002:
                        consensus += 1

            passes_gate = (
                n_hist >= self.MIN_SPINS_FOR_BET
                and ev >= self.MIN_EV_EDGE
                and z_score >= self.MIN_Z_SCORE
                and (prng_cracked or consensus >= self.MIN_CONSENSUS)
                and not stop_loss_hit
                and current_chips > 0
            )
            rec_chips = max(1, min(current_chips, int(round(current_chips * (kelly_quarter_pct / 100.0))))) if passes_gate else 0
            bets.append({
                "key": key,
                "label": label,
                "prob": prob,
                "b": b,
                "rr": f"{int(b)}:1",
                "ev": ev,
                "evPct": ev * 100.0,
                "zScore": round(z_score, 2),
                "consensus": consensus,
                "kellyPct": kelly_quarter_pct,
                "chips": rec_chips,
            })

        bets.sort(key=lambda x: (x["consensus"], x["kellyPct"], x["ev"]), reverse=True)
        return bets

    def _compute_best_wheel_zone(self, final_probs: np.ndarray) -> Dict[str, Any]:
        """Find best 5-number physical wheel neighbor zone (R:R = 6.2:1)."""
        best_center = 0
        best_prob = -1.0
        best_nums: List[int] = []

        for center_idx, center_num in enumerate(EUROPEAN_WHEEL_ORDER):
            neighbors = [EUROPEAN_WHEEL_ORDER[(center_idx + off) % 37] for off in (-2, -1, 0, 1, 2)]
            p_zone = sum(float(final_probs[n]) for n in neighbors)
            if p_zone > best_prob:
                best_prob = p_zone
                best_center = center_num
                best_nums = neighbors

        ev = best_prob * (36.0 / 5.0) - 1.0
        kelly_pct = min(6.0, max(0.0, (ev / 6.2) * 0.25 * 100.0))
        n_hist = len(self.history)
        p0_zone = 5.0 / 37.0
        se_zone = math.sqrt((p0_zone * (1.0 - p0_zone)) / max(1, n_hist))
        best_set = set(best_nums)
        obs_zone_hits = sum(1 for x in self.history if x in best_set)
        p_obs_zone = (obs_zone_hits / n_hist) if n_hist > 0 else p0_zone
        z_zone = (p_obs_zone - p0_zone) / se_zone if n_hist > 0 and se_zone > 0 else 0.0
        current_chips = max(0, int(round(self._bankroll_stack[-1]["bankroll"])))
        br_stats = self.get_bankroll_stats()
        stop_loss_hit = br_stats["betsPlaced"] >= 5 and br_stats["roiPct"] <= self.MAX_SESSION_LOSS_PCT

        if n_hist >= self.MIN_SPINS_FOR_BET and ev >= self.MIN_EV_EDGE and z_zone >= self.MIN_Z_SCORE and not stop_loss_hit and current_chips >= 5:
            raw_total = max(5, int(round(current_chips * (kelly_pct / 100.0))))
            per_num = max(1, min(current_chips // 5, round(raw_total / 5.0)))
            total_zone_chips = per_num * 5
        else:
            per_num = 0
            total_zone_chips = 0
        return {
            "center": best_center,
            "numbers": best_nums,
            "prob": best_prob,
            "rr": "6.2:1",
            "evPct": ev * 100.0,
            "zScore": round(z_zone, 2),
            "kellyPct": kelly_pct,
            "chipsPerNum": per_num,
            "totalChips": total_zone_chips,
        }

    def _compute_best_inside_combo(self, final_probs: np.ndarray) -> Dict[str, Any]:
        """Find highest risk-adjusted inside table combo (Split 17:1, Street 11:1, Corner 8:1)."""
        n_hist = len(self.history)
        current_chips = max(0, int(round(self._bankroll_stack[-1]["bankroll"])))
        br_stats = self.get_bankroll_stats()
        stop_loss_hit = br_stats["betsPlaced"] >= 5 and br_stats["roiPct"] <= self.MAX_SESSION_LOSS_PCT

        best: Optional[Dict[str, Any]] = None
        for kind, nums, b in INSIDE_COMBOS:
            p_combo = sum(float(final_probs[x]) for x in nums)
            ev = p_combo * (b + 1.0) - 1.0
            kelly_pct = min(5.0, max(0.0, (ev / b) * 0.25 * 100.0))
            p0 = len(nums) / 37.0
            se = math.sqrt((p0 * (1.0 - p0)) / max(1, n_hist))
            num_set = set(nums)
            obs_hits = sum(1 for x in self.history if x in num_set)
            p_obs = (obs_hits / n_hist) if n_hist > 0 else p0
            z_score = (p_obs - p0) / se if n_hist > 0 and se > 0 else 0.0

            if best is None or (kelly_pct, ev) > (best["kellyPct"], best["ev"]):
                passes = (
                    n_hist >= self.MIN_SPINS_FOR_BET
                    and ev >= self.MIN_EV_EDGE
                    and z_score >= self.MIN_Z_SCORE
                    and not stop_loss_hit
                    and current_chips > 0
                )
                chips = max(1, min(current_chips, int(round(current_chips * (kelly_pct / 100.0))))) if passes else 0
                best = {
                    "type": kind,
                    "numbers": list(nums),
                    "prob": p_combo,
                    "rr": f"{int(b)}:1",
                    "ev": ev,
                    "evPct": ev * 100.0,
                    "zScore": round(z_score, 2),
                    "kellyPct": kelly_pct,
                    "chips": chips,
                }
        assert best is not None
        return best

    def _build_bet_portfolio(
        self,
        final_probs: np.ndarray,
        outside_ranked: List[Dict[str, Any]],
        wheel_zone: Dict[str, Any],
        inside_combo: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Select a non-conflicting multi-bet portfolio across table & wheel spots."""
        current_chips = max(0, int(round(self._bankroll_stack[-1]["bankroll"])))
        selected: List[Dict[str, Any]] = []
        opposites = {
            "red": "black", "black": "red",
            "even": "odd", "odd": "even",
            "low": "high", "high": "low",
        }
        chosen_outside_keys: set[str] = set()
        picked_1to1 = 0
        picked_dozen = 0
        picked_col = 0

        for b in outside_ranked:
            if b["chips"] <= 0:
                continue
            key = b["key"]
            if opposites.get(key) in chosen_outside_keys:
                continue
            if b["b"] == 1.0:
                if picked_1to1 >= 1:
                    continue
                picked_1to1 += 1
            elif key.startswith("d"):
                if picked_dozen >= 1:
                    continue
                picked_dozen += 1
            elif key.startswith("c"):
                if picked_col >= 1:
                    continue
                picked_col += 1

            chosen_outside_keys.add(key)
            selected.append({
                "kind": "outside",
                "key": key,
                "label": b["label"],
                "rr": b["rr"],
                "b": b["b"],
                "prob": b["prob"],
                "evPct": b["evPct"],
                "consensus": b.get("consensus", 0),
                "chips": b["chips"],
                "chipsText": f"Put {b['chips']} chip{'s' if b['chips'] != 1 else ''}",
                "numbers": [x for x in range(1, 37) if _check_outside_hit(key, x)],
            })
            if len(selected) >= 3:
                break

        if wheel_zone["totalChips"] > 0:
            selected.append({
                "kind": "wheel_zone",
                "key": "wheel_zone",
                "label": f"Zone [{', '.join(str(x) for x in wheel_zone['numbers'])}]",
                "rr": wheel_zone["rr"],
                "b": 6.2,
                "prob": wheel_zone["prob"],
                "evPct": wheel_zone["evPct"],
                "chips": wheel_zone["totalChips"],
                "chipsPerNum": wheel_zone["chipsPerNum"],
                "chipsText": f"{wheel_zone['chipsPerNum']}/num ({wheel_zone['totalChips']} total)",
                "numbers": list(wheel_zone["numbers"]),
            })

        if inside_combo["chips"] > 0:
            selected.append({
                "kind": "inside_combo",
                "key": "inside_combo",
                "label": f"{inside_combo['type']} [{', '.join(str(x) for x in inside_combo['numbers'])}]",
                "rr": inside_combo["rr"],
                "b": float(inside_combo["rr"].split(":")[0]),
                "prob": inside_combo["prob"],
                "evPct": inside_combo["evPct"],
                "chips": inside_combo["chips"],
                "chipsText": f"Put {inside_combo['chips']} chip{'s' if inside_combo['chips'] != 1 else ''}",
                "numbers": list(inside_combo["numbers"]),
            })

        # Enforce total per-spin risk cap (max 15% of current chips across all simultaneous bets)
        max_spin_chips = max(1, int(round(current_chips * 0.15))) if current_chips > 0 else 0
        total_chips = sum(item["chips"] for item in selected)
        if total_chips > max_spin_chips and max_spin_chips > 0:
            scale = max_spin_chips / total_chips
            for item in selected:
                if item["kind"] == "wheel_zone":
                    per_num = max(1, int(item["chipsPerNum"] * scale))
                    item["chipsPerNum"] = per_num
                    item["chips"] = per_num * 5
                    item["chipsText"] = f"{per_num}/num ({item['chips']} total)"
                else:
                    item["chips"] = max(1, int(round(item["chips"] * scale)))
                    item["chipsText"] = f"Put {item['chips']} chip{'s' if item['chips'] != 1 else ''}"
            total_chips = sum(item["chips"] for item in selected)

        covered_nums: set[int] = set()
        for item in selected:
            covered_nums.update(item["numbers"])
        coverage_pct = sum(float(final_probs[x]) for x in covered_nums) * 100.0 if covered_nums else 0.0

        return {
            "bets": selected,
            "totalChips": total_chips,
            "spotCount": len(selected),
            "coveredNumbers": sorted(covered_nums),
            "coveragePct": round(coverage_pct, 1),
        }

    def predict_next(self, now_ms: Optional[int] = None, user_bets: Optional[List[Any]] = None) -> Dict[str, Any]:
        """Run Online ML + 4 Ensemble models, compute R:R/EV/Kelly, Wheel Zone, Inside Combo, and Gate."""
        ts_ms = now_ms if now_ms is not None else int(time.time() * 1000)
        features = self.learner.build_features(
            timestamp_ms=ts_ms,
            cycle_elapsed_sec=0.0,
            user_bets=user_bets or [],
        )
        _, ml_probs = self.learner.predict_top3(features)

        models = [
            ("Online ML (SGD)", lambda _h: ml_probs),
            ("Multi-Order Markov", self._prob_markov),
            ("EWMA Time-Decay", self._prob_ewma),
            ("Modulo Cycle", self._prob_modulo_cycle),
            ("Wheel Sector", self._prob_wheel_sector),
        ]

        n = len(self.history)
        scores = np.zeros(len(models), dtype=np.float64)
        eval_start = max(2, n - 10)
        eval_count = 0

        for t in range(eval_start, n):
            sub = self.history[:t]
            actual = self.history[t]
            rec_w = 0.92 ** (n - 1 - t)
            eval_count += 1
            for idx, (m_name, fn) in enumerate(models):
                if m_name == "Online ML (SGD)":
                    continue
                pred = fn(sub)
                scores[idx] += rec_w * (math.log(max(1e-4, float(pred[actual]))) - math.log(1.0 / 37.0))

        if n >= 5 and self.learner.loss_history:
            recent_losses = self.learner.loss_history[-10:]
            avg_gain = sum(math.log(37.0) - l for l in recent_losses) / len(recent_losses)
            scores[0] = avg_gain * min(5.0, eval_count) * 0.6

        if eval_count >= 8:
            shifted = (scores - scores.max()) * 1.1
            exp_s = np.exp(shifted)
            weights = exp_s / exp_s.sum()
            best_idx = int(np.argmax(weights))
            leader = f"{models[best_idx][0]} ({weights[best_idx] * 100:.0f}%)"
        else:
            weights = np.full(len(models), 1.0 / len(models))
            leader = "Warming Up (Balanced)"

        model_preds = [fn(self.history) for _, fn in models]
        blended = np.zeros(37, dtype=np.float64)
        for idx, mp in enumerate(model_preds):
            blended += weights[idx] * mp

        # If Time-Seed / Stateful PRNG is cracked, inject direct PRNG prediction into distribution
        prng_pred = self.prng_hunter.predict_next_from_prng(next_spin_ts_ms=ts_ms)
        prng_cracked = prng_pred is not None
        if prng_pred is not None:
            prng_num, prng_desc = prng_pred
            blended = blended * 0.45
            blended[prng_num] += 0.55
            leader = f"Time-Seed Cracked: {prng_desc}"

        final_probs = _normalize(blended)

        outside_ranked = self._compute_outside_ev(final_probs, model_preds=model_preds, prng_cracked=prng_cracked)
        wheel_zone = self._compute_best_wheel_zone(final_probs)
        inside_combo = self._compute_best_inside_combo(final_probs)
        portfolio = self._build_bet_portfolio(final_probs, outside_ranked, wheel_zone, inside_combo)

        best_bet = outside_ranked[0] if outside_ranked else None
        best_ev = best_bet["ev"] if best_bet else -1.0
        best_z = best_bet["zScore"] if best_bet else 0.0
        best_cons = best_bet["consensus"] if best_bet else 0
        br_stats = self.get_bankroll_stats()
        stop_loss_hit = br_stats["betsPlaced"] >= 5 and br_stats["roiPct"] <= self.MAX_SESSION_LOSS_PCT

        if n < self.MIN_SPINS_FOR_BET:
            should_skip = True
            skip_reason = f"WAIT / NO BET — Need {self.MIN_SPINS_FOR_BET}+ spins ({n}/{self.MIN_SPINS_FOR_BET})"
        elif stop_loss_hit:
            should_skip = True
            skip_reason = f"PAUSE / STOP-LOSS — Session ROI ({br_stats['roiPct']:+.1f}%) below {self.MAX_SESSION_LOSS_PCT:.0f}%"
        elif portfolio["spotCount"] == 0:
            should_skip = True
            if best_ev < self.MIN_EV_EDGE:
                skip_reason = f"SKIP / NO BET — Best EV ({best_ev * 100:+.1f}%) below +0.5%"
            elif best_z < self.MIN_Z_SCORE:
                skip_reason = f"SKIP / NO BET — Not statistically significant (Z={best_z:.2f} < {self.MIN_Z_SCORE:.1f})"
            else:
                skip_reason = f"SKIP / NO BET — Low model consensus ({best_cons}/5 < {self.MIN_CONSENSUS}/5)"
        else:
            should_skip = False
            skip_reason = ""

        return {
            "probs": final_probs,
            "outside_ranked": outside_ranked,
            "wheel_zone": wheel_zone,
            "inside_combo": inside_combo,
            "portfolio": portfolio,
            "should_skip": should_skip,
            "skip_reason": skip_reason,
            "leader": leader,
            "features": features,
        }

    def record_outcome(self, actual_number: int, pred_bundle: Dict[str, Any], cycle_number: int) -> None:
        """Learn from outcome, settle entire multi-bet portfolio on bankroll, check PRNG, and log."""
        now_ms = int(time.time() * 1000)
        last_probs: np.ndarray = pred_bundle["probs"]
        last_features: np.ndarray = pred_bundle["features"]
        portfolio_bets: List[Dict[str, Any]] = pred_bundle.get("portfolio", {}).get("bets", [])
        should_skip: bool = pred_bundle["should_skip"]

        # Settle all simultaneous bets in the portfolio
        prev_br = self._bankroll_stack[-1]
        new_br = dict(prev_br)
        if not should_skip and portfolio_bets:
            total_stake = sum(int(b["chips"]) for b in portfolio_bets)
            if total_stake > 0 and prev_br["bankroll"] >= total_stake:
                net_pnl = 0.0
                for b in portfolio_bets:
                    stake = int(b["chips"])
                    if b["kind"] == "outside":
                        if _check_outside_hit(b["key"], actual_number):
                            net_pnl += stake * float(b["b"])
                        else:
                            net_pnl -= stake
                    elif b["kind"] == "wheel_zone":
                        per_num = int(b["chipsPerNum"])
                        if actual_number in b["numbers"]:
                            net_pnl += per_num * 35.0 - (4.0 * per_num)
                        else:
                            net_pnl -= stake
                    elif b["kind"] == "inside_combo":
                        if actual_number in b["numbers"]:
                            net_pnl += stake * float(b["b"])
                        else:
                            net_pnl -= stake

                new_br["bets_placed"] += 1
                if net_pnl > 0:
                    new_br["bets_won"] += 1
                new_br["bankroll"] = max(0.0, prev_br["bankroll"] + net_pnl)
                new_br["peak"] = max(prev_br["peak"], new_br["bankroll"])
                dd = ((new_br["peak"] - new_br["bankroll"]) / new_br["peak"]) * 100.0 if new_br["peak"] > 0 else 0.0
                new_br["max_dd_pct"] = max(prev_br["max_dd_pct"], dd)
        self._bankroll_stack.append(new_br)

        top3_idx = np.argsort(last_probs)[::-1][:3]
        top3_items = [
            PredictionItem(number=int(i), confidence_pct=round(float(last_probs[i]) * 100.0, 2))
            for i in top3_idx
        ]
        is_hit = actual_number in {p.number for p in top3_items}
        if self.history:
            self.total_evaluated += 1
            if is_hit:
                self.hits += 1

        loss = self.learner.learn_from_outcome(
            features=last_features,
            actual_number=actual_number,
            predicted_probs=last_probs,
        )
        prng_match = self.prng_hunter.inspect_cycle(
            actual_number=actual_number,
            bet_start_ts_ms=self._last_bet_start_ms,
            spin_start_ts_ms=now_ms,
            result_ts_ms=now_ms,
            history=self.history,
        )
        if self.prng_hunter.stateful_seed is not None:
            algo, seed_val, _ = self.prng_hunter.stateful_seed
            self.last_prng_match_str = f"{algo} (seed={seed_val})"
        elif prng_match is not None:
            self.last_prng_match_str = f"{prng_match.algorithm} ({prng_match.offset_ms:+d}ms)"
        else:
            self.last_prng_match_str = None

        record = CycleRecord(
            session_id=self.logger.session_id,
            cycle_number=cycle_number,
            bet_start_ts_ms=self._last_bet_start_ms,
            spin_start_ts_ms=now_ms,
            result_ts_ms=now_ms,
            user_bets=[],
            predicted_numbers=top3_items,
            actual_number=actual_number,
            is_hit=is_hit,
            prng_match=prng_match,
            model_loss=loss,
        )
        self.logger.log_cycle(record)
        self.history.append(actual_number)
        self._last_bet_start_ms = now_ms

        drift_tag = " | DRIFT RESET!" if self.learner.drift_detected else ""
        prng_text = f" | PRNG: {self.last_prng_match_str}" if self.last_prng_match_str else ""
        print(
            f"  -> Recorded: {actual_number} ({get_color(actual_number).upper()}) | "
            f"ML Loss: {loss:.3f} | Bankroll: {new_br['bankroll']:.1f}{drift_tag}{prng_text}"
        )

    def undo_last(self) -> Optional[int]:
        if not self.history:
            return None
        removed = self.history.pop()
        if self.learner._history:
            self.learner._history.pop()
        if len(self._bankroll_stack) > 1:
            self._bankroll_stack.pop()
        return removed

    def print_recommendation(self, pred: Dict[str, Any]) -> None:
        probs = pred["probs"]
        outside_ranked = pred["outside_ranked"]
        wz = pred["wheel_zone"]
        br = self.get_bankroll_stats()
        top4_idx = np.argsort(probs)[::-1][:4]
        recent_str = " ".join(f"{x}({get_color(x)[0].upper()})" for x in reversed(self.history[-10:])) or "None yet"

        print("\n" + "=" * 68)
        print(f"Spins: {len(self.history)} | Leader: {pred['leader']} | Chips: {br['chips']} (ROI: {br['roiPct']:+.1f}%, MaxDD: {br['maxDrawdownPct']:.1f}%)")
        print(f"Recent: {recent_str}")
        print("-" * 68)
        if pred["should_skip"]:
            print(f"RECOMMENDATION: {pred['skip_reason']} -> Put 0 chips")
        else:
            print("BEST R:R + EV OUTSIDE BETS:")
            for b in outside_ranked[:2]:
                print(
                    f"  * {b['label']:<18} -> Put {b['chips']} chip(s) | P={b['prob']*100:5.1f}% | R:R={b['rr']} | "
                    f"EV={b['evPct']:+5.1f}%"
                )
        zone_chips_txt = f"{wz['chipsPerNum']} chip/num ({wz['totalChips']} total)" if wz["totalChips"] > 0 else "0 chips (Skip)"
        print(
            f"WHEEL ZONE (5 Neighbors, R:R {wz['rr']}): Center {wz['center']} {wz['numbers']} -> {zone_chips_txt} | "
            f"P={wz['prob']*100:.1f}% | EV={wz['evPct']:+.1f}%"
        )
        top4_str = "  |  ".join(f"{int(i)} ({get_color(int(i))[0].upper()}): {probs[int(i)]*100:.2f}%" for i in top4_idx)
        print(f"TOP 4 NUMBERS (35:1): {top4_str}")
        print("=" * 68)

    def run_interactive(self) -> None:
        print("Interactive Live Learning Mode (with EV, R:R, Kelly & Bankroll) started.")
        print("Enter winning number (0-36), 'u' undo, or 'q' quit.")
        cycle = 1
        try:
            while True:
                pred = self.predict_next()
                self.print_recommendation(pred)

                raw = input("\nEnter winning number (0-36) > ").strip().lower()
                if not raw:
                    continue
                if raw in ("q", "quit", "exit"):
                    break
                if raw in ("u", "undo"):
                    removed = self.undo_last()
                    print(f"  -> Undid spin: {removed}" if removed is not None else "  -> History empty.")
                    continue

                tokens = raw.replace(",", " ").split()
                nums: List[int] = []
                valid = True
                for tok in tokens:
                    if not tok.isdigit() or not (0 <= int(tok) <= 36):
                        print(f"  [!] Invalid number '{tok}'. Enter integers 0 to 36.")
                        valid = False
                        break
                    nums.append(int(tok))
                if not valid:
                    continue

                for num in nums:
                    pred = self.predict_next()
                    self.record_outcome(num, pred, cycle)
                    cycle += 1
        except (KeyboardInterrupt, EOFError):
            print("\nExiting interactive advisor.")
        finally:
            self.logger.close()
