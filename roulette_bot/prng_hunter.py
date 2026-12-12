"""Time-seeded & Stateful PRNG cracker with next-spin prediction."""

from collections import Counter
import hashlib
import random
from typing import Callable, Dict, List, Optional, Tuple

from .models import PRNGMatch


# =============================================================================
# Standard PRNG Implementations (Per-Seed Step & Stateful Generators)
# =============================================================================
def _mt_randint(seed: int) -> int:
    return random.Random(seed).randint(0, 36)


def _mt_float(seed: int) -> int:
    return int(random.Random(seed).random() * 37)


def _lcg_glibc(seed: int) -> int:
    state = (1103515245 * seed + 12345) & 0x7FFFFFFF
    return (state >> 16) % 37


def _lcg_msvc(seed: int) -> int:
    state = (214013 * seed + 2531011) & 0xFFFFFFFF
    return ((state >> 16) & 0x7FFF) % 37


def _lcg_java(seed: int) -> int:
    state = (seed ^ 0x5DEECE66D) & ((1 << 48) - 1)
    state = (state * 0x5DEECE66D + 0xB) & ((1 << 48) - 1)
    return (state >> 16) % 37


def _lcg_numrec(seed: int) -> int:
    state = (1664525 * seed + 1013904223) & 0xFFFFFFFF
    return (state >> 16) % 37


def _mulberry32(seed: int) -> int:
    t = (seed + 0x6D2B79F5) & 0xFFFFFFFF
    t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
    t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
    val = (t ^ (t >> 14)) & 0xFFFFFFFF
    return val % 37


def _xorshift32(seed: int) -> int:
    x = (seed & 0xFFFFFFFF) or 1
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= (x >> 17) & 0xFFFFFFFF
    x ^= (x << 5) & 0xFFFFFFFF
    return x % 37


def _xorshift64(seed: int) -> int:
    x = (seed & 0xFFFFFFFFFFFFFFFF) or 1
    x ^= (x << 13) & 0xFFFFFFFFFFFFFFFF
    x ^= (x >> 7) & 0xFFFFFFFFFFFFFFFF
    x ^= (x << 17) & 0xFFFFFFFFFFFFFFFF
    return x % 37


def _xorshift128_plus(seed: int) -> int:
    s0 = (seed & 0xFFFFFFFFFFFFFFFF) or 1
    s1 = ((seed * 6364136223846793005 + 1) & 0xFFFFFFFFFFFFFFFF) or 2
    s1 ^= (s1 << 23) & 0xFFFFFFFFFFFFFFFF
    s1 ^= (s1 >> 17) & 0xFFFFFFFFFFFFFFFF
    s1 ^= s0 ^ (s0 >> 26)
    return ((s1 + s0) & 0xFFFFFFFFFFFFFFFF) % 37


def _sha256_mod37(seed: int) -> int:
    digest = hashlib.sha256(str(seed).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 37


def _md5_mod37(seed: int) -> int:
    digest = hashlib.md5(str(seed).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 37


PRNG_CANDIDATES: Dict[str, Callable[[int], int]] = {
    "LCG_glibc": _lcg_glibc,
    "LCG_MSVC": _lcg_msvc,
    "LCG_Java": _lcg_java,
    "LCG_NumRec": _lcg_numrec,
    "Mulberry32": _mulberry32,
    "MersenneTwister_randint": _mt_randint,
    "MersenneTwister_float": _mt_float,
    "XorShift32": _xorshift32,
    "XorShift64": _xorshift64,
    "XorShift128+": _xorshift128_plus,
    "SHA256_mod37": _sha256_mod37,
    "MD5_mod37": _md5_mod37,
}


# Stateful sequence generators: return k consecutive outputs from initial seed
def _seq_mt_randint(seed: int, k: int) -> List[int]:
    r = random.Random(seed)
    return [r.randint(0, 36) for _ in range(k)]


def _seq_mt_float(seed: int, k: int) -> List[int]:
    r = random.Random(seed)
    return [int(r.random() * 37) for _ in range(k)]


def _seq_lcg_glibc(seed: int, k: int) -> List[int]:
    s = seed & 0x7FFFFFFF
    out = []
    for _ in range(k):
        s = (1103515245 * s + 12345) & 0x7FFFFFFF
        out.append((s >> 16) % 37)
    return out


def _seq_lcg_msvc(seed: int, k: int) -> List[int]:
    s = seed & 0xFFFFFFFF
    out = []
    for _ in range(k):
        s = (214013 * s + 2531011) & 0xFFFFFFFF
        out.append(((s >> 16) & 0x7FFF) % 37)
    return out


def _seq_lcg_numrec(seed: int, k: int) -> List[int]:
    s = seed & 0xFFFFFFFF
    out = []
    for _ in range(k):
        s = (1664525 * s + 1013904223) & 0xFFFFFFFF
        out.append((s >> 16) % 37)
    return out


def _seq_mulberry32(seed: int, k: int) -> List[int]:
    s = seed & 0xFFFFFFFF
    out = []
    for _ in range(k):
        s = (s + 0x6D2B79F5) & 0xFFFFFFFF
        t = ((s ^ (s >> 15)) * (s | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        out.append(((t ^ (t >> 14)) & 0xFFFFFFFF) % 37)
    return out


def _seq_xorshift32(seed: int, k: int) -> List[int]:
    x = (seed & 0xFFFFFFFF) or 1
    out = []
    for _ in range(k):
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= (x >> 17) & 0xFFFFFFFF
        x ^= (x << 5) & 0xFFFFFFFF
        out.append(x % 37)
    return out


STATEFUL_GENERATORS: Dict[str, Callable[[int, int], List[int]]] = {
    "Stateful_MT_randint": _seq_mt_randint,
    "Stateful_MT_float": _seq_mt_float,
    "Stateful_LCG_glibc": _seq_lcg_glibc,
    "Stateful_LCG_MSVC": _seq_lcg_msvc,
    "Stateful_LCG_NumRec": _seq_lcg_numrec,
    "Stateful_Mulberry32": _seq_mulberry32,
    "Stateful_XorShift32": _seq_xorshift32,
}


class PRNGHunter:
    """Scans winning outcomes against per-spin time-seeded & stateful PRNGs and predicts next output."""

    def __init__(
        self,
        tolerance_ms: int = 300,
        step_ms: int = 10,
        min_confirmations: int = 3,
    ) -> None:
        self.tolerance_ms = tolerance_ms
        self.step_ms = step_ms
        self.min_confirmations = min_confirmations
        self._signature_hits: Counter[Tuple[str, str, int]] = Counter()
        self.confirmed_match: Optional[PRNGMatch] = None
        self.stateful_seed: Optional[Tuple[str, int, int]] = None  # (algo, seed, seq_len)

    def crack_stateful_sequence(
        self,
        history: List[int],
        approx_start_ts_sec: int,
        window_sec: int = 120,
    ) -> Optional[Tuple[str, int, int]]:
        """Search for a single time-seed (in seconds) that reproduces the entire recent spin sequence."""
        if len(history) < 4:
            return None
        target = history[-4:]
        k = len(target)

        for offset_s in range(-window_sec, window_sec + 1):
            seed = approx_start_ts_sec + offset_s
            for algo_name, seq_fn in STATEFUL_GENERATORS.items():
                if seq_fn(seed, k) == target:
                    # Verify on full sequence if longer, or return the exact next index
                    next_num = seq_fn(seed, k + 1)[-1]
                    self.stateful_seed = (algo_name, seed, next_num)
                    return self.stateful_seed
        return None

    def predict_next_from_prng(self, next_spin_ts_ms: Optional[int] = None) -> Optional[Tuple[int, str]]:
        """If a PRNG seed/state has been confirmed, return (predicted_number, description)."""
        if self.stateful_seed is not None:
            algo, seed, next_num = self.stateful_seed
            return next_num, f"{algo} (seed={seed})"

        if self.confirmed_match is not None and next_spin_ts_ms is not None:
            fn = PRNG_CANDIDATES.get(self.confirmed_match.algorithm)
            if fn is not None:
                pred = fn(next_spin_ts_ms + self.confirmed_match.offset_ms)
                return pred, f"{self.confirmed_match.algorithm} ({self.confirmed_match.offset_ms:+d}ms)"
        return None

    def inspect_cycle(
        self,
        actual_number: int,
        bet_start_ts_ms: int,
        spin_start_ts_ms: int,
        result_ts_ms: int,
        history: Optional[List[int]] = None,
    ) -> Optional[PRNGMatch]:
        """Scan timestamp anchors (both ms and sec) +/- tolerance for matching time-seeded PRNGs."""
        anchors = (
            ("bet_start", bet_start_ts_ms),
            ("spin_start", spin_start_ts_ms),
            ("result_ts", result_ts_ms),
        )

        offsets = list(range(-self.tolerance_ms, self.tolerance_ms + 1, self.step_ms))
        if 0 not in offsets:
            offsets.append(0)

        matched_this_cycle: List[PRNGMatch] = []

        for anchor_name, base_ts in anchors:
            for offset_ms in offsets:
                seed = base_ts + offset_ms
                for algo_name, fn in PRNG_CANDIDATES.items():
                    if fn(seed) == actual_number:
                        sig = (algo_name, anchor_name, offset_ms)
                        self._signature_hits[sig] += 1
                        matched_this_cycle.append(
                            PRNGMatch(
                                algorithm=algo_name,
                                anchor_name=anchor_name,
                                anchor_ts_ms=base_ts,
                                offset_ms=offset_ms,
                                predicted_number=actual_number,
                            )
                        )

        # Also check Stateful PRNG across last 4 spins when history is available
        if history and len(history) >= 3:
            full_seq = history[-3:] + [actual_number]
            approx_sec = int(bet_start_ts_ms // 1000)
            self.crack_stateful_sequence(full_seq, approx_start_ts_sec=approx_sec, window_sec=60)

        if not matched_this_cycle:
            return None

        best_match: Optional[PRNGMatch] = None
        best_score = self.min_confirmations - 1
        for m in matched_this_cycle:
            sig = (m.algorithm, m.anchor_name, m.offset_ms)
            hits = self._signature_hits[sig]
            if hits > best_score:
                best_score = hits
                best_match = m

        if best_match is not None:
            self.confirmed_match = best_match

        return best_match
