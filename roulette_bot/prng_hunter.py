"""Time-seeded PRNG & algorithm hunter module."""

from collections import Counter
import hashlib
import random
from typing import Callable, Dict, List, Optional, Tuple

from .models import PRNGMatch


def _mt_randint(seed: int) -> int:
    return random.Random(seed).randint(0, 36)


def _mt_float(seed: int) -> int:
    return int(random.Random(seed).random() * 37)


def _lcg_glibc_hi(seed: int) -> int:
    state = (1103515245 * seed + 12345) & 0x7FFFFFFF
    return (state >> 16) % 37


def _lcg_numrec(seed: int) -> int:
    state = (1664525 * seed + 1013904223) & 0xFFFFFFFF
    return (state >> 16) % 37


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


PRNG_CANDIDATES: Dict[str, Callable[[int], int]] = {
    "LCG_glibc": _lcg_glibc_hi,
    "LCG_NumRec": _lcg_numrec,
    "MersenneTwister_randint": _mt_randint,
    "MersenneTwister_float": _mt_float,
    "XorShift64": _xorshift64,
    "XorShift128+": _xorshift128_plus,
    "SHA256_mod37": _sha256_mod37,
}


class PRNGHunter:
    """Scans winning outcomes against time-seeded PRNGs across cycle timestamps."""

    def __init__(
        self,
        tolerance_ms: int = 300,
        step_ms: int = 10,
        min_confirmations: int = 3,
    ) -> None:
        self.tolerance_ms = tolerance_ms
        self.step_ms = step_ms
        self.min_confirmations = min_confirmations
        # Tracks consistent hits for (algorithm, anchor_name, offset_ms) across cycles
        self._signature_hits: Counter[Tuple[str, str, int]] = Counter()

    def inspect_cycle(
        self,
        actual_number: int,
        bet_start_ts_ms: int,
        spin_start_ts_ms: int,
        result_ts_ms: int,
    ) -> Optional[PRNGMatch]:
        """Scan timestamp anchors +/- tolerance_ms for matching time-seeded PRNGs.

        Because a single pocket (1/37) can collide by chance when scanning offsets,
        only returns a confirmed PRNGMatch once a signature (algorithm, anchor, offset)
        matches consistently across `min_confirmations` cycles.
        """
        anchors = (
            ("bet_start", bet_start_ts_ms),
            ("spin_start", spin_start_ts_ms),
            ("result_ts", result_ts_ms),
        )

        # Keep fast-scan offsets including 0 and common steps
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

        if not matched_this_cycle:
            return None

        # Return the highest-confidence confirmed match
        best_match: Optional[PRNGMatch] = None
        best_score = self.min_confirmations - 1
        for m in matched_this_cycle:
            sig = (m.algorithm, m.anchor_name, m.offset_ms)
            hits = self._signature_hits[sig]
            if hits > best_score:
                best_score = hits
                best_match = m

        return best_match
