"""Multi-threaded 10-algorithm x 1,000,000-seed PRNG similarity scanner against real logs."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from typing import Callable, Dict, List, Tuple

import numpy as np

from roulette_bot.backtester import load_spins_from_csv_dir, load_spins_from_db
from roulette_bot.models import RED_NUMBERS, get_color

RED_LOOKUP = np.array([0 if i == 0 else (1 if i in RED_NUMBERS else 2) for i in range(37)], dtype=np.uint8)


def _eval_lcg_glibc(seeds: np.ndarray, target: np.ndarray, target_colors: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = (seeds & 0x7FFFFFFF).astype(np.uint64)
    hits = np.zeros(len(seeds), dtype=np.uint16)
    color_hits = np.zeros(len(seeds), dtype=np.uint16)
    prefix = np.zeros(len(seeds), dtype=np.uint16)
    prefix_alive = np.ones(len(seeds), dtype=bool)
    for t, tc in zip(target, target_colors):
        s = (1103515245 * s + 12345) & 0x7FFFFFFF
        out = (s >> 16) % 37
        eq = out == t
        hits += eq
        color_hits += RED_LOOKUP[out] == tc
        prefix_alive &= eq
        prefix += prefix_alive
    return hits, color_hits, prefix


def _eval_lcg_glibc_low(seeds: np.ndarray, target: np.ndarray, target_colors: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = (seeds & 0x7FFFFFFF).astype(np.uint64)
    hits = np.zeros(len(seeds), dtype=np.uint16)
    color_hits = np.zeros(len(seeds), dtype=np.uint16)
    prefix = np.zeros(len(seeds), dtype=np.uint16)
    prefix_alive = np.ones(len(seeds), dtype=bool)
    for t, tc in zip(target, target_colors):
        s = (1103515245 * s + 12345) & 0x7FFFFFFF
        out = s % 37
        eq = out == t
        hits += eq
        color_hits += RED_LOOKUP[out] == tc
        prefix_alive &= eq
        prefix += prefix_alive
    return hits, color_hits, prefix


def _eval_lcg_numrec(seeds: np.ndarray, target: np.ndarray, target_colors: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = seeds.astype(np.uint64)
    hits = np.zeros(len(seeds), dtype=np.uint16)
    color_hits = np.zeros(len(seeds), dtype=np.uint16)
    prefix = np.zeros(len(seeds), dtype=np.uint16)
    prefix_alive = np.ones(len(seeds), dtype=bool)
    for t, tc in zip(target, target_colors):
        s = (1664525 * s + 1013904223) & 0xFFFFFFFF
        out = (s >> 16) % 37
        eq = out == t
        hits += eq
        color_hits += RED_LOOKUP[out] == tc
        prefix_alive &= eq
        prefix += prefix_alive
    return hits, color_hits, prefix


def _eval_lcg_msvc(seeds: np.ndarray, target: np.ndarray, target_colors: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = seeds.astype(np.uint64)
    hits = np.zeros(len(seeds), dtype=np.uint16)
    color_hits = np.zeros(len(seeds), dtype=np.uint16)
    prefix = np.zeros(len(seeds), dtype=np.uint16)
    prefix_alive = np.ones(len(seeds), dtype=bool)
    for t, tc in zip(target, target_colors):
        s = (214013 * s + 2531011) & 0xFFFFFFFF
        out = ((s >> 16) & 0x7FFF) % 37
        eq = out == t
        hits += eq
        color_hits += RED_LOOKUP[out] == tc
        prefix_alive &= eq
        prefix += prefix_alive
    return hits, color_hits, prefix


def _eval_lcg_java48(seeds: np.ndarray, target: np.ndarray, target_colors: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask48 = (1 << 48) - 1
    s = (seeds.astype(np.uint64) ^ 0x5DEECE66D) & mask48
    hits = np.zeros(len(seeds), dtype=np.uint16)
    color_hits = np.zeros(len(seeds), dtype=np.uint16)
    prefix = np.zeros(len(seeds), dtype=np.uint16)
    prefix_alive = np.ones(len(seeds), dtype=bool)
    for t, tc in zip(target, target_colors):
        s = (s * 25214903917 + 11) & mask48
        out = (s >> 16) % 37
        eq = out == t
        hits += eq
        color_hits += RED_LOOKUP[out] == tc
        prefix_alive &= eq
        prefix += prefix_alive
    return hits, color_hits, prefix


def _eval_lcg_knuth64(seeds: np.ndarray, target: np.ndarray, target_colors: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = seeds.astype(np.uint64)
    hits = np.zeros(len(seeds), dtype=np.uint16)
    color_hits = np.zeros(len(seeds), dtype=np.uint16)
    prefix = np.zeros(len(seeds), dtype=np.uint16)
    prefix_alive = np.ones(len(seeds), dtype=bool)
    with np.errstate(over="ignore"):
        for t, tc in zip(target, target_colors):
            s = s * np.uint64(6364136223846793005) + np.uint64(1442695040888963407)
            out = (s >> np.uint64(32)) % np.uint64(37)
            eq = out == t
            hits += eq
            color_hits += RED_LOOKUP[out] == tc
            prefix_alive &= eq
            prefix += prefix_alive
    return hits, color_hits, prefix


def _eval_xorshift32(seeds: np.ndarray, target: np.ndarray, target_colors: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.maximum(1, seeds.astype(np.uint32))
    hits = np.zeros(len(seeds), dtype=np.uint16)
    color_hits = np.zeros(len(seeds), dtype=np.uint16)
    prefix = np.zeros(len(seeds), dtype=np.uint16)
    prefix_alive = np.ones(len(seeds), dtype=bool)
    for t, tc in zip(target, target_colors):
        x ^= x << np.uint32(13)
        x ^= x >> np.uint32(17)
        x ^= x << np.uint32(5)
        out = x % np.uint32(37)
        eq = out == t
        hits += eq
        color_hits += RED_LOOKUP[out] == tc
        prefix_alive &= eq
        prefix += prefix_alive
    return hits, color_hits, prefix


def _eval_xorshift64(seeds: np.ndarray, target: np.ndarray, target_colors: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.maximum(1, seeds.astype(np.uint64))
    hits = np.zeros(len(seeds), dtype=np.uint16)
    color_hits = np.zeros(len(seeds), dtype=np.uint16)
    prefix = np.zeros(len(seeds), dtype=np.uint16)
    prefix_alive = np.ones(len(seeds), dtype=bool)
    for t, tc in zip(target, target_colors):
        x ^= x << np.uint64(13)
        x ^= x >> np.uint64(7)
        x ^= x << np.uint64(17)
        out = x % np.uint64(37)
        eq = out == t
        hits += eq
        color_hits += RED_LOOKUP[out] == tc
        prefix_alive &= eq
        prefix += prefix_alive
    return hits, color_hits, prefix


def _eval_mulberry32(seeds: np.ndarray, target: np.ndarray, target_colors: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = seeds.astype(np.uint32)
    hits = np.zeros(len(seeds), dtype=np.uint16)
    color_hits = np.zeros(len(seeds), dtype=np.uint16)
    prefix = np.zeros(len(seeds), dtype=np.uint16)
    prefix_alive = np.ones(len(seeds), dtype=bool)
    with np.errstate(over="ignore"):
        for t, tc in zip(target, target_colors):
            s = s + np.uint32(0x6D2B79F5)
            z = (s ^ (s >> np.uint32(15))) * (s | np.uint32(1))
            z ^= z + ((z ^ (z >> np.uint32(7))) * (z | np.uint32(61)))
            out = (z ^ (z >> np.uint32(14))) % np.uint32(37)
            eq = out == t
            hits += eq
            color_hits += RED_LOOKUP[out] == tc
            prefix_alive &= eq
            prefix += prefix_alive
    return hits, color_hits, prefix


def _eval_splitmix64(seeds: np.ndarray, target: np.ndarray, target_colors: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = seeds.astype(np.uint64)
    hits = np.zeros(len(seeds), dtype=np.uint16)
    color_hits = np.zeros(len(seeds), dtype=np.uint16)
    prefix = np.zeros(len(seeds), dtype=np.uint16)
    prefix_alive = np.ones(len(seeds), dtype=bool)
    with np.errstate(over="ignore"):
        for t, tc in zip(target, target_colors):
            s = s + np.uint64(0x9E3779B97F4A7C15)
            z = s
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            out = (z ^ (z >> np.uint64(31))) % np.uint64(37)
            eq = out == t
            hits += eq
            color_hits += RED_LOOKUP[out] == tc
            prefix_alive &= eq
            prefix += prefix_alive
    return hits, color_hits, prefix


ALGORITHMS: Dict[str, Callable] = {
    "LCG_glibc": _eval_lcg_glibc,
    "LCG_glibc_low": _eval_lcg_glibc_low,
    "LCG_NumRec": _eval_lcg_numrec,
    "LCG_MSVC": _eval_lcg_msvc,
    "LCG_Java48": _eval_lcg_java48,
    "LCG_Knuth64": _eval_lcg_knuth64,
    "XorShift32": _eval_xorshift32,
    "XorShift64": _eval_xorshift64,
    "Mulberry32": _eval_mulberry32,
    "SplitMix64": _eval_splitmix64,
}


def _scan_one_algorithm(
    name: str,
    fn: Callable,
    seeds: np.ndarray,
    target: np.ndarray,
    target_colors: np.ndarray,
) -> Dict[str, object]:
    t0 = time.perf_counter()
    hits, color_hits, prefix = fn(seeds, target, target_colors)
    # Composite score prioritizes exact pocket hits, then longest exact prefix, then color matches
    score = hits.astype(np.int32) * 100 + prefix.astype(np.int32) * 40 + color_hits.astype(np.int32)
    best_idx = int(np.argmax(score))
    best_seed = int(seeds[best_idx])

    # Compute the predicted next number (step L+1) for the winning seed
    dummy_target = np.append(target, 0)
    dummy_colors = np.append(target_colors, 0)
    # Re-evaluate single seed for L+1 output
    single = np.array([best_seed], dtype=seeds.dtype)
    # Find next value by testing 0..36 on last step or direct step
    next_num = -1
    for candidate in range(37):
        dummy_target[-1] = candidate
        h2, _, _ = fn(single, dummy_target, dummy_colors)
        if int(h2[0]) == int(hits[best_idx]) + 1:
            next_num = candidate
            break

    elapsed = time.perf_counter() - t0
    return {
        "algorithm": name,
        "bestSeed": best_seed,
        "hits": int(hits[best_idx]),
        "prefix": int(prefix[best_idx]),
        "colorHits": int(color_hits[best_idx]),
        "targetLen": len(target),
        "nextNumber": next_num,
        "elapsedSec": round(elapsed, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-threaded 10-PRNG x 1M-state similarity matcher")
    parser.add_argument("--seeds", type=int, default=1_000_000, help="Seeds per algorithm (default: 1,000,000)")
    parser.add_argument("--window", type=int, default=16, help="Number of recent spins to match (default: 16)")
    parser.add_argument("--workers", type=int, default=10, help="Thread count (default: 10)")
    args = parser.parse_args()

    spins = load_spins_from_csv_dir("logs") or load_spins_from_db("roulette_sessions.db")
    nums = [s[0] for s in spins]
    if len(nums) < 4:
        print("Need at least 4 logged spins.")
        return

    target_list = nums[-args.window :]
    target = np.array(target_list, dtype=np.uint64)
    target_colors = RED_LOOKUP[target]

    print("=" * 78)
    print(f"MULTI-THREADED PRNG BENCHMARK | {len(ALGORITHMS)} Algorithms x {args.seeds:,} Seeds = {len(ALGORITHMS)*args.seeds:,} states")
    print(f"Target Sequence (last {len(target_list)} spins): {target_list}")
    print("=" * 78)

    seeds = np.arange(1, args.seeds + 1, dtype=np.uint64)
    t_all = time.perf_counter()
    results: List[Dict[str, object]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(_scan_one_algorithm, name, fn, seeds, target, target_colors): name
            for name, fn in ALGORITHMS.items()
        }
        for fut in as_completed(futures):
            results.append(fut.result())

    results.sort(key=lambda r: (r["hits"], r["prefix"], r["colorHits"]), reverse=True)
    total_time = time.perf_counter() - t_all

    for rank, r in enumerate(results, start=1):
        nxt = r["nextNumber"]
        nxt_str = f"{nxt:2d} ({get_color(nxt).upper()})" if nxt >= 0 else "?"
        print(
            f"#{rank:2d} {r['algorithm']:<15} | Seed={r['bestSeed']:<9} | "
            f"Hits={r['hits']:2d}/{r['targetLen']} | Prefix={r['prefix']:2d} | "
            f"Color={r['colorHits']:2d}/{r['targetLen']} | Next={nxt_str:<10} | {r['elapsedSec']:.2f}s"
        )
    print("=" * 78)
    print(f"Completed {len(ALGORITHMS) * args.seeds:,} states in {total_time:.2f}s across {args.workers} threads.")


if __name__ == "__main__":
    main()
