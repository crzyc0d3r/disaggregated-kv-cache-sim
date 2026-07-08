#!/usr/bin/env python3
"""Command-line entry point.

Usage:
    python cli.py demo        # walk through prefix-cache failure modes
    python cli.py benchmark   # run the three architectural benchmarks
"""

from __future__ import annotations

import sys

from cache.prefix_cache import PrefixCache


def demo() -> None:
    print("=== Exact-prefix caching: the three failure modes ===\n")

    doc_a = ["DOC_A:" + str(i) for i in range(20)]
    doc_b = ["DOC_B:" + str(i) for i in range(20)]

    print("1) Two docs cached only standalone, queried together (A then B):")
    cache1 = PrefixCache()
    cache1.store_prompt(doc_a)
    cache1.store_prompt(doc_b)
    stats_ab = cache1.lookup_prompt(doc_a + doc_b)
    print(f"   hit_rate={stats_ab.hit_rate:.1%} ({stats_ab.hit_chunks}/{stats_ab.total_chunks} chunks)")
    print("   -> only the doc-A prefix matches; 'A+B' was never cached as one sequence,")
    print("      so doc B has to be recomputed even though it was cached moments ago.\n")

    print("2) That combined 'A+B' answer is now cached as one sequence. A later")
    print("   query needing the same documents in the OPPOSITE order (B then A):")
    cache2 = PrefixCache()
    cache2.store_prompt(doc_a + doc_b)  # only the combined sequence is cached here
    stats_ba = cache2.lookup_prompt(doc_b + doc_a)
    print(f"   hit_rate={stats_ba.hit_rate:.1%} ({stats_ba.hit_chunks}/{stats_ba.total_chunks} chunks)")
    print("   -> full miss: identical content, but a different order means a different")
    print("      hash chain from the very first chunk.\n")

    print("3) Growing conversation history:")
    cache3 = PrefixCache()
    history = ["turn-1", "turn-2", "turn-3"]
    cache3.store_prompt(history)
    stats_grown = cache3.lookup_prompt(history + ["turn-4"])
    print(f"   hit_rate={stats_grown.hit_rate:.1%} ({stats_grown.hit_chunks}/{stats_grown.total_chunks} chunks) "
          "-- old turns still hit, the new turn doesn't (expected/cheap).")
    stats_edited = cache3.lookup_prompt(["turn-1", "turn-2-EDITED", "turn-3"])
    print(f"   hit_rate={stats_edited.hit_rate:.1%} ({stats_edited.hit_chunks}/{stats_edited.total_chunks} chunks) "
          "-- editing turn 2 invalidates everything from that point on, even though turn 3 is unchanged.")


def benchmark() -> None:
    from bench.benchmark import run_all
    run_all().print_summary()


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] not in ("demo", "benchmark"):
        print(__doc__)
        sys.exit(1)
    {"demo": demo, "benchmark": benchmark}[sys.argv[1]]()


if __name__ == "__main__":
    main()
