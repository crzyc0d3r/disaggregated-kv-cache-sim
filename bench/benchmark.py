"""Benchmarks tying the whole simulation together.

Three comparisons, each isolating one architectural idea from the
disaggregated KV-cache design:

1. In-process vs. disaggregated cache manager -- resource contention.
2. Single-tier (GPU-only) vs. multi-tier parallel lookup -- serving a
   request whose prefix was evicted from GPU but still lives on CPU/SSD.
3. Naive full-recompute vs. CacheBlend-style selective recompute -- for a
   multi-document RAG-style query built from independently cached docs.
"""

from __future__ import annotations

from dataclasses import dataclass

from cache.blend import blend
from cache.block_store import Tier
from cache.process import run_disaggregated, run_in_process
from engine.inference_engine import InferenceEngine


@dataclass
class BenchmarkReport:
    contention_in_process_s: float
    contention_disaggregated_s: float
    single_tier_ttft_s: float
    multi_tier_ttft_s: float
    naive_recompute_tokens: int
    blend_recompute_tokens: int
    blend_total_tokens: int

    def print_summary(self) -> None:
        contention_speedup = self.contention_in_process_s / self.contention_disaggregated_s
        tier_speedup = self.single_tier_ttft_s / self.multi_tier_ttft_s if self.multi_tier_ttft_s else float("inf")
        blend_speedup = self.naive_recompute_tokens / self.blend_recompute_tokens if self.blend_recompute_tokens else float("inf")

        print("=== Resource contention: in-process vs. disaggregated cache ===")
        print(f"  in-process    : {self.contention_in_process_s:.3f}s")
        print(f"  disaggregated : {self.contention_disaggregated_s:.3f}s")
        print(f"  speedup       : {contention_speedup:.2f}x")
        print()
        print("=== Multi-tier parallel lookup (block evicted from GPU) ===")
        print(f"  single-tier (sequential probe) TTFT : {self.single_tier_ttft_s:.4f}s")
        print(f"  multi-tier (parallel probe) TTFT     : {self.multi_tier_ttft_s:.4f}s")
        print(f"  speedup                              : {tier_speedup:.2f}x")
        print()
        print("=== CacheBlend: multi-document selective recompute ===")
        print(f"  naive full recompute   : {self.naive_recompute_tokens} tokens")
        print(f"  CacheBlend recompute    : {self.blend_recompute_tokens} / {self.blend_total_tokens} tokens "
              f"({self.blend_recompute_tokens / self.blend_total_tokens:.1%})")
        print(f"  speedup                 : {blend_speedup:.2f}x")


def run_contention_benchmark(n_requests: int = 8) -> tuple[float, float]:
    in_process = run_in_process(n_requests)
    disaggregated = run_disaggregated(n_requests)
    return in_process.wall_time_s, disaggregated.wall_time_s


def run_tier_benchmark() -> tuple[float, float]:
    """Cache a prompt's blocks only on SSD (as if evicted from GPU/CPU
    under memory pressure), then compare sequential vs. parallel tier
    lookup for serving a request that needs them."""
    chunks = [f"chunk-{i}" for i in range(6)]

    single = InferenceEngine(parallel_tiers=False)
    single.warm("p1", chunks, tier=Tier.SSD)
    single_result = single.serve("p1", chunks)

    multi = InferenceEngine(parallel_tiers=True)
    multi.warm("p1", chunks, tier=Tier.SSD)
    multi_result = multi.serve("p1", chunks)

    return single_result.ttft_s, multi_result.ttft_s


def run_blend_benchmark() -> tuple[int, int, int]:
    doc_a = [f"a-tok-{i}" for i in range(200)]
    doc_b = [f"b-tok-{i}" for i in range(200)]
    result = blend([doc_a, doc_b])
    return result.naive_recomputed_tokens, result.recomputed_tokens, result.total_tokens


def run_all() -> BenchmarkReport:
    in_process_s, disaggregated_s = run_contention_benchmark()
    single_ttft, multi_ttft = run_tier_benchmark()
    naive_tokens, blend_tokens, total_tokens = run_blend_benchmark()
    return BenchmarkReport(
        contention_in_process_s=in_process_s,
        contention_disaggregated_s=disaggregated_s,
        single_tier_ttft_s=single_ttft,
        multi_tier_ttft_s=multi_ttft,
        naive_recompute_tokens=naive_tokens,
        blend_recompute_tokens=blend_tokens,
        blend_total_tokens=total_tokens,
    )


if __name__ == "__main__":
    run_all().print_summary()
