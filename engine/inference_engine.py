"""A toy inference engine that only knows about block ids.

Ties ``PrefixCache`` + ``MultiTierBlockStore`` together to simulate
serving a batch of requests and measuring a simplified "time to first
token" (TTFT): the time spent resolving the request's prefix against the
cache (parallel multi-tier lookup) before generation can begin.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from cache.block_store import MultiTierBlockStore, Tier
from cache.prefix_cache import PrefixCache


@dataclass
class RequestResult:
    prompt_id: str
    hit_chunks: int
    total_chunks: int
    ttft_s: float


class InferenceEngine:
    def __init__(self, parallel_tiers: bool = True):
        self.store = MultiTierBlockStore(parallel=parallel_tiers)
        self.prefix_cache = PrefixCache(store=self.store)

    def warm(self, prompt_id: str, chunks: List[str], tier: Tier = Tier.GPU) -> None:
        self.prefix_cache.store_prompt(chunks, tier=tier)

    def serve(self, prompt_id: str, chunks: List[str]) -> RequestResult:
        hashes = self.prefix_cache._hash_chain(chunks)  # noqa: SLF001 (internal reuse within package)
        ttft = 0.0
        hit_chunks = 0
        for h in hashes:
            result = self.store.lookup(h)
            ttft += result.latency_s
            if result.hit:
                hit_chunks += 1
            else:
                break
        return RequestResult(prompt_id=prompt_id, hit_chunks=hit_chunks, total_chunks=len(chunks), ttft_s=ttft)
