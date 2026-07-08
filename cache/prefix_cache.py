"""Exact-prefix KV cache with hash-chained block ids.

This models standard "prompt caching" the way providers like Anthropic
describe it: a prompt is split into fixed-size chunks, and each chunk is
keyed by a hash of *everything before and including it* (a hash chain /
radix trie), so cache hits require an exact, contiguous, byte-for-byte
prefix match. That single design choice is what causes the three failure
modes this module demonstrates:

1. Multi-document RAG -- caching doc A alone and doc B alone doesn't help
   a query that needs both, because "A+B" is a different prefix than "A"
   or "B".
2. Document reordering -- "A then B" and "B then A" are different token
   sequences, so the same documents in a different order is a full miss.
3. Growing conversation history -- once new turns are appended, only the
   stable leading prefix still matches; everything after the first change
   is recomputed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import List

from .block_store import MultiTierBlockStore, Tier


def _chunk_hash(prior_hash: str, chunk: str) -> str:
    """Hash chain: H(i) = hash(H(i-1) + chunk_i). Mirrors how a radix/prefix
    trie derives a block id from the full path down to that node."""
    h = hashlib.sha256((prior_hash + "|" + chunk).encode("utf-8"))
    return h.hexdigest()[:16]


@dataclass
class PrefixCacheStats:
    total_chunks: int = 0
    hit_chunks: int = 0

    @property
    def hit_rate(self) -> float:
        return self.hit_chunks / self.total_chunks if self.total_chunks else 0.0


@dataclass
class PrefixCache:
    """Chunk-level exact-prefix cache backed by a :class:`MultiTierBlockStore`."""

    store: MultiTierBlockStore = field(default_factory=MultiTierBlockStore)

    def _hash_chain(self, chunks: List[str]) -> List[str]:
        hashes = []
        prior = "root"
        for c in chunks:
            prior = _chunk_hash(prior, c)
            hashes.append(prior)
        return hashes

    def store_prompt(self, chunks: List[str], tier: Tier = Tier.GPU) -> List[str]:
        """Compute and cache KV blocks for every prefix of ``chunks``."""
        hashes = self._hash_chain(chunks)
        for h in hashes:
            self.store.put(h, data=b"kv-block", tier=tier)
        return hashes

    def lookup_prompt(self, chunks: List[str]) -> PrefixCacheStats:
        """Walk the hash chain for ``chunks`` and count how many *leading*
        blocks hit before the first miss (exact-prefix semantics: a miss
        at position i invalidates everything after it too, since a real
        cache manager cannot skip ahead without recomputing the KV state
        that feeds later positions)."""
        hashes = self._hash_chain(chunks)
        stats = PrefixCacheStats(total_chunks=len(chunks))
        for h in hashes:
            if self.store.contains(h):
                stats.hit_chunks += 1
            else:
                break
        return stats
