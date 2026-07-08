"""Multi-tier KV block storage.

Models the storage hierarchy a production KV-cache manager streams from:
GPU HBM, host CPU RAM, local SSD, and a remote object store. Each tier has
a different simulated per-block latency. A block that has been evicted
from GPU memory but still lives on CPU/SSD/remote can still be served --
just slower -- instead of forcing a full recompute.

``MultiTierBlockStore.lookup`` checks every tier "simultaneously" (here:
concurrently, via a thread pool) and returns the fastest hit, mirroring
the "multi-tier parallel loading" behavior described for disaggregated
KV-cache managers: don't check tiers one at a time (GPU, then CPU, then
SSD, ...) -- race them and take whichever answers first.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Tier(Enum):
    GPU = "gpu"
    CPU = "cpu"
    SSD = "ssd"
    REMOTE = "remote"


# Simulated per-block round-trip latency for each tier, in seconds.
# Numbers are illustrative (relative ordering is what matters), scaled
# down so the demo runs fast; see README for the real-world analogues.
TIER_LATENCY_S = {
    Tier.GPU: 0.0005,
    Tier.CPU: 0.003,
    Tier.SSD: 0.015,
    Tier.REMOTE: 0.060,
}


@dataclass
class LookupResult:
    block_id: str
    hit: bool
    tier: Optional[Tier]
    latency_s: float


@dataclass
class MultiTierBlockStore:
    """A KV block store spanning GPU/CPU/SSD/remote tiers.

    Blocks are keyed by an opaque ``block_id`` (in practice a hash of the
    token sequence up to that point -- see ``PrefixCache``). A block may
    live in more than one tier at once (e.g. a hot block kept on GPU *and*
    backed up to CPU).
    """

    _tiers: dict = field(default_factory=lambda: {t: {} for t in Tier})
    parallel: bool = True

    def put(self, block_id: str, data: bytes, tier: Tier = Tier.GPU) -> None:
        self._tiers[tier][block_id] = data

    def evict(self, block_id: str, tier: Tier) -> None:
        self._tiers[tier].pop(block_id, None)

    def _check_tier(self, block_id: str, tier: Tier) -> LookupResult:
        time.sleep(TIER_LATENCY_S[tier])
        hit = block_id in self._tiers[tier]
        return LookupResult(block_id, hit, tier if hit else None, TIER_LATENCY_S[tier])

    def lookup(self, block_id: str) -> LookupResult:
        """Find ``block_id`` in the fastest tier that has it.

        When ``parallel`` is True, all tiers are probed concurrently and
        the first tier to answer *with a hit* wins -- total latency is
        bounded by the fastest tier holding the block, not the sum (or
        max) of every tier checked. When False, tiers are probed
        sequentially GPU -> CPU -> SSD -> REMOTE, which is what a naive
        single-threaded cache manager does.
        """
        order = [Tier.GPU, Tier.CPU, Tier.SSD, Tier.REMOTE]

        if not self.parallel:
            elapsed = 0.0
            for tier in order:
                r = self._check_tier(block_id, tier)
                elapsed += r.latency_s
                if r.hit:
                    return LookupResult(block_id, True, tier, elapsed)
            return LookupResult(block_id, False, None, elapsed)

        pool = ThreadPoolExecutor(max_workers=len(order))
        try:
            futures = {pool.submit(self._check_tier, block_id, t): t for t in order}
            start = time.monotonic()
            hit: Optional[LookupResult] = None
            for fut in as_completed(futures):
                r = fut.result()
                if r.hit:
                    # Race semantics: stop as soon as any tier reports a
                    # hit -- do not wait for slower tiers that would only
                    # confirm what we already know.
                    hit = r
                    break
            elapsed = time.monotonic() - start
            if hit is not None:
                return LookupResult(block_id, True, hit.tier, elapsed)
            return LookupResult(block_id, False, None, elapsed)
        finally:
            # Best-effort: don't block on straggler tier probes that are
            # no longer needed once we have (or ruled out) a hit.
            pool.shutdown(wait=False, cancel_futures=True)

    def contains(self, block_id: str) -> bool:
        return any(block_id in blocks for blocks in self._tiers.values())
