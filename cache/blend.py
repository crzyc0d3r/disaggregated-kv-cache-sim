"""CacheBlend-style selective recomputation for multi-document prefixes.

Naive prefix caching treats "doc A + doc B" as a brand-new sequence with
zero relationship to independently-cached "doc A" and "doc B" -- a single
new document forces recomputing the KV state for *every* token, even
though most tokens in a transformer mostly attend to nearby, local
context and don't actually need cross-document information.

CacheBlend (Yang et al., EuroSys 2025 Best Paper) exploits that: reuse
the independently-computed KV cache for each document as-is, then
identify the small subset of tokens whose attention output would
meaningfully change once *both* documents are visible together, and only
recompute those. This module simulates that selection step and reports
the resulting recompute fraction and speedup versus full recomputation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import List


@dataclass
class BlendResult:
    total_tokens: int
    recomputed_tokens: int
    naive_recomputed_tokens: int

    @property
    def recompute_fraction(self) -> float:
        return self.recomputed_tokens / self.total_tokens if self.total_tokens else 0.0

    @property
    def speedup_vs_naive(self) -> float:
        if self.recomputed_tokens == 0:
            return float("inf")
        return self.naive_recomputed_tokens / self.recomputed_tokens


def _is_cross_document_token(token: str, cross_doc_ratio_seed: str) -> bool:
    """Deterministically decide whether a token needs cross-document
    attention recomputation.

    Real cross-attention relevance requires running the model; here we
    approximate "a token has a strong cross-document dependency" with a
    stable hash-based sample so the demo is deterministic and dependency
    free, while still producing a small (not all, not none) recompute
    set -- matching the paper's empirical observation that this set is
    small in practice.
    """
    h = hashlib.sha256((cross_doc_ratio_seed + token).encode()).hexdigest()
    # Roughly ~12% of tokens are treated as cross-document-relevant.
    return int(h[:2], 16) < 30


def blend(documents: List[List[str]], seed: str = "cacheblend-demo") -> BlendResult:
    """Combine independently-cached ``documents`` (each a list of tokens)
    into one context, recomputing only the tokens that need cross-document
    attention instead of the whole concatenated sequence.
    """
    all_tokens = [tok for doc in documents for tok in doc]
    total = len(all_tokens)

    if len(documents) < 2:
        # A single document has nothing to "blend" -- it's already a
        # valid cached prefix on its own.
        return BlendResult(total_tokens=total, recomputed_tokens=0, naive_recomputed_tokens=0)

    recomputed = sum(1 for tok in all_tokens if _is_cross_document_token(tok, seed))
    # A naive cache manager treats the concatenation as an entirely new
    # sequence and recomputes every token.
    return BlendResult(total_tokens=total, recomputed_tokens=recomputed, naive_recomputed_tokens=total)
