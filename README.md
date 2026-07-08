# disaggregated-kv-cache-sim

A dependency-free simulation of why production LLM-serving KV caches are
moving from "a library bolted onto the inference engine" to "a separate
process the engine talks to over tiny control messages" -- and of the two
specific techniques that separation unlocks: parallel multi-tier lookup,
and CacheBlend-style selective recomputation for multi-document prompts.

## Why

Standard prompt/prefix caching only helps when a new request's prompt is
a byte-for-byte prefix of something already cached. That single
constraint causes three very common failures:

- **Multi-document RAG** -- caching document A and document B separately
  doesn't help a query that needs both; "A+B" is a different sequence
  than either one alone.
- **Document reordering** -- the same documents in a different order
  produce a different hash chain, so it's a full cache miss even though
  the content is identical.
- **Growing conversation history** -- editing or inserting content
  anywhere before the tail invalidates every cached block after that
  point, even for turns whose own content didn't change.

Separately, running the cache manager *inside* the inference engine's
process means cache I/O (moving KV tensors between GPU/CPU/SSD/remote
storage) and inference compute (attention, matmuls) compete for the same
thread/resources and can't overlap -- so heavier caching can actually
slow inference down.

This project reimplements the three ideas that address these problems,
as small, testable, from-scratch simulations:

1. **`cache/process.py`** -- an in-process cache manager (cache I/O and
   compute serialized on one thread) vs. a disaggregated one (cache I/O
   runs on a separate worker "process", the engine only exchanges block-id
   control messages with it and keeps computing concurrently).
2. **`cache/block_store.py`** -- a multi-tier block store (GPU/CPU/SSD/
   remote, each with different simulated latency) with parallel lookup
   across all tiers at once, instead of checking them one at a time.
3. **`cache/blend.py`** -- a CacheBlend-style selective recompute step for
   combining independently-cached documents: instead of recomputing an
   entire concatenated sequence, only the small subset of tokens with
   real cross-document attention dependencies gets recomputed.

This is a from-scratch, dependency-free reimplementation built to
understand and demo those architectural ideas concretely. It is not
affiliated with, and much smaller in scope than, the production project
it takes inspiration from:

- [lmcache/lmcache](https://github.com/lmcache/lmcache) -- the open-source
  disaggregated KV-cache manager (vLLM/SGLang/TensorRT-LLM integration,
  GPU-to-GPU zero-copy sharing, Kubernetes operator, Prometheus metrics)
  this project's architecture is based on.
- CacheBlend (Yang et al., EuroSys 2025 Best Paper) -- the selective
  cross-document recomputation technique `cache/blend.py` simulates.

## How it works

```mermaid
flowchart LR
    subgraph Engine["engine/inference_engine.py — inference engine"]
        A[serve request]
    end

    subgraph Cache["cache process (simulated via cache/process.py)"]
        B[PrefixCache<br/>hash-chain lookup]
        C[MultiTierBlockStore<br/>parallel GPU/CPU/SSD/remote probe]
        D[blend.py<br/>CacheBlend selective recompute]
    end

    A -- "block-id control message only" --> B
    B --> C
    C -- "hit: fastest tier wins" --> A
    C -- "miss beyond prefix" --> D
    D -- "recompute small cross-doc subset" --> A

    E[bench/benchmark.py] -.exercises.-> A
    E -.exercises.-> C
    E -.exercises.-> D
```

## Code map

| Path | Responsibility |
|---|---|
| `cache/block_store.py` | `MultiTierBlockStore`: GPU/CPU/SSD/remote tiers with per-tier simulated latency; `lookup()` probes all tiers concurrently (or sequentially, for comparison) and returns the fastest hit. |
| `cache/prefix_cache.py` | `PrefixCache`: hash-chains prompt chunks into block ids (radix-trie-style exact-prefix semantics) and reports how many leading chunks hit before the first miss. |
| `cache/blend.py` | `blend()`: CacheBlend-style combination of independently-cached documents -- deterministically selects the small cross-document-relevant token subset to recompute, instead of the whole sequence. |
| `cache/process.py` | `run_in_process()` vs `run_disaggregated()`: simulates cache I/O sharing a thread with compute (contention) vs. running on a separate worker communicating only via a control queue (no contention). |
| `engine/inference_engine.py` | `InferenceEngine`: wires `PrefixCache` + `MultiTierBlockStore` together to "serve" a request and measure a simplified time-to-first-token. |
| `bench/benchmark.py` | Three head-to-head benchmarks: contention (in-process vs. disaggregated), tier lookup (sequential vs. parallel), and recompute (naive vs. CacheBlend). Prints a summary table. |
| `cli.py` | Entry point: `python cli.py demo` walks through the three prefix-cache failure modes; `python cli.py benchmark` runs the benchmark suite. |
| `tests/` | Unit tests for prefix-cache hit/miss semantics, multi-tier lookup, blend recompute fractions, and the contention benchmark. |

## Run it

```bash
pip install -r requirements.txt

# Walk through why exact-prefix caching fails for RAG / reordering / history growth
python cli.py demo

# Run the three architectural benchmarks (contention, multi-tier, CacheBlend)
python cli.py benchmark

# Run the test suite
pytest
```

All latencies are simulated (`time.sleep` on illustrative constants) so
the whole thing runs in well under a second and needs no GPU, no model
weights, and no API key. The point is the *relative* behavior -- parallel
beats sequential, disaggregated beats contended, selective beats naive --
not the absolute numbers.
