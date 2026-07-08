from cache.block_store import MultiTierBlockStore, Tier
from cache.prefix_cache import PrefixCache


def test_full_hit_on_identical_prompt():
    cache = PrefixCache()
    chunks = ["a", "b", "c"]
    cache.store_prompt(chunks)
    stats = cache.lookup_prompt(chunks)
    assert stats.hit_chunks == 3
    assert stats.hit_rate == 1.0


def test_reorder_causes_full_miss():
    cache = PrefixCache()
    doc_a = ["A1", "A2"]
    doc_b = ["B1", "B2"]
    cache.store_prompt(doc_a + doc_b)
    stats = cache.lookup_prompt(doc_b + doc_a)
    assert stats.hit_chunks == 0


def test_multi_doc_not_covered_by_individual_caches():
    cache = PrefixCache()
    doc_a = ["A1", "A2"]
    doc_b = ["B1", "B2"]
    cache.store_prompt(doc_a)
    cache.store_prompt(doc_b)
    stats = cache.lookup_prompt(doc_a + doc_b)
    # only the doc_a prefix hits; doc_b appended breaks the chain
    assert stats.hit_chunks == 2
    assert stats.total_chunks == 4


def test_partial_history_growth_hits_stable_prefix():
    cache = PrefixCache()
    history = ["t1", "t2", "t3"]
    cache.store_prompt(history)
    stats = cache.lookup_prompt(history + ["t4"])
    assert stats.hit_chunks == 3


def test_multi_tier_store_hits_across_tiers():
    store = MultiTierBlockStore()
    store.put("blk1", b"data", tier=Tier.SSD)
    result = store.lookup("blk1")
    assert result.hit
    assert result.tier == Tier.SSD


def test_multi_tier_store_miss():
    store = MultiTierBlockStore()
    result = store.lookup("nonexistent")
    assert not result.hit
    assert result.tier is None
