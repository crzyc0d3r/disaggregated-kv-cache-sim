from cache.blend import blend


def test_single_document_needs_no_recompute():
    result = blend([[f"tok-{i}" for i in range(50)]])
    assert result.recomputed_tokens == 0
    assert result.total_tokens == 50


def test_two_documents_recompute_fraction_below_naive():
    doc_a = [f"a-{i}" for i in range(200)]
    doc_b = [f"b-{i}" for i in range(200)]
    result = blend([doc_a, doc_b])
    assert result.total_tokens == 400
    assert result.naive_recomputed_tokens == 400
    # CacheBlend should recompute meaningfully fewer tokens than a full
    # naive recompute -- that's the entire point of the technique.
    assert 0 < result.recomputed_tokens < result.naive_recomputed_tokens
    assert result.speedup_vs_naive > 1.0


def test_blend_is_deterministic():
    doc_a = [f"a-{i}" for i in range(50)]
    doc_b = [f"b-{i}" for i in range(50)]
    r1 = blend([doc_a, doc_b], seed="fixed-seed")
    r2 = blend([doc_a, doc_b], seed="fixed-seed")
    assert r1.recomputed_tokens == r2.recomputed_tokens
