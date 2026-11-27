"""Tests for RRF math, BM25 pre-filtering, glossary rewrite, and Act-Niyamawali linking."""

from legal_rag.indexing.bm25 import BM25Index
from legal_rag.linking.act_niyamawali import link_acts_and_rules
from legal_rag.retrieval.hybrid import reciprocal_rank_fusion
from legal_rag.retrieval.query_rewrite import rewrite_query


def test_rrf_fusion_ranking() -> None:
    list_dense = [
        ("c1", 0.9, {"chunk_id": "c1"}),
        ("c2", 0.8, {"chunk_id": "c2"}),
    ]
    list_bm25 = [
        ("c2", 8.0, {"chunk_id": "c2"}),
        ("c3", 6.0, {"chunk_id": "c3"}),
    ]
    fused = reciprocal_rank_fusion([list_dense, list_bm25], k=60)
    # c2 appears in both (rank 2 + rank 1) -> highest RRF score
    assert fused[0]["chunk_id"] == "c2"
    expected_c2 = 1 / 62 + 1 / 61
    assert abs(fused[0]["rrf_score"] - expected_c2) < 1e-9


def test_bm25_filters_before_scoring() -> None:
    chunks = [
        {"chunk_id": "a", "year_bs": "2080", "bench_type": "संयुक्त इजलास", "text": "अन्तरिम आदेश जारी"},
        {"chunk_id": "b", "year_bs": "2079", "bench_type": "एकल इजलास", "text": "अन्तरिम आदेश जारी अन्तरिम आदेश"},
    ]
    idx = BM25Index(chunks)
    hits = idx.search("अन्तरिम आदेश", filters={"year_bs": "2080"})
    assert len(hits) == 1
    assert hits[0][0]["chunk_id"] == "a"


def test_glossary_fallback_without_gemini(tmp_path) -> None:
    from legal_rag.config import Settings

    settings = Settings(data_dir=tmp_path)
    res = rewrite_query("कसैले मलाई ठगी गर्‍यो के गर्ने?", gemini=None, settings=settings, use_llm=False)
    assert res["used_glossary"] is True
    assert any("ठगी" in c for c in res["legal_concepts"])


def test_act_niyamawali_linking() -> None:
    edges = link_acts_and_rules()
    assert len(edges) >= 4
    methods = {e["method"] for e in edges}
    assert "structural_enabling_clause" in methods
