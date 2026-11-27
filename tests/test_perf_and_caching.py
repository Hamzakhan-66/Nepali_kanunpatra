"""Tests for query-rewrite bypass, timeout fallback, response/embed caching, and incremental ingest."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from legal_rag.api.main import AppState, create_app
from legal_rag.chunking.prakaran_chunker import chunk_verdict_document
from legal_rag.config import Settings
from legal_rag.indexing.bm25 import BM25Index
from legal_rag.indexing.embedder import HashMockEmbedder
from legal_rag.indexing.qdrant_store import QdrantVerdictStore
from legal_rag.pipeline import run_pipeline
from legal_rag.retrieval.hybrid import HybridRetriever
from legal_rag.retrieval.query_rewrite import clear_rewrite_memory_cache, rewrite_query


def _make_sample_doc(doc_id: str = "nkp-perf01") -> dict:
    return {
        "doc_id": doc_id,
        "source": {"url": "https://nkp.gov.np/perf.pdf", "page_count": 1},
        "metadata": {
            "case_type": "उत्प्रेषण",
            "case_numbers": [{"raw": "०७९-WO-१२३४", "norm": "079-WO-1234"}],
            "decision_date_bs": {
                "raw": "२०८०।०५।१२",
                "year": 2080,
                "month": 5,
                "day": 12,
                "norm": "2080-05-12",
            },
            "year_bs": "2080",
            "bench": {"bench_type": "संयुक्त इजलास", "judges": ["न्यायाधीश क", "न्यायाधीश ख"]},
            "court": "सर्वोच्च अदालत",
        },
        "litigants": {"plaintiff_applicant": ["रामबहादुर"], "defendant_respondent": ["नेपाल सरकार"]},
        "content": {"facts": "निवेदकले अन्तरिम आदेश माग गरी रिट निवेदन दर्ता गरेको संक्षिप्त तथ्य ।"},
        "paragraphs": [
            {
                "no": 4,
                "text": "अन्तरिम आदेश जारी हुनका लागि प्रथम दृष्ट्या मुद्दा, सुविधा र सन्तुलन तथा अपूरणीय क्षति विद्यमान हुनुपर्छ ।",
                "page_start": 2,
                "page_end": 2,
                "section": "holding",
            }
        ],
        "citations": {"acts": [{"name": "प्रमाण ऐन, २०३१", "sections": ["१०"]}], "rules": [], "precedents": []},
        "extraction": {"confidence": 0.95, "validation_status": "passed"},
    }


def test_rewrite_skips_llm_for_precise_and_glossary_queries(tmp_path) -> None:
    clear_rewrite_memory_cache()
    settings = Settings(data_dir=tmp_path)
    settings.ensure_dirs()

    mock_gemini = MagicMock()
    mock_gemini.is_configured = True

    # Precise legal query (contains ऐन / दफा / मुद्दा markers)
    precise = rewrite_query(
        "प्रमाण ऐन २०३१ दफा १० अनुसार सहमति कागजको मान्यता",
        gemini=mock_gemini,
        settings=settings,
        use_llm=True,
    )
    assert precise["used_llm"] is False

    # Glossary lay query ("कसैले मलाई ठगी गर्‍यो")
    glossary_q = rewrite_query(
        "कसैले मलाई ठगी गर्‍यो के गर्ने?",
        gemini=mock_gemini,
        settings=settings,
        use_llm=True,
    )
    assert glossary_q["used_glossary"] is True
    assert glossary_q["used_llm"] is False

    mock_gemini.generate_text.assert_not_called()


def test_rewrite_timeout_falls_back_to_original_query_results(tmp_path) -> None:
    clear_rewrite_memory_cache()
    settings = Settings(data_dir=tmp_path, rewrite_timeout_s=0.15)
    settings.ensure_dirs()
    doc = _make_sample_doc()
    (settings.processed_dir / f"{doc['doc_id']}.json").write_text(
        json.dumps(doc, ensure_ascii=False), encoding="utf-8"
    )
    chunks = chunk_verdict_document(doc, settings=settings)
    embedder = HashMockEmbedder(dim=128)
    vectors = embedder.embed_documents([c["embedded_text"] for c in chunks])
    qdrant = QdrantVerdictStore(settings=settings, client=QdrantClient(":memory:"))
    qdrant.upsert_chunks(chunks, vectors)
    bm25 = BM25Index(chunks)

    slow_gemini = MagicMock()
    slow_gemini.is_configured = True

    def _slow_generate(**kwargs):
        time.sleep(0.5)
        return SimpleNamespace(text='{"formal_query": "delayed"}')

    slow_gemini.generate_text.side_effect = _slow_generate

    retriever = HybridRetriever(
        embedder=embedder,
        qdrant_store=qdrant,
        bm25_index=bm25,
        gemini_client=slow_gemini,
        settings=settings,
    )
    try:
        t0 = time.perf_counter()
        res = retriever.search("बिरामी मान्छेलाई सहीछाप गराएको कागज मान्य हुन्छ?", top_k=3)
        elapsed = time.perf_counter() - t0
    finally:
        retriever.close()

    # Bound around rewrite_timeout_s (0.15s) rather than waiting full 0.5s
    assert elapsed < 0.45
    assert res["results"]
    assert res["results"][0]["citation"]["doc_id"] == "nkp-perf01"


def test_cache_hit_returns_identical_results_with_zero_gemini_calls(tmp_path) -> None:
    clear_rewrite_memory_cache()
    settings = Settings(data_dir=tmp_path)
    settings.ensure_dirs()
    doc = _make_sample_doc()
    (settings.processed_dir / f"{doc['doc_id']}.json").write_text(
        json.dumps(doc, ensure_ascii=False), encoding="utf-8"
    )
    chunks = chunk_verdict_document(doc, settings=settings)
    embedder = HashMockEmbedder(dim=128)
    vectors = embedder.embed_documents([c["embedded_text"] for c in chunks])
    qdrant = QdrantVerdictStore(settings=settings, client=QdrantClient(":memory:"))
    qdrant.upsert_chunks(chunks, vectors)
    bm25 = BM25Index(chunks)

    mock_gemini = MagicMock()
    mock_gemini.is_configured = True
    mock_gemini.generate_text.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "formal_query": "अन्तरिम आदेश जारी हुने अवस्था",
                "legal_concepts": ["अन्तरिम आदेश"],
                "candidate_acts": ["सर्वोच्च अदालत नियमावली"],
                "keywords": ["सुविधा", "सन्तुलन"],
            },
            ensure_ascii=False,
        )
    )

    retriever = HybridRetriever(
        embedder=embedder,
        qdrant_store=qdrant,
        bm25_index=bm25,
        gemini_client=mock_gemini,
        settings=settings,
    )
    app = create_app(
        settings=settings,
        custom_state=AppState(settings=settings, retriever=retriever, qdrant=qdrant, bm25=bm25, gemini=mock_gemini),
    )

    with TestClient(app) as client:
        # First vague non-glossary query triggers 1 Gemini rewrite call
        q = "कार्यालयले सुचना नदिई हटाए के गर्ने?"
        r1 = client.post("/api/v1/verdicts/search", json={"query": q, "top_k": 3})
        assert r1.status_code == 200
        assert mock_gemini.generate_text.call_count == 1

        # Second identical request hits TTL response cache with zero additional Gemini calls
        mock_gemini.generate_text.reset_mock()
        r2 = client.post("/api/v1/verdicts/search", json={"query": q, "top_k": 3})
        assert r2.status_code == 200
        assert r2.json() == r1.json()
        mock_gemini.generate_text.assert_not_called()


def test_incremental_ingest_skips_unchanged_docs(tmp_path) -> None:
    import pymupdf

    settings = Settings(
        data_dir=tmp_path,
        gemini_api_key="",
        qdrant_local_path=str(tmp_path / "qdrant_local"),
    )
    settings.ensure_dirs()
    pdf_file = settings.raw_dir / "sample.pdf"
    pdf_doc = pymupdf.open()
    pdf_doc.new_page()
    pdf_doc.save(str(pdf_file))
    pdf_doc.close()

    doc = _make_sample_doc("nkp-inc01")

    fake_src = SimpleNamespace(
        doc_id="nkp-inc01",
        source_url="https://nkp.gov.np/sample.pdf",
        pdf_path=str(pdf_file),
        downloaded_at="2026-01-01T00:00:00Z",
        sha256="abc123deadbeef",
        page_count=1,
    )

    extract_mock = MagicMock(return_value=[])
    ocr_mock = MagicMock(return_value=[])
    build_mock = MagicMock(return_value=doc)
    remediate_mock = MagicMock(return_value=(doc, []))

    with (
        patch("legal_rag.pipeline.scrape_nkp_pdfs", return_value=[fake_src]),
        patch("legal_rag.pipeline.extract_pdf_pages", extract_mock),
        patch("legal_rag.pipeline.ocr_document", ocr_mock),
        patch("legal_rag.pipeline.build_processed_document", build_mock),
        patch("legal_rag.pipeline.run_remediation_ladder", remediate_mock),
    ):
        first = run_pipeline(settings=settings, allow_mock_embedder=True)
        assert first["skipped_unchanged"] == 0
        assert extract_mock.call_count == 1
        assert settings.pipeline_state_path.exists()

        extract_mock.reset_mock()
        ocr_mock.reset_mock()
        second = run_pipeline(settings=settings, allow_mock_embedder=True)
        assert second["skipped_unchanged"] == 1
        assert second.get("skipped_index") is True
        extract_mock.assert_not_called()
        ocr_mock.assert_not_called()
