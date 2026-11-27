"""Smoke tests for FastAPI /health and /api/v1/verdicts/search with in-memory Qdrant & mock embedder."""

import json

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from legal_rag.api.main import AppState, create_app
from legal_rag.chunking.prakaran_chunker import chunk_verdict_document
from legal_rag.config import Settings
from legal_rag.indexing.bm25 import BM25Index
from legal_rag.indexing.embedder import HashMockEmbedder
from legal_rag.indexing.qdrant_store import QdrantVerdictStore
from legal_rag.retrieval.hybrid import HybridRetriever


def test_search_api_end_to_end_smoke(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path)
    settings.ensure_dirs()

    doc = {
        "doc_id": "nkp-smoke001",
        "source": {"url": "https://nkp.gov.np/smoke.pdf", "page_count": 2},
        "metadata": {
            "case_type": "उत्प्रेषण",
            "case_numbers": [{"raw": "०७९-WO-१२३४", "norm": "079-WO-1234"}],
            "decision_date_bs": {"raw": "२०८०।०५।१२", "year": 2080, "month": 5, "day": 12, "norm": "2080-05-12"},
            "year_bs": "2080",
            "bench": {"bench_type": "संयुक्त इजलास", "judges": ["न्यायाधीश क", "न्यायाधीश ख"]},
            "court": "सर्वोच्च अदालत",
        },
        "litigants": {"plaintiff_applicant": ["रामबहादुर"], "defendant_respondent": ["नेपाल सरकार"]},
        "content": {"facts": "निवेदकले अन्तरिम आदेश माग गरी रिट निवेदन दर्ता गरेको तथ्य ।"},
        "paragraphs": [
            {
                "no": 5,
                "text": "अन्तरिम आदेश जारी हुनका लागि प्रथम दृष्ट्या मुद्दा, सुविधा र सन्तुलन तथा अपूरणीय क्षति तीन आधार विद्यमान हुनुपर्छ ।",
                "page_start": 4,
                "page_end": 4,
                "section": "holding",
            }
        ],
        "citations": {"acts": [{"name": "सर्वोच्च अदालत नियमावली, २०७४", "sections": []}], "rules": [], "precedents": []},
        "extraction": {"confidence": 0.95, "validation_status": "passed"},
    }
    (settings.processed_dir / "nkp-smoke001.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    chunks = chunk_verdict_document(doc, settings=settings)
    embedder = HashMockEmbedder(dim=128)
    vectors = embedder.embed_documents([c["embedded_text"] for c in chunks])

    qdrant = QdrantVerdictStore(settings=settings, client=QdrantClient(":memory:"))
    # Verify vector dimension mismatch triggers clean collection recreation
    qdrant.ensure_collection(vector_dim=64)
    qdrant.upsert_chunks(chunks, vectors)
    bm25 = BM25Index(chunks)
    retriever = HybridRetriever(
        embedder=embedder,
        qdrant_store=qdrant,
        bm25_index=bm25,
        gemini_client=None,
        settings=settings,
    )

    app = create_app(
        settings=settings,
        custom_state=AppState(settings=settings, retriever=retriever, qdrant=qdrant, bm25=bm25),
    )

    with TestClient(app) as client:
        ui = client.get("/")
        assert ui.status_code == 200
        assert "Nepali Legal RAG" in ui.text

        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"
        assert h.json()["indexed_chunks"] == len(chunks)

        resp = client.post(
            "/api/v1/verdicts/search",
            json={
                "query": "अन्तरिम आदेश जारी हुने आधार र शर्तहरू के के हुन्?",
                "top_k": 5,
                "filters": {"year_bs": "2080", "bench_type": "संयुक्त इजलास"},
                "use_hybrid": True,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["query_interpretation"]["used_glossary"] is True
        assert len(body["results"]) >= 1
        top = body["results"][0]
        assert top["citation"]["doc_id"] == "nkp-smoke001"
        assert top["case"]["decision_date_bs"] == "2080-05-12"

        chat = client.post(
            "/api/v1/verdicts/chat",
            json={
                "query": "अन्तरिम आदेश जारी हुने आधार के हुन्?",
                "top_k": 3,
                "use_hybrid": True,
            },
        )
        assert chat.status_code == 200
        chat_body = chat.json()
        assert chat_body["answer"]
        assert chat_body["answer_source"] == "extractive_fallback"
        assert len(chat_body["results"]) >= 1

        verdicts = client.get("/api/v1/verdicts")
        assert verdicts.status_code == 200
        assert len(verdicts.json()["documents"]) == 1

        assert client.get("/api/v1/errors").status_code == 200
        assert client.get("/api/v1/links").status_code == 200
        assert client.get("/api/v1/review-queue").status_code == 200

        # Invalid top_k returns 422
        bad = client.post("/api/v1/verdicts/search", json={"query": "अन्तरिम आदेश", "top_k": 100})
        assert bad.status_code == 422
