"""FastAPI search service for Nepali Legal RAG."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from legal_rag.api.schemas import HealthResponse, SearchRequest, SearchResponse
from legal_rag.config import Settings, get_settings
from legal_rag.gemini_client import GeminiClient
from legal_rag.indexing.bm25 import BM25Index
from legal_rag.indexing.embedder import BaseEmbedder, GeminiEmbedder, HashMockEmbedder
from legal_rag.indexing.qdrant_store import QdrantVerdictStore
from legal_rag.logging_setup import setup_logging
from legal_rag.retrieval.hybrid import HybridRetriever

logger = logging.getLogger(__name__)

SEARCH_REQUESTS_TOTAL = Counter(
    "legal_rag_search_requests_total",
    "Total search requests handled",
    ["use_hybrid"],
)
SEARCH_LATENCY_SECONDS = Histogram(
    "legal_rag_search_latency_seconds",
    "Search request latency in seconds",
)


class AppState:
    def __init__(
        self,
        settings: Settings,
        retriever: HybridRetriever,
        qdrant: QdrantVerdictStore,
        bm25: BM25Index,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.qdrant = qdrant
        self.bm25 = bm25


def _build_default_state(settings: Settings) -> AppState:
    gemini = GeminiClient(settings=settings)
    embedder: BaseEmbedder
    if gemini.is_configured:
        embedder = GeminiEmbedder(gemini_client=gemini, settings=settings)
    else:
        logger.warning(
            "GEMINI_API_KEY not configured; API starting with HashMockEmbedder fallback."
        )
        embedder = HashMockEmbedder(dim=128)

    qdrant = QdrantVerdictStore(settings=settings)
    bm25 = BM25Index.load(settings.bm25_path)
    retriever = HybridRetriever(
        embedder=embedder,
        qdrant_store=qdrant,
        bm25_index=bm25,
        gemini_client=gemini,
        settings=settings,
    )
    return AppState(settings=settings, retriever=retriever, qdrant=qdrant, bm25=bm25)


def create_app(
    settings: Optional[Settings] = None,
    custom_state: Optional[AppState] = None,
) -> FastAPI:
    """Create FastAPI application instance with optional injected state for testing."""
    setup_logging((settings or get_settings()).log_level)

    @asynccontextmanager
    async def lifespan(app_inst: FastAPI):
        if custom_state is not None:
            app_inst.state.rag = custom_state
        else:
            cfg = settings or get_settings()
            app_inst.state.rag = _build_default_state(cfg)
        yield

    app = FastAPI(
        title="Nepali Legal RAG API (NKP Verdicts)",
        description=(
            "Hybrid BM25 + Gemini Dense Vector Search with Bikram Sambat metadata "
            "filtering and प्रकरण-level citations for Nepal Kanoon Patrika verdicts."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        rag: AppState = app.state.rag
        q_ok = rag.qdrant.is_healthy()
        q_count = rag.qdrant.count() if q_ok else 0
        bm_count = len(rag.bm25.chunks)
        proc_count = len(list(rag.settings.processed_dir.glob("*.json")))
        return HealthResponse(
            status="ok" if (q_ok or bm_count > 0) else "degraded",
            qdrant_connected=q_ok,
            indexed_chunks=q_count,
            bm25_chunks=bm_count,
            processed_docs=proc_count,
        )

    @app.get("/metrics", tags=["system"])
    def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/api/v1/verdicts/search", response_model=SearchResponse, tags=["search"])
    def search_verdicts(req: SearchRequest) -> SearchResponse:
        rag: AppState = app.state.rag
        if not req.query.strip():
            raise HTTPException(status_code=400, detail="Query must not be blank.")

        filters_dict: Optional[Dict[str, Any]] = None
        if req.filters is not None:
            raw_f = req.filters.model_dump(exclude_none=True)
            filters_dict = raw_f if raw_f else None

        SEARCH_REQUESTS_TOTAL.labels(use_hybrid=str(req.use_hybrid).lower()).inc()
        with SEARCH_LATENCY_SECONDS.time():
            try:
                result = rag.retriever.search(
                    query=req.query,
                    top_k=req.top_k,
                    filters=filters_dict,
                    use_hybrid=req.use_hybrid,
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Search failed: %s", exc)
                raise HTTPException(
                    status_code=503,
                    detail=f"Search backend error: {exc}",
                ) from exc

        return SearchResponse(**result)

    return app


app = create_app()
