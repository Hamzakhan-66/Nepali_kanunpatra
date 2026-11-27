"""FastAPI search & chatbot service for Nepali Legal RAG."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from cachetools import TTLCache
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from legal_rag.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    ResolveReviewRequest,
    SearchRequest,
    SearchResponse,
)
from legal_rag.config import Settings, get_settings
from legal_rag.extraction.normalize import normalize_nfc
from legal_rag.gemini_client import GeminiClient
from legal_rag.indexing.bm25 import BM25Index
from legal_rag.indexing.embedder import BaseEmbedder, GeminiEmbedder, HashMockEmbedder
from legal_rag.indexing.qdrant_store import QdrantVerdictStore
from legal_rag.logging_setup import setup_logging
from legal_rag.remediation.review_queue import (
    list_review_queue,
    resolve_review_item,
    show_review_item,
)
from legal_rag.retrieval.hybrid import HybridRetriever
from legal_rag.retrieval.query_rewrite import DEFAULT_WARMUP_QUERIES, prewarm_rewrite_cache

logger = logging.getLogger(__name__)

STATIC_INDEX_PATH = Path(__file__).parent / "static" / "index.html"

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
        gemini: Optional[GeminiClient] = None,
    ) -> None:
        self.settings = settings
        self.retriever = retriever
        self.qdrant = qdrant
        self.bm25 = bm25
        self.gemini = gemini
        self.response_cache: TTLCache[str, Dict[str, Any]] = TTLCache(maxsize=500, ttl=300)
        self.response_cache_lock = threading.Lock()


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
    return AppState(
        settings=settings,
        retriever=retriever,
        qdrant=qdrant,
        bm25=bm25,
        gemini=gemini,
    )


def _format_extractive_answer(query: str, results: List[Dict[str, Any]]) -> str:
    """Build a deterministic citation-grounded answer when LLM synthesis is skipped or unavailable."""
    if not results:
        return (
            f"तपाईंको प्रश्न (\"{query}\") सँग मेल खाने प्रमाणित नजीर वा प्रकरण भेटिएन। "
            "कृपया फिल्टर हटाएर वा अर्को कानूनी शब्द प्रयोग गरी पुनः खोज्नुहोस्।"
        )
    lines = ["फेला परेका सर्वोच्च अदालतका फैसला तथा प्रकरणहरूको सारांश:"]
    for item in results[:3]:
        cit = item["citation"]
        case = item["case"]
        case_no = ", ".join(case.get("case_numbers") or []) or cit["doc_id"]
        para_label = (
            f"प्रकरण {cit['paragraph_no']}"
            if cit.get("paragraph_no", 0) > 0
            else cit.get("kind", "विवरण")
        )
        snippet = item["chunk_text"].replace("\n", " ").strip()
        if len(snippet) > 320:
            snippet = snippet[:320].rsplit(" ", 1)[0] + "..."
        lines.append(
            f"• [{case.get('case_type') or 'फैसला'} | {case_no} | मिति {case.get('decision_date_bs') or 'N/A'} | {para_label}, पृष्ठ {cit.get('page', 1)}]: {snippet}"
        )
    return "\n\n".join(lines)


def _synthesize_grounded_answer(
    query: str,
    results: List[Dict[str, Any]],
    gemini: Optional[GeminiClient],
) -> tuple[str, str]:
    """Generate a concise Nepali answer strictly grounded in retrieved chunks."""
    if not results:
        return _format_extractive_answer(query, results), "extractive_fallback"
    if gemini is None or not gemini.is_configured:
        return _format_extractive_answer(query, results), "extractive_fallback"

    context_blocks: List[str] = []
    for item in results[:4]:
        cit = item["citation"]
        case = item["case"]
        case_no = ", ".join(case.get("case_numbers") or []) or cit["doc_id"]
        para = (
            f"प्रकरण {cit['paragraph_no']}"
            if cit.get("paragraph_no", 0) > 0
            else cit.get("kind", "facts")
        )
        context_blocks.append(
            f"[{cit['doc_id']} | {case_no} | {case.get('decision_date_bs', '')} | {para} | पृष्ठ {cit.get('page', 1)}]\n{item['chunk_text'][:1200]}"
        )

    prompt = (
        "तपाईं नेपाली सर्वोच्च अदालत (ने.का.प.) फैसला सहायक हुनुहुन्छ।\n"
        "तल दिइएका प्रमाणित प्रकरण (context) को आधारमा मात्र प्रयोगकर्ताको प्रश्नको स्पष्ट, संक्षिप्त र सटीक उत्तर नेपालीमा दिनुहोस्।\n"
        "नियम:\n"
        "1. संदर्भमा नभएको कुनै तथ्य, दफा वा मिति आफैं नथप्नुहोस्।\n"
        "2. प्रत्येक मुख्य बुँदामा स्रोत उद्धरण लेख्नुहोस् (जस्तै: [080-NF-0013, प्रकरण ४])।\n\n"
        f"प्रश्न: {query}\n\n"
        "सन्दर्भ अंशहरू:\n" + "\n---\n".join(context_blocks)
    )
    try:
        resp = gemini.generate_text(prompt=prompt, temperature=0.1)
        txt = (resp.text or "").strip()
        if len(txt) >= 30:
            return txt, "gemini_grounded"
    except Exception as exc:  # noqa: BLE001
        logger.warning("Grounded chat synthesis failed; using extractive fallback: %s", exc)
    return _format_extractive_answer(query, results), "extractive_fallback"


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
            try:
                prewarm_rewrite_cache(
                    DEFAULT_WARMUP_QUERIES,
                    gemini=app_inst.state.rag.gemini,
                    settings=cfg,
                )
                app_inst.state.rag.retriever.search(
                    query=DEFAULT_WARMUP_QUERIES[0],
                    top_k=1,
                    use_query_rewrite=False,
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Startup warmup skipped: %s", exc)
        try:
            yield
        finally:
            try:
                app_inst.state.rag.retriever.close()
            except Exception:  # noqa: BLE001
                pass

    app = FastAPI(
        title="Nepali Legal RAG API (NKP Verdicts)",
        description=(
            "Hybrid BM25 + Gemini Dense Vector Search, Chatbot Assistant, and "
            "HITL Observability APIs for Nepal Kanoon Patrika verdicts."
        ),
        version="0.2.0",
        lifespan=lifespan,
    )
    app.add_middleware(GZipMiddleware, minimum_size=512)

    @app.middleware("http")
    async def process_time_middleware(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Process-Time-ms"] = f"{elapsed_ms:.2f}"
        logger.info("http method=%s path=%s status=%d duration_ms=%.2f", request.method, request.url.path, response.status_code, elapsed_ms)
        return response

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def ui_home() -> HTMLResponse:
        if not STATIC_INDEX_PATH.exists():
            raise HTTPException(status_code=404, detail="Chat UI asset not found.")
        return HTMLResponse(content=STATIC_INDEX_PATH.read_text(encoding="utf-8"))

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
    async def search_verdicts(req: SearchRequest) -> SearchResponse:
        rag: AppState = app.state.rag
        q_norm = normalize_nfc(req.query.strip())
        if not q_norm:
            raise HTTPException(status_code=400, detail="Query must not be blank.")

        filters_dict: Optional[Dict[str, Any]] = None
        if req.filters is not None:
            raw_f = req.filters.model_dump(exclude_none=True)
            filters_dict = raw_f if raw_f else None

        cache_key = json.dumps(
            {
                "q": q_norm,
                "filters": filters_dict or {},
                "top_k": req.top_k,
                "use_hybrid": req.use_hybrid,
                "expand_context": req.expand_context,
                "max_chars": req.max_chars,
            },
            sort_keys=True,
            ensure_ascii=False,
        )

        SEARCH_REQUESTS_TOTAL.labels(use_hybrid=str(req.use_hybrid).lower()).inc()
        with SEARCH_LATENCY_SECONDS.time():
            t_cache = time.perf_counter()
            with rag.response_cache_lock:
                cached = rag.response_cache.get(cache_key)
            if cached is not None:
                out = copy.deepcopy(cached)
                if req.debug:
                    hit_ms = round((time.perf_counter() - t_cache) * 1000.0, 2)
                    out["timings_ms"] = {
                        "rewrite": 0.0,
                        "embed_query": 0.0,
                        "dense": 0.0,
                        "bm25": 0.0,
                        "rrf": 0.0,
                        "parent_context": 0.0,
                        "total": hit_ms,
                    }
                else:
                    out.pop("timings_ms", None)
                return SearchResponse(**out)

            try:
                result = await rag.retriever.search_async(
                    query=req.query,
                    top_k=req.top_k,
                    filters=filters_dict,
                    use_hybrid=req.use_hybrid,
                    debug=req.debug,
                    expand_context=req.expand_context,
                    max_chars=req.max_chars,
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Search failed: %s", exc)
                raise HTTPException(
                    status_code=503,
                    detail=f"Search backend error: {exc}",
                ) from exc

            to_cache = copy.deepcopy(result)
            to_cache.pop("timings_ms", None)
            with rag.response_cache_lock:
                rag.response_cache[cache_key] = to_cache

        return SearchResponse(**result)

    @app.post("/api/v1/verdicts/chat", response_model=ChatResponse, tags=["chat"])
    async def chat_verdicts(req: ChatRequest) -> ChatResponse:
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
                search_res = await rag.retriever.search_async(
                    query=req.query,
                    top_k=req.top_k,
                    filters=filters_dict,
                    use_hybrid=req.use_hybrid,
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Chat retrieval failed: %s", exc)
                raise HTTPException(
                    status_code=503,
                    detail=f"Search backend error: {exc}",
                ) from exc

        if req.generate_answer:
            answer, source = await asyncio.to_thread(
                _synthesize_grounded_answer,
                req.query,
                search_res["results"],
                rag.gemini or rag.retriever.gemini,
            )
        else:
            answer = _format_extractive_answer(req.query, search_res["results"])
            source = "search_only"

        return ChatResponse(
            query=req.query,
            answer=answer,
            answer_source=source,
            query_interpretation=search_res["query_interpretation"],
            results=search_res["results"],
            total_candidates=search_res["total_candidates"],
        )

    @app.get("/api/v1/verdicts", tags=["observability"])
    def list_verdicts() -> Dict[str, Any]:
        rag: AppState = app.state.rag
        docs: List[Dict[str, Any]] = []
        for p in sorted(rag.settings.processed_dir.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                meta = d.get("metadata", {})
                ext = d.get("extraction", {})
                docs.append(
                    {
                        "doc_id": d.get("doc_id"),
                        "case_type": meta.get("case_type"),
                        "case_numbers": [
                            c.get("norm") or c.get("raw")
                            for c in (meta.get("case_numbers") or [])
                        ],
                        "decision_date_bs": (meta.get("decision_date_bs") or {}).get("norm"),
                        "year_bs": meta.get("year_bs"),
                        "bench_type": (meta.get("bench") or {}).get("bench_type"),
                        "judges": (meta.get("bench") or {}).get("judges") or [],
                        "paragraphs_count": len(d.get("paragraphs") or []),
                        "chunks_count": len(d.get("chunks") or []),
                        "confidence": ext.get("confidence", 0.0),
                        "validation_status": ext.get("validation_status", "unknown"),
                        "source_url": (d.get("source") or {}).get("url", ""),
                    }
                )
            except (json.JSONDecodeError, OSError):
                continue
        return {"documents": docs}

    @app.get("/api/v1/errors", tags=["observability"])
    def get_error_log() -> Dict[str, Any]:
        rag: AppState = app.state.rag
        if not rag.settings.error_log_path.exists():
            return {"summary": {"documents": 0, "errors": 0, "by_severity": {}}, "errors": []}
        return json.loads(rag.settings.error_log_path.read_text(encoding="utf-8"))

    @app.get("/api/v1/links", tags=["observability"])
    def get_act_rule_links() -> Dict[str, Any]:
        rag: AppState = app.state.rag
        if not rag.settings.act_rule_links_path.exists():
            return {"links": []}
        return json.loads(rag.settings.act_rule_links_path.read_text(encoding="utf-8"))

    @app.get("/api/v1/review-queue", tags=["hitl"])
    def get_review_queue() -> Dict[str, Any]:
        rag: AppState = app.state.rag
        return {"items": list_review_queue(settings=rag.settings)}

    @app.get("/api/v1/review-queue/{doc_id}", tags=["hitl"])
    def get_review_queue_doc(doc_id: str) -> Dict[str, Any]:
        rag: AppState = app.state.rag
        try:
            return show_review_item(doc_id, settings=rag.settings)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/review-queue/{doc_id}/resolve", tags=["hitl"])
    def resolve_review_queue_doc(doc_id: str, req: ResolveReviewRequest) -> Dict[str, Any]:
        rag: AppState = app.state.rag
        try:
            result = resolve_review_item(
                doc_id=doc_id,
                field=req.field,
                value=req.value,
                settings=rag.settings,
                rechunk_and_reindex=req.rechunk_and_reindex,
            )
            rag.retriever.reload_indexes()
            rag.bm25 = rag.retriever.bm25
            with rag.response_cache_lock:
                rag.response_cache.clear()
            return result
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
