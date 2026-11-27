"""Pydantic v2 request and response schemas for the Legal RAG search API."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class SearchFilters(BaseModel):
    year_bs: Optional[str] = Field(default=None, description="Bikram Sambat decision year (e.g. '2080')")
    bench_type: Optional[str] = Field(default=None, description="Bench type (e.g. 'संयुक्त इजलास')")
    case_type: Optional[str] = Field(default=None, description="Case type (e.g. 'उत्प्रेषण')")
    doc_id: Optional[str] = Field(default=None, description="Restrict search to a single document ID")
    referenced_acts: Optional[str] = Field(default=None, description="Filter by cited Act name")
    kind: Optional[str] = Field(default=None, description="Chunk kind: paragraph | facts | header")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000, description="Nepali or mixed legal search query")
    top_k: int = Field(default=5, ge=1, le=50, description="Maximum number of results to return (1-50)")
    filters: Optional[SearchFilters] = None
    use_hybrid: bool = Field(default=True, description="True for BM25 + dense RRF; False for dense-only")
    debug: bool = Field(default=False, description="Include per-stage latency breakdown in timings_ms")
    expand_context: bool = Field(default=False, description="Include neighbor paragraphs when available")
    max_chars: Optional[int] = Field(default=None, ge=50, le=10000, description="Optional trim length for chunk_text")


class QueryInterpretation(BaseModel):
    formal_query: str
    legal_concepts: List[str] = Field(default_factory=list)
    used_glossary: bool = False


class CitationInfo(BaseModel):
    doc_id: str
    kind: str = "paragraph"
    paragraph_no: int = 0
    page: int = 1
    source_url: str = ""


class PartiesInfo(BaseModel):
    plaintiff: str = ""
    defendant: str = ""


class CaseContext(BaseModel):
    case_numbers: List[str] = Field(default_factory=list)
    case_type: str = ""
    decision_date_bs: str = ""
    bench_type: str = ""
    parties: PartiesInfo = Field(default_factory=PartiesInfo)


class SearchResultItem(BaseModel):
    rank: int
    score: float
    dense_score: float
    bm25_score: float
    rrf_score: float
    citation: CitationInfo
    chunk_text: str
    relevant_facts: str = ""
    case: CaseContext
    referenced_acts: List[str] = Field(default_factory=list)


class SearchResponse(BaseModel):
    query: str
    query_interpretation: QueryInterpretation
    results: List[SearchResultItem] = Field(default_factory=list)
    total_candidates: int = 0
    timings_ms: Optional[Dict[str, float]] = None


class HealthResponse(BaseModel):
    status: str
    qdrant_connected: bool
    indexed_chunks: int
    bm25_chunks: int
    processed_docs: int


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000, description="User legal question in Nepali or English")
    top_k: int = Field(default=5, ge=1, le=20)
    filters: Optional[SearchFilters] = None
    use_hybrid: bool = Field(default=True)
    generate_answer: bool = Field(default=True, description="Synthesize grounded answer from retrieved chunks")


class ChatResponse(BaseModel):
    query: str
    answer: str
    answer_source: str = "extractive_fallback"  # gemini_grounded | extractive_fallback | search_only
    query_interpretation: QueryInterpretation
    results: List[SearchResultItem] = Field(default_factory=list)
    total_candidates: int = 0


class ResolveReviewRequest(BaseModel):
    field: str = Field(..., min_length=1)
    value: str = Field(..., min_length=1)
    rechunk_and_reindex: bool = Field(default=True)

