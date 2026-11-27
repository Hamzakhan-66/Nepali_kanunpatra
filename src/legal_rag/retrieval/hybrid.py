"""Hybrid dense + BM25 retrieval with Reciprocal Rank Fusion (RRF) and parent context."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from legal_rag.config import Settings, get_settings
from legal_rag.gemini_client import GeminiClient
from legal_rag.indexing.bm25 import BM25Index
from legal_rag.indexing.embedder import BaseEmbedder
from legal_rag.indexing.qdrant_store import QdrantVerdictStore
from legal_rag.retrieval.query_rewrite import rewrite_query
from legal_rag.utils.timing import timed_stage


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Tuple[str, float, Dict[str, Any]]]],
    k: int = 60,
    weights: Optional[Sequence[float]] = None,
) -> List[Dict[str, Any]]:
    """Fuse multiple ranked lists via RRF: score = sum_i weight_i / (k + rank_i).

    Each ranked list element is (chunk_id, raw_score, payload).
    """
    if not ranked_lists:
        return []
    if weights is None:
        weights = [1.0] * len(ranked_lists)

    fused: Dict[str, Dict[str, Any]] = {}
    for list_idx, (rlist, w) in enumerate(zip(ranked_lists, weights)):
        for rank_idx, (chunk_id, raw_score, payload) in enumerate(rlist, start=1):
            entry = fused.setdefault(
                chunk_id,
                {
                    "chunk_id": chunk_id,
                    "payload": payload,
                    "rrf_score": 0.0,
                    "list_scores": {},
                },
            )
            entry["rrf_score"] += float(w) / float(k + rank_idx)
            # Track max raw score per list slot
            prev = entry["list_scores"].get(list_idx)
            if prev is None or raw_score > prev:
                entry["list_scores"][list_idx] = float(raw_score)

    out = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
    return out


class HybridRetriever:
    """Orchestrates query rewrite, Qdrant dense search, BM25 search, RRF, and parent context."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        qdrant_store: QdrantVerdictStore,
        bm25_index: BM25Index,
        gemini_client: Optional[GeminiClient] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder
        self.qdrant = qdrant_store
        self.bm25 = bm25_index
        self.gemini = gemini_client
        self._doc_cache: Dict[str, Dict[str, Any]] = {}

    def _load_parent_doc(self, doc_id: str) -> Dict[str, Any]:
        if doc_id in self._doc_cache:
            return self._doc_cache[doc_id]
        proc_path = self.settings.processed_dir / f"{doc_id}.json"
        if proc_path.exists():
            data = json.loads(proc_path.read_text(encoding="utf-8"))
            self._doc_cache[doc_id] = data
            return data
        return {}

    def reload_indexes(self) -> None:
        self._doc_cache.clear()
        self.bm25 = BM25Index.load(self.settings.bm25_path)

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        use_hybrid: bool = True,
        use_query_rewrite: bool = True,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
        debug: bool = False,
    ) -> Dict[str, Any]:
        """Run hybrid (or dense-only) retrieval with RRF fusion and parent case annotation."""
        timings: Dict[str, float] = {
            "rewrite": 0.0,
            "embed_query": 0.0,
            "dense": 0.0,
            "bm25": 0.0,
            "rrf": 0.0,
            "parent_context": 0.0,
            "total": 0.0,
        }
        with timed_stage("total", timings):
            candidate_n = self.settings.retrieval_candidate_n
            rrf_k = self.settings.rrf_k

            with timed_stage("rewrite", timings):
                if use_query_rewrite:
                    interp = rewrite_query(
                        query,
                        gemini=self.gemini,
                        settings=self.settings,
                        use_llm=True,
                    )
                else:
                    interp = {
                        "original_query": query,
                        "formal_query": query,
                        "expanded_query": query,
                        "legal_concepts": [],
                        "candidate_acts": [],
                        "keywords": [],
                        "used_glossary": False,
                        "used_llm": False,
                    }

            queries_to_run = [query]
            expanded = interp.get("expanded_query") or ""
            if expanded and expanded != query:
                queries_to_run.append(expanded)

            ranked_lists: List[List[Tuple[str, float, Dict[str, Any]]]] = []
            weights: List[float] = []
            dense_scores: Dict[str, float] = {}
            bm25_scores: Dict[str, float] = {}
            all_candidate_ids: set[str] = set()

            for q_text in queries_to_run:
                with timed_stage("embed_query", timings):
                    q_vec = self.embedder.embed_query(q_text)
                with timed_stage("dense", timings):
                    dense_hits = self.qdrant.search(
                        query_vector=q_vec,
                        top_n=candidate_n,
                        filters=filters,
                    )
                dense_list: List[Tuple[str, float, Dict[str, Any]]] = []
                for payload, score in dense_hits:
                    cid = str(payload.get("chunk_id"))
                    all_candidate_ids.add(cid)
                    dense_scores[cid] = max(dense_scores.get(cid, -1e9), float(score))
                    dense_list.append((cid, float(score), payload))
                if dense_list:
                    ranked_lists.append(dense_list)
                    weights.append(dense_weight)

                if use_hybrid and self.bm25.chunks:
                    with timed_stage("bm25", timings):
                        bm_hits = self.bm25.search(
                            query=q_text,
                            top_n=candidate_n,
                            filters=filters,
                        )
                    bm_list: List[Tuple[str, float, Dict[str, Any]]] = []
                    for payload, score in bm_hits:
                        cid = str(payload.get("chunk_id"))
                        all_candidate_ids.add(cid)
                        bm25_scores[cid] = max(bm25_scores.get(cid, 0.0), float(score))
                        bm_list.append((cid, float(score), payload))
                    if bm_list:
                        ranked_lists.append(bm_list)
                        weights.append(bm25_weight)

            with timed_stage("rrf", timings):
                fused = reciprocal_rank_fusion(ranked_lists, k=rrf_k, weights=weights)

            # Diversity cap: max N chunks per doc_id
            doc_counts: Dict[str, int] = defaultdict(int)
            max_per_doc = max(1, self.settings.max_chunks_per_doc)
            final_results: List[Dict[str, Any]] = []

            with timed_stage("parent_context", timings):
                for item in fused:
                    payload = item["payload"]
                    doc_id = str(payload.get("doc_id", ""))
                    if doc_counts[doc_id] >= max_per_doc:
                        continue
                    doc_counts[doc_id] += 1

                    parent = self._load_parent_doc(doc_id)
                    p_meta = parent.get("metadata", {})
                    p_lit = parent.get("litigants", {})
                    p_facts = (parent.get("content", {}).get("facts") or "").strip()
                    relevant_facts = p_facts[:600] + ("..." if len(p_facts) > 600 else "")

                    cid = item["chunk_id"]
                    rrf_val = round(float(item["rrf_score"]), 6)
                    d_val = round(float(dense_scores.get(cid, 0.0)), 4)
                    b_val = round(float(bm25_scores.get(cid, 0.0)), 4)

                    final_results.append(
                        {
                            "rank": len(final_results) + 1,
                            "score": rrf_val,
                            "dense_score": d_val,
                            "bm25_score": b_val,
                            "rrf_score": rrf_val,
                            "citation": {
                                "doc_id": doc_id,
                                "kind": payload.get("kind", "paragraph"),
                                "paragraph_no": int(payload.get("paragraph_no", 0) or 0),
                                "page": int(payload.get("page_start", 1) or 1),
                                "source_url": payload.get("source_url", ""),
                            },
                            "chunk_text": payload.get("text", ""),
                            "relevant_facts": relevant_facts,
                            "case": {
                                "case_numbers": payload.get("case_numbers") or [],
                                "case_type": payload.get("case_type") or p_meta.get("case_type") or "",
                                "decision_date_bs": payload.get("decision_date_bs") or "",
                                "bench_type": payload.get("bench_type") or "",
                                "parties": {
                                    "plaintiff": ", ".join(p_lit.get("plaintiff_applicant") or []),
                                    "defendant": ", ".join(p_lit.get("defendant_respondent") or []),
                                },
                            },
                            "referenced_acts": payload.get("referenced_acts") or [],
                        }
                    )
                    if len(final_results) >= top_k:
                        break

        out: Dict[str, Any] = {
            "query": query,
            "query_interpretation": {
                "formal_query": interp.get("formal_query", query),
                "legal_concepts": interp.get("legal_concepts", []),
                "used_glossary": bool(interp.get("used_glossary", False)),
            },
            "results": final_results,
            "total_candidates": len(all_candidate_ids),
        }
        if debug:
            out["timings_ms"] = timings
        return out
