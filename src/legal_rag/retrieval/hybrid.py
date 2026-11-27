"""Hybrid dense + BM25 retrieval with Reciprocal Rank Fusion (RRF) and parent context."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from legal_rag.config import Settings, get_settings
from legal_rag.gemini_client import GeminiClient
from legal_rag.indexing.bm25 import BM25Index
from legal_rag.indexing.embedder import BaseEmbedder
from legal_rag.indexing.qdrant_store import QdrantVerdictStore
from legal_rag.retrieval.query_rewrite import rewrite_query
from legal_rag.utils.timing import timed_stage

logger = logging.getLogger(__name__)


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
        self._executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="hybrid-ret")
        self._retrieval_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="hybrid-bm25")

    def _default_interp(self, query: str) -> Dict[str, Any]:
        return {
            "original_query": query,
            "formal_query": query,
            "expanded_query": query,
            "legal_concepts": [],
            "candidate_acts": [],
            "keywords": [],
            "used_glossary": False,
            "used_llm": False,
        }

    def _run_bm25_timed(
        self,
        q_text: str,
        candidate_n: int,
        filters: Optional[Dict[str, Any]],
    ) -> Tuple[List[Tuple[Dict[str, Any], float]], float]:
        t0 = time.perf_counter()
        hits = self.bm25.search(query=q_text, top_n=candidate_n, filters=filters)
        return hits, round((time.perf_counter() - t0) * 1000.0, 2)

    def _retrieve_single_query(
        self,
        q_text: str,
        candidate_n: int,
        filters: Optional[Dict[str, Any]],
        use_hybrid: bool,
    ) -> Dict[str, Any]:
        sub_timings = {"embed_query": 0.0, "dense": 0.0, "bm25": 0.0}
        bm_future = (
            self._retrieval_executor.submit(self._run_bm25_timed, q_text, candidate_n, filters)
            if (use_hybrid and self.bm25.chunks)
            else None
        )

        with timed_stage("embed_query", sub_timings):
            q_vec = self.embedder.embed_query(q_text)
        with timed_stage("dense", sub_timings):
            dense_hits = self.qdrant.search(
                query_vector=q_vec,
                top_n=candidate_n,
                filters=filters,
            )

        bm_hits: List[Tuple[Dict[str, Any], float]] = []
        if bm_future is not None:
            bm_hits, bm_ms = bm_future.result()
            sub_timings["bm25"] = bm_ms
        return {"dense_hits": dense_hits, "bm_hits": bm_hits, "timings": sub_timings}

    def _run_rewrite_timed(self, query: str) -> Tuple[Dict[str, Any], float]:
        t0 = time.perf_counter()
        interp = rewrite_query(
            query,
            gemini=self.gemini,
            settings=self.settings,
            use_llm=True,
        )
        return interp, round((time.perf_counter() - t0) * 1000.0, 2)

    def _assemble_results(
        self,
        query: str,
        interp: Dict[str, Any],
        per_query_outputs: List[Dict[str, Any]],
        top_k: int,
        rrf_k: int,
        dense_weight: float,
        bm25_weight: float,
        timings: Dict[str, float],
        expand_context: bool = False,
        max_chars: Optional[int] = None,
    ) -> Dict[str, Any]:
        ranked_lists: List[List[Tuple[str, float, Dict[str, Any]]]] = []
        weights: List[float] = []
        dense_scores: Dict[str, float] = {}
        bm25_scores: Dict[str, float] = {}
        all_candidate_ids: set[str] = set()

        for q_out in per_query_outputs:
            sub_t = q_out["timings"]
            timings["embed_query"] = round(timings["embed_query"] + sub_t["embed_query"], 2)
            timings["dense"] = round(timings["dense"] + sub_t["dense"], 2)
            timings["bm25"] = round(timings["bm25"] + sub_t["bm25"], 2)

            dense_list: List[Tuple[str, float, Dict[str, Any]]] = []
            for payload, score in q_out["dense_hits"]:
                cid = str(payload.get("chunk_id"))
                all_candidate_ids.add(cid)
                dense_scores[cid] = max(dense_scores.get(cid, -1e9), float(score))
                dense_list.append((cid, float(score), payload))
            if dense_list:
                ranked_lists.append(dense_list)
                weights.append(dense_weight)

            bm_list: List[Tuple[str, float, Dict[str, Any]]] = []
            for payload, score in q_out["bm_hits"]:
                cid = str(payload.get("chunk_id"))
                all_candidate_ids.add(cid)
                bm25_scores[cid] = max(bm25_scores.get(cid, 0.0), float(score))
                bm_list.append((cid, float(score), payload))
            if bm_list:
                ranked_lists.append(bm_list)
                weights.append(bm25_weight)

        with timed_stage("rrf", timings):
            fused = reciprocal_rank_fusion(ranked_lists, k=rrf_k, weights=weights)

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

                payload_parties = payload.get("parties")
                if not expand_context and isinstance(payload_parties, dict):
                    relevant_facts = str(payload.get("facts_snippet") or "")
                    case_type = payload.get("case_type") or ""
                    plaintiff = str(payload_parties.get("plaintiff") or "")
                    defendant = str(payload_parties.get("defendant") or "")
                else:
                    parent = self._load_parent_doc(doc_id)
                    p_meta = parent.get("metadata", {})
                    p_lit = parent.get("litigants", {})
                    p_facts = (parent.get("content", {}).get("facts") or "").strip()
                    relevant_facts = p_facts[:600] + ("..." if len(p_facts) > 600 else "")
                    case_type = payload.get("case_type") or p_meta.get("case_type") or ""
                    plaintiff = ", ".join(p_lit.get("plaintiff_applicant") or [])
                    defendant = ", ".join(p_lit.get("defendant_respondent") or [])

                chunk_text = str(payload.get("text", "") or "")
                if max_chars is not None and len(chunk_text) > max_chars:
                    chunk_text = chunk_text[:max_chars].rstrip() + "..."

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
                        "chunk_text": chunk_text,
                        "relevant_facts": relevant_facts,
                        "case": {
                            "case_numbers": payload.get("case_numbers") or [],
                            "case_type": case_type,
                            "decision_date_bs": payload.get("decision_date_bs") or "",
                            "bench_type": payload.get("bench_type") or "",
                            "parties": {
                                "plaintiff": plaintiff,
                                "defendant": defendant,
                            },
                        },
                        "referenced_acts": payload.get("referenced_acts") or [],
                    }
                )
                if len(final_results) >= top_k:
                    break

        return {
            "query": query,
            "query_interpretation": {
                "formal_query": interp.get("formal_query", query),
                "legal_concepts": interp.get("legal_concepts", []),
                "used_glossary": bool(interp.get("used_glossary", False)),
            },
            "results": final_results,
            "total_candidates": len(all_candidate_ids),
        }

    def _resolve_candidate_n(self, top_k: int) -> int:
        base_n = self.settings.retrieval_candidate_n
        if top_k > 10:
            return max(base_n, top_k * 3)
        return base_n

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

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._retrieval_executor.shutdown(wait=False, cancel_futures=True)

    async def search_async(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
        use_hybrid: bool = True,
        use_query_rewrite: bool = True,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
        debug: bool = False,
        expand_context: bool = False,
        max_chars: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run original-query retrieval and query rewrite concurrently with hard timeout."""
        timings: Dict[str, float] = {
            "rewrite": 0.0,
            "embed_query": 0.0,
            "dense": 0.0,
            "bm25": 0.0,
            "rrf": 0.0,
            "parent_context": 0.0,
            "total": 0.0,
        }
        t_total0 = time.perf_counter()
        candidate_n = self._resolve_candidate_n(top_k)
        rrf_k = self.settings.rrf_k

        orig_task = asyncio.to_thread(
            self._retrieve_single_query, query, candidate_n, filters, use_hybrid
        )
        if use_query_rewrite:
            timeout_s = max(0.05, float(self.settings.rewrite_timeout_s))

            async def _rewrite_bounded() -> Tuple[Dict[str, Any], float]:
                t_rw = time.perf_counter()
                try:
                    return await asyncio.wait_for(
                        asyncio.to_thread(self._run_rewrite_timed, query),
                        timeout=timeout_s,
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        "Query rewrite timed out after %.2fs; returning original-query results only",
                        timeout_s,
                    )
                    return self._default_interp(query), round((time.perf_counter() - t_rw) * 1000.0, 2)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Query rewrite error (%s); returning original-query results only", exc)
                    return self._default_interp(query), round((time.perf_counter() - t_rw) * 1000.0, 2)

            orig_out, (interp, rw_ms) = await asyncio.gather(orig_task, _rewrite_bounded())
            timings["rewrite"] = rw_ms
        else:
            orig_out = await orig_task
            interp = self._default_interp(query)

        per_query_outputs = [orig_out]
        expanded = interp.get("expanded_query") or ""
        if expanded and expanded != query:
            exp_out = await asyncio.to_thread(
                self._retrieve_single_query, expanded, candidate_n, filters, use_hybrid
            )
            per_query_outputs.append(exp_out)

        out = self._assemble_results(
            query=query,
            interp=interp,
            per_query_outputs=per_query_outputs,
            top_k=top_k,
            rrf_k=rrf_k,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
            timings=timings,
            expand_context=expand_context,
            max_chars=max_chars,
        )
        timings["total"] = round((time.perf_counter() - t_total0) * 1000.0, 2)
        if debug:
            out["timings_ms"] = timings
        return out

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
        expand_context: bool = False,
        max_chars: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run hybrid retrieval in parallel with query rewrite and hard timeout fallback."""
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
            candidate_n = self._resolve_candidate_n(top_k)
            rrf_k = self.settings.rrf_k
            t_start = time.perf_counter()
            deadline = t_start + max(0.05, float(self.settings.rewrite_timeout_s))

            orig_future = self._executor.submit(
                self._retrieve_single_query, query, candidate_n, filters, use_hybrid
            )
            rewrite_future = (
                self._executor.submit(self._run_rewrite_timed, query)
                if use_query_rewrite
                else None
            )

            orig_out = orig_future.result()

            if rewrite_future is not None:
                try:
                    rem = 0.0 if rewrite_future.done() else max(0.0, deadline - time.perf_counter())
                    interp, rw_ms = rewrite_future.result(timeout=rem)
                    timings["rewrite"] = rw_ms
                except FuturesTimeoutError:
                    logger.warning(
                        "Query rewrite timed out after %.2fs; returning original-query results only",
                        self.settings.rewrite_timeout_s,
                    )
                    interp = self._default_interp(query)
                    timings["rewrite"] = round((time.perf_counter() - t_start) * 1000.0, 2)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Query rewrite error (%s); returning original-query results only", exc)
                    interp = self._default_interp(query)
                    timings["rewrite"] = round((time.perf_counter() - t_start) * 1000.0, 2)
            else:
                interp = self._default_interp(query)

            per_query_outputs = [orig_out]
            expanded = interp.get("expanded_query") or ""
            if expanded and expanded != query:
                per_query_outputs.append(
                    self._retrieve_single_query(expanded, candidate_n, filters, use_hybrid)
                )

            out = self._assemble_results(
                query=query,
                interp=interp,
                per_query_outputs=per_query_outputs,
                top_k=top_k,
                rrf_k=rrf_k,
                dense_weight=dense_weight,
                bm25_weight=bm25_weight,
                timings=timings,
                expand_context=expand_context,
                max_chars=max_chars,
            )

        if debug:
            out["timings_ms"] = timings
        return out
