"""End-to-end ingestion, validation, chunking, and indexing CLI pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from legal_rag.chunking.prakaran_chunker import chunk_verdict_document
from legal_rag.config import Settings, get_settings
from legal_rag.extraction.ocr_gemini import PageOCRResult, ocr_document
from legal_rag.extraction.pdf_pages import extract_pdf_pages, find_first_verdict_page
from legal_rag.gemini_client import GeminiClient
from legal_rag.indexing.bm25 import BM25Index
from legal_rag.indexing.embedder import BaseEmbedder, GeminiEmbedder, HashMockEmbedder
from legal_rag.indexing.qdrant_store import QdrantVerdictStore
from legal_rag.linking.act_niyamawali import generate_act_rule_links
from legal_rag.logging_setup import setup_logging
from legal_rag.parsing.citations import extract_citations
from legal_rag.parsing.llm_assist import fill_missing_metadata_with_llm
from legal_rag.parsing.metadata import extract_metadata_regex
from legal_rag.parsing.sections import parse_sections
from legal_rag.remediation.ladder import run_remediation_ladder
from legal_rag.scraper.nkp_scraper import SourceDocument, scrape_nkp_pdfs
from legal_rag.utils.timing import timed_stage
from legal_rag.validation.error_log import write_error_log
from legal_rag.validation.rules import ErrorRecord, validate_document

logger = logging.getLogger(__name__)


def build_processed_document(
    source: SourceDocument,
    ocr_results: List[PageOCRResult],
    gemini: GeminiClient,
    settings: Settings,
    page_assets_by_num: Optional[Dict[int, str]] = None,
) -> Dict[str, Any]:
    """Assemble structured JSON document from OCR results using hybrid parsing."""
    page_texts = [r.text for r in ocr_results]
    full_text_path = settings.ocr_dir / source.doc_id / "full.txt"

    meta_bundle = extract_metadata_regex(
        page_texts,
        min_year=settings.bs_min_year,
        max_year=settings.bs_max_year,
    )
    sections = parse_sections(page_texts)
    citations = extract_citations("\n\n".join(page_texts))

    pages_payload = []
    levels_used: Dict[str, str] = {}
    for r in ocr_results:
        levels_used[str(r.page_num)] = r.level_used
        pages_payload.append(
            {
                "page_num": r.page_num,
                "level_used": r.level_used,
                "finish_reason": r.finish_reason,
                "devanagari_ratio": round(r.devanagari_ratio, 4),
                "needs_review": r.needs_review,
                "image_path": (page_assets_by_num or {}).get(r.page_num, ""),
                "text": r.text,
            }
        )

    doc: Dict[str, Any] = {
        "doc_id": source.doc_id,
        "source": {
            "url": source.source_url,
            "pdf_path": source.pdf_path,
            "sha256": source.sha256,
            "page_count": source.page_count,
        },
        "metadata": meta_bundle["metadata"],
        "litigants": meta_bundle["litigants"],
        "content": {
            "facts": sections.facts,
            "holding": sections.holding,
            "full_text_path": full_text_path.as_posix(),
        },
        "paragraphs": [
            {
                "no": p.no,
                "text": p.text,
                "page_start": p.page_start,
                "page_end": p.page_end,
                "section": p.section,
            }
            for p in sections.paragraphs
        ],
        "citations": citations,
        "extraction": {
            "ocr_levels_used": levels_used,
            "matched_patterns": meta_bundle["matched_patterns"],
            "paragraph_gaps": sections.paragraph_gaps,
            "paragraph_duplicates": sections.paragraph_duplicates,
            "ungrounded_llm_fields": [],
            "pages": pages_payload,
            "confidence": 0.0,
            "validation_status": "pending",
        },
    }

    # Constrained LLM fallback only for missing metadata fields
    doc, ungrounded = fill_missing_metadata_with_llm(
        doc,
        header_span="\n\n".join(page_texts[:2]),
        gemini=gemini,
        settings=settings,
    )
    if ungrounded:
        doc["extraction"]["ungrounded_llm_fields"].extend(ungrounded)

    return doc


def run_pipeline(
    settings: Optional[Settings] = None,
    max_pages_per_doc: Optional[int] = None,
    prefer_text_layer: bool = False,
    allow_mock_embedder: bool = False,
) -> Dict[str, Any]:
    """Run full end-to-end NKP pipeline: scrape -> OCR -> parse -> remediate -> chunk -> index."""
    settings = settings or get_settings()
    settings.ensure_dirs()
    gemini = GeminiClient(settings=settings)

    # 1. Scrape / load local PDFs
    sources = scrape_nkp_pdfs(settings=settings)
    if not sources:
        logger.warning("No PDFs found in %s after scrape.", settings.raw_dir)
        return {"documents": 0, "chunks_indexed": 0}

    all_errors: List[ErrorRecord] = []
    processed_docs: List[Dict[str, Any]] = []

    for src in sources:
        pdf_path = Path(src.pdf_path)
        logger.info("Processing %s (%s, %d pages)", src.doc_id, pdf_path.name, src.page_count)

        doc_timings: Dict[str, float] = {}
        # 2. Page extraction & rasterization
        effective_limit = max_pages_per_doc if max_pages_per_doc is not None else settings.ocr_max_pages
        start_page = find_first_verdict_page(pdf_path) if (effective_limit and effective_limit > 0) else 1
        with timed_stage("pdf_rasterize", doc_timings, log=True):
            assets = extract_pdf_pages(
                pdf_path,
                doc_id=src.doc_id,
                settings=settings,
                max_pages=effective_limit if effective_limit and effective_limit > 0 else None,
                start_page=start_page,
            )
        if effective_limit and effective_limit > 0:
            src_effective = SourceDocument(
                doc_id=src.doc_id,
                source_url=src.source_url,
                pdf_path=src.pdf_path,
                downloaded_at=src.downloaded_at,
                sha256=src.sha256,
                page_count=len(assets),
            )
        else:
            src_effective = src

        assets_by_num = {a.page_num: a.image_path for a in assets}

        # 3. Resilient OCR
        with timed_stage("ocr_doc", doc_timings, log=True):
            ocr_results = ocr_document(
                assets,
                gemini=gemini,
                settings=settings,
                prefer_text_layer=prefer_text_layer,
            )

        # 4. Hybrid structure parsing
        with timed_stage("parse_doc", doc_timings, log=True):
            doc = build_processed_document(
                source=src_effective,
                ocr_results=ocr_results,
                gemini=gemini,
                settings=settings,
                page_assets_by_num=assets_by_num,
            )

        # 5. Validation + automated remediation ladder + HITL queue
        with timed_stage("validate_remediate", doc_timings, log=True):
            doc, doc_errors = run_remediation_ladder(doc, gemini=gemini, settings=settings)
        all_errors.extend(doc_errors)

        # 6. Chunking (always store chunks on processed JSON; quarantine gate applies before indexing)
        with timed_stage("chunk_doc", doc_timings, log=True):
            chunks = chunk_verdict_document(doc, settings=settings)
        doc["chunks"] = chunks
        doc["extraction"]["timings_ms"] = doc_timings

        proc_path = settings.processed_dir / f"{src.doc_id}.json"
        proc_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        processed_docs.append(doc)
        logger.info(
            "Saved %s: status=%s confidence=%.3f chunks=%d errors=%d",
            proc_path.name,
            doc["extraction"]["validation_status"],
            doc["extraction"]["confidence"],
            len(chunks),
            len(doc_errors),
        )

    # 7. Write global ingestion_error_log.json
    write_error_log(settings.error_log_path, errors=all_errors, doc_count=len(processed_docs))

    # 8. Quarantine gate: index only passed* documents
    indexable_chunks: List[Dict[str, Any]] = []
    for doc in processed_docs:
        st = doc.get("extraction", {}).get("validation_status")
        if st in ("passed", "passed_with_warnings"):
            indexable_chunks.extend(doc.get("chunks", []))
        else:
            logger.warning(
                "Quarantining %s (status=%s) from vector index until HITL resolution.",
                doc["doc_id"],
                st,
            )

    # Fallback: if no docs passed due to missing API key, still persist BM25 if requested
    bm25_index = BM25Index(indexable_chunks)
    bm25_index.save(settings.bm25_path)

    indexed_count = 0
    if indexable_chunks:
        embedder: Optional[BaseEmbedder] = None
        if gemini.is_configured:
            embedder = GeminiEmbedder(gemini_client=gemini, settings=settings)
        elif allow_mock_embedder:
            embedder = HashMockEmbedder(dim=128)
        else:
            logger.warning("GEMINI_API_KEY not set; skipping Qdrant dense embedding step.")

        if embedder is not None:
            index_timings: Dict[str, float] = {}
            with timed_stage("embed_batch", index_timings, log=True):
                vectors = embedder.embed_documents([c["embedded_text"] for c in indexable_chunks])
            store = QdrantVerdictStore(settings=settings)
            if not store.wait_until_ready(timeout_sec=60):
                raise RuntimeError(f"Qdrant at {settings.qdrant_url} did not become ready in time.")
            with timed_stage("qdrant_upsert", index_timings, log=True):
                indexed_count = store.upsert_chunks(indexable_chunks, vectors)

    # 9. Act <-> Niyamawali linking prototype
    links = generate_act_rule_links(settings=settings)

    return {
        "documents": len(processed_docs),
        "total_errors": len(all_errors),
        "indexable_chunks": len(indexable_chunks),
        "qdrant_indexed": indexed_count,
        "act_rule_links": len(links),
    }


def main(argv: list[str] | None = None) -> int:
    setup_logging()
    parser = argparse.ArgumentParser(
        prog="python -m legal_rag.pipeline",
        description="Nepali Legal RAG end-to-end ingestion and indexing pipeline.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run", help="Execute the ingestion & indexing pipeline")
    p_run.add_argument("--all", action="store_true", help="Run all stages")
    p_run.add_argument("--max-pages", type=int, default=0, help="Limit pages per PDF (0=all)")
    p_run.add_argument(
        "--prefer-text-layer",
        action="store_true",
        help="Use usable Devanagari text layer directly when available",
    )
    p_run.add_argument(
        "--allow-mock-embedder",
        action="store_true",
        help="Use deterministic mock embedder if GEMINI_API_KEY is unset",
    )

    args = parser.parse_args(argv)
    if args.cmd == "run":
        summary = run_pipeline(
            max_pages_per_doc=args.max_pages or None,
            prefer_text_layer=args.prefer_text_layer,
            allow_mock_embedder=args.allow_mock_embedder,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
