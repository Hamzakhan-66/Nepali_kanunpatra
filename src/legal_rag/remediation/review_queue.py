"""HITL review queue persistence and resolution patching."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from legal_rag.config import Settings, get_settings
from legal_rag.extraction.normalize import normalize_identifier, normalize_text
from legal_rag.validation.bs_date import parse_and_validate_bs_date
from legal_rag.validation.error_log import write_error_log
from legal_rag.validation.rules import ErrorRecord, validate_document

logger = logging.getLogger(__name__)


def enqueue_review_items(
    doc: Dict[str, Any],
    errors: List[ErrorRecord],
    settings: Optional[Settings] = None,
) -> Optional[Path]:
    """Write or update data/review_queue/<doc_id>.json for unresolved human-review errors."""
    settings = settings or get_settings()
    needs_human = [
        e for e in errors
        if e.remediation.get("status") in ("needs_human", "pending") and e.severity in ("high", "medium")
    ]
    if not needs_human:
        return None

    doc_id = doc["doc_id"]
    pages_by_num = {
        int(p["page_num"]): p
        for p in doc.get("extraction", {}).get("pages", [])
        if p.get("page_num") is not None
    }

    items: List[Dict[str, Any]] = []
    for err in needs_human:
        pno = err.page or 1
        page_info = pages_by_num.get(pno, {})
        image_path = page_info.get("image_path") or (
            (settings.ocr_dir / doc_id / "pages" / f"page_{pno}.png").as_posix()
        )
        ocr_text = str(page_info.get("text", "") or "")
        items.append(
            {
                "error_id": err.error_id,
                "rule_id": err.rule_id,
                "severity": err.severity,
                "field": err.fields[0] if err.fields else "unknown",
                "fields": err.fields,
                "page": pno,
                "image_path": image_path,
                "ocr_text": ocr_text[:1200],
                "expected": err.expected,
                "found": err.found,
                "candidates": [],
                "status": "open",
            }
        )

    queue_path = settings.review_queue_dir / f"{doc_id}.json"
    payload = {
        "doc_id": doc_id,
        "status": "open",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "items": items,
    }
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    queue_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return queue_path


def list_review_queue(settings: Optional[Settings] = None) -> List[Dict[str, Any]]:
    """Return summary of all review queue files."""
    settings = settings or get_settings()
    out: List[Dict[str, Any]] = []
    for f in sorted(settings.review_queue_dir.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            out.append(
                {
                    "doc_id": data.get("doc_id", f.stem),
                    "status": data.get("status", "open"),
                    "open_items": sum(1 for i in data.get("items", []) if i.get("status") == "open"),
                    "total_items": len(data.get("items", [])),
                    "path": f.as_posix(),
                }
            )
        except (json.JSONDecodeError, OSError):
            continue
    return out


def show_review_item(doc_id: str, settings: Optional[Settings] = None) -> Dict[str, Any]:
    """Load full review queue details for a document."""
    settings = settings or get_settings()
    q_path = settings.review_queue_dir / f"{doc_id}.json"
    if not q_path.exists():
        raise FileNotFoundError(f"No review queue entry for {doc_id} at {q_path}")
    return json.loads(q_path.read_text(encoding="utf-8"))


def _get_nested_value(doc: Dict[str, Any], field: str) -> Any:
    meta = doc.get("metadata", {})
    if field == "decision_date_bs":
        return meta.get("decision_date_bs")
    if field in ("case_type", "case_numbers", "year_bs", "court"):
        return meta.get(field)
    if field in ("bench_type", "judges"):
        return meta.get("bench", {}).get(field)
    if field in ("plaintiff_applicant", "defendant_respondent"):
        return doc.get("litigants", {}).get(field)
    if field in ("facts", "holding"):
        return doc.get("content", {}).get(field)
    return None


def _patch_document_field(doc: Dict[str, Any], field: str, value: str, settings: Settings) -> None:
    norm_val = normalize_text(value)
    meta = doc.setdefault("metadata", {})
    bench = meta.setdefault("bench", {"judges": [], "bench_type": None})
    litigants = doc.setdefault("litigants", {})
    content = doc.setdefault("content", {})

    if field in ("decision_date_bs", "metadata.decision_date_bs"):
        parsed = parse_and_validate_bs_date(
            norm_val, min_year=settings.bs_min_year, max_year=settings.bs_max_year
        )
        meta["decision_date_bs"] = {
            "raw": norm_val,
            "year": parsed.year,
            "month": parsed.month,
            "day": parsed.day,
            "norm": parsed.norm,
        }
        if parsed.year:
            meta["year_bs"] = str(parsed.year)
    elif field in ("case_type", "metadata.case_type"):
        meta["case_type"] = norm_val
    elif field in ("case_numbers", "metadata.case_numbers"):
        parts = [p.strip() for p in value.split(",") if p.strip()]
        meta["case_numbers"] = [
            {"raw": p, "norm": normalize_identifier(p).replace(" ", "")}
            for p in parts
        ]
    elif field in ("bench_type", "metadata.bench.bench_type"):
        bench["bench_type"] = norm_val
    elif field in ("judges", "metadata.bench.judges"):
        bench["judges"] = [normalize_text(p.strip()) for p in value.split(",") if p.strip()]
    elif field in ("plaintiff_applicant", "litigants.plaintiff_applicant"):
        litigants["plaintiff_applicant"] = [
            normalize_text(p.strip()) for p in value.split(",") if p.strip()
        ]
    elif field in ("defendant_respondent", "litigants.defendant_respondent"):
        litigants["defendant_respondent"] = [
            normalize_text(p.strip()) for p in value.split(",") if p.strip()
        ]
    elif field in ("facts", "content.facts"):
        content["facts"] = norm_val
    elif field in ("holding", "content.holding"):
        content["holding"] = norm_val
    else:
        raise ValueError(f"Unsupported patch field: {field}")


def resolve_review_item(
    doc_id: str,
    field: str,
    value: str,
    settings: Optional[Settings] = None,
    rechunk_and_reindex: bool = True,
) -> Dict[str, Any]:
    """Resolve an HITL review item: patch JSON, revalidate, re-index, log correction."""
    settings = settings or get_settings()
    proc_path = settings.processed_dir / f"{doc_id}.json"
    if not proc_path.exists():
        raise FileNotFoundError(f"Processed document not found: {proc_path}")

    doc = json.loads(proc_path.read_text(encoding="utf-8"))
    original_val = _get_nested_value(doc, field.split(".")[-1])
    _patch_document_field(doc, field, value, settings)

    # Re-run validation
    errors, conf, status = validate_document(doc, settings=settings)
    doc.setdefault("extraction", {})["confidence"] = conf
    doc["extraction"]["validation_status"] = status

    # Update review queue file if present
    matched_rule_id = "MANUAL_PATCH"
    q_path = settings.review_queue_dir / f"{doc_id}.json"
    if q_path.exists():
        q_data = json.loads(q_path.read_text(encoding="utf-8"))
        for item in q_data.get("items", []):
            item_field = str(item.get("field", ""))
            if field in item_field or item_field.endswith(field):
                item["status"] = "resolved"
                item["resolved_value"] = value
                matched_rule_id = item.get("rule_id", matched_rule_id)
        all_done = all(i.get("status") == "resolved" for i in q_data.get("items", []))
        q_data["status"] = "resolved" if all_done else "partially_resolved"
        q_data["updated_at"] = datetime.now(timezone.utc).isoformat()
        q_path.write_text(json.dumps(q_data, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save patched processed JSON
    proc_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    # Append to data/corrections.jsonl
    correction_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "doc_id": doc_id,
        "field": field,
        "rule_id": matched_rule_id,
        "original": original_val,
        "corrected": value,
    }
    settings.corrections_path.parent.mkdir(parents=True, exist_ok=True)
    with settings.corrections_path.open("a", encoding="utf-8") as cf:
        cf.write(json.dumps(correction_entry, ensure_ascii=False) + "\n")

    # Refresh global ingestion_error_log.json across all processed docs
    all_errors: List[ErrorRecord] = []
    all_docs = sorted(settings.processed_dir.glob("*.json"))
    for p in all_docs:
        d = json.loads(p.read_text(encoding="utf-8"))
        d_errs, _, _ = validate_document(d, settings=settings)
        all_errors.extend(d_errs)
    write_error_log(settings.error_log_path, errors=all_errors, doc_count=len(all_docs))

    reindexed_chunks = 0
    if rechunk_and_reindex and status in ("passed", "passed_with_warnings"):
        try:
            from legal_rag.chunking.prakaran_chunker import chunk_verdict_document
            from legal_rag.gemini_client import GeminiClient
            from legal_rag.indexing.bm25 import rebuild_bm25_from_processed
            from legal_rag.indexing.embedder import GeminiEmbedder
            from legal_rag.indexing.qdrant_store import QdrantVerdictStore

            chunks = chunk_verdict_document(doc, settings=settings)
            doc["chunks"] = chunks
            proc_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

            gemini = GeminiClient(settings=settings)
            if gemini.is_configured and chunks:
                embedder = GeminiEmbedder(gemini_client=gemini, settings=settings)
                vectors = embedder.embed_documents([c["embedded_text"] for c in chunks])
                store = QdrantVerdictStore(settings=settings)
                store.upsert_chunks(chunks, vectors)
                reindexed_chunks = len(chunks)
            rebuild_bm25_from_processed(settings=settings)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Re-indexing after HITL patch failed (saved JSON/corrections): %s", exc)

    return {
        "doc_id": doc_id,
        "field": field,
        "confidence": conf,
        "validation_status": status,
        "remaining_errors": len(errors),
        "reindexed_chunks": reindexed_chunks,
    }
