"""Automated error remediation ladder (§4.3)."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from legal_rag.config import Settings, get_settings
from legal_rag.extraction.normalize import normalize_text
from legal_rag.extraction.ocr_gemini import ocr_page_with_ladder
from legal_rag.extraction.pdf_pages import PageAsset
from legal_rag.gemini_client import GeminiClient
from legal_rag.parsing.citations import extract_citations
from legal_rag.parsing.llm_assist import fill_missing_metadata_with_llm
from legal_rag.parsing.metadata import extract_metadata_regex
from legal_rag.parsing.sections import parse_sections
from legal_rag.remediation.review_queue import enqueue_review_items
from legal_rag.validation.rules import ErrorRecord, validate_document

logger = logging.getLogger(__name__)


def _reocr_header_strip(
    doc: Dict[str, Any],
    gemini: GeminiClient,
    settings: Settings,
) -> Optional[str]:
    """Re-OCR top 45% strip of page 1 for numeric/date/case_no remediation."""
    if not gemini.is_configured:
        return None
    pages = doc.get("extraction", {}).get("pages", [])
    if not pages:
        return None
    img_path_str = pages[0].get("image_path")
    if not img_path_str or not Path(img_path_str).exists():
        return None

    with Image.open(img_path_str) as img:
        w, h = img.size
        crop = img.crop((0, 0, w, int(h * 0.45)))
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        strip_bytes = buf.getvalue()

    prompt_path = settings.prompts_dir / "ocr_page_v2.md"
    prompt = (
        prompt_path.read_text(encoding="utf-8")
        if prompt_path.exists()
        else "Transcribe every header, date, and case number on this top page strip verbatim."
    )
    try:
        resp = gemini.generate_from_image(
            image_bytes=strip_bytes,
            prompt=prompt,
            mime_type="image/png",
            temperature=0.0,
            relax_safety=True,
        )
        return normalize_text(resp.text)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Header strip re-OCR failed for %s: %s", doc["doc_id"], exc)
        return None


def run_remediation_ladder(
    doc: Dict[str, Any],
    gemini: GeminiClient,
    settings: Optional[Settings] = None,
) -> Tuple[Dict[str, Any], List[ErrorRecord]]:
    """Attempt automated fixes mapped by error type, then queue unresolved items for HITL."""
    settings = settings or get_settings()
    errors, conf, status = validate_document(doc, settings=settings)
    history: List[Dict[str, Any]] = doc.setdefault("extraction", {}).setdefault(
        "remediation_history", []
    )
    if not errors:
        doc["extraction"]["confidence"] = conf
        doc["extraction"]["validation_status"] = status
        return doc, errors

    pages = doc.get("extraction", {}).get("pages", [])
    pages_by_num = {int(p["page_num"]): p for p in pages if p.get("page_num") is not None}
    changed = False

    # 1. OCR errors -> re-run ladder or force L4/L3 if page was still incomplete
    ocr_pages_to_retry = sorted(
        {e.page for e in errors if e.error_type == "ocr" and e.page is not None}
    )
    for pno in ocr_pages_to_retry[: settings.ocr_max_attempts_per_step]:
        p_info = pages_by_num.get(pno)
        if not p_info or not p_info.get("image_path") or not Path(p_info["image_path"]).exists():
            continue
        if p_info.get("level_used") in ("L4", "L5"):
            continue
        asset = PageAsset(
            doc_id=doc["doc_id"],
            page_num=pno,
            image_path=p_info["image_path"],
            text_layer="",
            text_layer_devanagari_ratio=0.0,
            text_layer_garbage_ratio=0.0,
            has_usable_text_layer=False,
            width_px=0,
            height_px=0,
        )
        new_res = ocr_page_with_ladder(asset, gemini=gemini, settings=settings)
        p_info["level_used"] = new_res.level_used
        p_info["text"] = new_res.text
        p_info["finish_reason"] = new_res.finish_reason
        p_info["devanagari_ratio"] = new_res.devanagari_ratio
        doc["extraction"].setdefault("ocr_levels_used", {})[str(pno)] = new_res.level_used
        history.append(
            {
                "step": "ocr_retry",
                "page": pno,
                "result_level": new_res.level_used,
                "needs_review": new_res.needs_review,
            }
        )
        changed = True

    # 2. Numeric/Metadata errors -> header strip re-OCR + LLM assist
    has_meta_or_num = any(
        e.error_type in ("numeric", "metadata") and e.rule_id != "DIGIT_MIXED_SCRIPT"
        for e in errors
    )
    if has_meta_or_num and pages:
        header_strip = _reocr_header_strip(doc, gemini=gemini, settings=settings)
        page_texts = [str(p.get("text", "") or "") for p in pages]
        if header_strip:
            page_texts[0] = header_strip + "\n" + page_texts[0]
            re_meta = extract_metadata_regex(
                page_texts,
                min_year=settings.bs_min_year,
                max_year=settings.bs_max_year,
            )
            # Fill only missing or previously invalid metadata fields
            for k in ("case_type", "case_numbers", "decision_date_bs", "year_bs"):
                if not doc["metadata"].get(k) and re_meta["metadata"].get(k):
                    doc["metadata"][k] = re_meta["metadata"][k]
                    changed = True
            history.append({"step": "header_strip_reocr", "applied": True})

        doc, ungrounded = fill_missing_metadata_with_llm(
            doc,
            header_span="\n".join(page_texts[:2]),
            gemini=gemini,
            settings=settings,
        )
        if ungrounded:
            doc["extraction"].setdefault("ungrounded_llm_fields", []).extend(ungrounded)
        history.append(
            {
                "step": "llm_assist_metadata",
                "ungrounded_rejected": len(ungrounded),
            }
        )
        changed = True

    # 3. Structural errors -> re-run section & citation parsing if OCR text changed
    if changed and pages:
        page_texts = [str(p.get("text", "") or "") for p in pages]
        sec = parse_sections(page_texts)
        if sec.facts and len(sec.facts) > len(doc.get("content", {}).get("facts", "")):
            doc["content"]["facts"] = sec.facts
        if sec.holding and len(sec.holding) > len(doc.get("content", {}).get("holding", "")):
            doc["content"]["holding"] = sec.holding
        if sec.paragraphs and len(sec.paragraphs) > len(doc.get("paragraphs", [])):
            doc["paragraphs"] = [
                {
                    "no": p.no,
                    "text": p.text,
                    "page_start": p.page_start,
                    "page_end": p.page_end,
                    "section": p.section,
                }
                for p in sec.paragraphs
            ]
        doc["citations"] = extract_citations("\n\n".join(page_texts))

    # Re-validate after automated remediation
    post_errors, post_conf, post_status = validate_document(doc, settings=settings)

    # Mark remaining high/medium errors as needs_human and enqueue for HITL
    for err in post_errors:
        if err.severity in ("high", "medium"):
            err.remediation["status"] = "needs_human"
        else:
            err.remediation["status"] = "pending"

    post_conf, post_status = validate_document_status_with_remediation(doc, post_errors)
    doc["extraction"]["confidence"] = post_conf
    doc["extraction"]["validation_status"] = post_status

    enqueue_review_items(doc, post_errors, settings=settings)
    return doc, post_errors


def validate_document_status_with_remediation(
    doc: Dict[str, Any],
    errors: List[ErrorRecord],
) -> Tuple[float, str]:
    from legal_rag.validation.rules import compute_confidence_and_status

    return compute_confidence_and_status(doc, errors)
