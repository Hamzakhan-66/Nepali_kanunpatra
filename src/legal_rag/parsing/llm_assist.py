"""Constrained LLM fallback for missing metadata with verbatim grounding verification."""

from __future__ import annotations

import json
import logging
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from legal_rag.config import Settings, get_settings
from legal_rag.extraction.normalize import normalize_identifier, normalize_text
from legal_rag.gemini_client import GeminiClient
from legal_rag.validation.bs_date import parse_and_validate_bs_date

logger = logging.getLogger(__name__)


def is_grounded_in_text(value: str, source_text: str, min_ratio: float = 0.90) -> bool:
    """Verify that an LLM-extracted value appears verbatim or with >= 0.90 fuzzy match."""
    val = normalize_text(value or "")
    src = normalize_text(source_text or "")
    if not val or not src:
        return False
    if val in src:
        return True
    # Sliding window fuzzy substring check over normalized whitespace
    val_compact = re.sub(r"\s+", " ", val)
    src_compact = re.sub(r"\s+", " ", src)
    if val_compact in src_compact:
        return True

    n = len(val_compact)
    if n < 3 or len(src_compact) < n:
        return False

    best = 0.0
    step = max(1, n // 4)
    for start in range(0, len(src_compact) - n + 1, step):
        window = src_compact[start : start + n + 4]
        ratio = SequenceMatcher(None, val_compact, window).ratio()
        if ratio >= min_ratio:
            return True
        if ratio > best:
            best = ratio
    return best >= min_ratio


def _extract_json_obj(raw_text: str) -> Dict[str, Any]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.MULTILINE)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}


def fill_missing_metadata_with_llm(
    parsed_doc: Dict[str, Any],
    header_span: str,
    gemini: GeminiClient,
    settings: Optional[Settings] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    """Use Gemini only for missing metadata fields, verifying verbatim grounding.

    Returns (updated_parsed_doc, ungrounded_events).
    """
    settings = settings or get_settings()
    meta = parsed_doc.setdefault("metadata", {})
    litigants = parsed_doc.setdefault("litigants", {})
    bench = meta.setdefault("bench", {"judges": [], "bench_type": None})

    missing: List[str] = []
    if not meta.get("case_type"):
        missing.append("case_type")
    if not meta.get("case_numbers"):
        missing.append("case_numbers")
    if not meta.get("decision_date_bs"):
        missing.append("decision_date_bs")
    if not bench.get("bench_type"):
        missing.append("bench_type")
    if not bench.get("judges"):
        missing.append("judges")
    if not litigants.get("plaintiff_applicant"):
        missing.append("plaintiff_applicant")
    if not litigants.get("defendant_respondent"):
        missing.append("defendant_respondent")

    if not missing or not gemini.is_configured:
        return parsed_doc, []

    prompt_path = settings.prompts_dir / "structure_extract_v1.md"
    template = (
        prompt_path.read_text(encoding="utf-8")
        if prompt_path.exists()
        else "Extract {missing_fields} as JSON with verbatim quotes from:\n{text_span}"
    )
    prompt = template.format(
        missing_fields=json.dumps(missing, ensure_ascii=False),
        text_span=header_span[:5000],
    )

    ungrounded: List[Dict[str, str]] = []
    try:
        resp = gemini.generate_text(
            prompt=prompt,
            temperature=0.0,
            response_mime_type="application/json",
            model=settings.gemini_fast_model,
            kind="extract",
        )
        extracted = _extract_json_obj(resp.text)
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM assist metadata extraction failed: %s", exc)
        return parsed_doc, []

    def _verify_str(field_name: str, candidate: Any) -> Optional[str]:
        if not isinstance(candidate, str) or not candidate.strip():
            return None
        if is_grounded_in_text(candidate, header_span, min_ratio=0.90):
            return normalize_text(candidate)
        ungrounded.append({"field": field_name, "value": candidate})
        return None

    def _verify_list(field_name: str, candidates: Any) -> List[str]:
        if not isinstance(candidates, list):
            return []
        verified: List[str] = []
        for item in candidates:
            ok = _verify_str(field_name, item)
            if ok:
                verified.append(ok)
        return verified

    if "case_type" in missing and extracted.get("case_type"):
        if ok := _verify_str("case_type", extracted["case_type"]):
            meta["case_type"] = ok

    if "case_numbers" in missing and extracted.get("case_numbers"):
        ok_nums = _verify_list("case_numbers", extracted["case_numbers"])
        if ok_nums:
            meta["case_numbers"] = [
                {"raw": v, "norm": normalize_identifier(v).replace(" ", "")}
                for v in ok_nums
            ]

    if "decision_date_bs" in missing and extracted.get("decision_date_bs"):
        if ok_dt := _verify_str("decision_date_bs", extracted["decision_date_bs"]):
            parsed_dt = parse_and_validate_bs_date(
                ok_dt,
                min_year=settings.bs_min_year,
                max_year=settings.bs_max_year,
            )
            meta["decision_date_bs"] = {
                "raw": ok_dt,
                "year": parsed_dt.year,
                "month": parsed_dt.month,
                "day": parsed_dt.day,
                "norm": parsed_dt.norm,
            }
            if parsed_dt.year:
                meta["year_bs"] = str(parsed_dt.year)

    if "bench_type" in missing and extracted.get("bench_type"):
        if ok_bt := _verify_str("bench_type", extracted["bench_type"]):
            bench["bench_type"] = ok_bt

    if "judges" in missing and extracted.get("judges"):
        if ok_j := _verify_list("judges", extracted["judges"]):
            bench["judges"] = ok_j

    if "plaintiff_applicant" in missing and extracted.get("plaintiff_applicant"):
        if ok_p := _verify_list("plaintiff_applicant", extracted["plaintiff_applicant"]):
            litigants["plaintiff_applicant"] = ok_p

    if "defendant_respondent" in missing and extracted.get("defendant_respondent"):
        if ok_d := _verify_list("defendant_respondent", extracted["defendant_respondent"]):
            litigants["defendant_respondent"] = ok_d

    return parsed_doc, ungrounded
