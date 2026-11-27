"""Registry of deterministic validation rules and confidence scoring."""

from __future__ import annotations

import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from legal_rag.config import Settings, get_settings
from legal_rag.extraction.normalize import (
    devanagari_ratio,
    devanagari_to_ascii_digits,
    find_mixed_script_numbers,
)
from legal_rag.extraction.ocr_gemini import BAD_FINISH_REASONS, has_degenerate_repetition
from legal_rag.validation.bs_date import parse_and_validate_bs_date

CASE_NO_VALID_RE = re.compile(
    r"^(?:\d{2,4}-[A-Za-z0-9]{1,6}-\d{1,6}|\d{3,6}|.+नं\.?\s*\d+)$"
)


@dataclass
class ErrorRecord:
    """Structured validation error conforming to ingestion_error_log.json schema."""

    error_id: str
    doc_id: str
    rule_id: str
    error_type: str  # ocr | numeric | metadata | structural | llm
    severity: str    # high | medium | low
    page: Optional[int]
    fields: List[str]
    expected: str
    found: str
    message: str
    remediation: Dict[str, str] = field(
        default_factory=lambda: {"action": "none", "status": "pending"}
    )
    detected_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _make_error(
    doc_id: str,
    rule_id: str,
    error_type: str,
    severity: str,
    fields: List[str],
    expected: str,
    found: str,
    message: str,
    page: Optional[int] = None,
    action: str = "review",
    status: str = "pending",
) -> ErrorRecord:
    return ErrorRecord(
        error_id=str(uuid.uuid4()),
        doc_id=doc_id,
        rule_id=rule_id,
        error_type=error_type,
        severity=severity,
        page=page,
        fields=fields,
        expected=expected,
        found=found,
        message=message,
        remediation={"action": action, "status": status},
    )


RuleFunc = Callable[[Dict[str, Any], Settings], List[ErrorRecord]]
RULE_REGISTRY: List[RuleFunc] = []


def register_rule(fn: RuleFunc) -> RuleFunc:
    RULE_REGISTRY.append(fn)
    return fn


@register_rule
def rule_ocr_checks(doc: Dict[str, Any], settings: Settings) -> List[ErrorRecord]:
    doc_id = doc["doc_id"]
    pages = doc.get("extraction", {}).get("pages", [])
    errors: List[ErrorRecord] = []
    for p in pages:
        pno = p.get("page_num")
        fr = str(p.get("finish_reason", "")).upper()
        text = str(p.get("text", "") or "")
        dev_r = p.get("devanagari_ratio")
        if dev_r is None:
            dev_r = devanagari_ratio(text)

        if fr in BAD_FINISH_REASONS or p.get("level_used") == "L5":
            errors.append(
                _make_error(
                    doc_id=doc_id,
                    rule_id="OCR_RECITATION",
                    error_type="ocr",
                    severity="high",
                    page=pno,
                    fields=[f"pages[{pno}].finish_reason"],
                    expected="STOP",
                    found=fr or "L5",
                    message=f"Page {pno} ended with non-normal finish_reason={fr}.",
                    action="retry_L3_or_L4",
                )
            )
        if len(text.strip()) < 30:
            errors.append(
                _make_error(
                    doc_id=doc_id,
                    rule_id="OCR_EMPTY_PAGE",
                    error_type="ocr",
                    severity="high",
                    page=pno,
                    fields=[f"pages[{pno}].text"],
                    expected=">= 30 chars",
                    found=f"{len(text.strip())} chars",
                    message=f"Page {pno} OCR output is blank or nearly empty.",
                    action="retry_next_ocr_level",
                )
            )
        elif dev_r < settings.ocr_min_devanagari_ratio:
            errors.append(
                _make_error(
                    doc_id=doc_id,
                    rule_id="OCR_LOW_DEVANAGARI",
                    error_type="ocr",
                    severity="medium",
                    page=pno,
                    fields=[f"pages[{pno}].devanagari_ratio"],
                    expected=f">= {settings.ocr_min_devanagari_ratio:.2f}",
                    found=f"{dev_r:.2f}",
                    message=f"Page {pno} Devanagari ratio {dev_r:.2f} below threshold.",
                    action="retry_L2_or_L4",
                )
            )
        if has_degenerate_repetition(text):
            errors.append(
                _make_error(
                    doc_id=doc_id,
                    rule_id="OCR_REPETITION_LOOP",
                    error_type="ocr",
                    severity="medium",
                    page=pno,
                    fields=[f"pages[{pno}].text"],
                    expected="non-repetitive text",
                    found="repeating n-gram loop",
                    message=f"Page {pno} contains degenerate n-gram repetition.",
                    action="retry_L3",
                )
            )
    return errors


@register_rule
def rule_date_checks(doc: Dict[str, Any], settings: Settings) -> List[ErrorRecord]:
    doc_id = doc["doc_id"]
    dt_obj = doc.get("metadata", {}).get("decision_date_bs")
    if not dt_obj or not dt_obj.get("raw"):
        return [
            _make_error(
                doc_id=doc_id,
                rule_id="DATE_MISSING",
                error_type="metadata",
                severity="high",
                page=1,
                fields=["metadata.decision_date_bs"],
                expected="valid BS decision date",
                found="missing",
                message="Decision date (फैसला मिति) could not be extracted.",
                action="reocr_header_strip_or_hitl",
            )
        ]

    res = parse_and_validate_bs_date(
        str(dt_obj.get("raw", "")),
        min_year=settings.bs_min_year,
        max_year=settings.bs_max_year,
    )
    errors: List[ErrorRecord] = []
    if not res.is_valid:
        errors.append(
            _make_error(
                doc_id=doc_id,
                rule_id="DATE_INVALID_BS",
                error_type="numeric",
                severity="high",
                page=1,
                fields=["metadata.decision_date_bs"],
                expected="valid BS calendar date (1990-2100)",
                found=str(dt_obj.get("raw")),
                message=res.error_reason or "Invalid Bikram Sambat date.",
                action="reocr_header_strip_or_hitl",
            )
        )
    elif res.is_future:
        errors.append(
            _make_error(
                doc_id=doc_id,
                rule_id="DATE_FUTURE",
                error_type="numeric",
                severity="high",
                page=1,
                fields=["metadata.decision_date_bs"],
                expected="date <= today",
                found=str(res.norm or dt_obj.get("raw")),
                message="Decision date is in the future relative to today.",
                action="queue_hitl",
            )
        )
    return errors


@register_rule
def rule_case_number_checks(doc: Dict[str, Any], settings: Settings) -> List[ErrorRecord]:
    doc_id = doc["doc_id"]
    meta = doc.get("metadata", {})
    case_nums = meta.get("case_numbers") or []
    errors: List[ErrorRecord] = []

    if not case_nums:
        errors.append(
            _make_error(
                doc_id=doc_id,
                rule_id="CASE_NO_MALFORMED",
                error_type="numeric",
                severity="high",
                page=1,
                fields=["metadata.case_numbers"],
                expected="at least one valid case number (e.g. 079-WO-1234)",
                found="missing",
                message="No case number extracted.",
                action="reocr_header_strip_or_hitl",
            )
        )
        return errors

    valid_any = False
    dec_year = None
    if meta.get("decision_date_bs") and meta["decision_date_bs"].get("year"):
        dec_year = int(meta["decision_date_bs"]["year"])

    for idx, c in enumerate(case_nums):
        norm = str(c.get("norm", "") or devanagari_to_ascii_digits(str(c.get("raw", ""))))
        if CASE_NO_VALID_RE.match(norm):
            valid_any = True
        if dec_year:
            # Check leading 3-digit (079 -> 2079) or 4-digit BS year (2079)
            m3 = re.match(r"^(0\d{2})-", norm)
            m4 = re.match(r"^(20\d{2})\b", norm)
            case_yr = (2000 + int(m3.group(1))) if m3 else (int(m4.group(1)) if m4 else None)
            if case_yr and case_yr > dec_year:
                errors.append(
                    _make_error(
                        doc_id=doc_id,
                        rule_id="CASE_NO_YEAR_MISMATCH",
                        error_type="numeric",
                        severity="medium",
                        page=1,
                        fields=[f"metadata.case_numbers[{idx}]"],
                        expected=f"case year <= {dec_year}",
                        found=f"{case_yr} in {norm}",
                        message=f"Case number year {case_yr} is later than decision year {dec_year}.",
                        action="queue_hitl",
                    )
                )

    if not valid_any:
        errors.append(
            _make_error(
                doc_id=doc_id,
                rule_id="CASE_NO_MALFORMED",
                error_type="numeric",
                severity="high",
                page=1,
                fields=["metadata.case_numbers"],
                expected="valid NKP case number pattern",
                found=str([c.get("norm") for c in case_nums]),
                message="Extracted case numbers do not match known NKP formats.",
                action="reocr_header_strip_or_hitl",
            )
        )
    return errors


@register_rule
def rule_mixed_script_digits(doc: Dict[str, Any], settings: Settings) -> List[ErrorRecord]:
    doc_id = doc["doc_id"]
    pages = doc.get("extraction", {}).get("pages", [])
    errors: List[ErrorRecord] = []
    for p in pages:
        mixed = find_mixed_script_numbers(str(p.get("text", "") or ""))
        if mixed:
            errors.append(
                _make_error(
                    doc_id=doc_id,
                    rule_id="DIGIT_MIXED_SCRIPT",
                    error_type="numeric",
                    severity="low",
                    page=p.get("page_num"),
                    fields=[f"pages[{p.get('page_num')}].text"],
                    expected="single script per numeric token",
                    found=", ".join(mixed[:5]),
                    message=f"Mixed Devanagari/ASCII digits found: {', '.join(mixed[:5])}.",
                    action="normalize_digits",
                )
            )
    return errors


@register_rule
def rule_bench_and_parties(doc: Dict[str, Any], settings: Settings) -> List[ErrorRecord]:
    doc_id = doc["doc_id"]
    bench = doc.get("metadata", {}).get("bench", {})
    judges = bench.get("judges") or []
    bench_type = bench.get("bench_type") or ""
    litigants = doc.get("litigants", {})
    plaintiffs = litigants.get("plaintiff_applicant") or []
    defendants = litigants.get("defendant_respondent") or []
    errors: List[ErrorRecord] = []

    if not judges:
        errors.append(
            _make_error(
                doc_id=doc_id,
                rule_id="JUDGES_MISSING",
                error_type="metadata",
                severity="medium",
                page=1,
                fields=["metadata.bench.judges"],
                expected=">= 1 judge name",
                found="empty",
                message="No judge names extracted.",
                action="llm_assist_or_hitl",
            )
        )
    elif bench_type:
        count = len(judges)
        if "एकल" in bench_type and count != 1:
            errors.append(
                _make_error(
                    doc_id=doc_id,
                    rule_id="BENCH_COUNT_MISMATCH",
                    error_type="metadata",
                    severity="medium",
                    page=1,
                    fields=["metadata.bench.judges", "metadata.bench.bench_type"],
                    expected="1 judge for एकल इजलास",
                    found=f"{count} judges",
                    message=f"Bench type '{bench_type}' expects 1 judge, found {count}.",
                    action="queue_hitl",
                )
            )
        elif "संयुक्त" in bench_type and count < 2:
            errors.append(
                _make_error(
                    doc_id=doc_id,
                    rule_id="BENCH_COUNT_MISMATCH",
                    error_type="metadata",
                    severity="medium",
                    page=1,
                    fields=["metadata.bench.judges", "metadata.bench.bench_type"],
                    expected=">= 2 judges for संयुक्त इजलास",
                    found=f"{count} judge(s)",
                    message=f"Bench type '{bench_type}' expects >=2 judges, found {count}.",
                    action="queue_hitl",
                )
            )
        elif "पूर्ण" in bench_type and count < 3:
            errors.append(
                _make_error(
                    doc_id=doc_id,
                    rule_id="BENCH_COUNT_MISMATCH",
                    error_type="metadata",
                    severity="medium",
                    page=1,
                    fields=["metadata.bench.judges", "metadata.bench.bench_type"],
                    expected=">= 3 judges for पूर्ण इजलास",
                    found=f"{count} judge(s)",
                    message=f"Bench type '{bench_type}' expects >=3 judges, found {count}.",
                    action="queue_hitl",
                )
            )

    if not plaintiffs or not defendants:
        missing_sides = []
        if not plaintiffs:
            missing_sides.append("litigants.plaintiff_applicant")
        if not defendants:
            missing_sides.append("litigants.defendant_respondent")
        errors.append(
            _make_error(
                doc_id=doc_id,
                rule_id="PARTIES_MISSING",
                error_type="metadata",
                severity="medium",
                page=1,
                fields=missing_sides,
                expected="non-empty plaintiff and defendant",
                found=f"missing {', '.join(missing_sides)}",
                message="Plaintiff/applicant or defendant/respondent is empty.",
                action="llm_assist_or_hitl",
            )
        )
    return errors


@register_rule
def rule_structural_checks(doc: Dict[str, Any], settings: Settings) -> List[ErrorRecord]:
    doc_id = doc["doc_id"]
    content = doc.get("content", {})
    facts = str(content.get("facts", "") or "").strip()
    holding = str(content.get("holding", "") or "").strip()
    paragraphs = doc.get("paragraphs") or []
    extraction = doc.get("extraction", {})
    pages = extraction.get("pages") or []
    expected_pages = doc.get("source", {}).get("page_count")
    errors: List[ErrorRecord] = []

    if len(facts) < 80:
        errors.append(
            _make_error(
                doc_id=doc_id,
                rule_id="FACTS_MISSING",
                error_type="structural",
                severity="high",
                page=1,
                fields=["content.facts"],
                expected=">= 80 chars in तथ्य/facts section",
                found=f"{len(facts)} chars",
                message="Facts section (तथ्य) missing or too short.",
                action="rerun_section_parser",
            )
        )

    if len(holding) < 80:
        errors.append(
            _make_error(
                doc_id=doc_id,
                rule_id="HOLDING_MISSING",
                error_type="structural",
                severity="high",
                page=None,
                fields=["content.holding"],
                expected=">= 80 chars in ठहर/holding section",
                found=f"{len(holding)} chars",
                message="Holding section (ठहर/निर्णय) missing or too short.",
                action="rerun_section_parser",
            )
        )

    if not paragraphs:
        errors.append(
            _make_error(
                doc_id=doc_id,
                rule_id="PARAGRAPH_NONE",
                error_type="structural",
                severity="high",
                page=None,
                fields=["paragraphs"],
                expected=">= 1 numbered प्रकरण",
                found="0 paragraphs",
                message="Zero numbered paragraphs (प्रकरण) detected.",
                action="rerun_section_parser",
            )
        )
    else:
        seen: set[int] = set()
        prev = None
        for idx, p in enumerate(paragraphs):
            no = int(p["no"])
            if no in seen:
                errors.append(
                    _make_error(
                        doc_id=doc_id,
                        rule_id="PARAGRAPH_DUPLICATE",
                        error_type="structural",
                        severity="medium",
                        page=p.get("page_start"),
                        fields=[f"paragraphs[{idx}]"],
                        expected="unique paragraph numbers",
                        found=f"duplicate {no}",
                        message=f"Duplicate प्रकरण number {no} detected.",
                        action="queue_hitl",
                    )
                )
            seen.add(no)
            if prev is not None and no > prev + 1:
                missing_nos = list(range(prev + 1, no))
                errors.append(
                    _make_error(
                        doc_id=doc_id,
                        rule_id="PARAGRAPH_GAP",
                        error_type="structural",
                        severity="medium",
                        page=p.get("page_start"),
                        fields=[f"paragraphs[{idx}]"],
                        expected=str(prev + 1),
                        found=f"{no} (missing {missing_nos})",
                        message=f"Paragraph numbering jumped from {prev} to {no}.",
                        action="retry_L3_page",
                    )
                )
            prev = no

    for dup in extraction.get("paragraph_duplicates", []):
        if not any(e.rule_id == "PARAGRAPH_DUPLICATE" and str(dup) in e.found for e in errors):
            errors.append(
                _make_error(
                    doc_id=doc_id,
                    rule_id="PARAGRAPH_DUPLICATE",
                    error_type="structural",
                    severity="medium",
                    page=None,
                    fields=["paragraphs"],
                    expected="unique paragraph numbers",
                    found=f"duplicate {dup}",
                    message=f"Duplicate प्रकरण number {dup} observed during parsing.",
                    action="queue_hitl",
                )
            )

    if expected_pages is not None and pages and len(pages) != int(expected_pages):
        errors.append(
            _make_error(
                doc_id=doc_id,
                rule_id="PAGE_COUNT_MISMATCH",
                error_type="structural",
                severity="medium",
                page=None,
                fields=["extraction.pages", "source.page_count"],
                expected=str(expected_pages),
                found=str(len(pages)),
                message=f"OCR'd page count ({len(pages)}) != PDF page count ({expected_pages}).",
                action="reprocess_pdf",
            )
        )
    return errors


@register_rule
def rule_citation_and_llm_checks(doc: Dict[str, Any], settings: Settings) -> List[ErrorRecord]:
    doc_id = doc["doc_id"]
    citations = doc.get("citations", {})
    errors: List[ErrorRecord] = []

    for idx, rule in enumerate(citations.get("rules", [])):
        if not rule.get("rule_no"):
            errors.append(
                _make_error(
                    doc_id=doc_id,
                    rule_id="CITATION_UNPARSEABLE",
                    error_type="structural",
                    severity="low",
                    page=None,
                    fields=[f"citations.rules[{idx}]"],
                    expected="rule name with rule_no",
                    found=str(rule.get("name")),
                    message=f"Niyamawali '{rule.get('name')}' found without specific rule number.",
                    action="ignore_or_enrich",
                )
            )

    for item in doc.get("extraction", {}).get("ungrounded_llm_fields", []):
        errors.append(
            _make_error(
                doc_id=doc_id,
                rule_id="LLM_NOT_GROUNDED",
                error_type="llm",
                severity="high",
                page=1,
                fields=[str(item.get("field", "metadata"))],
                expected="verbatim substring in OCR text",
                found=str(item.get("value", "")),
                message="LLM-extracted field rejected because it was not grounded in OCR text.",
                action="discard_and_queue_hitl",
            )
        )
    return errors


def compute_confidence_and_status(
    doc: Dict[str, Any],
    errors: List[ErrorRecord],
) -> tuple[float, str]:
    """Compute [0, 1] confidence score and validation_status."""
    extraction = doc.get("extraction", {})
    levels = extraction.get("ocr_levels_used") or {}
    total_pages = max(1, len(levels))
    l1_pages = sum(1 for lv in levels.values() if lv in ("L1", "TEXT_LAYER"))
    l1_frac = l1_pages / total_pages

    para_count = len(doc.get("paragraphs") or [])
    para_score = min(1.0, para_count / 3.0)

    base = 0.50 * l1_frac + 0.50 * para_score
    # Ensure clean L1 docs with >=3 paragraphs reach >= 0.90
    if para_count >= 1 and l1_frac >= 0.5:
        base = max(base, 0.85 + 0.15 * l1_frac)

    penalty = 0.0
    unrecoverable_high = False
    for err in errors:
        rem_status = err.remediation.get("status", "pending")
        if rem_status == "resolved":
            continue
        if err.severity == "high":
            penalty += 0.25
            if rem_status in ("needs_human", "failed", "unrecoverable"):
                unrecoverable_high = True
        elif err.severity == "medium":
            penalty += 0.10
        elif err.severity == "low":
            penalty += 0.03

    confidence = round(max(0.0, min(1.0, base - penalty)), 4)

    if unrecoverable_high:
        status = "failed"
    elif confidence >= 0.85:
        status = "passed"
    elif confidence >= 0.60:
        status = "passed_with_warnings"
    else:
        status = "needs_review"

    return confidence, status


def validate_document(
    doc: Dict[str, Any],
    settings: Optional[Settings] = None,
) -> tuple[List[ErrorRecord], float, str]:
    """Run all registered validation rules against a processed verdict dict."""
    settings = settings or get_settings()
    errors: List[ErrorRecord] = []
    for rule_fn in RULE_REGISTRY:
        errors.extend(rule_fn(doc, settings))
    confidence, status = compute_confidence_and_status(doc, errors)
    return errors, confidence, status
