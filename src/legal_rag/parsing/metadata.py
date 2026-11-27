"""Label-anchored regex metadata extraction for NKP Supreme Court verdicts."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

from legal_rag.extraction.normalize import (
    devanagari_to_ascii_digits,
    normalize_identifier,
    normalize_text,
)
from legal_rag.validation.bs_date import parse_and_validate_bs_date

CASE_NUMBER_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "labelled_case_no",
        re.compile(
            r"(?:मुद्दा\s*नं\.?|रिट\s*नं\.?|दर्ता\s*नं\.?|निर्णय\s*नं\.?|नि\.?\s*नं\.?|अपील\s*नं\.?)"
            r"\s*[:ः\-]?\s*([०-९0-9]{2,4}\s*[-–/]\s*[A-Za-z०-९0-9]{1,6}\s*[-–/]\s*[०-९0-9]{1,6}|[०-९0-9]{3,6})"
        ),
    ),
    (
        "standard_nkp_code",
        re.compile(
            r"\b([०-९0-9]{3}\s*[-–/]\s*[A-Za-z]{1,4}\s*[-–/]\s*[०-९0-9]{2,6})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "samvat_case_no",
        re.compile(
            r"(?:सं\.?\s*|सम्वत्\s*)([०-९0-9]{4}\s*(?:सालको)?\s*(?:दे\.|फौ\.|रि\.|मु\.|अ\.)[^।\n]{1,25}?नं\.?\s*[०-९0-9]+)"
        ),
    ),
]

DATE_LABEL_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    (
        "decision_date_labelled",
        re.compile(
            r"(?:फैसला\s*मिति|निर्णय\s*मिति|आदेश\s*मिति)\s*[:ः\-]?\s*"
            r"([०-९0-9]{4}\s*[।./\-]\s*[०-९0-9]{1,2}\s*[।./\-]\s*[०-९0-9]{1,2}(?:\s*[।./\-]\s*[०-९0-9])?)"
        ),
    ),
    (
        "generic_date_labelled",
        re.compile(
            r"(?:मिति)\s*[:ः\-]?\s*"
            r"([०-९0-9]{4}\s*[।./\-]\s*[०-९0-9]{1,2}\s*[।./\-]\s*[०-९0-9]{1,2}(?:\s*[।./\-]\s*[०-९0-9])?)"
        ),
    ),
    (
        "samvat_date_inline",
        re.compile(
            r"(?:सम्वत्|संवत्|इति\s*संवत्)\s*([०-९0-9]{4})\s*साल\s*([ऀ-ॿ]+)\s*([०-९0-9]{1,2})\s*गते"
        ),
    ),
    (
        "bare_bs_date",
        re.compile(
            r"\b([०-९0-9]{4}\s*[।./\-]\s*[०-९0-9]{1,2}\s*[।./\-]\s*[०-९0-9]{1,2}(?:\s*[।./\-]\s*[०-९0-9])?)\b"
        ),
    ),
]

NEPALI_MONTHS = {
    "बैशाख": 1, "वैशाख": 1,
    "जेठ": 2, "जेष्ठ": 2,
    "असार": 3, "आषाढ": 3,
    "साउन": 4, "श्रावण": 4,
    "भदौ": 5, "भाद्र": 5,
    "असोज": 6, "आश्विन": 6,
    "कात्तिक": 7, "कार्तिक": 7,
    "मंसिर": 8, "मार्ग": 8, "मङ्सिर": 8,
    "पुस": 9, "पौष": 9,
    "माघ": 10,
    "फागुन": 11, "फाल्गुन": 11,
    "चैत": 12, "चैत्र": 12,
}

BENCH_TYPES = [
    ("बृहत् पूर्ण इजलास", re.compile(r"बृहत्\s*पूर्ण\s*इजलास")),
    ("पूर्ण इजलास", re.compile(r"पूर्ण\s*इजलास")),
    ("विशेष इजलास", re.compile(r"विशेष\s*इजलास")),
    ("संयुक्त इजलास", re.compile(r"संयुक्त\s*इजलास")),
    ("एकल इजलास", re.compile(r"एकल\s*इजलास")),
]

CASE_TYPE_KEYWORDS = [
    "उत्प्रेषण",
    "परमादेश",
    "बन्दीप्रत्यक्षीकरण",
    "प्रतिषेध",
    "अधिकारपृच्छा",
    "रिट निवेदन",
    "पुनरावेदन",
    "दोहोर्‍याई पाउँ",
    "साधक",
    "मुद्दा",
]


def _clean_party_fragment(raw: str) -> List[str]:
    text = re.sub(r"\s+", " ", raw).strip(" :-।,")
    # Drop trailing procedural clauses like "समेत विरुद्ध" or "तर्फबाट"
    text = re.split(r"\b(?:विरुद्ध|विपक्षी|तर्फबाट|समेत\s*१)\b", text)[0].strip(" :-।,")
    if not text:
        return []
    parts = [p.strip(" :-।,") for p in re.split(r"\s*(?:,|तथा)\s*", text) if p.strip(" :-।,")]
    return parts[:5]


def extract_metadata_regex(
    pages_text: List[str],
    min_year: int = 1990,
    max_year: int = 2100,
) -> Dict[str, Any]:
    """Extract verdict metadata deterministically from the opening pages."""
    header_text = normalize_text("\n".join(pages_text[:2]) if pages_text else "")
    full_text = normalize_text("\n".join(pages_text) if pages_text else "")
    matched_patterns: Dict[str, str] = {}

    # 1. Court
    court = None
    if "सर्वोच्च अदालत" in header_text or "सर्वोच्च अदालत" in full_text[:1500]:
        court = "सर्वोच्च अदालत"
        matched_patterns["court"] = "exact_supreme_court"
    elif m := re.search(r"(उच्च अदालत[^\n।]{0,30}|जिल्ला अदालत[^\n।]{0,30})", header_text):
        court = m.group(1).strip()
        matched_patterns["court"] = "lower_court_regex"

    # 2. Case type
    case_type = None
    if m := re.search(r"(?:मुद्दा|विषय)\s*[:ः\-]\s*([^\n।]{2,80})", header_text):
        case_type = m.group(1).strip(" :-।")
        matched_patterns["case_type"] = "label_mudda_bishaya"
    else:
        for kw in CASE_TYPE_KEYWORDS:
            if kw in header_text:
                case_type = kw
                matched_patterns["case_type"] = f"keyword:{kw}"
                break

    # 3. Case numbers
    case_numbers: List[Dict[str, str]] = []
    seen_norm: set[str] = set()
    for pat_name, pat in CASE_NUMBER_PATTERNS:
        for m in pat.finditer(header_text):
            raw_val = m.group(1).strip(" :-।")
            norm_val = normalize_identifier(raw_val).replace(" ", "")
            if norm_val and norm_val not in seen_norm:
                seen_norm.add(norm_val)
                case_numbers.append({"raw": raw_val, "norm": norm_val})
                matched_patterns.setdefault("case_numbers", pat_name)

    # 4. Decision date (BS)
    decision_date: Dict[str, Any] | None = None
    search_pool = header_text + "\n" + full_text[-2500:]
    for pat_name, pat in DATE_LABEL_PATTERNS:
        m = pat.search(search_pool)
        if not m:
            continue
        if pat_name == "samvat_date_inline":
            yr_raw, mon_name, day_raw = m.group(1), m.group(2).strip(), m.group(3)
            mon_num = NEPALI_MONTHS.get(mon_name)
            if mon_num:
                yr_ascii = devanagari_to_ascii_digits(yr_raw)
                day_ascii = devanagari_to_ascii_digits(day_raw)
                candidate = f"{yr_ascii}-{mon_num:02d}-{int(day_ascii):02d}"
                parsed = parse_and_validate_bs_date(candidate, min_year=min_year, max_year=max_year)
                decision_date = {
                    "raw": m.group(0),
                    "year": parsed.year,
                    "month": parsed.month,
                    "day": parsed.day,
                    "norm": parsed.norm,
                }
                matched_patterns["decision_date_bs"] = pat_name
                break
        else:
            raw_dt = m.group(1).strip()
            parsed = parse_and_validate_bs_date(raw_dt, min_year=min_year, max_year=max_year)
            if parsed.year is not None:
                decision_date = {
                    "raw": raw_dt,
                    "year": parsed.year,
                    "month": parsed.month,
                    "day": parsed.day,
                    "norm": parsed.norm,
                }
                matched_patterns["decision_date_bs"] = pat_name
                break

    year_bs = str(decision_date["year"]) if decision_date and decision_date.get("year") else None
    if not year_bs:
        if m := re.search(r"(?:सम्वत्|संवत्|साल)\s*([०-९0-9]{4})", header_text):
            year_bs = devanagari_to_ascii_digits(m.group(1))
            matched_patterns["year_bs"] = "samvat_year"

    # 5. Bench type & Judges
    bench_type = None
    for b_name, b_re in BENCH_TYPES:
        if b_re.search(header_text):
            bench_type = b_name
            matched_patterns["bench_type"] = b_name
            break

    judges: List[str] = []
    judge_pat = re.compile(
        r"(?:सम्माननीय\s*प्रधान\s*न्यायाधीश|माननीय\s*(?:प्रधान\s*)?न्यायाधीश|मा\.?\s*न्या\.?|न्यायाधीश(?!हरू))\s*(?:श्री\s*)?([^\n।:]{3,80})"
    )
    for m in judge_pat.finditer(header_text):
        frag = m.group(1).strip(" :-।,")
        # Split multiple judges separated by 'र' or ','
        for sub in re.split(r"\s+(?:र|तथा)\s+|,\s*", frag):
            cleaned = re.sub(r"^(?:श्री|माननीय|न्यायाधीश)\s+", "", sub).strip(" :-।,")
            if 3 <= len(cleaned) <= 60 and cleaned not in judges:
                judges.append(cleaned)
    if judges:
        matched_patterns["judges"] = "judge_title_regex"

    # 6. Litigants
    plaintiffs: List[str] = []
    defendants: List[str] = []
    for line in header_text.splitlines():
        if m := re.search(r"(?:वादी|निवेदक|पुनरावेदक)\s*[:ः\-]\s*(.+)", line):
            for p in _clean_party_fragment(m.group(1)):
                if p not in plaintiffs:
                    plaintiffs.append(p)
        if m := re.search(r"(?:प्रतिवादी|विपक्षी|प्रत्यर्थी)\s*[:ः\-]\s*(.+)", line):
            for d in _clean_party_fragment(m.group(1)):
                if d not in defendants:
                    defendants.append(d)
    if plaintiffs:
        matched_patterns["plaintiff_applicant"] = "label_regex"
    if defendants:
        matched_patterns["defendant_respondent"] = "label_regex"

    return {
        "metadata": {
            "case_type": case_type,
            "case_numbers": case_numbers,
            "decision_date_bs": decision_date,
            "year_bs": year_bs,
            "bench": {
                "judges": judges,
                "bench_type": bench_type,
            },
            "court": court,
        },
        "litigants": {
            "plaintiff_applicant": plaintiffs,
            "defendant_respondent": defendants,
        },
        "matched_patterns": matched_patterns,
    }
