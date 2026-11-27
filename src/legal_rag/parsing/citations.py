"""Deterministic legal citation extraction (Acts, Rules, Sections, Precedents)."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from legal_rag.extraction.normalize import devanagari_to_ascii_digits, normalize_text

# Note: exclude Devanagari Danda (\u0964, \u0965) and newlines from title span
DEV_WORD = r"[\u0900-\u0963\u0966-\u097F\(\)\-]+"
ACT_RE = re.compile(
    rf"((?:{DEV_WORD}[ \t]+){{1,5}}ऐन(?:,[ \t]*[०-९0-9]{{4}})?)"
)
RULE_RE = re.compile(
    rf"((?:{DEV_WORD}[ \t]+){{1,5}}नियमावली(?:,[ \t]*[०-९0-9]{{4}})?)"
)
SECTION_RE = re.compile(
    r"(?:दफा|धारा)\s*([०-९0-9]+(?:\s*\([०-९0-9क-ह]+\))?)"
)
RULE_NO_RE = re.compile(
    r"नियम\s*([०-९0-9]+(?:\s*\([०-९0-9क-ह]+\))?)"
)
PRECEDENT_RE = re.compile(
    r"(ने\.?\s*का\.?\s*प\.?\s*[०-९0-9]{4}[^\n।]{0,45}?(?:नि\.?\s*नं\.?|निर्णय\s*नं\.?)\s*[०-९0-9]+)"
)
PRECEDENT_FALLBACK_RE = re.compile(
    r"((?:नि\.?\s*नं\.?|निर्णय\s*नं\.?)\s*[०-९0-9]{3,6})"
)


def _clean_title(title: str) -> str:
    cleaned = re.sub(r"\s+", " ", title).strip(" ,।-:")
    # Strip common leading conjunctions/prepositions
    cleaned = re.sub(r"^(?:तथा|एवं|र|उक्त|प्रचलित|सो|यस)\s+", "", cleaned)
    return cleaned.strip(" ,।-:")


def extract_citations(full_text: str) -> Dict[str, Any]:
    """Extract cited Acts, Rules/Niyamawali, and NKP Precedents (नजिर)."""
    text = normalize_text(full_text)

    acts_map: Dict[str, set[str]] = {}
    for m in ACT_RE.finditer(text):
        act_name = _clean_title(m.group(1))
        if len(act_name) < 5:
            continue
        window = text[m.end() : m.end() + 80]
        secs = [devanagari_to_ascii_digits(s.strip()) for s in SECTION_RE.findall(window)]
        bucket = acts_map.setdefault(act_name, set())
        bucket.update(secs)

    # Also capture standalone sections if mentioned before "ऐन" in a small window
    for m in ACT_RE.finditer(text):
        act_name = _clean_title(m.group(1))
        if act_name in acts_map:
            pre_window = text[max(0, m.start() - 60) : m.start()]
            secs = [devanagari_to_ascii_digits(s.strip()) for s in SECTION_RE.findall(pre_window)]
            acts_map[act_name].update(secs)

    acts: List[Dict[str, Any]] = [
        {"name": name, "sections": sorted(secs)}
        for name, secs in acts_map.items()
    ]

    rules_map: Dict[str, set[str]] = {}
    for m in RULE_RE.finditer(text):
        rule_name = _clean_title(m.group(1))
        if len(rule_name) < 7:
            continue
        window = text[m.end() : m.end() + 80]
        rnos = [devanagari_to_ascii_digits(r.strip()) for r in RULE_NO_RE.findall(window)]
        bucket = rules_map.setdefault(rule_name, set())
        bucket.update(rnos)

    rules: List[Dict[str, Any]] = []
    for name, rnos in rules_map.items():
        if rnos:
            for rno in sorted(rnos):
                rules.append({"name": name, "rule_no": rno})
        else:
            rules.append({"name": name, "rule_no": None})

    seen_prec: set[str] = set()
    precedents: List[Dict[str, str]] = []
    for pat in (PRECEDENT_RE, PRECEDENT_FALLBACK_RE):
        for m in pat.finditer(text):
            raw = re.sub(r"\s+", " ", m.group(1)).strip(" ,।")
            norm = devanagari_to_ascii_digits(raw)
            if norm not in seen_prec:
                seen_prec.add(norm)
                precedents.append({"raw": raw, "norm": norm})

    return {
        "acts": acts,
        "rules": rules,
        "precedents": precedents,
    }
