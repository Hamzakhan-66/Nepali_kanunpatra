"""Deterministic section splitting (facts / holding) and monotonic प्रकरण detection."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from legal_rag.extraction.normalize import devanagari_to_ascii_digits, normalize_text

FACTS_HEADING_RE = re.compile(
    r"^\s*\*{0,2}(?:मुद्दाको\s+संक्षिप्त\s+तथ्य|संक्षिप्त\s+तथ्य|तथ्य\s+खण्ड|तथ्य)\*{0,2}\s*[:ः\-।]?\s*$",
    re.MULTILINE,
)
HOLDING_HEADING_RE = re.compile(
    r"^\s*\*{0,2}(?:अदालतको\s+ठहर|ठहर\s+खण्ड|आदेश\s+खण्ड|ठहर|निर्णय|फैसला|आदेश)\*{0,2}\s*[:ः\-।]?\s*$",
    re.MULTILINE,
)

# Inline heading fallbacks when heading is followed by text on the same line
FACTS_INLINE_RE = re.compile(
    r"(?:^|\n)\s*\*{0,2}(?:मुद्दाको\s+संक्षिप्त\s+तथ्य|संक्षिप्त\s+तथ्य|तथ्य\s+खण्ड|तथ्य)\*{0,2}\s*[:ः\-]\s*",
)
HOLDING_INLINE_RE = re.compile(
    r"(?:^|\n)\s*\*{0,2}(?:अदालतको\s+ठहर|ठहर\s+खण्ड|आदेश\s+खण्ड|ठहर|निर्णय|फैसला)\*{0,2}\s*[:ः\-]\s*",
)

# Numbered paragraph (प्रकरण) marker at start of line: e.g., "१. ", "12) ", "प्रकरण ३."
PRAKARAN_LINE_RE = re.compile(
    r"^\s*(?:प्रकरण\s*)?([०-९0-9]{1,3})\s*[\.\)।\)]\s+(.+)$"
)
PAGE_MARKER_RE = re.compile(r"^---\s*PAGE\s+(\d+)\s*---\s*$")


@dataclass
class ParsedParagraph:
    """One numbered प्रकरण extracted from the verdict."""

    no: int
    text: str
    page_start: int
    page_end: int
    section: str = "holding"


@dataclass
class SectionsResult:
    """Structured facts, holding, and numbered paragraphs."""

    facts: str
    holding: str
    paragraphs: List[ParsedParagraph] = field(default_factory=list)
    paragraph_gaps: List[Tuple[int, int]] = field(default_factory=list)
    paragraph_duplicates: List[int] = field(default_factory=list)


def split_facts_and_holding(full_text: str) -> Tuple[str, str]:
    """Locate तथ्य and ठहर/निर्णय/फैसला headings and split text by offset."""
    clean = normalize_text(full_text)
    if not clean:
        return "", ""

    facts_match = FACTS_HEADING_RE.search(clean) or FACTS_INLINE_RE.search(clean)
    # Search for holding heading AFTER facts_match when facts_match exists (NKP puts "फैसला" before "तथ्य खण्ड")
    search_start = facts_match.end() if facts_match else 0
    holding_match = (
        HOLDING_HEADING_RE.search(clean, pos=search_start)
        or HOLDING_INLINE_RE.search(clean, pos=search_start)
    )

    facts_text = ""
    holding_text = ""

    if facts_match and holding_match:
        facts_text = clean[facts_match.end() : holding_match.start()].strip()
        holding_text = clean[holding_match.end() :].strip()
    elif facts_match:
        # Look for numbered प्रकरण (1. / १.) after facts heading as start of holding
        first_para_after = re.search(
            r"(?:^|\n)\s*(?:प्रकरण\s*)?[१1]\s*[\.\)।\)]\s+",
            clean[facts_match.end() :],
        )
        if first_para_after:
            split_at = facts_match.end() + first_para_after.start()
            facts_text = clean[facts_match.end() : split_at].strip()
            holding_text = clean[split_at:].strip()
        else:
            facts_text = clean[facts_match.end() :].strip()
    elif holding_match:
        facts_text = clean[: holding_match.start()].strip()
        holding_text = clean[holding_match.end() :].strip()
    else:
        # Heuristic fallback: locate first numbered प्रकरण as holding start
        first_para = re.search(r"(?:^|\n)\s*[०-९0-9]{1,2}\s*[\.\)।]\s+", clean)
        if first_para:
            facts_text = clean[: first_para.start()].strip()
            holding_text = clean[first_para.start() :].strip()
        else:
            holding_text = clean

    return facts_text, holding_text


def extract_paragraphs_from_pages(
    pages_text: List[str],
    holding_text: Optional[str] = None,
) -> Tuple[List[ParsedParagraph], List[Tuple[int, int]], List[int]]:
    """Detect numbered प्रकरण lines with strict monotonic sequence enforcement.

    Numbers that jump wildly (likely cited section numbers or BS years) are treated as
    continuation lines of the active paragraph rather than new प्रकरण boundaries.
    """
    lines_with_page: List[Tuple[int, str]] = []
    for p_idx, page_txt in enumerate(pages_text, start=1):
        for ln in normalize_text(page_txt).splitlines():
            if PAGE_MARKER_RE.match(ln.strip()):
                continue
            lines_with_page.append((p_idx, ln))

    # Determine where holding starts in lines_with_page if holding_text is provided
    start_idx = 0
    if holding_text:
        holding_snippet = holding_text.splitlines()[0].strip()[:40] if holding_text.splitlines() else ""
        if holding_snippet:
            for idx, (_, ln) in enumerate(lines_with_page):
                if holding_snippet in ln:
                    start_idx = idx
                    break

    paragraphs: List[ParsedParagraph] = []
    gaps: List[Tuple[int, int]] = []
    duplicates: List[int] = []

    current_no: Optional[int] = None
    current_lines: List[str] = []
    current_p_start: int = 1
    current_p_end: int = 1

    def _flush() -> None:
        if current_no is not None and current_lines:
            paragraphs.append(
                ParsedParagraph(
                    no=current_no,
                    text=normalize_text("\n".join(current_lines)),
                    page_start=current_p_start,
                    page_end=current_p_end,
                    section="holding",
                )
            )

    for page_num, line in lines_with_page[start_idx:]:
        m = PRAKARAN_LINE_RE.match(line)
        if m:
            num = int(devanagari_to_ascii_digits(m.group(1)))
            body = m.group(2).strip()

            if current_no is None:
                # Start sequence at 1 (or small opening number <= 3)
                if 1 <= num <= 3:
                    current_no = num
                    current_lines = [body]
                    current_p_start = page_num
                    current_p_end = page_num
                    continue
            else:
                if num == current_no:
                    duplicates.append(num)
                    current_lines.append(line.strip())
                    current_p_end = page_num
                    continue
                # Enforce monotonic increasing sequence within reasonable step jump (<= 5)
                if current_no < num <= current_no + 5:
                    if num > current_no + 1:
                        gaps.append((current_no + 1, num - 1))
                    _flush()
                    current_no = num
                    current_lines = [body]
                    current_p_start = page_num
                    current_p_end = page_num
                    continue
                # Otherwise ignore outlier number (e.g., section 151. or year 2074.)
        if current_no is not None:
            current_lines.append(line.strip())
            current_p_end = page_num

    _flush()
    return paragraphs, gaps, duplicates


def parse_sections(pages_text: List[str]) -> SectionsResult:
    """Parse facts, holding, and monotonic प्रकरण paragraphs from page texts."""
    full_text = "\n\n".join(normalize_text(p) for p in pages_text)
    facts, holding = split_facts_and_holding(full_text)
    paragraphs, gaps, duplicates = extract_paragraphs_from_pages(pages_text, holding_text=holding)
    return SectionsResult(
        facts=facts,
        holding=holding,
        paragraphs=paragraphs,
        paragraph_gaps=gaps,
        paragraph_duplicates=duplicates,
    )
