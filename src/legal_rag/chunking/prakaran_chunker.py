"""Deterministic paragraph-level (प्रकरण) chunking with contextual prefixes and uuid5 IDs."""

from __future__ import annotations

import re
import uuid
from typing import Any, Dict, List, Optional

from legal_rag.config import Settings, get_settings
from legal_rag.extraction.normalize import normalize_text

CHUNK_NAMESPACE = uuid.UUID("7f3b5f8e-3c1a-4c32-9c3d-9a8d2c6a1001")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[।\.!?])\s+")


def make_chunk_id(doc_id: str, kind: str, para_no: int, sub_idx: int) -> str:
    """Deterministic uuid5 chunk ID for idempotent Qdrant upserts."""
    key = f"{doc_id}:{kind}:{para_no}:{sub_idx}"
    return str(uuid.uuid5(CHUNK_NAMESPACE, key))


def _split_long_text(text: str, max_chars: int) -> List[str]:
    """Split text exceeding max_chars on Devanagari/Latin sentence boundaries (।)."""
    clean = normalize_text(text)
    if len(clean) <= max_chars:
        return [clean] if clean else []

    sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(clean) if s.strip()]
    if len(sentences) <= 1:
        # Hard split by words if a single sentence has no danda
        words = clean.split()
        parts: List[str] = []
        buf = ""
        for w in words:
            if buf and len(buf) + 1 + len(w) > max_chars:
                parts.append(buf)
                buf = w
            else:
                buf = f"{buf} {w}".strip()
        if buf:
            parts.append(buf)
        return parts

    parts = []
    cur = ""
    for sent in sentences:
        if cur and len(cur) + 1 + len(sent) > max_chars:
            parts.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        parts.append(cur)
    return parts


def _build_context_prefix(doc: Dict[str, Any]) -> str:
    meta = doc.get("metadata", {})
    case_type = meta.get("case_type") or "मुद्दा"
    case_nums = [c.get("norm") or c.get("raw") for c in (meta.get("case_numbers") or [])]
    case_no = case_nums[0] if case_nums else "N/A"
    dt_obj = meta.get("decision_date_bs") or {}
    decision_date = dt_obj.get("norm") or dt_obj.get("raw") or "N/A"
    bench_type = (meta.get("bench") or {}).get("bench_type") or "इजलास"
    return f"[{case_type} {case_no} | {decision_date} | {bench_type}]"


def _base_payload(doc: Dict[str, Any]) -> Dict[str, Any]:
    meta = doc.get("metadata", {})
    bench = meta.get("bench") or {}
    dt_obj = meta.get("decision_date_bs") or {}
    citations = doc.get("citations") or {}

    referenced_acts = [a["name"] for a in citations.get("acts", []) if a.get("name")]
    referenced_sections: List[str] = []
    for a in citations.get("acts", []):
        for s in a.get("sections", []):
            if s not in referenced_sections:
                referenced_sections.append(s)
    referenced_rules = [r["name"] for r in citations.get("rules", []) if r.get("name")]
    cited_precedents = [
        p.get("norm") or p.get("raw")
        for p in citations.get("precedents", [])
        if p.get("raw") or p.get("norm")
    ]

    litigants = doc.get("litigants") or {}
    raw_facts = normalize_text((doc.get("content") or {}).get("facts", "") or "")
    facts_snippet = raw_facts[:400] + ("..." if len(raw_facts) > 400 else "")

    return {
        "doc_id": doc["doc_id"],
        "case_type": meta.get("case_type") or "",
        "case_numbers": [
            c.get("norm") or c.get("raw")
            for c in (meta.get("case_numbers") or [])
            if c.get("norm") or c.get("raw")
        ],
        "year_bs": str(meta.get("year_bs") or ""),
        "decision_date_bs": str(dt_obj.get("norm") or dt_obj.get("raw") or ""),
        "bench_type": bench.get("bench_type") or "",
        "judges": bench.get("judges") or [],
        "parties": {
            "plaintiff": ", ".join(litigants.get("plaintiff_applicant") or []),
            "defendant": ", ".join(litigants.get("defendant_respondent") or []),
        },
        "facts_snippet": facts_snippet,
        "referenced_acts": referenced_acts,
        "referenced_sections": referenced_sections,
        "referenced_rules": referenced_rules,
        "cited_precedents": cited_precedents,
        "source_url": doc.get("source", {}).get("url", ""),
        "extraction_confidence": float(
            doc.get("extraction", {}).get("confidence", 0.0) or 0.0
        ),
    }


def chunk_verdict_document(
    doc: Dict[str, Any],
    settings: Optional[Settings] = None,
) -> List[Dict[str, Any]]:
    """Chunk a validated verdict into header, facts, and प्रकरण-aligned paragraph chunks."""
    settings = settings or get_settings()
    min_chars = settings.chunk_min_chars
    max_chars = settings.chunk_max_chars

    doc_id = doc["doc_id"]
    prefix = _build_context_prefix(doc)
    base = _base_payload(doc)
    chunks: List[Dict[str, Any]] = []

    # 1. Case Header chunk (metadata summary)
    meta = doc.get("metadata", {})
    litigants = doc.get("litigants", {})
    header_lines = [
        f"अदालत: {meta.get('court') or 'सर्वोच्च अदालत'}",
        f"मुद्दा: {meta.get('case_type') or ''}",
        f"मुद्दा नं.: {', '.join(base['case_numbers'])}",
        f"फैसला मिति: {base['decision_date_bs']}",
        f"इजलास: {base['bench_type']} ({', '.join(base['judges'])})",
        f"वादी/निवेदक: {', '.join(litigants.get('plaintiff_applicant') or [])}",
        f"प्रतिवादी/विपक्षी: {', '.join(litigants.get('defendant_respondent') or [])}",
        f"ऐन/नियम: {', '.join(base['referenced_acts'] + base['referenced_rules'])}",
        f"नजिर: {', '.join(base['cited_precedents'])}",
    ]
    header_text = normalize_text("\n".join(ln for ln in header_lines if not ln.endswith(": ")))
    chunks.append(
        {
            **base,
            "chunk_id": make_chunk_id(doc_id, "header", 0, 0),
            "kind": "header",
            "paragraph_no": 0,
            "sub_idx": 0,
            "text": header_text,
            "embedded_text": f"{prefix} विवरण: {header_text}",
            "page_start": 1,
            "page_end": 1,
        }
    )

    # 2. Facts chunks
    facts_text = normalize_text(doc.get("content", {}).get("facts", "") or "")
    if facts_text:
        for sub_idx, part in enumerate(_split_long_text(facts_text, max_chars)):
            chunks.append(
                {
                    **base,
                    "chunk_id": make_chunk_id(doc_id, "facts", 0, sub_idx),
                    "kind": "facts",
                    "paragraph_no": 0,
                    "sub_idx": sub_idx,
                    "text": part,
                    "embedded_text": f"{prefix} तथ्य: {part}",
                    "page_start": 1,
                    "page_end": 2,
                }
            )

    # 3. Paragraph (प्रकरण) chunks: merge short paragraphs (< min_chars) with next,
    # split long paragraphs (> max_chars) on sentence boundaries (।).
    raw_paras = list(doc.get("paragraphs") or [])
    merged_paras: List[Dict[str, Any]] = []
    i = 0
    while i < len(raw_paras):
        cur = dict(raw_paras[i])
        cur_text = normalize_text(cur.get("text", ""))
        cur_no = int(cur["no"])
        p_start = int(cur.get("page_start") or 1)
        p_end = int(cur.get("page_end") or p_start)

        while len(cur_text) < min_chars and i + 1 < len(raw_paras):
            i += 1
            nxt = raw_paras[i]
            nxt_text = normalize_text(nxt.get("text", ""))
            cur_text = f"{cur_text}\n{nxt_text}".strip()
            p_end = max(p_end, int(nxt.get("page_end") or p_start))

        merged_paras.append(
            {
                "no": cur_no,
                "text": cur_text,
                "page_start": p_start,
                "page_end": p_end,
            }
        )
        i += 1

    for mp in merged_paras:
        pno = mp["no"]
        parts = _split_long_text(mp["text"], max_chars)
        for sub_idx, part in enumerate(parts):
            chunks.append(
                {
                    **base,
                    "chunk_id": make_chunk_id(doc_id, "paragraph", pno, sub_idx),
                    "kind": "paragraph",
                    "paragraph_no": pno,
                    "sub_idx": sub_idx,
                    "text": part,
                    "embedded_text": f"{prefix} प्रकरण {pno}: {part}",
                    "page_start": mp["page_start"],
                    "page_end": mp["page_end"],
                }
            )

    return chunks
