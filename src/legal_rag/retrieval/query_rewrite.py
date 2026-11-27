"""Vague/colloquial query resolution via deterministic glossary + Gemini rewrite."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from legal_rag.config import Settings, get_settings
from legal_rag.extraction.normalize import normalize_nfc
from legal_rag.gemini_client import GeminiClient

logger = logging.getLogger(__name__)

DEFAULT_GLOSSARY_PATH = Path(__file__).parent / "glossary.json"


def load_glossary(path: Path = DEFAULT_GLOSSARY_PATH) -> Dict[str, List[str]]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def lookup_glossary(query: str, glossary: Dict[str, List[str]]) -> List[str]:
    """Deterministically match lay phrases in the query against glossary.json."""
    q_norm = normalize_nfc(query).strip()
    concepts: List[str] = []
    for phrase, mapped in glossary.items():
        p_norm = normalize_nfc(phrase).strip()
        if p_norm in q_norm:
            for item in mapped:
                if item not in concepts:
                    concepts.append(item)
    return concepts


def _load_rewrite_cache(cache_path: Path) -> Dict[str, Dict[str, Any]]:
    if not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _save_rewrite_cache(cache_path: Path, cache: Dict[str, Dict[str, Any]]) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(cache_path)


def rewrite_query(
    query: str,
    gemini: Optional[GeminiClient] = None,
    settings: Optional[Settings] = None,
    glossary_path: Path = DEFAULT_GLOSSARY_PATH,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Expand a vague/colloquial query into formal Nepali legal terminology."""
    settings = settings or get_settings()
    q_norm = normalize_nfc(query).strip()
    glossary = load_glossary(glossary_path)
    glossary_hits = lookup_glossary(q_norm, glossary)

    cache = _load_rewrite_cache(settings.query_rewrite_cache_path)
    if q_norm in cache:
        cached = dict(cache[q_norm])
        cached["cached"] = True
        return cached

    formal_query = q_norm
    legal_concepts = list(glossary_hits)
    candidate_acts: List[str] = []
    keywords: List[str] = []
    used_llm = False

    if use_llm and gemini is not None and gemini.is_configured:
        prompt_path = settings.prompts_dir / "query_rewrite_v1.md"
        template = (
            prompt_path.read_text(encoding="utf-8")
            if prompt_path.exists()
            else "Rewrite to formal Nepali legal JSON: {query}\nHints: {glossary_hints}"
        )
        prompt = template.format(
            query=q_norm,
            glossary_hints=", ".join(glossary_hits) if glossary_hits else "None",
        )
        try:
            resp = gemini.generate_text(
                prompt=prompt,
                temperature=0.0,
                response_mime_type="application/json",
                model=settings.gemini_fast_model,
                kind="rewrite",
            )
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", resp.text.strip(), flags=re.MULTILINE)
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                used_llm = True
                if parsed.get("formal_query"):
                    formal_query = normalize_nfc(str(parsed["formal_query"]))
                for c in parsed.get("legal_concepts") or []:
                    c_norm = normalize_nfc(str(c))
                    if c_norm and c_norm not in legal_concepts:
                        legal_concepts.append(c_norm)
                for a in parsed.get("candidate_acts") or []:
                    a_norm = normalize_nfc(str(a))
                    if a_norm and a_norm not in candidate_acts:
                        candidate_acts.append(a_norm)
                for k in parsed.get("keywords") or []:
                    k_norm = normalize_nfc(str(k))
                    if k_norm and k_norm not in keywords:
                        keywords.append(k_norm)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Gemini query rewrite failed; falling back to glossary: %s", exc)

    if glossary_hits and formal_query == q_norm:
        formal_query = f"{q_norm} {' '.join(glossary_hits[:4])}".strip()

    expanded_terms = list(dict.fromkeys([formal_query, *legal_concepts, *candidate_acts, *keywords]))
    expanded_query = " ".join(expanded_terms).strip()

    result = {
        "original_query": q_norm,
        "formal_query": formal_query,
        "expanded_query": expanded_query,
        "legal_concepts": legal_concepts,
        "candidate_acts": candidate_acts,
        "keywords": keywords,
        "used_glossary": bool(glossary_hits),
        "used_llm": used_llm,
    }

    if used_llm:
        cache[q_norm] = result
        _save_rewrite_cache(settings.query_rewrite_cache_path, cache)

    return result
