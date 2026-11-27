"""Vague/colloquial query resolution via deterministic glossary, heuristic skip, TTL+SQLite cache, and fast Gemini rewrite."""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from cachetools import TTLCache

from legal_rag.config import Settings, get_settings
from legal_rag.extraction.normalize import normalize_nfc
from legal_rag.gemini_client import GeminiClient

logger = logging.getLogger(__name__)

DEFAULT_GLOSSARY_PATH = Path(__file__).parent / "glossary.json"

# Legal terms indicating a query is already framed in formal legal terminology
LEGAL_TERM_MARKERS = (
    "ऐन", "दफा", "धारा", "नियम", "नियमावली", "संहिता",
    "मुद्दा", "निवेदन", "रिट", "आदेश", "फैसला", "इजलास",
    "नजिर", "ने.का.प", "उत्प्रेषण", "परमादेश", "बन्दीप्रत्यक्षीकरण",
    "प्रतिषेध", "पुनरावलोकन", "पुनरावेदन", "प्रमाण", "हदम्याद",
    "प्रकरण", "अंश", "बढुवा", "निजामती",
)

# Process-wide LRU TTL cache (1000 entries, 24h)
_REWRITE_TTL_CACHE: TTLCache[str, Dict[str, Any]] = TTLCache(maxsize=1000, ttl=86400)
_REWRITE_CACHE_LOCK = threading.Lock()


def clear_rewrite_memory_cache() -> None:
    with _REWRITE_CACHE_LOCK:
        _REWRITE_TTL_CACHE.clear()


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


def is_vague(query: str, glossary_hits: Optional[List[str]] = None) -> bool:
    """Return True only when a query lacks formal legal terms and missed the glossary."""
    if glossary_hits:
        return False
    q_norm = normalize_nfc(query).strip()
    if not q_norm:
        return False
    if any(term in q_norm for term in LEGAL_TERM_MARKERS):
        return False
    if re.search(r"\b\d{3}-[A-Za-z]{1,4}-\d{2,6}\b", q_norm):
        return False
    return True


class SQLiteRewriteCache:
    """Persistent SQLite cache for query rewrites in data/rewrite_cache.sqlite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=10.0)

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rewrites (
                    query_norm TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get(self, query_norm: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM rewrites WHERE query_norm = ?",
                (query_norm,),
            ).fetchone()
            if row:
                return json.loads(row[0])
        return None

    def put(self, query_norm: str, payload: Dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO rewrites (query_norm, payload_json) VALUES (?, ?)",
                (query_norm, json.dumps(payload, ensure_ascii=False)),
            )
            conn.commit()


def _get_sqlite_cache(settings: Settings) -> SQLiteRewriteCache:
    return SQLiteRewriteCache(settings.data_dir / "rewrite_cache.sqlite")


def rewrite_query(
    query: str,
    gemini: Optional[GeminiClient] = None,
    settings: Optional[Settings] = None,
    glossary_path: Path = DEFAULT_GLOSSARY_PATH,
    use_llm: bool = True,
) -> Dict[str, Any]:
    """Expand a vague/colloquial query into formal Nepali legal terminology.

    Hot-path rules:
    1. Memory TTLCache / SQLite cache hit -> 0 ms return.
    2. Glossary match -> deterministic expansion, skip LLM.
    3. Precise query (`not is_vague(query)`) -> skip LLM.
    4. Only vague queries that miss the glossary call Gemini fast model.
    """
    settings = settings or get_settings()
    q_norm = normalize_nfc(query).strip()
    cache_key = f"{settings.data_dir}:{q_norm}"

    with _REWRITE_CACHE_LOCK:
        if cache_key in _REWRITE_TTL_CACHE:
            cached = dict(_REWRITE_TTL_CACHE[cache_key])
            cached["cached"] = True
            return cached

    sqlite_cache = _get_sqlite_cache(settings)
    db_hit = sqlite_cache.get(q_norm)
    if db_hit is not None:
        with _REWRITE_CACHE_LOCK:
            _REWRITE_TTL_CACHE[cache_key] = dict(db_hit)
        db_hit["cached"] = True
        return db_hit

    glossary = load_glossary(glossary_path)
    glossary_hits = lookup_glossary(q_norm, glossary)

    formal_query = q_norm
    legal_concepts = list(glossary_hits)
    candidate_acts: List[str] = []
    keywords: List[str] = []
    used_llm = False

    should_call_llm = (
        use_llm
        and gemini is not None
        and gemini.is_configured
        and is_vague(q_norm, glossary_hits=glossary_hits)
    )

    if should_call_llm:
        prompt_path = settings.prompts_dir / "query_rewrite_v1.md"
        template = (
            prompt_path.read_text(encoding="utf-8")
            if prompt_path.exists()
            else "Rewrite to formal Nepali legal JSON: {query}\nHints: {glossary_hints}"
        )
        prompt = template.format(
            query=q_norm,
            glossary_hints="None",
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

    # Cache deterministic/glossary hits in memory, and LLM rewrites in both memory + SQLite
    with _REWRITE_CACHE_LOCK:
        _REWRITE_TTL_CACHE[cache_key] = dict(result)
    if used_llm or glossary_hits:
        sqlite_cache.put(q_norm, result)

    return result


def prewarm_rewrite_cache(
    queries: Sequence[str],
    gemini: Optional[GeminiClient] = None,
    settings: Optional[Settings] = None,
) -> int:
    """Prewarm in-memory TTL rewrite cache from SQLite cache plus deterministic query paths."""
    settings = settings or get_settings()
    sqlite_cache = _get_sqlite_cache(settings)
    glossary = load_glossary()
    count = 0

    for q in queries:
        q_norm = normalize_nfc(q.strip())
        if not q_norm:
            continue
        db_hit = sqlite_cache.get(q_norm)
        if db_hit is not None:
            with _REWRITE_CACHE_LOCK:
                _REWRITE_TTL_CACHE[q_norm] = dict(db_hit)
            count += 1
            continue
        glossary_hits = lookup_glossary(q_norm, glossary)
        if not is_vague(q_norm, glossary_hits=glossary_hits):
            rewrite_query(q_norm, gemini=gemini, settings=settings, use_llm=False)
            count += 1
    return count


DEFAULT_WARMUP_QUERIES: tuple[str, ...] = (
    "अंश चलन् र विवाह प्रमाण सम्बन्धी मुद्दामा प्रमाण ऐनको व्यवस्था के छ?",
    "मुलुकी देवानी संहिता २०७४ दफा ६७ अनुसार विवाह प्रमाणित हुने आधार",
    "निजामती सेवा ऐन २०४९ दफा २१ र २२ बमोजिम बढुवा प्रक्रिया",
    "उत्प्रेषण र परमादेश रिट निवेदनमा अन्तरिम आदेश जारी हुने आधार",
    "प्रमाण ऐन २०३१ दफा १० अनुसार सहमति कागजको कानूनी मान्यता",
    "अंश र दोस्रो विवाह बारे अदालतको निर्णय",
    "कर्मचारी बढुवा रोकेको विरुद्ध के उपचार छ?",
    "बिरामी मान्छेलाई सहीछाप गराएको कागज मान्य हुन्छ कि हुँदैन?",
    "जागिरमा पदपूर्ति सूचनामा नाम छुटाए के गर्ने?",
    "अन्तरिम आदेश रोक्का गर्न के चाहिन्छ?",
)
