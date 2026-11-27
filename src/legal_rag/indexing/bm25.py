"""BM25 lexical index over verdict chunks with Nepali tokenization and pre-filtering."""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rank_bm25 import BM25Okapi

from legal_rag.config import Settings, get_settings
from legal_rag.extraction.normalize import devanagari_to_ascii_digits, normalize_nfc

NEPALI_STOPWORDS = {
    "को", "का", "की", "मा", "ले", "लाई", "हो", "छ", "छन्", "छैन",
    "र", "पनि", "यो", "त्यो", "यी", "ती", "तथा", "एवं", "वा", "अथवा",
    "गरेको", "भएको", "गर्न", "हुने", "भने", "न", "थियो", "थिए", "गर्ने",
    "समेत", "उक्त", "सो", "यस", "त्यस", "आदि", "देखि", "सम्म", "बाट",
    "भई", "गरे", "गरी", "हुँदा", "भन्ने", "ने", "नै", "कि", "त",
}

PUNCT_RE = re.compile(r"[।,.;:!?\"'()\[\]{}<>/\\\-–—_+*=|~`@#$%^&]+")


def tokenize_nepali(text: str) -> List[str]:
    """Normalize NFC, convert digits to ASCII, strip punctuation, drop stopwords."""
    norm = devanagari_to_ascii_digits(normalize_nfc(text)).lower()
    cleaned = PUNCT_RE.sub(" ", norm)
    tokens = [tok for tok in cleaned.split() if tok and tok not in NEPALI_STOPWORDS]
    return tokens


def chunk_matches_filters(chunk: Dict[str, Any], filters: Optional[Dict[str, Any]]) -> bool:
    """Apply metadata payload filters deterministically."""
    if not filters:
        return True
    for key, expected in filters.items():
        if expected is None or expected == "":
            continue
        actual = chunk.get(key)
        if isinstance(expected, list):
            if isinstance(actual, list):
                if not any(e in actual for e in expected):
                    return False
            elif actual not in expected:
                return False
        else:
            if isinstance(actual, list):
                if expected not in actual:
                    return False
            elif str(actual or "") != str(expected):
                return False
    return True


class BM25Index:
    """Persisted BM25Okapi index over chunks with pre-scoring metadata filtering."""

    def __init__(
        self,
        chunks: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.chunks: List[Dict[str, Any]] = list(chunks or [])
        self.tokenized_corpus: List[List[str]] = [
            tokenize_nepali(c.get("embedded_text") or c.get("text") or "")
            for c in self.chunks
        ]
        self.bm25: Optional[BM25Okapi] = (
            BM25Okapi(self.tokenized_corpus) if self.tokenized_corpus else None
        )

    def search(
        self,
        query: str,
        top_n: int = 50,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Filter candidate chunks BEFORE scoring, then return top_n (chunk, score)."""
        if not self.chunks or self.bm25 is None:
            return []

        q_tokens = tokenize_nepali(query)
        if not q_tokens:
            return []

        # Filter candidate indices BEFORE scoring
        candidate_indices = [
            idx for idx, ch in enumerate(self.chunks) if chunk_matches_filters(ch, filters)
        ]
        if not candidate_indices:
            return []

        # Score only the filtered candidate subset via get_batch_scores
        scores = self.bm25.get_batch_scores(q_tokens, candidate_indices)
        q_set = set(q_tokens)
        scored = []
        for idx, score in zip(candidate_indices, scores):
            doc_tokens = set(self.tokenized_corpus[idx])
            overlap = len(q_set & doc_tokens)
            if overlap == 0:
                continue
            # On small corpora (e.g. 2 docs), rank_bm25 IDF can be <= 0 when a term appears in all docs.
            adj_score = float(score) if float(score) > 0.0 else float(overlap) * 0.01
            scored.append((self.chunks[idx], adj_score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_n]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({"chunks": self.chunks, "tokenized_corpus": self.tokenized_corpus}, f)

    @classmethod
    def load(cls, path: Path) -> "BM25Index":
        if not path.exists():
            return cls([])
        with path.open("rb") as f:
            data = pickle.load(f)
        inst = cls([])
        inst.chunks = data.get("chunks", [])
        inst.tokenized_corpus = data.get("tokenized_corpus", [])
        inst.bm25 = BM25Okapi(inst.tokenized_corpus) if inst.tokenized_corpus else None
        return inst


def rebuild_bm25_from_processed(settings: Optional[Settings] = None) -> BM25Index:
    """Rebuild BM25 index across all validated processed documents."""
    settings = settings or get_settings()
    all_chunks: List[Dict[str, Any]] = []
    for p in sorted(settings.processed_dir.glob("*.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        status = doc.get("extraction", {}).get("validation_status", "")
        if status not in ("passed", "passed_with_warnings"):
            continue
        all_chunks.extend(doc.get("chunks", []))
    index = BM25Index(all_chunks)
    index.save(settings.bm25_path)
    return index
