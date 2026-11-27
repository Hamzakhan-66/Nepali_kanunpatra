"""Swappable embedder interface with Gemini embeddings and SQLite caching."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from cachetools import TTLCache

from legal_rag.config import Settings, get_settings
from legal_rag.extraction.normalize import normalize_nfc
from legal_rag.gemini_client import GeminiClient

_QUERY_EMBED_TTL_CACHE: TTLCache[str, List[float]] = TTLCache(maxsize=1000, ttl=86400)
_QUERY_EMBED_LOCK = threading.Lock()


def clear_embed_memory_cache() -> None:
    """Clear in-memory query embedding TTL cache."""
    with _QUERY_EMBED_LOCK:
        _QUERY_EMBED_TTL_CACHE.clear()


class BaseEmbedder(ABC):
    """Abstract embedder interface so Gemini can be swapped (e.g. bge-m3)."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the underlying embedding model."""

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed document chunks."""

    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """Embed a single search query."""


class SQLiteEmbeddingCache:
    """Thread-safe SQLite cache keyed by (model, task_type, sha256(text))."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), timeout=30.0)

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    vector_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    @staticmethod
    def _make_key(model: str, task_type: str, text: str) -> str:
        norm = normalize_nfc(text)
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        return f"{model}:{task_type}:{digest}"

    def get_many(
        self, model: str, task_type: str, texts: Sequence[str]
    ) -> Dict[int, List[float]]:
        if not texts:
            return {}
        keys = [self._make_key(model, task_type, t) for t in texts]
        placeholders = ",".join("?" for _ in keys)
        found_by_key: Dict[str, List[float]] = {}
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT cache_key, vector_json FROM embeddings WHERE cache_key IN ({placeholders})",
                keys,
            ).fetchall()
            for k, vjson in rows:
                found_by_key[k] = json.loads(vjson)
        return {
            idx: found_by_key[k]
            for idx, k in enumerate(keys)
            if k in found_by_key
        }

    def put_many(
        self,
        model: str,
        task_type: str,
        items: Sequence[tuple[str, List[float]]],
    ) -> None:
        if not items:
            return
        rows = [
            (
                self._make_key(model, task_type, text),
                model,
                task_type,
                json.dumps(vec),
            )
            for text, vec in items
        ]
        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO embeddings (cache_key, model, task_type, vector_json)
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()


class GeminiEmbedder(BaseEmbedder):
    """Gemini embedding implementation with task types, batching, TTL memory cache, and SQLite cache."""

    def __init__(
        self,
        gemini_client: Optional[GeminiClient] = None,
        settings: Optional[Settings] = None,
        batch_size: int = 100,
    ) -> None:
        self.settings = settings or get_settings()
        self.gemini = gemini_client or GeminiClient(settings=self.settings)
        self.batch_size = max(1, min(100, batch_size))
        self.cache = SQLiteEmbeddingCache(self.settings.embed_cache_path)

    @property
    def model_name(self) -> str:
        return self.settings.gemini_embed_model

    def _embed_with_cache(self, texts: Sequence[str], task_type: str) -> List[List[float]]:
        if not texts:
            return []
        norm_texts = [normalize_nfc(t) for t in texts]
        cached = self.cache.get_many(self.model_name, task_type, norm_texts)
        missing_indices = [i for i in range(len(norm_texts)) if i not in cached]

        results: List[Optional[List[float]]] = [cached.get(i) for i in range(len(norm_texts))]

        # Deduplicate missing texts before calling Gemini
        unique_missing: Dict[str, List[int]] = {}
        for idx in missing_indices:
            unique_missing.setdefault(norm_texts[idx], []).append(idx)

        unique_texts = list(unique_missing.keys())
        for start in range(0, len(unique_texts), self.batch_size):
            batch_texts = unique_texts[start : start + self.batch_size]
            vecs = self.gemini.embed_texts(
                batch_texts,
                task_type=task_type,
                model=self.model_name,
            )
            to_store: List[tuple[str, List[float]]] = []
            for txt, vec in zip(batch_texts, vecs):
                to_store.append((txt, vec))
                for idx in unique_missing[txt]:
                    results[idx] = vec
            self.cache.put_many(self.model_name, task_type, to_store)

        return [r if r is not None else [] for r in results]

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return self._embed_with_cache(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> List[float]:
        norm = normalize_nfc(text)
        mem_key = SQLiteEmbeddingCache._make_key(self.model_name, "RETRIEVAL_QUERY", norm)
        with _QUERY_EMBED_LOCK:
            hit = _QUERY_EMBED_TTL_CACHE.get(mem_key)
            if hit is not None:
                return list(hit)

        vecs = self._embed_with_cache([norm], task_type="RETRIEVAL_QUERY")
        vec = vecs[0] if vecs else []
        if vec:
            with _QUERY_EMBED_LOCK:
                _QUERY_EMBED_TTL_CACHE[mem_key] = list(vec)
        return vec


class HashMockEmbedder(BaseEmbedder):
    """Deterministic character n-gram hash embedder for offline tests."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    @property
    def model_name(self) -> str:
        return f"hash-mock-{self.dim}"

    def _encode(self, text: str) -> List[float]:
        norm = normalize_nfc(text).lower()
        vec = np.zeros(self.dim, dtype=np.float32)
        if not norm:
            vec[0] = 1.0
            return vec.tolist()
        for token in norm.split():
            h = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0
            for i in range(max(0, len(token) - 2)):
                tri = token[i : i + 3]
                ht = int(hashlib.sha256(tri.encode("utf-8")).hexdigest(), 16)
                vec[ht % self.dim] += 0.5
        norm_val = float(np.linalg.norm(vec))
        if norm_val > 0:
            vec /= norm_val
        return vec.tolist()

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._encode(text)
