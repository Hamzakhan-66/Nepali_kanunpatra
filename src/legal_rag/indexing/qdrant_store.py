"""Qdrant vector store client, collection setup, payload indexing, and filtering."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from qdrant_client import QdrantClient, models

from legal_rag.config import Settings, get_settings

logger = logging.getLogger(__name__)

KEYWORD_INDEX_FIELDS = (
    "year_bs",
    "bench_type",
    "case_type",
    "doc_id",
    "referenced_acts",
    "kind",
)

SEARCH_PAYLOAD_FIELDS = [
    "chunk_id",
    "doc_id",
    "kind",
    "paragraph_no",
    "page_start",
    "source_url",
    "text",
    "case_numbers",
    "case_type",
    "decision_date_bs",
    "bench_type",
    "referenced_acts",
    "parties",
    "facts_snippet",
]


def build_qdrant_filter(filters: Optional[Dict[str, Any]]) -> Optional[models.Filter]:
    """Convert a simple dict of metadata filters into a Qdrant Filter."""
    if not filters:
        return None
    conditions: List[models.Condition] = []
    for key, val in filters.items():
        if val is None or val == "":
            continue
        if isinstance(val, list):
            if not val:
                continue
            conditions.append(
                models.FieldCondition(key=key, match=models.MatchAny(any=val))
            )
        else:
            conditions.append(
                models.FieldCondition(key=key, match=models.MatchValue(value=val))
            )
    return models.Filter(must=conditions) if conditions else None


class QdrantVerdictStore:
    """Wrapper around QdrantClient for NKP verdict chunk storage and search."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        client: Optional[QdrantClient] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.collection_name = self.settings.qdrant_collection
        self._is_remote = False
        self._collection_ready: Optional[int] = None
        if client is not None:
            self.client = client
        elif self.settings.qdrant_local_path:
            self.client = QdrantClient(path=self.settings.qdrant_local_path)
        else:
            self._is_remote = True
            self.client = QdrantClient(
                url=self.settings.qdrant_url,
                prefer_grpc=True,
            )

    def wait_until_ready(self, timeout_sec: int = 60, poll_interval: float = 2.0) -> bool:
        """Wait for Qdrant server to respond before indexing."""
        if self.settings.qdrant_local_path:
            return True
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if self.is_healthy():
                return True
            time.sleep(poll_interval)
        return self.is_healthy()

    def ensure_collection(self, vector_dim: int) -> None:
        """Create the verdict_chunks collection and keyword payload indexes if missing."""
        if self._collection_ready == int(vector_dim):
            return
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name in existing:
            try:
                info = self.client.get_collection(self.collection_name)
                cur_size = info.config.params.vectors.size
                if cur_size and int(cur_size) != int(vector_dim):
                    logger.warning(
                        "Recreating Qdrant collection %s due to vector dim change (%s -> %s)",
                        self.collection_name,
                        cur_size,
                        vector_dim,
                    )
                    self.client.delete_collection(self.collection_name)
                    existing.remove(self.collection_name)
            except Exception as exc:  # noqa: BLE001
                logger.debug("Could not inspect collection vector size: %s", exc)

        if self.collection_name not in existing:
            quant_cfg = (
                models.ScalarQuantization(
                    scalar=models.ScalarQuantizationConfig(
                        type=models.ScalarType.INT8,
                        always_ram=True,
                    )
                )
                if self._is_remote
                else None
            )
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=vector_dim,
                    distance=models.Distance.COSINE,
                ),
                quantization_config=quant_cfg,
            )
            for field_name in KEYWORD_INDEX_FIELDS:
                try:
                    self.client.create_payload_index(
                        collection_name=self.collection_name,
                        field_name=field_name,
                        field_schema=models.PayloadSchemaType.KEYWORD,
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Payload index creation skipped for %s: %s", field_name, exc)
        self._collection_ready = int(vector_dim)

    def upsert_chunks(
        self,
        chunks: Sequence[Dict[str, Any]],
        vectors: Sequence[Sequence[float]],
        batch_size: int = 128,
    ) -> int:
        """Idempotently upsert chunk payloads and vectors by deterministic uuid5 chunk_id."""
        if not chunks or not vectors:
            return 0
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")

        dim = len(vectors[0])
        self.ensure_collection(dim)

        points: List[models.PointStruct] = []
        for ch, vec in zip(chunks, vectors):
            payload = {k: v for k, v in ch.items() if k != "embedded_text"}
            points.append(
                models.PointStruct(
                    id=str(ch["chunk_id"]),
                    vector=list(vec),
                    payload=payload,
                )
            )

        total = len(points)
        for start in range(0, total, batch_size):
            is_last = (start + batch_size) >= total
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + batch_size],
                wait=is_last,
            )
        return total

    def search(
        self,
        query_vector: Sequence[float],
        top_n: int = 20,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Query Qdrant collection with optional payload filters."""
        if not query_vector:
            return []
        if self._collection_ready is None:
            existing = [c.name for c in self.client.get_collections().collections]
            if self.collection_name not in existing:
                return []
            self._collection_ready = len(query_vector)

        q_filter = build_qdrant_filter(filters)
        try:
            query_kwargs: Dict[str, Any] = {
                "collection_name": self.collection_name,
                "query": list(query_vector),
                "query_filter": q_filter,
                "limit": top_n,
                "with_payload": SEARCH_PAYLOAD_FIELDS,
                "with_vectors": False,
            }
            if self._is_remote:
                query_kwargs["search_params"] = models.SearchParams(hnsw_ef=64)
            response = self.client.query_points(**query_kwargs)
        except Exception:
            self._collection_ready = None
            existing = [c.name for c in self.client.get_collections().collections]
            if self.collection_name not in existing:
                return []
            raise

        points = getattr(response, "points", None) or []
        return [
            (dict(pt.payload or {}), float(pt.score or 0.0))
            for pt in points
        ]

    def count(self) -> int:
        try:
            existing = [c.name for c in self.client.get_collections().collections]
            if self.collection_name not in existing:
                return 0
            info = self.client.get_collection(self.collection_name)
            return int(getattr(info, "points_count", 0) or 0)
        except Exception:  # noqa: BLE001
            return 0

    def is_healthy(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:  # noqa: BLE001
            return False
