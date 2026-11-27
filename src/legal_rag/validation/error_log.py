"""Structured ingestion error log persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from legal_rag.validation.rules import ErrorRecord


def build_error_log_payload(
    errors: List[ErrorRecord],
    doc_count: int,
    injected: bool = False,
) -> Dict[str, Any]:
    """Build ingestion_error_log.json payload matching §4.2 schema."""
    by_severity = {"high": 0, "medium": 0, "low": 0}
    for e in errors:
        if e.severity in by_severity:
            by_severity[e.severity] += 1

    payload: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "documents": doc_count,
            "errors": len(errors),
            "by_severity": by_severity,
        },
        "errors": [e.to_dict() for e in errors],
    }
    if injected:
        payload["injected_faults"] = True
        payload["note"] = (
            "Synthetic fault-injection demonstration log; not real document errors."
        )
    return payload


def write_error_log(
    path: Path,
    errors: List[ErrorRecord],
    doc_count: int,
    injected: bool = False,
) -> Dict[str, Any]:
    """Write error log atomically as UTF-8 JSON."""
    payload = build_error_log_payload(errors, doc_count=doc_count, injected=injected)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    return payload
