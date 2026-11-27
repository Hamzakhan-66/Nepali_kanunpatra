"""Fault-injection demonstration script for validation observability (§4.2)."""

from __future__ import annotations

import copy
import json
from typing import Any, Dict, List

from legal_rag.config import Settings, get_settings
from legal_rag.validation.error_log import write_error_log
from legal_rag.validation.rules import validate_document


def inject_faults_into_doc(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Create a deliberately corrupted copy of a verdict document for testing."""
    bad = copy.deepcopy(doc)
    bad["doc_id"] = f"{doc.get('doc_id', 'nkp-demo')}-fault-demo"
    bad.setdefault("metadata", {})["decision_date_bs"] = {
        "raw": "२०८०।१५।४०",
        "year": 2080,
        "month": 15,
        "day": 40,
    }
    bad.setdefault("content", {})["facts"] = ""
    bad["paragraphs"] = [
        {"no": 1, "text": "पहिलो प्रकरण", "page_start": 2, "page_end": 2, "section": "holding"},
        {"no": 3, "text": "तेस्रो प्रकरण", "page_start": 3, "page_end": 3, "section": "holding"},
    ]
    pages = bad.setdefault("extraction", {}).setdefault("pages", [])
    if pages:
        pages[0]["finish_reason"] = "RECITATION"
        pages[0]["text"] = ""
    else:
        bad["extraction"]["pages"] = [
            {"page_num": 1, "level_used": "L5", "finish_reason": "RECITATION", "text": ""}
        ]
    return bad


def run_fault_injection_demo(settings: Settings | None = None) -> Dict[str, Any]:
    """Run validation on a fault-injected document and write data/ingestion_error_log.demo.json."""
    settings = settings or get_settings()
    processed_files = sorted(settings.processed_dir.glob("*.json"))
    if processed_files:
        base_doc = json.loads(processed_files[0].read_text(encoding="utf-8"))
    else:
        base_doc = {
            "doc_id": "nkp-sample000001",
            "source": {"url": "local://sample.pdf", "pdf_path": "data/raw/sample.pdf", "sha256": "0" * 64, "page_count": 3},
            "metadata": {
                "case_type": "रिट निवेदन",
                "case_numbers": [{"raw": "०७९-WO-१२३४", "norm": "079-WO-1234"}],
                "decision_date_bs": {"raw": "२०८०।०५।१२", "year": 2080, "month": 5, "day": 12},
                "year_bs": "2080",
                "bench": {"judges": ["ईश्वरप्रसाद खतिवडा"], "bench_type": "संयुक्त इजलास"},
                "court": "सर्वोच्च अदालत",
            },
            "litigants": {"plaintiff_applicant": ["रामबहादुर"], "defendant_respondent": ["नेपाल सरकार"]},
            "content": {"facts": "तथ्य ...", "holding": "ठहर ..."},
            "paragraphs": [],
            "citations": {"acts": [], "rules": [], "precedents": []},
            "extraction": {"ocr_levels_used": {"1": "L1"}, "pages": []},
        }

    corrupted = inject_faults_into_doc(base_doc)
    errors, conf, status = validate_document(corrupted, settings=settings)
    out_path = settings.data_dir / "ingestion_error_log.demo.json"
    payload = write_error_log(out_path, errors=errors, doc_count=1, injected=True)
    payload["demo_doc_confidence"] = conf
    payload["demo_doc_status"] = status
    return payload


if __name__ == "__main__":
    result = run_fault_injection_demo()
    print(json.dumps(result, ensure_ascii=False, indent=2))
