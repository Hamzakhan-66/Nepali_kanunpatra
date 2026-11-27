"""Tests for validation rules and fault-injection error logging."""

from legal_rag.config import Settings
from legal_rag.validation.demo_faults import inject_faults_into_doc
from legal_rag.validation.rules import validate_document


def _clean_doc() -> dict:
    return {
        "doc_id": "nkp-clean000001",
        "source": {"url": "https://nkp.gov.np/x.pdf", "pdf_path": "data/raw/x.pdf", "sha256": "a" * 64, "page_count": 2},
        "metadata": {
            "case_type": "उत्प्रेषण",
            "case_numbers": [{"raw": "०७९-WO-१२३४", "norm": "079-WO-1234"}],
            "decision_date_bs": {"raw": "२०८०।०५।१२", "year": 2080, "month": 5, "day": 12},
            "year_bs": "2080",
            "bench": {"judges": ["ईश्वरप्रसाद खतिवडा", "सपना प्रधान मल्ल"], "bench_type": "संयुक्त इजलास"},
            "court": "सर्वोच्च अदालत",
        },
        "litigants": {
            "plaintiff_applicant": ["रामबहादुर थापा"],
            "defendant_respondent": ["नेपाल सरकार"],
        },
        "content": {
            "facts": "तथ्य " + ("निवेदकले दायर गरेको रिट निवेदनको संक्षिप्त तथ्य विवरण " * 4),
            "holding": "ठहर " + ("संवैधानिक तथा कानूनी प्रश्नमा अदालतको विस्तृत विवेचना " * 4),
        },
        "paragraphs": [
            {"no": 1, "text": "पहिलो प्रकरण विस्तृत विवरण", "page_start": 1, "page_end": 1, "section": "holding"},
            {"no": 2, "text": "दोस्रो प्रकरण विस्तृत विवरण", "page_start": 2, "page_end": 2, "section": "holding"},
        ],
        "citations": {"acts": [{"name": "श्रम ऐन, २०७४", "sections": ["145"]}], "rules": [], "precedents": []},
        "extraction": {
            "ocr_levels_used": {"1": "L1", "2": "L1"},
            "pages": [
                {"page_num": 1, "level_used": "L1", "finish_reason": "STOP", "devanagari_ratio": 0.9, "text": "सर्वोच्च अदालतको फैसला तथ्य विवरण " * 5},
                {"page_num": 2, "level_used": "L1", "finish_reason": "STOP", "devanagari_ratio": 0.9, "text": "अदालतको ठहर र निर्णय विवरण " * 5},
            ],
        },
    }


def test_clean_doc_passes(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path)
    doc = _clean_doc()
    errors, conf, status = validate_document(doc, settings=settings)
    assert errors == []
    assert conf >= 0.85
    assert status == "passed"


def test_fault_injection_triggers_expected_rules(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path)
    corrupted = inject_faults_into_doc(_clean_doc())
    errors, conf, status = validate_document(corrupted, settings=settings)
    rule_ids = {e.rule_id for e in errors}
    assert "OCR_RECITATION" in rule_ids
    assert "OCR_EMPTY_PAGE" in rule_ids
    assert "DATE_INVALID_BS" in rule_ids
    assert "FACTS_MISSING" in rule_ids
    assert "PARAGRAPH_GAP" in rule_ids
    assert conf < 0.6
    assert status == "needs_review"


def test_bench_count_and_case_year_mismatch(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path)
    doc = _clean_doc()
    doc["metadata"]["bench"]["judges"] = ["एक मात्र न्यायाधीश"]
    doc["metadata"]["case_numbers"] = [{"raw": "०८२-WO-०००१", "norm": "082-WO-0001"}]
    errors, _, _ = validate_document(doc, settings=settings)
    rule_ids = {e.rule_id for e in errors}
    assert "BENCH_COUNT_MISMATCH" in rule_ids
    assert "CASE_NO_YEAR_MISMATCH" in rule_ids
