"""Tests for प्रकरण chunking boundaries, merging, splitting, and deterministic IDs."""

from legal_rag.chunking.prakaran_chunker import chunk_verdict_document, make_chunk_id
from legal_rag.config import Settings


def test_chunk_id_determinism() -> None:
    id1 = make_chunk_id("nkp-abc", "paragraph", 3, 0)
    id2 = make_chunk_id("nkp-abc", "paragraph", 3, 0)
    id3 = make_chunk_id("nkp-abc", "paragraph", 4, 0)
    assert id1 == id2
    assert id1 != id3


def test_chunker_merges_short_and_splits_long(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path, chunk_min_chars=120, chunk_max_chars=250)
    long_sentence = "अदालतले संवैधानिक सिद्धान्त र प्राकृतिक न्यायको आधारमा विस्तृत विश्लेषण गरेको छ । "
    doc = {
        "doc_id": "nkp-test123",
        "source": {"url": "https://nkp.gov.np/test.pdf"},
        "metadata": {
            "case_type": "उत्प्रेषण",
            "case_numbers": [{"raw": "०७९-WO-१२३४", "norm": "079-WO-1234"}],
            "decision_date_bs": {"raw": "२०८०।०५।१२", "norm": "2080-05-12"},
            "year_bs": "2080",
            "bench": {"bench_type": "संयुक्त इजलास", "judges": ["न्यायाधीश क", "न्यायाधीश ख"]},
        },
        "litigants": {"plaintiff_applicant": ["क"], "defendant_respondent": ["ख"]},
        "content": {"facts": "निवेदकको संक्षिप्त तथ्य विवरण यहाँ उल्लेख छ ।"},
        "paragraphs": [
            {"no": 1, "text": "अत्यन्त छोटो प्रकरण ।", "page_start": 2, "page_end": 2},
            {"no": 2, "text": "दोस्रो प्रकरण पर्याप्त लामो विवरणसहितको पाठ " * 4, "page_start": 2, "page_end": 3},
            {"no": 3, "text": long_sentence * 6, "page_start": 3, "page_end": 4},
        ],
        "citations": {"acts": [{"name": "श्रम ऐन, २०७४", "sections": ["१४५"]}], "rules": [], "precedents": []},
        "extraction": {"confidence": 0.92},
    }
    chunks = chunk_verdict_document(doc, settings=settings)
    kinds = [c["kind"] for c in chunks]
    assert "header" in kinds
    assert "facts" in kinds
    para_chunks = [c for c in chunks if c["kind"] == "paragraph"]
    # Para 1 (<120) merged into para 1+2, para 3 (>250) split into multiple sub_idx
    p3_subs = [c for c in para_chunks if c["paragraph_no"] == 3]
    assert len(p3_subs) >= 2
    assert [c["sub_idx"] for c in p3_subs] == list(range(len(p3_subs)))
    assert "[उत्प्रेषण 079-WO-1234 | 2080-05-12 | संयुक्त इजलास] प्रकरण 3:" in p3_subs[0]["embedded_text"]
