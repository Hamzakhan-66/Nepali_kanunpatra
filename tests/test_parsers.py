"""Tests for metadata, sections, monotonic प्रकरण parsing, citations, and LLM grounding."""

from legal_rag.parsing.citations import extract_citations
from legal_rag.parsing.llm_assist import is_grounded_in_text
from legal_rag.parsing.metadata import extract_metadata_regex
from legal_rag.parsing.sections import parse_sections


SAMPLE_VERDICT_PAGES = [
    """सर्वोच्च अदालत, संयुक्त इजलास
माननीय न्यायाधीश श्री ईश्वरप्रसाद खतिवडा
माननीय न्यायाधीश श्री सपना प्रधान मल्ल
फैसला मिति: २०८०।०५।१२।४
मुद्दा: उत्प्रेषण / परमादेश
मुद्दा नं.: ०७९-WO-१२३४
निवेदक: रामबहादुर थापा
विपक्षी: नेपाल सरकार, प्रधानमन्त्री तथा मन्त्रिपरिषद्को कार्यालय

तथ्य
निवेदकले श्रम ऐन, २०७४ को दफा १४५ र मुलुकी देवानी कार्यविधि संहिता, २०७४ को दफा १५१ बमोजिम निवेदन दर्ता गराएको देखिन्छ । ने.का.प. २०६५, अङ्क ५, नि.नं. ७८९३ मा प्रतिपादित सिद्धान्त समेत आकर्षित हुन्छ ।
""",
    """ठहर
१. प्रस्तुत रिट निवेदनमा निवेदकको माग दाबी र विपक्षीको लिखित जवाफ अध्ययन गरियो ।
१५१. मुलुकी देवानी कार्यविधि संहिताको दफा उल्लेख भएको वाक्यांश यहाँ सुरु भए तापनि यो प्रकरण नम्बर होइन ।
२. संविधानको धारा १३३ बमोजिम अधिकारक्षेत्रको त्रुटि देखिएमा उत्प्रेषणको आदेश जारी हुन सक्ने देखिन्छ ।
३. तसर्थ निवेदकको माग बमोजिम परमादेशको आदेश जारी हुने ठहर्छ ।
""",
]


def test_metadata_regex_extraction() -> None:
    res = extract_metadata_regex(SAMPLE_VERDICT_PAGES)
    meta = res["metadata"]
    assert meta["court"] == "सर्वोच्च अदालत"
    assert meta["case_numbers"][0]["norm"] == "079-WO-1234"
    assert meta["decision_date_bs"]["year"] == 2080
    assert meta["decision_date_bs"]["month"] == 5
    assert meta["decision_date_bs"]["day"] == 12
    assert meta["bench"]["bench_type"] == "संयुक्त इजलास"
    assert len(meta["bench"]["judges"]) == 2
    assert res["litigants"]["plaintiff_applicant"]
    assert res["litigants"]["defendant_respondent"]


def test_sections_and_monotonic_prakaran_ignores_outliers() -> None:
    sec = parse_sections(SAMPLE_VERDICT_PAGES)
    assert "श्रम ऐन" in sec.facts
    assert "अधिकारक्षेत्रको त्रुटि" in sec.holding
    nos = [p.no for p in sec.paragraphs]
    assert nos == [1, 2, 3]
    # Outlier "151." stayed inside paragraph 1 instead of splitting
    assert "१५१." in sec.paragraphs[0].text


def test_citations_extraction() -> None:
    cits = extract_citations("\n".join(SAMPLE_VERDICT_PAGES))
    act_names = [a["name"] for a in cits["acts"]]
    assert any("श्रम ऐन" in n for n in act_names)
    assert cits["precedents"]


def test_llm_grounding_check() -> None:
    src = "माननीय न्यायाधीश श्री ईश्वरप्रसाद खतिवडा"
    assert is_grounded_in_text("ईश्वरप्रसाद खतिवडा", src)
    assert not is_grounded_in_text("काल्पनिक न्यायाधीश", src)
