"""Tests for OCR fallback ladder (L1->L2->L3->L4->L5), strip stitching, and HITL queue."""

import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from legal_rag.config import Settings
from legal_rag.extraction.ocr_gemini import (
    evaluate_ocr_output,
    has_degenerate_repetition,
    ocr_page_with_ladder,
    stitch_strip_texts,
)
from legal_rag.extraction.pdf_pages import PageAsset, is_text_layer_usable
from legal_rag.remediation.review_queue import enqueue_review_items, resolve_review_item
from legal_rag.validation.rules import validate_document


def test_legacy_mojibake_rejected_by_text_layer_check() -> None:
    mojibake = "नेपाल कानून पिýका सवō¸च अदालत पूणª इजलास Æयायाधीश ®ी " * 4
    usable, _, _ = is_text_layer_usable(mojibake)
    assert usable is False


def test_evaluate_ocr_output_catches_recitation_and_loops() -> None:
    loop_text = "\n".join(["यो एउटै दोहोरिएको हरफ हो ।"] * 8)
    assert has_degenerate_repetition(loop_text) is True

    failed, reasons = evaluate_ocr_output(loop_text, finish_reason="RECITATION")
    assert failed is True
    assert "finish_reason=RECITATION" in reasons
    assert "repetition_loop" in reasons


def test_strip_stitching_dedupes_overlap() -> None:
    s1 = "पहिलो हरफ\nदोस्रो हरफ\nतेस्रो हरफ"
    s2 = "दोस्रो हरफ\nतेस्रो हरफ\nचौथो हरफ"
    stitched = stitch_strip_texts([s1, s2])
    assert stitched.splitlines() == ["पहिलो हरफ", "दोस्रो हरफ", "तेस्रो हरफ", "चौथो हरफ"]


def test_ocr_ladder_falls_back_from_recitation_to_l3_strips(tmp_path, monkeypatch) -> None:
    settings = Settings(data_dir=tmp_path)
    settings.ensure_dirs()
    img_path = settings.ocr_dir / "nkp-test" / "pages" / "page_1.png"
    img_path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (200, 300), color="white").save(img_path)

    asset = PageAsset(
        doc_id="nkp-test",
        page_num=1,
        image_path=img_path.as_posix(),
        text_layer="",
        text_layer_devanagari_ratio=0.0,
        text_layer_garbage_ratio=0.0,
        has_usable_text_layer=False,
        width_px=200,
        height_px=300,
    )

    calls = []

    class FakeGemini:
        is_configured = True

        def generate_from_image(self, image_bytes, prompt, mime_type="image/png", temperature=0.0, relax_safety=False):
            calls.append(relax_safety)
            # L1 (first call) hits RECITATION -> fail fast straight to L3 strips (calls 2,3,4)
            if len(calls) == 1:
                return SimpleNamespace(
                    text="",
                    finish_reason="RECITATION",
                    model="fake-gemini",
                    prompt_tokens=10,
                    candidate_tokens=0,
                )
            return SimpleNamespace(
                text="सर्वोच्च अदालतको संयुक्त इजलासबाट भएको फैसलाको विवरण हरफ " + str(len(calls)),
                finish_reason="STOP",
                model="fake-gemini",
                prompt_tokens=10,
                candidate_tokens=20,
            )

    res = ocr_page_with_ladder(asset, gemini=FakeGemini(), settings=settings)
    assert res.level_used == "L3"
    assert not res.needs_review
    assert len(calls) == 4  # L1 RECITATION -> fail fast -> L3 (3 strips)


def test_hitl_resolve_patches_validates_and_logs_correction(tmp_path) -> None:
    settings = Settings(data_dir=tmp_path)
    settings.ensure_dirs()
    doc = {
        "doc_id": "nkp-hitl01",
        "source": {"url": "https://nkp.gov.np/h.pdf", "page_count": 1},
        "metadata": {
            "case_type": "उत्प्रेषण",
            "case_numbers": [{"raw": "०७९-WO-१२३४", "norm": "079-WO-1234"}],
            "decision_date_bs": None,
            "year_bs": None,
            "bench": {"bench_type": "संयुक्त इजलास", "judges": ["न्यायाधीश क", "न्यायाधीश ख"]},
            "court": "सर्वोच्च अदालत",
        },
        "litigants": {"plaintiff_applicant": ["क"], "defendant_respondent": ["ख"]},
        "content": {"facts": "तथ्य " + ("विस्तृत तथ्य विवरण " * 8), "holding": "ठहर " + ("विस्तृत ठहर विवरण " * 8)},
        "paragraphs": [{"no": 1, "text": "पहिलो प्रकरण विस्तृत विवरण " * 6, "page_start": 1, "page_end": 1, "section": "holding"}],
        "citations": {"acts": [], "rules": [], "precedents": []},
        "extraction": {
            "ocr_levels_used": {"1": "L1"},
            "pages": [{"page_num": 1, "level_used": "L1", "finish_reason": "STOP", "devanagari_ratio": 0.9, "text": "सर्वोच्च अदालत फैसला " * 10}],
        },
    }
    proc_path = settings.processed_dir / "nkp-hitl01.json"
    proc_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    errs, _, _ = validate_document(doc, settings=settings)
    assert any(e.rule_id == "DATE_MISSING" for e in errs)
    enqueue_review_items(doc, errs, settings=settings)

    res = resolve_review_item(
        doc_id="nkp-hitl01",
        field="decision_date_bs",
        value="२०८०।०५।१२",
        settings=settings,
        rechunk_and_reindex=False,
    )
    assert res["validation_status"] == "passed"
    assert res["remaining_errors"] == 0
    assert settings.corrections_path.exists()
    lines = settings.corrections_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["corrected"] == "२०८०।०५।१२"
