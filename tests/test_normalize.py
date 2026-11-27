"""Tests for Devanagari normalization, digit conversion, and OCR confusion repair."""

from legal_rag.extraction.normalize import (
    ascii_to_devanagari_digits,
    devanagari_ratio,
    devanagari_to_ascii_digits,
    find_mixed_script_numbers,
    fix_numeric_ocr_confusions,
    garbage_ratio,
    normalize_identifier,
    normalize_text,
)


def test_digit_conversion_roundtrip() -> None:
    assert devanagari_to_ascii_digits("२०८०।०५।१२") == "2080।05।12"
    assert ascii_to_devanagari_digits("079-WO-1234") == "०७९-WO-१२३४"


def test_numeric_confusion_fixes_only_numeric_tokens() -> None:
    sample = "२०८O।O५।१२ मा Order र ङ र ड तथा २l गते"
    fixed = fix_numeric_ocr_confusions(sample)
    assert "२०८०।०५।१२" in fixed
    assert "२१" in fixed
    # English words and Devanagari ङ/ड remain untouched
    assert "Order" in fixed
    assert "ङ" in fixed
    assert "ड" in fixed


def test_normalize_text_preserves_newlines_and_strips_zero_width() -> None:
    raw = "फैसला\u200b   मिति:\u00a0 २०८०।०५।१२ |\n१. पहिलो   प्रकरण\u200d"
    norm = normalize_text(raw)
    assert "\u200b" not in norm
    assert "\u200d" not in norm
    assert "\n" in norm
    assert "१. पहिलो प्रकरण" in norm


def test_normalize_identifier() -> None:
    assert normalize_identifier(" ०७९-WO-१२३४ ") == "079-WO-1234"


def test_devanagari_and_garbage_ratios() -> None:
    nep = "सर्वोच्च अदालतको संयुक्त इजलासबाट भएको फैसला"
    gibberish = "paññik ÿakaçana savō¸ca adalata ±"
    assert devanagari_ratio(nep) > 0.9
    assert devanagari_ratio(gibberish) < 0.2
    assert garbage_ratio(gibberish) > 0.1


def test_mixed_script_detection() -> None:
    assert find_mixed_script_numbers("मुद्दा नं. २०8० र दफा १५1") == ["२०8०", "१५1"]
    assert find_mixed_script_numbers("२०८० र 2080") == []
