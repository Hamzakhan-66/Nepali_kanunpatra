"""Deterministic Devanagari, digit, and whitespace normalization."""

from __future__ import annotations

import re
import unicodedata

DEVANAGARI_TO_ASCII = str.maketrans("०१२३४५६७८९", "0123456789")
ASCII_TO_DEVANAGARI = str.maketrans("0123456789", "०१२३४५६७८९")

# Zero-width and directional control characters common in PDFs/OCR
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")

# Devanagari Unicode block: U+0900..U+097F
DEVANAGARI_CHAR_RE = re.compile(r"[\u0900-\u097F]")
# Include Latin-Extended / Latin-1 Supplement in letter denominator so mojibake lowers ratio
ALPHA_NUM_CHAR_RE = re.compile(r"[\u0900-\u097FA-Za-z0-9\u00C0-\u024F]")
# Legacy Nepali font (Preeti/Kantipur/Himali) mojibake codepoints & PUA glyphs
LEGACY_MOJIBAKE_RE = re.compile(r"[\u00A1-\u024F\uF000-\uF8FF]")

# Numeric tokens where O/o/l/I confusions are safe to repair:
# Must contain at least one digit or separator (., /, -, ।) alongside digits.
NUMERIC_CONFUSION_TOKEN_RE = re.compile(
    r"(?<![A-Za-z\u0900-\u097F])"
    r"([०-९0-9]+[०-९0-9OoIl।./-]*[OoIl][०-९0-9OoIl।./-]*|[OoIl][०-९0-9।./-]*[०-९0-9]+[०-९0-9OoIl।./-]*)"
    r"(?![A-Za-z\u0900-\u097F])"
)

MIXED_SCRIPT_NUMBER_RE = re.compile(
    r"(?=\S*[०-९])(?=\S*[0-9])[०-९0-9]+"
)


def normalize_nfc(text: str) -> str:
    """Apply Unicode NFC normalization."""
    return unicodedata.normalize("NFC", text or "")


def devanagari_to_ascii_digits(text: str) -> str:
    """Convert Devanagari digits (०-९) to ASCII digits (0-9)."""
    return normalize_nfc(text).translate(DEVANAGARI_TO_ASCII)


def ascii_to_devanagari_digits(text: str) -> str:
    """Convert ASCII digits (0-9) to Devanagari digits (०-९)."""
    return normalize_nfc(text).translate(ASCII_TO_DEVANAGARI)


def fix_numeric_ocr_confusions(text: str) -> str:
    """Fix O/o->0 and l/I->1 ONLY inside tokens that match numeric patterns.

    Leaves normal English words and Devanagari characters (like ङ/ड) untouched.
    Case numbers like '079-WO-1234' contain letters 'WO' attached via '-', so we only
    replace tokens that are purely numeric-like (digits, separators, and O/o/l/I).
    """

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        # Only fix if token actually contains at least one Devanagari or ASCII digit
        if not re.search(r"[०-९0-9]", token):
            return token
        # Preserve Devanagari script if token uses Devanagari digits, else ASCII
        uses_dev = bool(re.search(r"[०-९]", token)) and not bool(re.search(r"[0-9]", token))
        if uses_dev:
            return token.replace("O", "०").replace("o", "०").replace("l", "१").replace("I", "१")
        return token.replace("O", "0").replace("o", "0").replace("l", "1").replace("I", "1")

    return NUMERIC_CONFUSION_TOKEN_RE.sub(_replace, text)


def normalize_text(text: str, fix_numeric_confusions_flag: bool = True) -> str:
    """Normalize Devanagari text while preserving line breaks for paragraph parsing."""
    if not text:
        return ""
    out = normalize_nfc(text)
    out = ZERO_WIDTH_RE.sub("", out)
    # Normalize Windows/old Mac newlines
    out = out.replace("\r\n", "\n").replace("\r", "\n")
    # Normalize non-breaking spaces and tabs to single space
    out = out.replace("\u00a0", " ").replace("\t", " ")
    # Normalize vertical bar / pipe used as danda when adjacent to Devanagari (do not eat newlines)
    out = re.sub(r"(?<=[\u0900-\u097F])[ \t]*\|[ \t]*", " । ", out)
    # Ensure consistent spacing around danda without eating newlines
    out = re.sub(r"[ ]+।", "।", out)
    # Collapse multiple horizontal spaces per line, preserve newlines
    lines = [re.sub(r" {2,}", " ", line).strip() for line in out.split("\n")]
    # Collapse 3+ blank lines to at most 2 newlines
    out = "\n".join(lines)
    out = re.sub(r"\n{3,}", "\n\n", out)
    if fix_numeric_confusions_flag:
        out = fix_numeric_ocr_confusions(out)
    return out.strip()


def normalize_identifier(text: str) -> str:
    """Normalize an identifier/number (e.g. case number or date) to canonical ASCII digits."""
    cleaned = normalize_text(text, fix_numeric_confusions_flag=True)
    cleaned = devanagari_to_ascii_digits(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def devanagari_ratio(text: str) -> float:
    """Compute fraction of alphanumeric/Devanagari characters that are Devanagari."""
    if not text:
        return 0.0
    relevant = ALPHA_NUM_CHAR_RE.findall(text)
    if not relevant:
        return 0.0
    dev = DEVANAGARI_CHAR_RE.findall(text)
    return len(dev) / len(relevant)


def garbage_ratio(text: str) -> float:
    """Estimate fraction of non-Devanagari, non-standard ASCII/punctuation characters."""
    if not text:
        return 1.0
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 1.0
    weird = 0
    for c in non_ws:
        cp = ord(c)
        is_dev = 0x0900 <= cp <= 0x097F
        is_ascii_print = 0x20 <= cp <= 0x7E
        if not (is_dev or is_ascii_print):
            weird += 1
    return weird / len(non_ws)


def legacy_font_mojibake_ratio(text: str) -> float:
    """Detect legacy-font (Preeti/Kantipur) mojibake mapped to Latin-Extended or PUA."""
    if not text:
        return 0.0
    non_ws = [c for c in text if not c.isspace()]
    if not non_ws:
        return 0.0
    return len(LEGACY_MOJIBAKE_RE.findall(text)) / len(non_ws)


def find_mixed_script_numbers(text: str) -> list[str]:
    """Return tokens that mix Devanagari and ASCII digits in the same token."""
    return MIXED_SCRIPT_NUMBER_RE.findall(normalize_nfc(text))
