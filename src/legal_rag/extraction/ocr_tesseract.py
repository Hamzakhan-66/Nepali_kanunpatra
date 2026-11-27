"""Tesseract OCR fallback engine (L4) using nep+hin."""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import Tuple

import pytesseract
from PIL import Image

from legal_rag.extraction.normalize import normalize_text

logger = logging.getLogger(__name__)


def _configure_tesseract_cmd() -> None:
    """Locate tesseract binary if not already on PATH (helpful on Windows)."""
    if shutil.which("tesseract"):
        return
    win_default = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if win_default.exists():
        pytesseract.pytesseract.tesseract_cmd = str(win_default)


def run_tesseract_ocr(image_path: Path, lang: str = "nep+hin") -> Tuple[str, str]:
    """Run Tesseract OCR on a page image, falling back across available languages.

    Returns (normalized_text, language_used).
    """
    _configure_tesseract_cmd()
    try:
        available = set(pytesseract.get_languages(config=""))
    except Exception:  # noqa: BLE001
        available = set()

    candidate_langs = [lang, "nep", "hin", "eng"]
    chosen = "eng"
    for cand in candidate_langs:
        parts = cand.split("+")
        if not available or all(p in available for p in parts):
            chosen = cand
            break

    if chosen != lang:
        logger.warning(
            "Requested Tesseract lang '%s' unavailable (installed=%s); using '%s'.",
            lang,
            sorted(available),
            chosen,
        )

    with Image.open(image_path) as img:
        text = pytesseract.image_to_string(img, lang=chosen)

    return normalize_text(text), chosen
