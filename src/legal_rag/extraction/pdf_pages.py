"""PyMuPDF page text-layer inspection and PNG rasterization."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pymupdf

from legal_rag.config import Settings, get_settings
from legal_rag.extraction.normalize import (
    devanagari_ratio,
    garbage_ratio,
    legacy_font_mojibake_ratio,
    normalize_text,
)

logger = logging.getLogger(__name__)


@dataclass
class PageAsset:
    """Extracted metadata and rasterized page image path for one PDF page."""

    doc_id: str
    page_num: int  # 1-indexed
    image_path: str
    text_layer: str
    text_layer_devanagari_ratio: float
    text_layer_garbage_ratio: float
    has_usable_text_layer: bool
    width_px: int
    height_px: int
    pdf_path: str = ""


def is_text_layer_usable(
    text: str,
    min_devanagari: float = 0.55,
    max_garbage: float = 0.05,
    max_mojibake: float = 0.02,
    min_chars: int = 80,
) -> tuple[bool, float, float]:
    """Return (usable, dev_ratio, garb_ratio).

    NKP PDFs often embed Preeti/Kantipur/legacy-font encodings with Latin-Extended
    mojibake mixed alongside Devanagari; those are rejected so OCR handles them.
    """
    cleaned = (text or "").strip()
    dev_r = devanagari_ratio(cleaned)
    garb_r = garbage_ratio(cleaned)
    moji_r = legacy_font_mojibake_ratio(cleaned)
    usable = (
        len(cleaned) >= min_chars
        and dev_r >= min_devanagari
        and garb_r <= max_garbage
        and moji_r <= max_mojibake
    )
    return usable, dev_r, garb_r


def find_first_verdict_page(pdf_path: Path) -> int:
    """For full-issue NKP PDFs (>30 pages), skip front-matter/TOC to the first verdict page (1-indexed)."""
    with pymupdf.open(pdf_path) as doc:
        if len(doc) <= 30:
            return 1
        scan_limit = min(len(doc), 30)
        for idx in range(4, scan_limit):
            txt = doc[idx].get_text("text") or ""
            # Match both Unicode Devanagari and Kantipur/Preeti legacy-encoded NKP verdict headers
            has_court_or_bench = any(
                marker in txt
                for marker in ("इजलास", "सवō¸च अदालत", "सर्वोच्च अदालत")
            )
            has_judge_or_dec = any(
                marker in txt
                for marker in ("Æयायाधीश", "न्यायाधीश", "nनण", "निर्णय नं")
            )
            if has_court_or_bench and has_judge_or_dec:
                return idx + 1
    return 1


def extract_pdf_pages(
    pdf_path: Path,
    doc_id: str,
    settings: Optional[Settings] = None,
    force_rasterize: bool = False,
    max_pages: Optional[int] = None,
    start_page: int = 1,
) -> List[PageAsset]:
    """Inspect text layers and rasterize pages to grayscale JPEG at 150-200 DPI."""
    settings = settings or get_settings()
    pages_dir = settings.ocr_dir / doc_id / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    assets: List[PageAsset] = []
    zoom = settings.ocr_dpi / 72.0
    mat = pymupdf.Matrix(zoom, zoom)

    with pymupdf.open(pdf_path) as doc:
        start_idx = max(0, start_page - 1)
        end_idx = min(len(doc), start_idx + max_pages) if max_pages and max_pages > 0 else len(doc)
        for idx in range(start_idx, end_idx):
            page_num = idx + 1
            page = doc[idx]
            raw_text = normalize_text(page.get_text("text") or "")
            usable, dev_r, garb_r = is_text_layer_usable(
                raw_text,
                min_devanagari=settings.ocr_min_text_layer_devanagari,
            )

            img_path = pages_dir / f"page_{page_num}.jpg"
            if force_rasterize or not img_path.exists():
                pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csGRAY, alpha=False)
                pix.save(img_path.as_posix(), jpg_quality=80)
                w, h = pix.width, pix.height
            else:
                pix = page.get_pixmap(matrix=pymupdf.Matrix(1, 1), alpha=False)
                w = int(pix.width * zoom)
                h = int(pix.height * zoom)

            assets.append(
                PageAsset(
                    doc_id=doc_id,
                    page_num=page_num,
                    image_path=img_path.as_posix(),
                    text_layer=raw_text,
                    text_layer_devanagari_ratio=round(dev_r, 4),
                    text_layer_garbage_ratio=round(garb_r, 4),
                    has_usable_text_layer=usable,
                    width_px=w,
                    height_px=h,
                    pdf_path=pdf_path.as_posix(),
                )
            )
            logger.debug(
                "%s page %d: usable_text=%s dev_ratio=%.2f garb_ratio=%.2f",
                doc_id,
                page_num,
                usable,
                dev_r,
                garb_r,
            )

    return assets
