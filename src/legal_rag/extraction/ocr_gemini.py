"""Resilient per-page OCR with fallback ladder L1 -> L2 -> L3 -> L4 -> L5."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pymupdf
from PIL import Image

from legal_rag.config import Settings, get_settings
from legal_rag.extraction.normalize import devanagari_ratio, normalize_text
from legal_rag.extraction.ocr_tesseract import run_tesseract_ocr
from legal_rag.extraction.pdf_pages import PageAsset
from legal_rag.gemini_client import GeminiClient

logger = logging.getLogger(__name__)

BAD_FINISH_REASONS = {"RECITATION", "SAFETY", "MAX_TOKENS", "OTHER", "NO_CANDIDATES"}
OCR_PROMPT_VERSION = "ocr_v2"


@dataclass
class PageOCRResult:
    """Final OCR outcome for a single PDF page."""

    doc_id: str
    page_num: int
    level_used: str  # L1 | L2 | L3 | L4 | L5 | TEXT_LAYER
    text: str
    finish_reason: str
    devanagari_ratio: float
    needs_review: bool = False
    fail_reasons: List[str] = field(default_factory=list)
    attempts: List[Dict[str, Any]] = field(default_factory=list)


def has_degenerate_repetition(text: str) -> bool:
    """Detect repeating n-gram or line loops typical of VLM decoding failure."""
    lines = [ln.strip() for ln in (text or "").splitlines() if len(ln.strip()) >= 12]
    if len(lines) >= 6:
        counts = Counter(lines)
        most_common_count = counts.most_common(1)[0][1]
        if most_common_count >= 5 and (most_common_count / len(lines)) > 0.30:
            return True

    words = re.findall(r"\S+", text or "")
    if len(words) >= 32:
        ngrams = [" ".join(words[i : i + 5]) for i in range(len(words) - 4)]
        counts = Counter(ngrams)
        top_n = counts.most_common(1)[0][1]
        if top_n >= 5 and (top_n / max(1, len(ngrams))) > 0.25:
            return True
    return False


def evaluate_ocr_output(
    text: str,
    finish_reason: str,
    expected_min_chars: int = 40,
    min_devanagari: float = 0.45,
) -> tuple[bool, List[str]]:
    """Return (failed, reasons) according to quality & safety thresholds."""
    reasons: List[str] = []
    if finish_reason.upper() in BAD_FINISH_REASONS:
        reasons.append(f"finish_reason={finish_reason}")

    stripped = (text or "").strip()
    if not stripped:
        reasons.append("empty_text")
    elif len(stripped) < expected_min_chars:
        reasons.append(f"short_output:{len(stripped)}<{expected_min_chars}")

    dev_r = devanagari_ratio(stripped)
    if stripped and dev_r < min_devanagari:
        reasons.append(f"low_devanagari:{dev_r:.2f}<{min_devanagari:.2f}")

    if has_degenerate_repetition(stripped):
        reasons.append("repetition_loop")

    return len(reasons) > 0, reasons


def split_image_into_strips(
    image_path: Path,
    num_strips: int = 3,
    overlap_ratio: float = 0.05,
    pdf_path: Optional[str] = None,
    page_num: Optional[int] = None,
    strip_dpi: int = 250,
) -> List[bytes]:
    """Slice a page image into horizontal strips (~5% vertical overlap), optionally at 250 DPI from PDF."""
    strips: List[bytes] = []
    if pdf_path and page_num and Path(pdf_path).exists():
        zoom = strip_dpi / 72.0
        with pymupdf.open(pdf_path) as doc:
            idx = max(0, min(len(doc) - 1, page_num - 1))
            pix = doc[idx].get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY, alpha=False)
            with Image.open(io.BytesIO(pix.tobytes("png"))) as img:
                w, h = img.size
                step = h / num_strips
                overlap_px = int(h * overlap_ratio)
                for i in range(num_strips):
                    top = max(0, int(i * step) - (overlap_px if i > 0 else 0))
                    bottom = min(h, int((i + 1) * step) + (overlap_px if i < num_strips - 1 else 0))
                    crop = img.crop((0, top, w, bottom))
                    buf = io.BytesIO()
                    crop.save(buf, format="PNG")
                    strips.append(buf.getvalue())
                return strips

    with Image.open(image_path) as img:
        w, h = img.size
        step = h / num_strips
        overlap_px = int(h * overlap_ratio)
        for i in range(num_strips):
            top = max(0, int(i * step) - (overlap_px if i > 0 else 0))
            bottom = min(h, int((i + 1) * step) + (overlap_px if i < num_strips - 1 else 0))
            crop = img.crop((0, top, w, bottom))
            buf = io.BytesIO()
            crop.save(buf, format="PNG")
            strips.append(buf.getvalue())
    return strips


def stitch_strip_texts(strip_texts: List[str]) -> str:
    """Stitch OCR text from overlapping horizontal strips, deduplicating boundary lines."""
    if not strip_texts:
        return ""
    merged_lines: List[str] = []
    for idx, chunk in enumerate(strip_texts):
        lines = [ln for ln in chunk.splitlines() if ln.strip()]
        if idx == 0 or not merged_lines:
            merged_lines.extend(lines)
            continue
        # Check up to last 4 lines of previous strip for exact/near overlap
        tail = merged_lines[-4:]
        skip_k = 0
        for overlap_len in range(min(len(tail), len(lines)), 0, -1):
            if tail[-overlap_len:] == lines[:overlap_len]:
                skip_k = overlap_len
                break
        merged_lines.extend(lines[skip_k:])
    return normalize_text("\n".join(merged_lines))


def _load_prompt(prompts_dir: Path, filename: str, fallback: str) -> str:
    p = prompts_dir / filename
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    return fallback


def _save_raw_attempt(
    doc_ocr_dir: Path,
    page_num: int,
    level: str,
    payload: Dict[str, Any],
) -> None:
    doc_ocr_dir.mkdir(parents=True, exist_ok=True)
    out_path = doc_ocr_dir / f"page_{page_num}.{level}.json"
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _load_cached_page_ocr(doc_ocr_dir: Path, page_num: int) -> Optional[PageOCRResult]:
    """Reuse an already-successful cached OCR response to conserve free-tier quota."""
    for level in ("L1", "L2", "L3", "TEXT_LAYER"):
        p = doc_ocr_dir / f"page_{page_num}.{level}.json"
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if not data.get("failed", True) and (data.get("text") or "").strip():
                txt = normalize_text(data["text"])
                return PageOCRResult(
                    doc_id=doc_ocr_dir.name,
                    page_num=page_num,
                    level_used=level,
                    text=txt,
                    finish_reason=str(data.get("finish_reason", "STOP")),
                    devanagari_ratio=devanagari_ratio(txt),
                    needs_review=False,
                )
        except (json.JSONDecodeError, OSError):
            continue
    return None


def _page_cache_key(image_bytes: bytes, prompt_version: str, model: str) -> str:
    h = hashlib.sha256()
    h.update(image_bytes)
    h.update(b"|")
    h.update(prompt_version.encode("utf-8"))
    h.update(b"|")
    h.update(model.encode("utf-8"))
    return h.hexdigest()


def _load_hash_cache(settings: Settings, key: str, doc_id: str, page_num: int) -> Optional[PageOCRResult]:
    cache_path = settings.ocr_cache_dir / f"{key}.json"
    if not cache_path.exists():
        return None
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        txt = normalize_text(data.get("text") or "")
        if txt and not data.get("failed", True):
            return PageOCRResult(
                doc_id=doc_id,
                page_num=page_num,
                level_used=str(data.get("level_used", "L1")),
                text=txt,
                finish_reason=str(data.get("finish_reason", "STOP")),
                devanagari_ratio=devanagari_ratio(txt),
                needs_review=False,
            )
    except (json.JSONDecodeError, OSError):
        return None
    return None


def _save_hash_cache(settings: Settings, key: str, res: PageOCRResult) -> None:
    if res.needs_review or not res.text.strip():
        return
    settings.ocr_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = settings.ocr_cache_dir / f"{key}.json"
    cache_path.write_text(
        json.dumps(
            {
                "level_used": res.level_used,
                "finish_reason": res.finish_reason,
                "failed": False,
                "text": res.text,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def ocr_page_with_ladder(
    asset: PageAsset,
    gemini: GeminiClient,
    settings: Optional[Settings] = None,
    prefer_text_layer: bool = True,
) -> PageOCRResult:
    """Run L1 -> (RECITATION -> L3) -> L4 -> L5 fallback ladder on a single PDF page."""
    settings = settings or get_settings()
    doc_ocr_dir = settings.ocr_dir / asset.doc_id
    image_path = Path(asset.image_path)

    cached = _load_cached_page_ocr(doc_ocr_dir, asset.page_num)
    if cached is not None:
        logger.info("Reusing cached %s OCR for %s page %d", cached.level_used, asset.doc_id, asset.page_num)
        return cached

    # Estimate minimum expected characters if a usable text layer exists
    expected_min = 40
    if asset.has_usable_text_layer and len(asset.text_layer) > 100:
        expected_min = max(40, int(len(asset.text_layer) * 0.30))

    if prefer_text_layer and asset.has_usable_text_layer:
        _save_raw_attempt(
            doc_ocr_dir,
            asset.page_num,
            "TEXT_LAYER",
            {
                "level": "TEXT_LAYER",
                "finish_reason": "TEXT_LAYER",
                "text": asset.text_layer,
                "failed": False,
                "fail_reasons": [],
            },
        )
        return PageOCRResult(
            doc_id=asset.doc_id,
            page_num=asset.page_num,
            level_used="TEXT_LAYER",
            text=asset.text_layer,
            finish_reason="TEXT_LAYER",
            devanagari_ratio=asset.text_layer_devanagari_ratio,
            needs_review=False,
        )

    image_bytes = image_path.read_bytes()
    mime_type = "image/jpeg" if image_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    model_id = str(getattr(settings, "gemini_model", "default"))
    hash_key = _page_cache_key(image_bytes, OCR_PROMPT_VERSION, model_id)
    hash_hit = _load_hash_cache(settings, hash_key, asset.doc_id, asset.page_num)
    if hash_hit is not None:
        logger.info("Reusing sha256 cached %s OCR for %s page %d", hash_hit.level_used, asset.doc_id, asset.page_num)
        return hash_hit
    prompt_v1 = _load_prompt(
        settings.prompts_dir,
        "ocr_page_v1.md",
        "Transcribe all visible Nepali and English text on this page faithfully.",
    )
    prompt_v2 = _load_prompt(
        settings.prompts_dir,
        "ocr_page_v2.md",
        "Perform a faithful line-by-line transcription of this scanned court page.",
    )

    attempts: List[Dict[str, Any]] = []
    best_candidate: Optional[tuple[str, str, str, List[str]]] = None

    # L1 & L2: Full-page Gemini VLM OCR
    if gemini.is_configured:
        for level, prompt, relax_safety in (
            ("L1", prompt_v1, False),
            ("L2", prompt_v2, True),
        ):
            try:
                resp = gemini.generate_from_image(
                    image_bytes=image_bytes,
                    prompt=prompt,
                    mime_type=mime_type,
                    temperature=0.0,
                    relax_safety=relax_safety,
                )
                norm = normalize_text(resp.text)
                failed, reasons = evaluate_ocr_output(
                    norm,
                    resp.finish_reason,
                    expected_min_chars=expected_min,
                    min_devanagari=settings.ocr_min_devanagari_ratio,
                )
                record = {
                    "level": level,
                    "model": resp.model,
                    "finish_reason": resp.finish_reason,
                    "prompt_tokens": resp.prompt_tokens,
                    "candidate_tokens": resp.candidate_tokens,
                    "devanagari_ratio": round(devanagari_ratio(norm), 4),
                    "failed": failed,
                    "fail_reasons": reasons,
                    "text": norm,
                }
                _save_raw_attempt(doc_ocr_dir, asset.page_num, level, record)
                attempts.append({k: v for k, v in record.items() if k != "text"})

                if not failed:
                    out_res = PageOCRResult(
                        doc_id=asset.doc_id,
                        page_num=asset.page_num,
                        level_used=level,
                        text=norm,
                        finish_reason=resp.finish_reason,
                        devanagari_ratio=devanagari_ratio(norm),
                        needs_review=False,
                        fail_reasons=[],
                        attempts=attempts,
                    )
                    _save_hash_cache(settings, hash_key, out_res)
                    return out_res
                if best_candidate is None or len(norm) > len(best_candidate[1]):
                    best_candidate = (level, norm, resp.finish_reason, reasons)
                if resp.finish_reason.upper() == "RECITATION":
                    logger.info(
                        "Page %d %s returned RECITATION; failing fast to L3 strips",
                        asset.page_num,
                        level,
                    )
                    break
            except Exception as exc:  # noqa: BLE001
                err_rec = {
                    "level": level,
                    "finish_reason": "EXCEPTION",
                    "failed": True,
                    "fail_reasons": [str(exc)],
                    "text": "",
                }
                _save_raw_attempt(doc_ocr_dir, asset.page_num, level, err_rec)
                attempts.append({k: v for k, v in err_rec.items() if k != "text"})

        # L3: Horizontal strip splitting (3 strips with 5% overlap, 250 DPI when PDF available)
        try:
            strips = split_image_into_strips(
                image_path,
                num_strips=3,
                overlap_ratio=0.05,
                pdf_path=asset.pdf_path or None,
                page_num=asset.page_num,
                strip_dpi=250,
            )
            strip_texts: List[str] = []
            strip_reasons: List[str] = []
            strip_finishes: List[str] = []
            for idx, strip_bytes in enumerate(strips, start=1):
                resp = gemini.generate_from_image(
                    image_bytes=strip_bytes,
                    prompt=prompt_v2,
                    mime_type="image/png",
                    temperature=0.0,
                    relax_safety=True,
                )
                strip_norm = normalize_text(resp.text)
                strip_finishes.append(resp.finish_reason)
                if resp.finish_reason.upper() in BAD_FINISH_REASONS:
                    strip_reasons.append(f"strip_{idx}:{resp.finish_reason}")
                if strip_norm:
                    strip_texts.append(strip_norm)

            stitched = stitch_strip_texts(strip_texts)
            failed, reasons = evaluate_ocr_output(
                stitched,
                "STOP" if not strip_reasons else strip_finishes[0],
                expected_min_chars=expected_min,
                min_devanagari=settings.ocr_min_devanagari_ratio,
            )
            reasons = list(dict.fromkeys(strip_reasons + reasons))
            record = {
                "level": "L3",
                "finish_reason": ",".join(strip_finishes),
                "devanagari_ratio": round(devanagari_ratio(stitched), 4),
                "failed": failed,
                "fail_reasons": reasons,
                "text": stitched,
            }
            _save_raw_attempt(doc_ocr_dir, asset.page_num, "L3", record)
            attempts.append({k: v for k, v in record.items() if k != "text"})

            if not failed:
                out_res = PageOCRResult(
                    doc_id=asset.doc_id,
                    page_num=asset.page_num,
                    level_used="L3",
                    text=stitched,
                    finish_reason="STOP",
                    devanagari_ratio=devanagari_ratio(stitched),
                    needs_review=False,
                    fail_reasons=[],
                    attempts=attempts,
                )
                _save_hash_cache(settings, hash_key, out_res)
                return out_res
            if best_candidate is None or len(stitched) > len(best_candidate[1]):
                best_candidate = ("L3", stitched, ",".join(strip_finishes), reasons)
        except Exception as exc:  # noqa: BLE001
            err_rec = {
                "level": "L3",
                "finish_reason": "EXCEPTION",
                "failed": True,
                "fail_reasons": [str(exc)],
                "text": "",
            }
            _save_raw_attempt(doc_ocr_dir, asset.page_num, "L3", err_rec)
            attempts.append({k: v for k, v in err_rec.items() if k != "text"})
    else:
        logger.warning(
            "GEMINI_API_KEY not configured; skipping L1-L3 Gemini OCR for %s page %d.",
            asset.doc_id,
            asset.page_num,
        )

    # L4: Tesseract fallback (nep+hin)
    try:
        tess_text, tess_lang = run_tesseract_ocr(image_path, lang="nep+hin")
        failed, reasons = evaluate_ocr_output(
            tess_text,
            "TESSERACT",
            expected_min_chars=expected_min,
            min_devanagari=settings.ocr_min_devanagari_ratio,
        )
        record = {
            "level": "L4",
            "tesseract_lang": tess_lang,
            "finish_reason": "TESSERACT",
            "devanagari_ratio": round(devanagari_ratio(tess_text), 4),
            "failed": failed,
            "fail_reasons": reasons,
            "text": tess_text,
        }
        _save_raw_attempt(doc_ocr_dir, asset.page_num, "L4", record)
        attempts.append({k: v for k, v in record.items() if k != "text"})

        if not failed:
            return PageOCRResult(
                doc_id=asset.doc_id,
                page_num=asset.page_num,
                level_used="L4",
                text=tess_text,
                finish_reason="TESSERACT",
                devanagari_ratio=devanagari_ratio(tess_text),
                needs_review=False,
                fail_reasons=[],
                attempts=attempts,
            )
        if best_candidate is None or len(tess_text) > len(best_candidate[1]):
            best_candidate = ("L4", tess_text, "TESSERACT", reasons)
    except Exception as exc:  # noqa: BLE001
        err_rec = {
            "level": "L4",
            "finish_reason": "EXCEPTION",
            "failed": True,
            "fail_reasons": [str(exc)],
            "text": "",
        }
        _save_raw_attempt(doc_ocr_dir, asset.page_num, "L4", err_rec)
        attempts.append({k: v for k, v in err_rec.items() if k != "text"})

    # L5: Mark needs_review (preserve best available text or usable text layer as fallback)
    fallback_text = asset.text_layer if asset.has_usable_text_layer else (best_candidate[1] if best_candidate else "")
    fail_reasons = best_candidate[3] if best_candidate else ["all_ocr_levels_failed"]
    l5_rec = {
        "level": "L5",
        "finish_reason": "NEEDS_REVIEW",
        "failed": True,
        "fail_reasons": fail_reasons,
        "text": fallback_text,
    }
    _save_raw_attempt(doc_ocr_dir, asset.page_num, "L5", l5_rec)
    attempts.append({k: v for k, v in l5_rec.items() if k != "text"})

    return PageOCRResult(
        doc_id=asset.doc_id,
        page_num=asset.page_num,
        level_used="L5",
        text=fallback_text,
        finish_reason="NEEDS_REVIEW",
        devanagari_ratio=devanagari_ratio(fallback_text),
        needs_review=True,
        fail_reasons=fail_reasons,
        attempts=attempts,
    )


def ocr_document(
    assets: List[PageAsset],
    gemini: GeminiClient,
    settings: Optional[Settings] = None,
    prefer_text_layer: bool = True,
) -> List[PageOCRResult]:
    """OCR all pages concurrently (semaphore-bounded) and persist full.txt + pages_summary.json."""
    settings = settings or get_settings()
    if not assets:
        return []
    doc_id = assets[0].doc_id
    doc_ocr_dir = settings.ocr_dir / doc_id
    doc_ocr_dir.mkdir(parents=True, exist_ok=True)
    concurrency = max(1, int(getattr(settings, "ocr_concurrency", 4)))

    async def _run_all() -> List[PageOCRResult]:
        sem = asyncio.Semaphore(concurrency)

        async def _one(asset: PageAsset) -> PageOCRResult:
            async with sem:
                t0 = time.perf_counter()
                res = await asyncio.to_thread(
                    ocr_page_with_ladder,
                    asset,
                    gemini,
                    settings,
                    prefer_text_layer,
                )
                logger.info(
                    "[ocr_page] doc=%s page=%d level=%s duration_ms=%.2f",
                    asset.doc_id,
                    asset.page_num,
                    res.level_used,
                    (time.perf_counter() - t0) * 1000.0,
                )
                return res

        return list(await asyncio.gather(*[_one(a) for a in assets]))

    try:
        asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=1) as pool:
            results = pool.submit(lambda: asyncio.run(_run_all())).result()
    except RuntimeError:
        results = asyncio.run(_run_all())

    results.sort(key=lambda r: r.page_num)

    full_parts = []
    for res in results:
        full_parts.append(f"--- PAGE {res.page_num} ---\n{res.text}")
    full_text = "\n\n".join(full_parts)
    (doc_ocr_dir / "full.txt").write_text(full_text, encoding="utf-8")

    summary = [asdict(r) for r in results]
    (doc_ocr_dir / "pages_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return results
