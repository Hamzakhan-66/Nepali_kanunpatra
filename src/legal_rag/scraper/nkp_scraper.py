"""Scraper for Nepal Kanoon Patrika (NKP) verdict PDFs."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urljoin, urlsplit, urlunsplit

import pymupdf
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from legal_rag.config import Settings, get_settings

logger = logging.getLogger(__name__)

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,ne;q=0.8",
    "Connection": "keep-alive",
}


@dataclass
class SourceDocument:
    """Metadata for a downloaded or manually supplied NKP PDF."""

    doc_id: str
    source_url: str
    pdf_path: str
    downloaded_at: str
    sha256: str
    page_count: int


def _normalize_url(url: str) -> str:
    parts = urlsplit(url)
    clean_path = re.sub(r"/{2,}", "/", parts.path)
    return urlunsplit((parts.scheme, parts.netloc, clean_path, parts.query, parts.fragment))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _pdf_page_count(path: Path) -> int:
    with pymupdf.open(path) as doc:
        return len(doc)


def _build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=3,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(BROWSER_HEADERS)
    return session


def extract_pdf_links(html: str, base_url: str) -> List[str]:
    """Extract unique PDF URLs from an NKP HTML page."""
    soup = BeautifulSoup(html, "lxml")
    seen: set[str] = set()
    urls: List[str] = []
    for tag in soup.find_all("a", href=True):
        href = str(tag["href"]).strip()
        if not href or href.startswith("#") or href.lower().startswith("javascript:"):
            continue
        if ".pdf" not in href.lower():
            continue
        joined = _normalize_url(urljoin(base_url, href))
        if joined not in seen:
            seen.add(joined)
            urls.append(joined)
    return urls


def load_manifest(manifest_path: Path) -> Dict[str, SourceDocument]:
    """Load existing manifest entries keyed by sha256."""
    if not manifest_path.exists():
        return {}
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        out: Dict[str, SourceDocument] = {}
        for item in raw.get("documents", []):
            doc = SourceDocument(**item)
            out[doc.sha256] = doc
        return out
    except (json.JSONDecodeError, OSError, TypeError) as exc:
        logger.warning("Could not parse manifest %s: %s", manifest_path, exc)
        return {}


def save_manifest(manifest_path: Path, docs: List[SourceDocument]) -> None:
    """Persist manifest JSON atomically."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "documents": [asdict(d) for d in docs],
    }
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(manifest_path)


def register_local_pdfs(
    raw_dir: Path,
    existing_by_sha: Optional[Dict[str, SourceDocument]] = None,
) -> List[SourceDocument]:
    """Discover all PDFs in data/raw/ and ensure they have valid SourceDocument metadata."""
    existing = dict(existing_by_sha or {})
    docs_by_sha: Dict[str, SourceDocument] = {}

    for pdf_file in sorted(raw_dir.glob("*.pdf")):
        sha = _sha256_file(pdf_file)
        if sha in existing:
            prev = existing[sha]
            docs_by_sha[sha] = SourceDocument(
                doc_id=prev.doc_id,
                source_url=prev.source_url,
                pdf_path=pdf_file.as_posix(),
                downloaded_at=prev.downloaded_at,
                sha256=sha,
                page_count=_pdf_page_count(pdf_file),
            )
        else:
            docs_by_sha[sha] = SourceDocument(
                doc_id=f"nkp-{sha[:12]}",
                source_url=f"local://{pdf_file.name}",
                pdf_path=pdf_file.as_posix(),
                downloaded_at=datetime.now(timezone.utc).isoformat(),
                sha256=sha,
                page_count=_pdf_page_count(pdf_file),
            )
    return list(docs_by_sha.values())


def _candidate_download_urls(url: str) -> List[str]:
    """Expand an NKP PDF URL to also try the supremecourt.gov.np mirror on 404."""
    urls = [url]
    parts = urlsplit(url)
    if parts.netloc.lower() == "nkp.gov.np" and "/publication/" in parts.path:
        mirror = urlunsplit(("https", "supremecourt.gov.np", parts.path, parts.query, parts.fragment))
        urls.append(mirror)
    elif parts.scheme == "http" and parts.netloc.lower() == "supremecourt.gov.np":
        https_url = urlunsplit(("https", parts.netloc, parts.path, parts.query, parts.fragment))
        urls.insert(0, https_url)
    return list(dict.fromkeys(urls))


def scrape_nkp_pdfs(
    settings: Optional[Settings] = None,
    limit: Optional[int] = None,
    min_pages: int = 2,
    max_pages: int = 250,
) -> List[SourceDocument]:
    """Download up to `limit` NKP PDFs into data/raw/, failing gracefully if offline."""
    settings = settings or get_settings()
    settings.ensure_dirs()
    target_count = limit or settings.scraper_min_pdfs
    manifest_path = settings.raw_dir / "manifest.json"
    existing_by_sha = load_manifest(manifest_path)

    local_docs = register_local_pdfs(settings.raw_dir, existing_by_sha)
    if len(local_docs) >= target_count:
        logger.info(
            "Found %d existing PDFs in %s (target=%d); skipping download.",
            len(local_docs),
            settings.raw_dir,
            target_count,
        )
        save_manifest(manifest_path, local_docs)
        return local_docs

    session = _build_session()
    candidate_urls: List[str] = []
    seen_candidates: set[str] = set()
    index_pages = list(
        dict.fromkeys([settings.nkp_base_url, "https://nkp.gov.np/bulletin", *settings.nkp_fallback_urls])
    )
    for base in index_pages:
        try:
            logger.info("Fetching NKP index page: %s", base)
            resp = session.get(base, timeout=settings.scraper_timeout_sec)
            resp.raise_for_status()
            if "Request Rejected" in resp.text:
                logger.warning("NKP WAF rejected request to %s", base)
                continue
            for link in extract_pdf_links(resp.text, base):
                for resolved in _candidate_download_urls(link):
                    if resolved not in seen_candidates:
                        seen_candidates.add(resolved)
                        candidate_urls.append(resolved)
        except requests.RequestException as exc:
            logger.warning("Failed to fetch NKP portal %s: %s", base, exc)

    if not candidate_urls:
        logger.warning(
            "No PDF links retrieved from NKP portal. Falling back to local PDFs in %s.",
            settings.raw_dir,
        )
        local_docs = register_local_pdfs(settings.raw_dir, existing_by_sha)
        save_manifest(manifest_path, local_docs)
        return local_docs

    known_shas = {d.sha256 for d in local_docs}
    known_urls = {d.source_url for d in local_docs}
    skipped_404_prefixes: set[str] = set()

    for url in candidate_urls:
        if len(local_docs) >= target_count:
            break
        if url in known_urls:
            continue
        if "nkp.gov.np/publication/" in url and "nkp_404" in skipped_404_prefixes:
            continue

        filename = Path(urlsplit(url).path).name or "verdict.pdf"
        if not filename.lower().endswith(".pdf"):
            filename = f"{filename}.pdf"
        dest_path = settings.raw_dir / filename

        try:
            logger.info("Downloading NKP PDF: %s", url)
            r = session.get(url, timeout=settings.scraper_timeout_sec)
            if r.status_code == 404 and "nkp.gov.np/publication/" in url:
                skipped_404_prefixes.add("nkp_404")
                logger.info("nkp.gov.np/publication/ returned 404; switching to supremecourt.gov.np mirror.")
                continue
            r.raise_for_status()
            content_type = r.headers.get("Content-Type", "").lower()
            if not r.content.startswith(b"%PDF") and "pdf" not in content_type:
                logger.warning("Skipping non-PDF response from %s (%s)", url, content_type)
                continue

            sha = hashlib.sha256(r.content).hexdigest()
            if sha in known_shas:
                logger.info("Skipping duplicate PDF sha256=%s from %s", sha[:12], url)
                continue

            # Check page count so we pick readable multi-page verdicts within quota
            with pymupdf.open(stream=r.content, filetype="pdf") as doc:
                pages = len(doc)
            if pages < min_pages or pages > max_pages:
                logger.info(
                    "Skipping %s (page_count=%d outside [%d, %d])",
                    filename,
                    pages,
                    min_pages,
                    max_pages,
                )
                continue

            dest_path.write_bytes(r.content)
            doc_id = f"nkp-{sha[:12]}"
            entry = SourceDocument(
                doc_id=doc_id,
                source_url=url,
                pdf_path=dest_path.as_posix(),
                downloaded_at=datetime.now(timezone.utc).isoformat(),
                sha256=sha,
                page_count=pages,
            )
            local_docs.append(entry)
            known_shas.add(sha)
            known_urls.add(url)
            logger.info("Saved %s (%s, %d pages)", dest_path.name, doc_id, pages)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Error downloading %s: %s", url, exc)

    save_manifest(manifest_path, local_docs)
    return local_docs


if __name__ == "__main__":
    from legal_rag.logging_setup import setup_logging

    setup_logging()
    docs = scrape_nkp_pdfs()
    print(json.dumps([asdict(d) for d in docs], ensure_ascii=False, indent=2))
