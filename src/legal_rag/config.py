"""Configuration management for Nepali Legal RAG."""

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini API
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash", alias="GEMINI_MODEL")
    gemini_fast_model: str = Field(default="gemini-3.1-flash-lite", alias="GEMINI_FAST_MODEL")
    gemini_fallback_model: str = Field(default="gemini-3-flash-preview", alias="GEMINI_FALLBACK_MODEL")
    gemini_embed_model: str = Field(default="gemini-embedding-001", alias="GEMINI_EMBED_MODEL")
    gemini_thinking_budget: int = Field(default=0, alias="GEMINI_THINKING_BUDGET")
    gemini_rpm: int = Field(default=8, alias="GEMINI_RPM")
    gemini_max_retries: int = Field(default=5, alias="GEMINI_MAX_RETRIES")

    # Qdrant
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    qdrant_collection: str = Field(default="verdict_chunks", alias="QDRANT_COLLECTION")
    qdrant_local_path: str = Field(default="", alias="QDRANT_LOCAL_PATH")

    # Paths
    data_dir: Path = Field(default=Path("data"), alias="DATA_DIR")
    prompts_dir: Path = Field(default=Path("prompts"), alias="PROMPTS_DIR")

    # Scraper
    nkp_base_url: str = Field(default="https://nkp.gov.np/nkppdf", alias="NKP_BASE_URL")
    nkp_fallback_urls: List[str] = Field(
        default_factory=lambda: [
            "https://nkp.gov.np/nkppdf",
        ]
    )
    scraper_min_pdfs: int = Field(default=2, alias="SCRAPER_MIN_PDFS")
    scraper_timeout_sec: int = Field(default=30, alias="SCRAPER_TIMEOUT_SEC")

    # OCR & Parsing
    ocr_dpi: int = Field(default=180, alias="OCR_DPI")
    ocr_concurrency: int = Field(default=4, alias="OCR_CONCURRENCY")
    ocr_max_pages: int = Field(default=8, alias="OCR_MAX_PAGES")
    ocr_min_devanagari_ratio: float = Field(default=0.45, alias="OCR_MIN_DEVANAGARI_RATIO")
    ocr_min_text_layer_devanagari: float = Field(default=0.55, alias="OCR_MIN_TEXT_LAYER_DEVANAGARI")
    ocr_max_attempts_per_step: int = Field(default=2, alias="OCR_MAX_ATTEMPTS_PER_STEP")
    pipeline_version: str = Field(default="v2", alias="PIPELINE_VERSION")
    bs_min_year: int = Field(default=1990, alias="BS_MIN_YEAR")
    bs_max_year: int = Field(default=2100, alias="BS_MAX_YEAR")
    current_bs_year: int = Field(default=2083, alias="CURRENT_BS_YEAR")

    # Chunking
    chunk_min_chars: int = Field(default=120, alias="CHUNK_MIN_CHARS")
    chunk_max_chars: int = Field(default=2500, alias="CHUNK_MAX_CHARS")

    # Retrieval
    rrf_k: int = Field(default=60, alias="RRF_K")
    retrieval_candidate_n: int = Field(default=20, alias="RETRIEVAL_CANDIDATE_N")
    max_chunks_per_doc: int = Field(default=3, alias="MAX_CHUNKS_PER_DOC")
    rewrite_timeout_s: float = Field(default=2.0, alias="REWRITE_TIMEOUT_S")

    # Logging
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def ocr_dir(self) -> Path:
        return self.data_dir / "ocr"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def review_queue_dir(self) -> Path:
        return self.data_dir / "review_queue"

    @property
    def usage_path(self) -> Path:
        return self.data_dir / "usage.json"

    @property
    def error_log_path(self) -> Path:
        return self.data_dir / "ingestion_error_log.json"

    @property
    def corrections_path(self) -> Path:
        return self.data_dir / "corrections.jsonl"

    @property
    def embed_cache_path(self) -> Path:
        return self.data_dir / "embed_cache.sqlite"

    @property
    def bm25_path(self) -> Path:
        return self.data_dir / "bm25.pkl"

    @property
    def query_rewrite_cache_path(self) -> Path:
        return self.data_dir / "query_rewrite_cache.json"

    @property
    def act_rule_links_path(self) -> Path:
        return self.data_dir / "act_rule_links.json"

    @property
    def ocr_cache_dir(self) -> Path:
        return self.data_dir / "ocr_cache"

    @property
    def pipeline_state_path(self) -> Path:
        return self.data_dir / ".pipeline_state.json"

    def ensure_dirs(self) -> None:
        """Create required data subdirectories."""
        for p in (
            self.data_dir,
            self.raw_dir,
            self.ocr_dir,
            self.ocr_cache_dir,
            self.processed_dir,
            self.review_queue_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    settings = Settings()
    settings.ensure_dirs()
    return settings
