"""Resilient Google Gemini client with rate limiting, retries, and usage accounting."""

from __future__ import annotations

import json
import logging
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from google import genai
from google.genai import types

from legal_rag.config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class GeminiResponse:
    """Normalized response returned from Gemini generate calls."""

    text: str
    finish_reason: str
    prompt_tokens: int = 0
    candidate_tokens: int = 0
    total_tokens: int = 0
    model: str = ""
    raw_metadata: Dict[str, Any] = field(default_factory=dict)


class RateLimiter:
    """Thread-safe minimum-interval rate limiter."""

    def __init__(self, rpm: int) -> None:
        self.rpm = max(1, rpm)
        self.min_interval = 60.0 / float(self.rpm)
        self._lock = threading.Lock()
        self._last_call_ts = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call_ts
            if elapsed < self.min_interval:
                sleep_for = self.min_interval - elapsed
                time.sleep(sleep_for)
            self._last_call_ts = time.monotonic()


class UsageTracker:
    """Thread-safe persistent Gemini token/call counter."""

    def __init__(self, usage_path: Path) -> None:
        self.usage_path = usage_path
        self._lock = threading.Lock()

    def _load(self) -> Dict[str, Any]:
        if self.usage_path.exists():
            try:
                return json.loads(self.usage_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                pass
        return {
            "total_calls": 0,
            "successful_calls": 0,
            "failed_calls": 0,
            "prompt_tokens": 0,
            "candidate_tokens": 0,
            "total_tokens": 0,
            "by_model": {},
            "errors": [],
            "last_updated": None,
        }

    def _save(self, data: Dict[str, Any]) -> None:
        self.usage_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.usage_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(self.usage_path)

    def record_call(
        self,
        model: str,
        operation: str,
        prompt_tokens: int = 0,
        candidate_tokens: int = 0,
        total_tokens: int = 0,
        success: bool = True,
        error: Optional[str] = None,
    ) -> None:
        with self._lock:
            data = self._load()
            data["total_calls"] += 1
            if success:
                data["successful_calls"] += 1
            else:
                data["failed_calls"] += 1
                if error:
                    data["errors"].append(
                        {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "model": model,
                            "operation": operation,
                            "error": error[:300],
                        }
                    )
                    data["errors"] = data["errors"][-100:]

            data["prompt_tokens"] += int(prompt_tokens or 0)
            data["candidate_tokens"] += int(candidate_tokens or 0)
            data["total_tokens"] += int(total_tokens or (prompt_tokens + candidate_tokens))

            model_stats = data["by_model"].setdefault(
                model,
                {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "candidate_tokens": 0,
                    "total_tokens": 0,
                },
            )
            model_stats["calls"] += 1
            model_stats["prompt_tokens"] += int(prompt_tokens or 0)
            model_stats["candidate_tokens"] += int(candidate_tokens or 0)
            model_stats["total_tokens"] += int(total_tokens or (prompt_tokens + candidate_tokens))
            data["last_updated"] = datetime.now(timezone.utc).isoformat()
            self._save(data)


def _is_daily_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "generaterequestsperday" in msg or "perday" in msg


def _is_retryable_exception(exc: Exception) -> bool:
    if _is_daily_quota_error(exc):
        return False
    msg = str(exc).lower()
    retry_markers = (
        "429",
        "500",
        "503",
        "504",
        "resource_exhausted",
        "resource exhausted",
        "rate limit",
        "quota",
        "unavailable",
        "deadline",
        "timeout",
        "timed out",
        "connection",
    )
    return any(m in msg for m in retry_markers)


def gen_config(
    kind: str = "default",
    thinking_budget: int = 0,
    temperature: float = 0.0,
    safety_settings: Optional[List[types.SafetySetting]] = None,
    response_mime_type: Optional[str] = None,
) -> types.GenerateContentConfig:
    """Build tight GenerateContentConfig with thinking disabled by default."""
    cfg: Dict[str, Any] = {
        "temperature": temperature,
        "thinking_config": types.ThinkingConfig(thinking_budget=thinking_budget),
    }
    if kind == "ocr":
        cfg["max_output_tokens"] = 8192
    elif kind == "rewrite":
        cfg["max_output_tokens"] = 300
        cfg["response_mime_type"] = response_mime_type or "application/json"
    elif kind == "extract":
        cfg["max_output_tokens"] = 2048
        cfg["response_mime_type"] = response_mime_type or "application/json"
    elif kind == "chat":
        cfg["max_output_tokens"] = 1024

    if response_mime_type and "response_mime_type" not in cfg:
        cfg["response_mime_type"] = response_mime_type
    if safety_settings is not None:
        cfg["safety_settings"] = safety_settings
    return types.GenerateContentConfig(**cfg)


class GeminiClient:
    """Wrapper over google-genai with rate limiting, retries, and usage tracking."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.rate_limiter = RateLimiter(self.settings.gemini_rpm)
        self.usage = UsageTracker(self.settings.usage_path)
        self._client: Optional[genai.Client] = None

    @property
    def is_configured(self) -> bool:
        key = (self.settings.gemini_api_key or "").strip()
        return bool(key) and key != "your_gemini_api_key_here"

    def _get_client(self) -> genai.Client:
        if not self.is_configured:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Set it in .env or environment."
            )
        if self._client is None:
            self._client = genai.Client(
                api_key=self.settings.gemini_api_key,
                http_options=types.HttpOptions(timeout=45000),
            )
        return self._client

    def _run_with_retry(self, model: str, operation: str, fn, max_attempts: Optional[int] = None):
        max_retries = max(1, max_attempts if max_attempts is not None else self.settings.gemini_max_retries)
        last_exc: Optional[Exception] = None
        for attempt in range(max_retries):
            self.rate_limiter.wait()
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                self.usage.record_call(
                    model=model,
                    operation=operation,
                    success=False,
                    error=str(exc),
                )
                if attempt == max_retries - 1 or not _is_retryable_exception(exc):
                    raise
                backoff = min(60.0, (2 ** attempt) * 2.0 + random.uniform(0.2, 1.5))
                logger.warning(
                    "Gemini %s failed (attempt %d/%d): %s; retrying in %.1fs",
                    operation,
                    attempt + 1,
                    max_retries,
                    exc,
                    backoff,
                )
                time.sleep(backoff)
        if last_exc:
            raise last_exc

    @staticmethod
    def _extract_usage(response: Any) -> tuple[int, int, int]:
        meta = getattr(response, "usage_metadata", None)
        if not meta:
            return 0, 0, 0
        prompt_t = getattr(meta, "prompt_token_count", 0) or 0
        cand_t = getattr(meta, "candidates_token_count", 0) or 0
        total_t = getattr(meta, "total_token_count", 0) or (prompt_t + cand_t)
        return int(prompt_t), int(cand_t), int(total_t)

    @staticmethod
    def _extract_finish_reason(response: Any) -> str:
        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            return "NO_CANDIDATES"
        fr = getattr(candidates[0], "finish_reason", None)
        if fr is None:
            return "UNKNOWN"
        name = getattr(fr, "name", None)
        return str(name or fr).split(".")[-1]

    @staticmethod
    def _extract_text(response: Any) -> str:
        try:
            text = getattr(response, "text", None)
            if text is not None:
                return str(text)
        except Exception:  # noqa: BLE001
            pass
        candidates = getattr(response, "candidates", None) or []
        parts_out: List[str] = []
        for cand in candidates:
            content = getattr(cand, "content", None)
            parts = getattr(content, "parts", None) or []
            for part in parts:
                pt = getattr(part, "text", None)
                if pt:
                    parts_out.append(str(pt))
        return "\n".join(parts_out)

    def generate_from_image(
        self,
        image_bytes: bytes,
        prompt: str,
        mime_type: str = "image/png",
        temperature: float = 0.0,
        relax_safety: bool = False,
        model: Optional[str] = None,
        kind: str = "ocr",
    ) -> GeminiResponse:
        """Send a single image + prompt to Gemini VLM."""
        model_name = model or self.settings.gemini_model
        client = self._get_client()

        safety_settings = None
        if relax_safety:
            safety_settings = [
                types.SafetySetting(
                    category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                    threshold=types.HarmBlockThreshold.BLOCK_NONE,
                ),
                types.SafetySetting(
                    category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                    threshold=types.HarmBlockThreshold.BLOCK_NONE,
                ),
                types.SafetySetting(
                    category=types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                    threshold=types.HarmBlockThreshold.BLOCK_NONE,
                ),
                types.SafetySetting(
                    category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                    threshold=types.HarmBlockThreshold.BLOCK_NONE,
                ),
            ]

        config = gen_config(
            kind=kind,
            thinking_budget=self.settings.gemini_thinking_budget,
            temperature=temperature,
            safety_settings=safety_settings,
        )
        image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)

        def _call(target_model: str):
            return client.models.generate_content(
                model=target_model,
                contents=[image_part, prompt],
                config=config,
            )

        try:
            raw = self._run_with_retry(model_name, "ocr_image", lambda: _call(model_name), max_attempts=2)
        except Exception as exc:  # noqa: BLE001
            fb = (self.settings.gemini_fallback_model or "").strip()
            if fb and fb != model_name and (_is_daily_quota_error(exc) or _is_retryable_exception(exc)):
                logger.warning("Switching ocr_image to fallback model %s after %s: %s", fb, model_name, exc)
                model_name = fb
                raw = self._run_with_retry(model_name, "ocr_image", lambda: _call(model_name), max_attempts=2)
            else:
                raise
        prompt_t, cand_t, total_t = self._extract_usage(raw)
        finish_reason = self._extract_finish_reason(raw)
        text = self._extract_text(raw)

        self.usage.record_call(
            model=model_name,
            operation="ocr_image",
            prompt_tokens=prompt_t,
            candidate_tokens=cand_t,
            total_tokens=total_t,
            success=True,
        )
        return GeminiResponse(
            text=text,
            finish_reason=finish_reason,
            prompt_tokens=prompt_t,
            candidate_tokens=cand_t,
            total_tokens=total_t,
            model=model_name,
            raw_metadata={"finish_reason": finish_reason},
        )

    def generate_text(
        self,
        prompt: str,
        temperature: float = 0.0,
        response_mime_type: Optional[str] = None,
        model: Optional[str] = None,
        kind: str = "default",
    ) -> GeminiResponse:
        """Send a text-only prompt to Gemini."""
        model_name = model or self.settings.gemini_model
        client = self._get_client()

        config = gen_config(
            kind=kind,
            thinking_budget=self.settings.gemini_thinking_budget,
            temperature=temperature,
            response_mime_type=response_mime_type,
        )

        def _call(target_model: str):
            return client.models.generate_content(
                model=target_model,
                contents=prompt,
                config=config,
            )

        try:
            raw = self._run_with_retry(model_name, "generate_text", lambda: _call(model_name))
        except Exception as exc:  # noqa: BLE001
            fb = (self.settings.gemini_fallback_model or "").strip()
            if fb and fb != model_name and (_is_daily_quota_error(exc) or _is_retryable_exception(exc)):
                logger.warning("Switching generate_text to fallback model %s after %s: %s", fb, model_name, exc)
                model_name = fb
                raw = self._run_with_retry(model_name, "generate_text", lambda: _call(model_name))
            else:
                raise
        prompt_t, cand_t, total_t = self._extract_usage(raw)
        finish_reason = self._extract_finish_reason(raw)
        text = self._extract_text(raw)

        self.usage.record_call(
            model=model_name,
            operation="generate_text",
            prompt_tokens=prompt_t,
            candidate_tokens=cand_t,
            total_tokens=total_t,
            success=True,
        )
        return GeminiResponse(
            text=text,
            finish_reason=finish_reason,
            prompt_tokens=prompt_t,
            candidate_tokens=cand_t,
            total_tokens=total_t,
            model=model_name,
            raw_metadata={"finish_reason": finish_reason},
        )

    def embed_texts(
        self,
        texts: Sequence[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        model: Optional[str] = None,
    ) -> List[List[float]]:
        """Embed texts using Gemini embedding model."""
        if not texts:
            return []
        model_name = model or self.settings.gemini_embed_model
        client = self._get_client()
        config = types.EmbedContentConfig(task_type=task_type)

        def _call():
            return client.models.embed_content(
                model=model_name,
                contents=list(texts),
                config=config,
            )

        raw = self._run_with_retry(model_name, "embed_content", _call)
        # Approximate token accounting for embeddings if usage_metadata is absent
        approx_tokens = sum(max(1, len(t) // 3) for t in texts)
        self.usage.record_call(
            model=model_name,
            operation=f"embed_{task_type.lower()}",
            prompt_tokens=approx_tokens,
            candidate_tokens=0,
            total_tokens=approx_tokens,
            success=True,
        )
        embeddings = getattr(raw, "embeddings", None) or []
        return [list(e.values) for e in embeddings]
