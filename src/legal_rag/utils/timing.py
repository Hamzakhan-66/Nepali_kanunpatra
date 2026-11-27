"""Per-stage timing decorator and context manager in milliseconds."""

from __future__ import annotations

import functools
import logging
import time
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, Optional

logger = logging.getLogger(__name__)


@contextmanager
def timed_stage(
    stage: str,
    timings: Optional[Dict[str, float]] = None,
    log: bool = False,
) -> Iterator[None]:
    """Context manager recording elapsed milliseconds into `timings[stage]`."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if timings is not None:
            timings[stage] = round(timings.get(stage, 0.0) + elapsed_ms, 2)
        if log:
            logger.info("timing stage=%s elapsed_ms=%.2f", stage, elapsed_ms)


def timed(stage: str, log: bool = True) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator that logs execution time of a function in milliseconds."""

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if log:
                    logger.info("timing stage=%s fn=%s elapsed_ms=%.2f", stage, fn.__name__, elapsed_ms)

        return _wrapper

    return _decorator

