"""Shared retry behavior for public HTTP APIs."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from email.utils import parsedate_to_datetime
from datetime import datetime, timezone
from typing import TypeVar

import httpx

logger = logging.getLogger(__name__)
T = TypeVar("T")


class ExternalToolError(RuntimeError):
    """A credential-safe error suitable for logs and API warnings."""


async def with_retries(
    operation: Callable[[], Awaitable[T]], *, attempts: int, provider: str
) -> T:
    """Retry rate limits, transport failures, and 5xx responses with backoff."""
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return await operation()
        except httpx.HTTPStatusError as exc:
            last_error = exc
            status = exc.response.status_code
            if status != 429 and status < 500:
                raise ExternalToolError(
                    f"{provider} request failed with HTTP {status}"
                ) from None
            retry_after = exc.response.headers.get("Retry-After")
            delay = _retry_delay(retry_after, attempt)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            last_error = exc
            delay = min(2 ** (attempt - 1), 8)
        if attempt == attempts:
            break
        logger.info("provider=%s retry=%d delay_seconds=%.1f", provider, attempt, delay)
        await asyncio.sleep(delay)
    assert last_error is not None
    if isinstance(last_error, httpx.HTTPStatusError):
        detail = f"HTTP {last_error.response.status_code}"
    elif isinstance(last_error, httpx.TimeoutException):
        detail = "a timeout"
    else:
        detail = "a network error"
    raise ExternalToolError(f"{provider} request failed after {attempts} attempt(s): {detail}") from None


def _retry_delay(header: str | None, attempt: int) -> float:
    if header:
        try:
            return min(float(header), 30)
        except ValueError:
            try:
                parsed = parsedate_to_datetime(header)
                return max(0, min((parsed - datetime.now(timezone.utc)).total_seconds(), 30))
            except (TypeError, ValueError):
                pass
    return min(2 ** (attempt - 1), 8)
