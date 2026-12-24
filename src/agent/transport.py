"""HTTP access to an OpenAI compatible chat completions endpoint."""

import asyncio
import random
import ssl
from typing import Any, Final

from httpx2 import AsyncClient, Response, Timeout, TransportError
from loguru import logger
from pydantic import SecretStr

MAX_ATTEMPTS: Final = 5
RETRY_BASE_DELAY: Final = 0.5
RETRY_MAX_DELAY: Final = 8.0
# A longer `Retry-After` would hold an LLM slot idle; back off instead.
RETRY_AFTER_LIMIT: Final = 60.0
ERROR_BODY_CHARS: Final = 500


class LLMStatusError(RuntimeError):
    """The endpoint answered with an error status that retries did not clear."""

    def __init__(self, status_code: int, body: str) -> None:
        self.status_code = status_code
        super().__init__(f"LLM endpoint answered {status_code}: {body}")


def build_llm_http_client(timeout_seconds: float) -> AsyncClient:
    """Shared LLM transport for every job.

    `trust_env=False` ignores proxy environment variables and
    `follow_redirects=False` refuses 30x, so neither can steer an outbound
    call away from the caller-supplied LLM endpoint.
    """
    timeout = Timeout(timeout_seconds, connect=10.0)
    return AsyncClient(timeout=timeout, follow_redirects=False, trust_env=False)


class LLMClient:
    def __init__(self, http: AsyncClient, *, base_url: str, api_key: SecretStr) -> None:
        self._http = http
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._api_key = api_key

    async def complete(self, body: dict[str, Any]) -> dict[str, Any]:
        """Post one chat completion and return the decoded reply.

        Network errors, timeouts, rate limits and server errors are retried
        up to MAX_ATTEMPTS requests in total.

        Raises:
            LLMStatusError: On an error status that is final or outlasts the
                retries.
            TransportError: If the last attempt fails without an answer.
        """
        key = self._api_key.get_secret_value()
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = await self._http.post(
                    self._url, headers={"Authorization": f"Bearer {key}"}, json=body
                )
            # httpx2 surfaces some TLS failures on a reused connection as a raw
            # SSLError instead of a TransportError.
            except (TransportError, ssl.SSLError) as exc:
                if attempt == MAX_ATTEMPTS:
                    raise
                reason, delay = repr(exc), _backoff(attempt)
            else:
                if response.is_success:
                    return response.json()
                if attempt == MAX_ATTEMPTS or not _is_transient(response.status_code):
                    # Some endpoints echo the key they reject.
                    text = response.text.replace(key, "***")
                    raise LLMStatusError(response.status_code, text[:ERROR_BODY_CHARS])
                reason = str(response.status_code)
                delay = _retry_after(response) or _backoff(attempt)
            logger.debug(
                "LLM request failed ({}); attempt {}/{}, next in {:.1f}s",
                reason,
                attempt,
                MAX_ATTEMPTS,
                delay,
            )
            await asyncio.sleep(delay)
        raise AssertionError("unreachable: every attempt returns or raises")


def _is_transient(status: int) -> bool:
    return status in (408, 409, 429) or status >= 500


def _retry_after(response: Response) -> float | None:
    """The wait the endpoint asks for, when given in seconds and reasonable."""
    try:
        seconds = float(response.headers.get("retry-after", ""))
    except ValueError:
        return None
    return seconds if 0 < seconds <= RETRY_AFTER_LIMIT else None


def _backoff(attempt: int) -> float:
    delay = min(RETRY_BASE_DELAY * 2 ** (attempt - 1), RETRY_MAX_DELAY)
    return delay * random.uniform(0.75, 1)
