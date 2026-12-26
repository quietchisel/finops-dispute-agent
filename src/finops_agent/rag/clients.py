"""Resilient DashScope embedding & rerank clients and 3-state circuit breaker.

Implements cloud retrieval resilience contracts:
- Strict Pydantic v2 request/response schemas (zero raw dict leakage, strict
  pre-coercion boolean rejection).
- Synchronous, epoch-fenced 3-state ``AsyncCircuitBreaker``
  (CLOSED -> OPEN -> HALF_OPEN) with single-probe anti-thundering-herd guard
  and fallback probe lease timeout.
- ``DashScopeEmbeddingClient`` with <= 5.0s true wall-clock timeout, max 1
  bounded retry with jitter for non-probe retryable failures only, strictly 1
  request (0 retries) for HALF_OPEN probes, and 0 retries for non-retryable
  client/schema errors.
- ``DashScopeRerankClient`` with hard 3.0s wall-clock timeout, 0 retries for
  Fail-Open, and secret-safe exception boundaries.
"""

from __future__ import annotations

import asyncio
import json
import math
import secrets
import time
from collections.abc import Awaitable, Callable, Sequence
from enum import StrEnum
from typing import Any, Final, Protocol, cast

import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator

from finops_agent.rag.vectors import DEFAULT_EMBEDDING_DIMENSIONS, validate_embedding

MAX_EMBEDDING_TIMEOUT_SECONDS: Final[float] = 5.0
MAX_RERANK_TIMEOUT_SECONDS: Final[float] = 3.0
DEFAULT_RETRY_BASE_DELAY_SECONDS: Final[float] = 0.25
DEFAULT_CIRCUIT_FAILURE_THRESHOLD: Final[int] = 3
DEFAULT_CIRCUIT_COOLDOWN_SECONDS: Final[float] = 30.0
DEFAULT_CIRCUIT_PROBE_TIMEOUT_SECONDS: Final[float] = 10.0

_PLACEHOLDER_PREFIXES: Final[tuple[str, ...]] = (
    "replace_with_",
    "your_",
    "your-",
    "sk-xxx",
    "sk-placeholder",
)
_PLACEHOLDER_SUBSTRINGS: Final[tuple[str, ...]] = (
    "placeholder",
    "changeme",
    "replace_me",
)

_SYS_RANDOM = secrets.SystemRandom()


def _default_jitter(low: float, high: float) -> float:
    return _SYS_RANDOM.uniform(low, high)


def is_placeholder_or_missing_api_key(api_key: SecretStr | str | None) -> bool:
    """Return ``True`` when an API key is missing, blank, or an obvious placeholder."""
    raw = api_key.get_secret_value() if isinstance(api_key, SecretStr) else (api_key or "")
    normalized = raw.strip().lower()
    if not normalized:
        return True
    if "<" in normalized or ">" in normalized:
        return True
    if any(normalized.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES):
        return True
    return any(marker in normalized for marker in _PLACEHOLDER_SUBSTRINGS)


class CircuitState(StrEnum):
    """3-state circuit breaker states."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    """Raised when the circuit breaker rejects a call without sending HTTP traffic."""

    def __init__(
        self,
        message: str = "Embedding circuit breaker is open.",
        *,
        reason: str = "embedding_circuit_open",
    ) -> None:
        super().__init__(message)
        self.reason = reason


class EmbeddingUnavailableError(RuntimeError):
    """Typed error raised when cloud embedding generation fails or is misconfigured."""

    def __init__(self, message: str, *, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


class RerankUnavailableError(RuntimeError):
    """Typed error raised when cloud reranking fails, times out, or returns invalid data."""

    def __init__(self, message: str, *, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


class EmbeddingRequest(BaseModel):
    """Strict OpenAI-compatible DashScope ``/embeddings`` request payload."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    input: list[str] = Field(min_length=1)
    dimensions: int = Field(ge=1, le=4096)


class EmbeddingDatum(BaseModel):
    """Single vector item returned by OpenAI-compatible ``/embeddings``."""

    model_config = ConfigDict(extra="ignore")

    index: int = Field(ge=0)
    embedding: list[float]

    @field_validator("index", mode="before")
    @classmethod
    def _reject_bool_index(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("index must be an int, not bool.")
        return value

    @field_validator("embedding", mode="before")
    @classmethod
    def _reject_bool_embedding_elements(cls, value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            items = cast(Sequence[Any], value)
            for idx, elem in enumerate(items):
                if isinstance(elem, bool):
                    raise ValueError(f"Embedding element at index {idx} must be float, not bool.")
            return items
        return value


class EmbeddingResponse(BaseModel):
    """Validated envelope returned by OpenAI-compatible ``/embeddings``."""

    model_config = ConfigDict(extra="ignore")

    data: list[EmbeddingDatum]

    def extract_vectors(
        self,
        *,
        expected_count: int,
        expected_dimensions: int,
    ) -> list[list[float]]:
        """Validate response item count, indices, dimensions, and finite non-zero floats."""
        if len(self.data) != expected_count:
            raise ValueError(
                f"Embedding response vector count mismatch: expected {expected_count}, "
                f"got {len(self.data)}."
            )

        indexed: dict[int, list[float]] = {}
        for item in self.data:
            if item.index >= expected_count:
                raise ValueError(
                    f"Embedding response index {item.index} out of bounds for {expected_count}."
                )
            if item.index in indexed:
                raise ValueError(f"Duplicate embedding response index: {item.index}.")
            indexed[item.index] = validate_embedding(
                item.embedding,
                expected_dimensions=expected_dimensions,
            )

        return [indexed[idx] for idx in range(expected_count)]


class RerankInput(BaseModel):
    """Strict input section for DashScope ``text-rerank``."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)
    documents: list[str] = Field(min_length=1)


class RerankParameters(BaseModel):
    """Strict parameters section for DashScope ``text-rerank``."""

    model_config = ConfigDict(extra="forbid")

    top_n: int = Field(ge=1)
    return_documents: bool = False


class RerankRequest(BaseModel):
    """Strict request payload for DashScope ``text-rerank``."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    input: RerankInput
    parameters: RerankParameters


class RerankResultItem(BaseModel):
    """Single scored document index returned by DashScope ``text-rerank``."""

    model_config = ConfigDict(extra="ignore")

    index: int = Field(ge=0)
    relevance_score: float

    @field_validator("index", mode="before")
    @classmethod
    def _reject_bool_index(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("index must be an int, not bool.")
        return value

    @field_validator("relevance_score", mode="before")
    @classmethod
    def _reject_bool_score(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("relevance_score must be a float, not bool.")
        return value

    @field_validator("relevance_score")
    @classmethod
    def _validate_finite_score(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(f"relevance_score must be finite, got {value!r}.")
        return float(value)


class RerankOutput(BaseModel):
    """Validated ``output`` section of DashScope ``text-rerank`` response."""

    model_config = ConfigDict(extra="ignore")

    results: list[RerankResultItem]


class RerankResponse(BaseModel):
    """Validated envelope returned by DashScope ``text-rerank``."""

    model_config = ConfigDict(extra="ignore")

    output: RerankOutput

    def extract_ranked_items(
        self,
        *,
        document_count: int,
        top_n: int,
    ) -> list[RerankResultItem]:
        """Validate strict index bounds and uniqueness, then return deterministically sorted."""
        if document_count <= 0:
            return []
        if not self.output.results:
            raise ValueError("Rerank response returned empty results for non-empty documents.")

        seen_indices: set[int] = set()
        validated: list[RerankResultItem] = []
        for item in self.output.results:
            if item.index < 0 or item.index >= document_count:
                raise ValueError(
                    f"Rerank result index {item.index} out of bounds for {document_count} docs."
                )
            if item.index in seen_indices:
                raise ValueError(f"Duplicate rerank result index: {item.index}.")
            seen_indices.add(item.index)
            validated.append(item)

        validated.sort(key=lambda entry: (-entry.relevance_score, entry.index))
        return validated[:top_n]


class AsyncEmbeddingProvider(Protocol):
    """Protocol for asynchronous query/batch embedding providers."""

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...
    async def embed_query(self, text: str) -> list[float]: ...


class AsyncRerankProvider(Protocol):
    """Protocol for asynchronous document rerank providers."""

    async def rerank(
        self,
        *,
        query: str,
        documents: Sequence[str],
        top_n: int,
    ) -> list[RerankResultItem]: ...


class AsyncCircuitBreaker:
    """Synchronous, epoch-fenced 3-state circuit breaker safe under single-threaded asyncio.

    All state transitions are intentionally synchronous (zero ``await`` points) so
    transitions and ``finally:`` probe releases are atomic and cannot be interrupted
    by ``asyncio.CancelledError``.
    """

    def __init__(
        self,
        *,
        failure_threshold: int = DEFAULT_CIRCUIT_FAILURE_THRESHOLD,
        cooldown_seconds: float = DEFAULT_CIRCUIT_COOLDOWN_SECONDS,
        probe_timeout_seconds: float = DEFAULT_CIRCUIT_PROBE_TIMEOUT_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1.")
        if not math.isfinite(cooldown_seconds) or cooldown_seconds <= 0:
            raise ValueError("cooldown_seconds must be a positive finite number.")
        if not math.isfinite(probe_timeout_seconds) or probe_timeout_seconds <= 0:
            raise ValueError("probe_timeout_seconds must be a positive finite number.")

        self._failure_threshold = failure_threshold
        self._cooldown_seconds = cooldown_seconds
        self._probe_timeout_seconds = probe_timeout_seconds
        self._clock = clock
        self._state: CircuitState = CircuitState.CLOSED
        self._consecutive_failures: int = 0
        self._opened_at: float | None = None
        self._probe_in_flight: bool = False
        self._probe_started_at: float | None = None
        self._epoch: int = 0

    @property
    def state(self) -> CircuitState:
        """Return the current effective state, accounting for cooldown expiry."""
        if (
            self._state == CircuitState.OPEN
            and self._opened_at is not None
            and (self._clock() - self._opened_at) >= self._cooldown_seconds
        ):
            return CircuitState.HALF_OPEN
        return self._state

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    @property
    def epoch(self) -> int:
        """Return the monotonic transition epoch fencing stale completions."""
        return self._epoch

    def before_call(self) -> tuple[bool, int]:
        """Authorize a call or fail fast with ``CircuitOpenError``.

        Returns ``(is_probe, epoch)`` where ``is_probe`` is ``True`` iff this
        caller acquired the exclusive ``HALF_OPEN`` probe slot.
        """
        if self._state == CircuitState.CLOSED:
            return False, self._epoch

        now = self._clock()
        if self._state == CircuitState.OPEN:
            if self._opened_at is None or (now - self._opened_at) < self._cooldown_seconds:
                raise CircuitOpenError()
            self._state = CircuitState.HALF_OPEN
            self._epoch += 1
            self._probe_in_flight = True
            self._probe_started_at = now
            return True, self._epoch

        # HALF_OPEN: allow strictly 1 probe in flight unless the probe lease expired.
        if self._probe_in_flight:
            if (
                self._probe_started_at is not None
                and (now - self._probe_started_at) >= self._probe_timeout_seconds
            ):
                self._epoch += 1
                self._probe_in_flight = True
                self._probe_started_at = now
                return True, self._epoch
            raise CircuitOpenError(
                "Embedding circuit breaker HALF_OPEN probe is already in flight."
            )

        self._epoch += 1
        self._probe_in_flight = True
        self._probe_started_at = now
        return True, self._epoch

    def record_success(self, *, is_probe: bool = False, epoch: int | None = None) -> None:
        """Close the circuit on valid epoch completion and reset failure counts."""
        if epoch is not None and epoch != self._epoch:
            return
        if self._state == CircuitState.OPEN:
            return
        if self._state == CircuitState.HALF_OPEN:
            if not is_probe:
                return
            self._state = CircuitState.CLOSED
            self._consecutive_failures = 0
            self._opened_at = None
            self._probe_in_flight = False
            self._probe_started_at = None
            self._epoch += 1
            return

        # CLOSED state
        if is_probe:
            return
        self._consecutive_failures = 0
        self._opened_at = None

    def record_retryable_failure(
        self,
        *,
        is_probe: bool = False,
        epoch: int | None = None,
    ) -> None:
        """Record a retryable upstream failure, opening or re-opening the circuit as needed."""
        if epoch is not None and epoch != self._epoch:
            return
        if self._state == CircuitState.OPEN:
            return
        if self._state == CircuitState.HALF_OPEN:
            if not is_probe:
                return
            self._state = CircuitState.OPEN
            self._opened_at = self._clock()
            self._probe_in_flight = False
            self._probe_started_at = None
            self._consecutive_failures = max(
                self._consecutive_failures + 1,
                self._failure_threshold,
            )
            self._epoch += 1
            return

        # CLOSED state
        if is_probe:
            return
        self._consecutive_failures += 1
        if self._consecutive_failures >= self._failure_threshold:
            self._state = CircuitState.OPEN
            self._opened_at = self._clock()
            self._epoch += 1

    def release_probe_without_tripping(
        self,
        *,
        is_probe: bool,
        epoch: int | None = None,
    ) -> None:
        """Release an acquired HALF_OPEN probe slot without mutating CLOSED failure count."""
        if not is_probe:
            return
        if epoch is not None and epoch != self._epoch:
            return
        if self._state == CircuitState.HALF_OPEN:
            self._probe_in_flight = False
            self._probe_started_at = None
            self._epoch += 1


def _is_retryable_status(status_code: int) -> bool:
    return status_code == 429 or status_code >= 500


class DashScopeEmbeddingClient:
    """Async DashScope OpenAI-compatible embedding client with retry classification & breaker."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient,
        base_url: str,
        model: str,
        api_key: SecretStr | str,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
        timeout_seconds: float = MAX_EMBEDDING_TIMEOUT_SECONDS,
        max_retries: int = 1,
        retry_base_delay_seconds: float = DEFAULT_RETRY_BASE_DELAY_SECONDS,
        circuit_breaker: AsyncCircuitBreaker | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        jitter_fn: Callable[[float, float], float] = _default_jitter,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must not be blank.")
        if not model.strip():
            raise ValueError("model must not be blank.")
        if dimensions <= 0:
            raise ValueError("dimensions must be a positive integer.")
        if not math.isfinite(timeout_seconds) or not (
            0.0 < timeout_seconds <= MAX_EMBEDDING_TIMEOUT_SECONDS
        ):
            raise ValueError(f"timeout_seconds must be in (0, {MAX_EMBEDDING_TIMEOUT_SECONDS}].")
        if not (0 <= max_retries <= 1):
            raise ValueError("max_retries must be 0 or 1.")
        if not math.isfinite(retry_base_delay_seconds) or retry_base_delay_seconds < 0.0:
            raise ValueError("retry_base_delay_seconds must be >= 0.")

        self._http_client = http_client
        self._endpoint_url = f"{base_url.rstrip('/')}/embeddings"
        self._model = model.strip()
        self._api_key = api_key if isinstance(api_key, SecretStr) else SecretStr(api_key)
        self._dimensions = dimensions
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._retry_base_delay_seconds = retry_base_delay_seconds
        self._circuit_breaker = circuit_breaker or AsyncCircuitBreaker(clock=clock)
        self._clock = clock
        self._sleep_fn = sleep_fn
        self._jitter_fn = jitter_fn

    @property
    def circuit_breaker(self) -> AsyncCircuitBreaker:
        return self._circuit_breaker

    async def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        vectors = await self.embed_texts([text])
        return vectors[0]

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed one or more strings with strict schema validation and circuit-breaker guard."""
        if not texts:
            return []

        if is_placeholder_or_missing_api_key(self._api_key):
            raise EmbeddingUnavailableError(
                "DashScope embedding API key is missing or placeholder.",
                reason="embedding_not_configured",
            )

        payload = EmbeddingRequest(
            model=self._model,
            input=list(texts),
            dimensions=self._dimensions,
        )
        headers = {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }

        is_probe = False
        epoch: int | None = None
        outcome_recorded = False
        had_retryable_failure = False

        try:
            is_probe, epoch = self._circuit_breaker.before_call()
            deadline = self._clock() + self._timeout_seconds
            # HALF_OPEN probe executes strictly 1 upstream request (zero retry).
            max_attempts = 1 if is_probe else (1 + self._max_retries)

            last_retryable_reason = "embedding_service_unavailable"
            last_retryable_message = "DashScope embedding service unavailable."

            for attempt in range(max_attempts):
                remaining = deadline - self._clock()
                if remaining <= 0.0:
                    had_retryable_failure = True
                    last_retryable_reason = "embedding_service_unavailable"
                    last_retryable_message = "DashScope embedding exceeded total timeout budget."
                    break

                try:
                    async with asyncio.timeout(remaining):
                        response = await self._http_client.post(
                            self._endpoint_url,
                            json=payload.model_dump(),
                            headers=headers,
                            timeout=httpx.Timeout(remaining),
                        )
                except (TimeoutError, httpx.TimeoutException):
                    had_retryable_failure = True
                    last_retryable_reason = "embedding_service_unavailable"
                    last_retryable_message = "DashScope embedding request timed out."
                except httpx.TransportError:
                    had_retryable_failure = True
                    last_retryable_reason = "embedding_service_unavailable"
                    last_retryable_message = "DashScope embedding transport error."
                else:
                    if response.status_code == 200:
                        try:
                            vectors = self._parse_and_validate_response(
                                response,
                                expected_count=len(payload.input),
                            )
                        except EmbeddingUnavailableError:
                            self._circuit_breaker.release_probe_without_tripping(
                                is_probe=is_probe,
                                epoch=epoch,
                            )
                            outcome_recorded = True
                            raise
                        self._circuit_breaker.record_success(is_probe=is_probe, epoch=epoch)
                        outcome_recorded = True
                        return vectors

                    if _is_retryable_status(response.status_code):
                        had_retryable_failure = True
                        last_retryable_reason = "embedding_service_unavailable"
                        last_retryable_message = (
                            f"DashScope embedding returned retryable HTTP {response.status_code}."
                        )
                    else:
                        self._circuit_breaker.release_probe_without_tripping(
                            is_probe=is_probe,
                            epoch=epoch,
                        )
                        outcome_recorded = True
                        raise EmbeddingUnavailableError(
                            f"DashScope embedding returned non-retryable HTTP "
                            f"{response.status_code}.",
                            reason="embedding_http_error",
                        )

                if attempt + 1 < max_attempts:
                    remaining_after = deadline - self._clock()
                    if remaining_after <= 0.0:
                        break
                    jitter = max(0.0, self._jitter_fn(0.0, self._retry_base_delay_seconds * 0.5))
                    retry_delay = self._retry_base_delay_seconds + jitter
                    if retry_delay >= remaining_after:
                        break
                    if retry_delay > 0.0:
                        await self._sleep_fn(retry_delay)

            self._circuit_breaker.record_retryable_failure(is_probe=is_probe, epoch=epoch)
            outcome_recorded = True
            raise EmbeddingUnavailableError(last_retryable_message, reason=last_retryable_reason)
        finally:
            if not outcome_recorded:
                if had_retryable_failure:
                    self._circuit_breaker.record_retryable_failure(
                        is_probe=is_probe,
                        epoch=epoch,
                    )
                else:
                    self._circuit_breaker.release_probe_without_tripping(
                        is_probe=is_probe,
                        epoch=epoch,
                    )

    def _parse_and_validate_response(
        self,
        response: httpx.Response,
        *,
        expected_count: int,
    ) -> list[list[float]]:
        try:
            raw_json = response.json()
        except json.JSONDecodeError:
            raise EmbeddingUnavailableError(
                "DashScope embedding returned malformed JSON.",
                reason="embedding_invalid_response",
            ) from None

        try:
            parsed = EmbeddingResponse.model_validate(raw_json)
            return parsed.extract_vectors(
                expected_count=expected_count,
                expected_dimensions=self._dimensions,
            )
        except ValidationError as exc:
            raise EmbeddingUnavailableError(
                "DashScope embedding returned invalid response schema "
                f"({exc.error_count()} validation error(s)).",
                reason="embedding_invalid_response",
            ) from None
        except ValueError as exc:
            raise EmbeddingUnavailableError(
                f"DashScope embedding returned invalid response payload: {exc}",
                reason="embedding_invalid_response",
            ) from None


class DashScopeRerankClient:
    """Async DashScope ``text-rerank`` client with hard 3.0s timeout and 0 retries."""

    def __init__(
        self,
        *,
        http_client: httpx.AsyncClient,
        base_url: str,
        model: str,
        api_key: SecretStr | str,
        timeout_seconds: float = MAX_RERANK_TIMEOUT_SECONDS,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must not be blank.")
        if not model.strip():
            raise ValueError("model must not be blank.")
        if not math.isfinite(timeout_seconds) or not (
            0.0 < timeout_seconds <= MAX_RERANK_TIMEOUT_SECONDS
        ):
            raise ValueError(f"timeout_seconds must be in (0, {MAX_RERANK_TIMEOUT_SECONDS}].")

        self._http_client = http_client
        self._endpoint_url = base_url.strip()
        self._model = model.strip()
        self._api_key = api_key if isinstance(api_key, SecretStr) else SecretStr(api_key)
        self._timeout_seconds = timeout_seconds

    async def rerank(
        self,
        *,
        query: str,
        documents: Sequence[str],
        top_n: int,
    ) -> list[RerankResultItem]:
        """Rerank candidate documents with 0 retries and strict index/score validation."""
        if not documents or top_n <= 0:
            return []

        if is_placeholder_or_missing_api_key(self._api_key):
            raise RerankUnavailableError(
                "DashScope rerank API key is missing or placeholder.",
                reason="rerank_not_configured",
            )

        effective_top_n = min(top_n, len(documents))
        payload = RerankRequest(
            model=self._model,
            input=RerankInput(query=query, documents=list(documents)),
            parameters=RerankParameters(top_n=effective_top_n),
        )
        headers = {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }

        try:
            async with asyncio.timeout(self._timeout_seconds):
                response = await self._http_client.post(
                    self._endpoint_url,
                    json=payload.model_dump(),
                    headers=headers,
                    timeout=httpx.Timeout(self._timeout_seconds),
                )
        except (TimeoutError, httpx.TimeoutException):
            raise RerankUnavailableError(
                "DashScope rerank request timed out.",
                reason="rerank_timeout",
            ) from None
        except httpx.TransportError:
            raise RerankUnavailableError(
                "DashScope rerank transport error.",
                reason="rerank_http_error",
            ) from None

        if response.status_code != 200:
            raise RerankUnavailableError(
                f"DashScope rerank returned HTTP {response.status_code}.",
                reason="rerank_http_error",
            )

        try:
            raw_json = response.json()
        except json.JSONDecodeError:
            raise RerankUnavailableError(
                "DashScope rerank returned malformed JSON.",
                reason="rerank_invalid_response",
            ) from None

        try:
            parsed = RerankResponse.model_validate(raw_json)
            return parsed.extract_ranked_items(
                document_count=len(documents),
                top_n=effective_top_n,
            )
        except ValidationError as exc:
            raise RerankUnavailableError(
                "DashScope rerank returned invalid response schema "
                f"({exc.error_count()} validation error(s)).",
                reason="rerank_invalid_response",
            ) from None
        except ValueError as exc:
            raise RerankUnavailableError(
                f"DashScope rerank returned invalid response payload: {exc}",
                reason="rerank_invalid_response",
            ) from None
