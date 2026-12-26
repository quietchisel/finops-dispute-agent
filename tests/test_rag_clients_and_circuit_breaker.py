"""Unit tests for DashScope clients, epoch-fenced circuit breaker, models, and app lifespan."""

from __future__ import annotations

import asyncio
import math
import secrets
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from pydantic import SecretStr, ValidationError

import finops_agent.api.app as app_module
from finops_agent.api.app import create_app
from finops_agent.api.health import EXPECTED_SCHEMAS, DatabaseHealth
from finops_agent.config import Settings
from finops_agent.rag.clients import (
    AsyncCircuitBreaker,
    CircuitOpenError,
    CircuitState,
    DashScopeEmbeddingClient,
    DashScopeRerankClient,
    EmbeddingDatum,
    EmbeddingUnavailableError,
    RerankResultItem,
    RerankUnavailableError,
    is_placeholder_or_missing_api_key,
)
from finops_agent.rag.ingest import PolicyDocumentRecord
from finops_agent.rag.ingest import main as ingest_main
from finops_agent.rag.retriever import RetrievalRequest
from finops_agent.rag.tokenizer import FinOpsTokenizer

EMBED_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
EMBED_ENDPOINT = f"{EMBED_BASE_URL}/embeddings"
RERANK_ENDPOINT = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
VALID_TEST_KEY = f"sk-unit-{secrets.token_hex(12)}"
REPO_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = REPO_ROOT / "data" / "policies" / "finops_policies_v1.json"


class _FakeClock:
    def __init__(self, initial: float = 100.0) -> None:
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def _noop_sleep(_delay: float) -> None:
    return None


def _ok_embed_payload(count: int = 1, dims: int = 4) -> dict[str, Any]:
    return {
        "object": "list",
        "model": "text-embedding-v3",
        "data": [
            {"object": "embedding", "index": idx, "embedding": [0.25] * dims}
            for idx in range(count)
        ],
        "usage": {"prompt_tokens": 8, "total_tokens": 8},
    }


def test_placeholder_api_key_detection() -> None:
    assert is_placeholder_or_missing_api_key("")
    assert is_placeholder_or_missing_api_key("   ")
    assert is_placeholder_or_missing_api_key(SecretStr("replace_with_embedding_api_key"))
    assert is_placeholder_or_missing_api_key("your_api_key_here")
    assert is_placeholder_or_missing_api_key("sk-placeholder-123")
    assert is_placeholder_or_missing_api_key("<INSERT_KEY>")
    assert not is_placeholder_or_missing_api_key(VALID_TEST_KEY)


@pytest.mark.asyncio
async def test_embedding_client_retries_once_on_429_503_and_timeout() -> None:
    for failure_side_effect in (
        httpx.Response(429, json={"message": "rate limited"}),
        httpx.Response(503, json={"message": "upstream unavailable"}),
        httpx.ReadTimeout("read timed out"),
        httpx.ConnectError("connection reset"),
    ):
        clock = _FakeClock()
        breaker = AsyncCircuitBreaker(failure_threshold=3, cooldown_seconds=30.0, clock=clock)
        with respx.mock(assert_all_called=True) as mock:
            route = mock.post(EMBED_ENDPOINT).mock(
                side_effect=[failure_side_effect, failure_side_effect]
            )
            async with httpx.AsyncClient() as http_client:
                client = DashScopeEmbeddingClient(
                    http_client=http_client,
                    base_url=EMBED_BASE_URL,
                    model="text-embedding-v3",
                    api_key=VALID_TEST_KEY,
                    dimensions=4,
                    circuit_breaker=breaker,
                    clock=clock,
                    sleep_fn=_noop_sleep,
                )
                with pytest.raises(EmbeddingUnavailableError) as exc_info:
                    await client.embed_query("信用卡盗刷")

            assert route.call_count == 2  # initial attempt + max 1 bounded retry
            assert exc_info.value.reason == "embedding_service_unavailable"
            assert VALID_TEST_KEY not in str(exc_info.value)
            assert breaker.consecutive_failures == 1


@pytest.mark.asyncio
async def test_embedding_client_succeeds_on_second_attempt_after_retryable_503() -> None:
    clock = _FakeClock()
    breaker = AsyncCircuitBreaker(failure_threshold=3, cooldown_seconds=30.0, clock=clock)
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(EMBED_ENDPOINT).mock(
            side_effect=[
                httpx.Response(503, json={"message": "temporary"}),
                httpx.Response(200, json=_ok_embed_payload(count=1, dims=4)),
            ]
        )
        async with httpx.AsyncClient() as http_client:
            client = DashScopeEmbeddingClient(
                http_client=http_client,
                base_url=EMBED_BASE_URL,
                model="text-embedding-v3",
                api_key=VALID_TEST_KEY,
                dimensions=4,
                circuit_breaker=breaker,
                clock=clock,
                sleep_fn=_noop_sleep,
            )
            vec = await client.embed_query("重复扣款冲正")

    assert route.call_count == 2
    assert vec == [0.25, 0.25, 0.25, 0.25]
    assert breaker.state == CircuitState.CLOSED
    assert breaker.consecutive_failures == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "expected_reason"),
    [
        (httpx.Response(400, json={"error": "bad request"}), "embedding_http_error"),
        (httpx.Response(401, json={"error": "unauthorized"}), "embedding_http_error"),
        (httpx.Response(403, json={"error": "forbidden"}), "embedding_http_error"),
        (httpx.Response(200, content=b"{not-valid-json"), "embedding_invalid_response"),
        (
            httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]}),
            "embedding_invalid_response",
        ),
        (
            httpx.Response(
                200,
                content=b'{"data":[{"index":0,"embedding":[0.1,NaN,0.2,0.3]}]}',
                headers={"Content-Type": "application/json"},
            ),
            "embedding_invalid_response",
        ),
        (
            httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.0, 0.0, 0.0, 0.0]}]}),
            "embedding_invalid_response",
        ),
        (
            httpx.Response(200, json={"data": [{"index": 0, "embedding": [True, 0.2, 0.3, 0.4]}]}),
            "embedding_invalid_response",
        ),
        (
            httpx.Response(200, json=_ok_embed_payload(count=2, dims=4)),
            "embedding_invalid_response",
        ),
    ],
)
async def test_embedding_client_non_retryable_errors_do_zero_retries_and_never_trip_breaker(
    response: httpx.Response,
    expected_reason: str,
) -> None:
    clock = _FakeClock()
    breaker = AsyncCircuitBreaker(failure_threshold=3, cooldown_seconds=30.0, clock=clock)
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(EMBED_ENDPOINT).mock(return_value=response)
        async with httpx.AsyncClient() as http_client:
            client = DashScopeEmbeddingClient(
                http_client=http_client,
                base_url=EMBED_BASE_URL,
                model="text-embedding-v3",
                api_key=VALID_TEST_KEY,
                dimensions=4,
                circuit_breaker=breaker,
                clock=clock,
                sleep_fn=_noop_sleep,
            )
            with pytest.raises(EmbeddingUnavailableError) as exc_info:
                await client.embed_query("盗刷挂失")

    assert route.call_count == 1  # strictly 0 retries
    assert exc_info.value.reason == expected_reason
    assert VALID_TEST_KEY not in str(exc_info.value)
    assert exc_info.value.__cause__ is None
    assert breaker.consecutive_failures == 0
    assert breaker.state == CircuitState.CLOSED


@pytest.mark.asyncio
async def test_embedding_client_missing_or_placeholder_key_makes_zero_http_calls() -> None:
    with respx.mock(assert_all_called=False) as mock:
        route = mock.post(EMBED_ENDPOINT).mock(
            return_value=httpx.Response(200, json=_ok_embed_payload(count=1, dims=4))
        )
        async with httpx.AsyncClient() as http_client:
            client = DashScopeEmbeddingClient(
                http_client=http_client,
                base_url=EMBED_BASE_URL,
                model="text-embedding-v3",
                api_key="replace_with_embedding_api_key",
                dimensions=4,
            )
            with pytest.raises(EmbeddingUnavailableError) as exc_info:
                await client.embed_query("盗刷")

    assert route.call_count == 0
    assert exc_info.value.reason == "embedding_not_configured"


@pytest.mark.asyncio
async def test_circuit_breaker_three_states_and_single_probe_anti_thundering_herd() -> None:
    clock = _FakeClock(initial=1000.0)
    breaker = AsyncCircuitBreaker(failure_threshold=3, cooldown_seconds=30.0, clock=clock)
    probe_started = asyncio.Event()
    release_probe = asyncio.Event()
    http_calls = 0

    async def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        if http_calls <= 3:
            return httpx.Response(503, json={"message": "outage"})
        if http_calls == 4:
            # First HALF_OPEN probe fails -> must re-open circuit
            return httpx.Response(503, json={"message": "still down"})
        if http_calls == 5:
            # Second HALF_OPEN probe held open so concurrent callers collide on HALF_OPEN
            probe_started.set()
            await release_probe.wait()
            return httpx.Response(200, json=_ok_embed_payload(count=1, dims=4))
        return httpx.Response(200, json=_ok_embed_payload(count=1, dims=4))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(EMBED_ENDPOINT).mock(side_effect=_handler)
        async with httpx.AsyncClient() as http_client:
            client = DashScopeEmbeddingClient(
                http_client=http_client,
                base_url=EMBED_BASE_URL,
                model="text-embedding-v3",
                api_key=VALID_TEST_KEY,
                dimensions=4,
                max_retries=0,
                circuit_breaker=breaker,
                clock=clock,
                sleep_fn=_noop_sleep,
            )

            # 1. Three retryable failures trip CLOSED -> OPEN.
            for expected_failures in (1, 2, 3):
                with pytest.raises(EmbeddingUnavailableError):
                    await client.embed_query("盗刷")
                assert breaker.consecutive_failures == expected_failures
            assert breaker.state == CircuitState.OPEN
            assert http_calls == 3

            # 2. While OPEN during cooldown: 0 HTTP calls, fail-fast CircuitOpenError.
            clock.advance(15.0)
            with pytest.raises(CircuitOpenError) as open_exc:
                await client.embed_query("盗刷")
            assert open_exc.value.reason == "embedding_circuit_open"
            assert http_calls == 3

            # 3. Cooldown elapsed -> HALF_OPEN; failed probe re-opens circuit and resets cooldown.
            clock.advance(15.0)
            assert breaker.state == CircuitState.HALF_OPEN
            with pytest.raises(EmbeddingUnavailableError):
                await client.embed_query("盗刷")
            assert http_calls == 4
            assert breaker.state == CircuitState.OPEN

            # Still OPEN right after re-open (cooldown reset).
            clock.advance(29.0)
            with pytest.raises(CircuitOpenError):
                await client.embed_query("盗刷")
            assert http_calls == 4

            # 4. Cooldown expires again -> 5 concurrent tasks enter HALF_OPEN;
            # strictly 1 probe hits HTTP while 4 fail fast with CircuitOpenError.
            clock.advance(1.0)
            assert breaker.state == CircuitState.HALF_OPEN

            probe_task = asyncio.create_task(client.embed_query("probe"))
            await probe_started.wait()

            concurrent_results = await asyncio.gather(
                *(client.embed_query(f"burst-{i}") for i in range(4)),
                return_exceptions=True,
            )
            assert all(isinstance(res, CircuitOpenError) for res in concurrent_results)
            assert http_calls == 5  # strictly 1 probe in flight

            release_probe.set()
            probe_vec = await probe_task
            assert probe_vec == [0.25, 0.25, 0.25, 0.25]
            assert breaker.state == CircuitState.CLOSED
            assert breaker.consecutive_failures == 0

            # 5. Subsequent normal call succeeds in CLOSED state.
            recovered_vec = await client.embed_query("正常恢复")
            assert recovered_vec == [0.25, 0.25, 0.25, 0.25]
            assert http_calls == 6


@pytest.mark.asyncio
async def test_circuit_breaker_half_open_probe_cancellation_unexpected_error_and_lease_timeout() -> (
    None
):
    clock = _FakeClock(initial=500.0)
    breaker = AsyncCircuitBreaker(
        failure_threshold=1,
        cooldown_seconds=10.0,
        probe_timeout_seconds=5.0,
        clock=clock,
    )
    # Trip CLOSED -> OPEN, then advance into HALF_OPEN.
    _, closed_epoch = breaker.before_call()
    breaker.record_retryable_failure(is_probe=False, epoch=closed_epoch)
    assert breaker.state == CircuitState.OPEN
    clock.advance(10.0)
    assert breaker.state == CircuitState.HALF_OPEN

    # 1. CancelledError during HALF_OPEN probe releases probe slot synchronously without deadlock.
    probe_entered = asyncio.Event()
    call_idx = 0

    async def _handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 1:
            probe_entered.set()
            await asyncio.sleep(60.0)
        if call_idx == 2:
            raise RuntimeError("unexpected transport crash")
        return httpx.Response(200, json=_ok_embed_payload(count=1, dims=4))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(EMBED_ENDPOINT).mock(side_effect=_handler)
        async with httpx.AsyncClient() as http_client:
            client = DashScopeEmbeddingClient(
                http_client=http_client,
                base_url=EMBED_BASE_URL,
                model="text-embedding-v3",
                api_key=VALID_TEST_KEY,
                dimensions=4,
                max_retries=1,
                circuit_breaker=breaker,
                clock=clock,
                sleep_fn=_noop_sleep,
            )

            cancelled_task = asyncio.create_task(client.embed_query("cancel-probe"))
            await probe_entered.wait()
            cancelled_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled_task

            # Probe slot is released; state remains HALF_OPEN and next caller is NOT deadlocked.
            assert breaker.state == CircuitState.HALF_OPEN

            # 2. Unexpected RuntimeError during HALF_OPEN probe also releases slot cleanly.
            with pytest.raises(RuntimeError, match="unexpected transport crash"):
                await client.embed_query("crash-probe")
            assert breaker.state == CircuitState.HALF_OPEN

            # 3. Next caller immediately acquires probe and closes the circuit on success.
            vec = await client.embed_query("recovery-probe")
            assert vec == [0.25, 0.25, 0.25, 0.25]
            assert breaker.state == CircuitState.CLOSED

    # 4. Fallback probe_timeout_seconds lease breaks deadlock even if a manual caller leaks probe.
    _, ep_c = breaker.before_call()
    breaker.record_retryable_failure(is_probe=False, epoch=ep_c)
    clock.advance(10.0)
    is_probe_1, ep_1 = breaker.before_call()
    assert is_probe_1 is True
    with pytest.raises(CircuitOpenError):
        breaker.before_call()

    clock.advance(5.0)
    is_probe_2, ep_2 = breaker.before_call()
    assert is_probe_2 is True
    assert ep_2 > ep_1
    # Stale probe #1 completion is ignored by epoch fence.
    breaker.record_success(is_probe=True, epoch=ep_1)
    assert breaker.state == CircuitState.HALF_OPEN
    # Active probe #2 closes cleanly.
    breaker.record_success(is_probe=True, epoch=ep_2)
    assert breaker.state == CircuitState.CLOSED


def test_circuit_breaker_epoch_fencing_ignores_stale_closed_completions() -> None:
    clock = _FakeClock(initial=100.0)
    breaker = AsyncCircuitBreaker(failure_threshold=2, cooldown_seconds=30.0, clock=clock)

    # Slow CLOSED request acquires epoch 0.
    is_probe_slow, slow_epoch = breaker.before_call()
    assert is_probe_slow is False

    # Two concurrent CLOSED failures trip the breaker to OPEN (epoch advances).
    _, ep = breaker.before_call()
    breaker.record_retryable_failure(is_probe=False, epoch=ep)
    breaker.record_retryable_failure(is_probe=False, epoch=ep)
    assert breaker.state == CircuitState.OPEN
    assert breaker.epoch > slow_epoch

    # Stale CLOSED success / failure arriving during OPEN is ignored.
    breaker.record_success(is_probe=False, epoch=slow_epoch)
    assert breaker.state == CircuitState.OPEN
    breaker.record_retryable_failure(is_probe=False, epoch=slow_epoch)
    assert breaker.state == CircuitState.OPEN

    # Transition to HALF_OPEN with active probe.
    clock.advance(30.0)
    is_probe, probe_epoch = breaker.before_call()
    assert is_probe is True
    assert probe_epoch > slow_epoch

    # Stale CLOSED completion arriving during HALF_OPEN (with stale epoch OR is_probe=False)
    # MUST NOT settle HALF_OPEN into CLOSED or OPEN.
    breaker.record_success(is_probe=False, epoch=slow_epoch)
    assert breaker.state == CircuitState.HALF_OPEN
    breaker.record_success(is_probe=False, epoch=probe_epoch)
    assert breaker.state == CircuitState.HALF_OPEN
    breaker.record_retryable_failure(is_probe=False, epoch=slow_epoch)
    assert breaker.state == CircuitState.HALF_OPEN
    breaker.record_retryable_failure(is_probe=False, epoch=probe_epoch)
    assert breaker.state == CircuitState.HALF_OPEN

    # Real probe settles HALF_OPEN -> CLOSED.
    breaker.record_success(is_probe=True, epoch=probe_epoch)
    assert breaker.state == CircuitState.CLOSED


@pytest.mark.asyncio
async def test_half_open_probe_fires_strictly_one_request_even_with_max_retries_one() -> None:
    clock = _FakeClock(initial=200.0)
    breaker = AsyncCircuitBreaker(failure_threshold=1, cooldown_seconds=10.0, clock=clock)
    _, ep = breaker.before_call()
    breaker.record_retryable_failure(is_probe=False, epoch=ep)
    clock.advance(10.0)
    assert breaker.state == CircuitState.HALF_OPEN

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(EMBED_ENDPOINT).mock(
            return_value=httpx.Response(503, json={"message": "still down"})
        )
        async with httpx.AsyncClient() as http_client:
            client = DashScopeEmbeddingClient(
                http_client=http_client,
                base_url=EMBED_BASE_URL,
                model="text-embedding-v3",
                api_key=VALID_TEST_KEY,
                dimensions=4,
                max_retries=1,
                circuit_breaker=breaker,
                clock=clock,
                sleep_fn=_noop_sleep,
            )
            with pytest.raises(EmbeddingUnavailableError):
                await client.embed_query("probe-no-retry")

    assert route.call_count == 1  # strictly 1 upstream request, 0 retries for probe
    assert breaker.state == CircuitState.OPEN


@pytest.mark.asyncio
async def test_wall_clock_timeout_and_skip_wasted_backoff_and_backoff_cancel() -> None:
    # 1. True asyncio.timeout enforces wall-clock limit on hanging embedding & rerank transports.
    async def _hanging_handler(_request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5.0)
        return httpx.Response(200, json=_ok_embed_payload(count=1, dims=4))

    with respx.mock(assert_all_called=False) as mock:
        mock.post(EMBED_ENDPOINT).mock(side_effect=_hanging_handler)
        mock.post(RERANK_ENDPOINT).mock(side_effect=_hanging_handler)
        async with httpx.AsyncClient() as http_client:
            embed_client = DashScopeEmbeddingClient(
                http_client=http_client,
                base_url=EMBED_BASE_URL,
                model="text-embedding-v3",
                api_key=VALID_TEST_KEY,
                dimensions=4,
                timeout_seconds=0.05,
                max_retries=0,
            )
            with pytest.raises(EmbeddingUnavailableError) as embed_exc:
                await embed_client.embed_query("wall-clock-timeout")
            assert embed_exc.value.reason == "embedding_service_unavailable"

            rerank_client = DashScopeRerankClient(
                http_client=http_client,
                base_url=RERANK_ENDPOINT,
                model="gte-rerank-v2",
                api_key=VALID_TEST_KEY,
                timeout_seconds=0.05,
            )
            with pytest.raises(RerankUnavailableError) as rerank_exc:
                await rerank_client.rerank(query="盗刷", documents=["doc"], top_n=1)
            assert rerank_exc.value.reason == "rerank_timeout"
            assert rerank_exc.value.__cause__ is None

    # 2. Skip wasted backoff sleep when retry_delay >= remaining_after.
    clock = _FakeClock(initial=100.0)
    sleep_calls: list[float] = []

    async def _recording_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    async def _slow_503_handler(_request: httpx.Request) -> httpx.Response:
        clock.advance(0.90)  # Leaves only 0.10s out of 1.0s budget; retry_delay=0.25s >= 0.10s.
        return httpx.Response(503, json={"message": "slow failure"})

    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(EMBED_ENDPOINT).mock(side_effect=_slow_503_handler)
        async with httpx.AsyncClient() as http_client:
            client = DashScopeEmbeddingClient(
                http_client=http_client,
                base_url=EMBED_BASE_URL,
                model="text-embedding-v3",
                api_key=VALID_TEST_KEY,
                dimensions=4,
                timeout_seconds=1.0,
                max_retries=1,
                retry_base_delay_seconds=0.25,
                clock=clock,
                sleep_fn=_recording_sleep,
                jitter_fn=lambda _low, _high: 0.0,
            )
            with pytest.raises(EmbeddingUnavailableError):
                await client.embed_query("budget-exhausted")

    assert route.call_count == 1
    assert sleep_calls == []

    # 3. Cancellation during retry backoff after retryable 503 records the retryable failure.
    clock2 = _FakeClock(initial=100.0)
    breaker2 = AsyncCircuitBreaker(failure_threshold=2, cooldown_seconds=30.0, clock=clock2)
    backoff_entered = asyncio.Event()

    async def _blocking_sleep(_delay: float) -> None:
        backoff_entered.set()
        await asyncio.sleep(60.0)

    with respx.mock(assert_all_called=True) as mock:
        mock.post(EMBED_ENDPOINT).mock(return_value=httpx.Response(503, json={"message": "down"}))
        async with httpx.AsyncClient() as http_client:
            client2 = DashScopeEmbeddingClient(
                http_client=http_client,
                base_url=EMBED_BASE_URL,
                model="text-embedding-v3",
                api_key=VALID_TEST_KEY,
                dimensions=4,
                timeout_seconds=5.0,
                max_retries=1,
                retry_base_delay_seconds=0.25,
                circuit_breaker=breaker2,
                clock=clock2,
                sleep_fn=_blocking_sleep,
            )
            task = asyncio.create_task(client2.embed_query("cancel-in-backoff"))
            await backoff_entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    assert breaker2.consecutive_failures == 1


@pytest.mark.asyncio
async def test_rerank_client_happy_path_and_strict_error_classification() -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(RERANK_ENDPOINT).mock(
            return_value=httpx.Response(
                200,
                json={
                    "output": {
                        "results": [
                            {"index": 1, "relevance_score": 0.92},
                            {"index": 0, "relevance_score": 0.65},
                        ]
                    },
                    "request_id": "req-123",
                },
            )
        )
        async with httpx.AsyncClient() as http_client:
            client = DashScopeRerankClient(
                http_client=http_client,
                base_url=RERANK_ENDPOINT,
                model="gte-rerank-v2",
                api_key=VALID_TEST_KEY,
                timeout_seconds=3.0,
            )
            ranked = await client.rerank(
                query="盗刷拒付",
                documents=["doc-a", "doc-b"],
                top_n=2,
            )

    assert route.call_count == 1
    assert [(item.index, item.relevance_score) for item in ranked] == [(1, 0.92), (0, 0.65)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("side_effect", "expected_reason"),
    [
        (httpx.ReadTimeout("3s timeout"), "rerank_timeout"),
        (httpx.ConnectError("connection reset"), "rerank_http_error"),
        (httpx.Response(429, json={"message": "rate limit"}), "rerank_http_error"),
        (httpx.Response(500, json={"message": "server error"}), "rerank_http_error"),
        (httpx.Response(401, json={"message": "unauthorized"}), "rerank_http_error"),
        (httpx.Response(200, content=b"not-json"), "rerank_invalid_response"),
        (
            httpx.Response(
                200,
                json={"output": {"results": [{"index": 5, "relevance_score": 0.9}]}},
            ),
            "rerank_invalid_response",
        ),
        (
            httpx.Response(
                200,
                json={
                    "output": {
                        "results": [
                            {"index": 0, "relevance_score": 0.9},
                            {"index": 0, "relevance_score": 0.8},
                        ]
                    }
                },
            ),
            "rerank_invalid_response",
        ),
        (
            httpx.Response(
                200,
                json={"output": {"results": [{"index": 0, "relevance_score": True}]}},
            ),
            "rerank_invalid_response",
        ),
        (
            httpx.Response(
                200,
                content=b'{"output":{"results":[{"index":0,"relevance_score":NaN}]}}',
                headers={"Content-Type": "application/json"},
            ),
            "rerank_invalid_response",
        ),
    ],
)
async def test_rerank_client_zero_retries_typed_reasons_and_no_chained_secret_cause(
    side_effect: Any,
    expected_reason: str,
) -> None:
    with respx.mock(assert_all_called=True) as mock:
        route = mock.post(RERANK_ENDPOINT).mock(side_effect=side_effect)
        async with httpx.AsyncClient() as http_client:
            client = DashScopeRerankClient(
                http_client=http_client,
                base_url=RERANK_ENDPOINT,
                model="gte-rerank-v2",
                api_key=VALID_TEST_KEY,
                timeout_seconds=3.0,
            )
            with pytest.raises(RerankUnavailableError) as exc_info:
                await client.rerank(query="盗刷", documents=["a", "b"], top_n=2)

    assert route.call_count == 1  # strictly 0 retries for Fail-Open
    assert exc_info.value.reason == expected_reason
    assert VALID_TEST_KEY not in str(exc_info.value)
    # Prevent chained httpx exceptions carrying Authorization: Bearer headers.
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None or exc_info.value.__suppress_context__ is True


@pytest.mark.asyncio
async def test_validation_error_messages_do_not_echo_raw_upstream_payloads() -> None:
    sentinel = "SENSITIVE_UPSTREAM_PAYLOAD_SENTINEL_999"
    with respx.mock(assert_all_called=True) as mock:
        mock.post(EMBED_ENDPOINT).mock(
            return_value=httpx.Response(200, json={"data": sentinel}),
        )
        mock.post(RERANK_ENDPOINT).mock(
            return_value=httpx.Response(200, json={"output": {"results": sentinel}}),
        )
        async with httpx.AsyncClient() as http_client:
            embed_client = DashScopeEmbeddingClient(
                http_client=http_client,
                base_url=EMBED_BASE_URL,
                model="text-embedding-v3",
                api_key=VALID_TEST_KEY,
                dimensions=4,
            )
            with pytest.raises(EmbeddingUnavailableError) as embed_exc:
                await embed_client.embed_query("盗刷")
            assert sentinel not in str(embed_exc.value)
            assert "validation error(s)" in str(embed_exc.value)

            rerank_client = DashScopeRerankClient(
                http_client=http_client,
                base_url=RERANK_ENDPOINT,
                model="gte-rerank-v2",
                api_key=VALID_TEST_KEY,
            )
            with pytest.raises(RerankUnavailableError) as rerank_exc:
                await rerank_client.rerank(query="盗刷", documents=["doc"], top_n=1)
            assert sentinel not in str(rerank_exc.value)
            assert "validation error(s)" in str(rerank_exc.value)


def test_pydantic_pre_coercion_bool_guards_bigint_bounds_and_iterative_scan_setting() -> None:
    # 1. Pre-coercion boolean rejection on rerank & embedding response models.
    with pytest.raises(ValidationError):
        RerankResultItem.model_validate({"index": 0, "relevance_score": True})
    with pytest.raises(ValidationError):
        RerankResultItem.model_validate({"index": False, "relevance_score": 0.5})
    with pytest.raises(ValidationError):
        EmbeddingDatum.model_validate({"index": 0, "embedding": [True, 0.5]})
    with pytest.raises(ValidationError):
        EmbeddingDatum.model_validate({"index": True, "embedding": [0.5, 0.5]})

    # 2. Pre-coercion boolean rejection & BIGINT overflow on RetrievalRequest.
    for bad_kwargs in (
        {"query": "盗刷", "account_id": True},
        {"query": "盗刷", "caller_clearance": True},
        {"query": "盗刷", "top_k": True},
        {"query": "盗刷", "account_id": 9_223_372_036_854_775_808},
    ):
        with pytest.raises(ValidationError):
            RetrievalRequest.model_validate(bad_kwargs)

    # 3. Pre-coercion boolean rejection & BIGINT overflow on PolicyDocumentRecord.
    base_doc: dict[str, Any] = {
        "doc_id": "POL-BOOL",
        "policy_version": "1",
        "chunk_index": 0,
        "effective_from": datetime(2026, 1, 1, tzinfo=UTC),
        "content": "测试策略内容",
    }
    for field_override in (
        {"account_id": True},
        {"clearance_level": True},
        {"chunk_index": False},
        {"account_id": 9_223_372_036_854_775_808},
    ):
        with pytest.raises(ValidationError):
            PolicyDocumentRecord.model_validate({**base_doc, **field_override})

    # 4. Settings rejects PGVECTOR_ITERATIVE_SCAN="off" at runtime configuration boundary.
    bad_scan_kwargs: dict[str, Any] = {"_env_file": None, "PGVECTOR_ITERATIVE_SCAN": "off"}
    with pytest.raises(ValidationError):
        Settings(**bad_scan_kwargs)


def test_ingest_cli_live_mode_safety_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_file = tmp_path / "live_guard_jieba.cache"

    # 1. Missing/placeholder EMBEDDING_API_KEY -> refuses with exit code 2.
    monkeypatch.setenv("EMBEDDING_API_KEY", "replace_with_embedding_api_key")
    rc_placeholder = ingest_main(
        [
            "--corpus",
            str(CORPUS_PATH),
            "--mode",
            "live",
            "--cache-file",
            str(cache_file),
        ]
    )
    assert rc_placeholder == 2

    # 2. Valid key but corpus size (15) exceeds --max-chunks=5 -> refuses with exit code 2.
    monkeypatch.setenv("EMBEDDING_API_KEY", VALID_TEST_KEY)
    rc_cap = ingest_main(
        [
            "--corpus",
            str(CORPUS_PATH),
            "--mode",
            "live",
            "--max-chunks",
            "5",
            "--cache-file",
            str(cache_file),
        ]
    )
    assert rc_cap == 2


@pytest.mark.asyncio
async def test_fastapi_lifespan_preloads_tokenizer_and_manages_http_client(
    tmp_path: Path,
) -> None:
    cache_file = tmp_path / "lifespan_jieba.cache"

    async def ok_probe() -> DatabaseHealth:
        return DatabaseHealth(
            connected=True,
            database="finops_agent",
            schemas=list(EXPECTED_SCHEMAS),
        )

    settings_kwargs: dict[str, Any] = {
        "_env_file": None,
        "APP_ENV": "test",
        "DATABASE_URL": SecretStr(""),
        "JIEBA_CACHE_FILE": str(cache_file),
    }
    app = create_app(
        settings=Settings(**settings_kwargs),
        db_probe=ok_probe,
        preload_tokenizer=True,
    )

    async with app.router.lifespan_context(app):
        tokenizer = app.state.rag_tokenizer
        http_client = app.state.http_client
        assert isinstance(tokenizer, FinOpsTokenizer)
        assert tokenizer.is_loaded is True
        assert cache_file.is_file()
        assert isinstance(http_client, httpx.AsyncClient)
        assert not http_client.is_closed

    assert app.state.http_client.is_closed

    # Verify injected http_client is preserved and NOT closed by lifespan shutdown.
    async with httpx.AsyncClient() as external_client:
        injected_tokenizer = FinOpsTokenizer(cache_file=tmp_path / "injected.cache")
        app2 = create_app(
            settings=Settings(**settings_kwargs),
            db_probe=ok_probe,
            rag_tokenizer=injected_tokenizer,
            preload_tokenizer=False,
            http_client=external_client,
        )
        async with app2.router.lifespan_context(app2):
            assert app2.state.rag_tokenizer is injected_tokenizer
            assert not injected_tokenizer.is_loaded
            assert app2.state.http_client is external_client
        assert not external_client.is_closed

    assert math.isfinite(0.25)


@pytest.mark.asyncio
async def test_fastapi_lifespan_still_closes_http_client_when_pool_close_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailingClosePool:
        def __init__(self, **_kwargs: Any) -> None:
            self.opened = False
            self.closed = False

        async def open(self, *, wait: bool = False) -> None:
            _ = wait
            self.opened = True

        async def close(self) -> None:
            self.closed = True
            raise RuntimeError("simulated pool close failure")

    monkeypatch.setattr(app_module, "AsyncConnectionPool", _FailingClosePool)

    settings_kwargs: dict[str, Any] = {
        "_env_file": None,
        "APP_ENV": "test",
        "DATABASE_URL": SecretStr("postgresql://agent_app@127.0.0.1:5432/finops_agent"),
        "JIEBA_CACHE_FILE": str(tmp_path / "pool_close_err.cache"),
    }
    app = create_app(
        settings=Settings(**settings_kwargs),
        preload_tokenizer=False,
    )

    with pytest.raises(RuntimeError, match="simulated pool close failure"):
        async with app.router.lifespan_context(app):
            assert not app.state.http_client.is_closed

    # AsyncExitStack guarantees managed_http_client.aclose() still ran despite pool.close() raising.
    assert app.state.http_client.is_closed
