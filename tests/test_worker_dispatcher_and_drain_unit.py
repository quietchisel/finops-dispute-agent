"""Unit tests for ``DisputeJobDispatcher``, two-phase drain, watchdog, graph boundary, and compose."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr

from finops_agent.agent.graph import build_dispute_graph
from finops_agent.agent.proposals import PersistedProposal, ProposalDraft
from finops_agent.config import Settings
from finops_agent.db.checkpointer import FENCING_EPOCH_KEY, FENCING_JOB_ID_KEY
from finops_agent.llm.router import DeterministicFakeChatModel, LLMResponse, LLMRouter
from finops_agent.mcp.core_banking import InvalidStateTransitionError
from finops_agent.mcp.governance import GovernanceConfigError, compute_proposal_hash
from finops_agent.worker.dispatcher import DisputeJobDispatcher
from finops_agent.worker.main import run_watchdog_loop
from finops_agent.worker.queue import (
    JOB_KIND_APPROVAL_EXPIRE,
    JOB_KIND_APPROVAL_RESUME,
    JOB_KIND_CHATWOOT_MESSAGE,
    FencingError,
    JobRecord,
)
from finops_agent.worker.runner import AsyncJobWorker


def _make_job(
    *,
    account_id: int = 10,
    conversation_id: int = 42,
    job_kind: str = JOB_KIND_CHATWOOT_MESSAGE,
    payload: dict[str, Any] | None = None,
    fencing_epoch: int = 3,
    message_id: int | None = 100,
) -> JobRecord:
    now = datetime.now(UTC)
    return JobRecord(
        job_id=uuid.uuid4(),
        delivery_id=f"deliv-{uuid.uuid4().hex[:10]}",
        account_id=account_id,
        conversation_id=conversation_id,
        message_id=message_id if job_kind == JOB_KIND_CHATWOOT_MESSAGE else None,
        event_type=job_kind,
        status="running",
        fencing_epoch=fencing_epoch,
        lease_owner="worker-test",
        lease_until=now + timedelta(seconds=90),
        attempt_count=1,
        payload_sha256="a" * 64,
        redacted_payload=payload or {"redacted_content": "申请争议核查"},
        last_error=None,
        created_at=now,
        updated_at=now,
        job_kind=job_kind,
        priority=0 if job_kind != JOB_KIND_CHATWOOT_MESSAGE else 10,
        available_at=now,
    )


class _UnitReadExec:
    async def search_policies(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {"chunks": [{"chunk_id": "FINOPS-POL-001:v2:c0", "policy_version": "v2"}]}

    async def get_account_summary(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {
            "found": True,
            "account": {
                "core_account_id": "ACC-U1",
                "ledger_version": 5,
                "status": "active",
                "currency": "CNY",
                "balance_cents": 500_000,
            },
        }

    async def list_transactions(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {"core_account_id": "ACC-U1", "transactions": []}

    async def get_dispute_status(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {"disputes": []}


class _UnitWriteExec:
    def __init__(self) -> None:
        self.adjustments: list[dict[str, Any]] = []
        self.notes: list[dict[str, Any]] = []

    async def issue_dispute_adjustment(self, **kwargs: Any) -> Mapping[str, Any]:
        self.adjustments.append(dict(kwargs))
        return {"ok": True, "transaction_id": "TX-U1"}

    async def update_account_status(self, **kwargs: Any) -> Mapping[str, Any]:
        return {"ok": True, "status": kwargs.get("target_status")}

    async def post_private_note(self, **kwargs: Any) -> Mapping[str, Any]:
        self.notes.append(dict(kwargs))
        return {"ok": True, "message_id": 1001}


class _UnitPersister:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def persist(self, draft: ProposalDraft) -> PersistedProposal:
        phash = compute_proposal_hash(
            secret=self._settings.proposal_hmac_secret,
            account_id=draft.account_id,
            conversation_id=draft.conversation_id,
            core_account_id=draft.core_account_id,
            tool_name=draft.tool_name,
            amount_cents=draft.amount_cents,
            expected_ledger_version=draft.expected_ledger_version,
            merchant_name=draft.merchant_name,
            current_status=draft.current_status,
            target_status=draft.target_status,
        )
        return PersistedProposal(
            proposal_id=uuid.UUID("22222222-3333-4444-5555-666666666666"),
            proposal_hash=phash,
            risk_level="L2",
            required_approvals=1,
            expires_at=datetime.now(UTC) + timedelta(hours=24),
            reused=False,
            pii_vault_rows_extended=0,
            risk_reasons=("amount_exceeds_l1_max",),
        )


def _unit_settings() -> Settings:
    return Settings(
        _env_file=None,
        proposal_hmac_secret=SecretStr("unit-proposal-secret-32-chars-min"),
        hitl_l1_max_amount_cents=50_000,
        hitl_l2_max_amount_cents=500_000,
    )


@pytest.mark.asyncio
async def test_dispatcher_message_interrupt_defer_resume_and_idempotent_noop() -> None:
    settings = _unit_settings()
    l2_json = json.dumps(
        {
            "action_type": "issue_dispute_adjustment",
            "amount_cents": 150_000,
            "merchant_name": "MERCH",
            "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
            "draft_note": "已依据 FINOPS-POL-001:v2:c0 提交 L2 调账。",
        },
        ensure_ascii=False,
    )
    llm = DeterministicFakeChatModel(
        script=[
            LLMResponse(
                content="查账户和政策",
                model="m",
                provider="p",
                tool_calls=(
                    {
                        "id": "tc1",
                        "name": "get_account_summary",
                        "args": {"core_account_id": "ACC-U1"},
                    },
                    {"id": "tc2", "name": "search_policies", "args": {"query": "调账"}},
                ),
            ),
            LLMResponse(content="done", model="m", provider="p"),
            LLMResponse(content=l2_json, model="m", provider="p"),
        ]
    )
    writer = _UnitWriteExec()
    graph = build_dispute_graph(
        llm_router=LLMRouter(primary=llm),
        read_executor=_UnitReadExec(),
        write_executor=writer,
        proposal_persister=_UnitPersister(settings),
        settings=settings,
        checkpointer=MemorySaver(),
    )
    dispatcher = DisputeJobDispatcher(graph=graph)

    job_msg = _make_job(
        job_kind=JOB_KIND_CHATWOOT_MESSAGE, payload={"redacted_content": "盗刷申诉"}
    )
    cfg = dispatcher.build_run_config(job_msg)
    configurable = cfg.get("configurable")
    assert configurable is not None
    assert configurable["thread_id"] == "conv:10:42"
    assert configurable["job_id"] == str(job_msg.job_id)
    assert configurable["fencing_epoch"] == 3
    assert configurable[FENCING_JOB_ID_KEY] == str(job_msg.job_id)
    assert configurable[FENCING_EPOCH_KEY] == 3

    # 1. First message runs until HITL interrupt
    assert await dispatcher.dispatch(job_msg) == "completed"
    assert writer.adjustments == []

    # 2. Second message while interrupted is deferred cleanly
    job_msg_2 = _make_job(job_kind=JOB_KIND_CHATWOOT_MESSAGE, message_id=101)
    assert await dispatcher.dispatch(job_msg_2) == "deferred_interrupted"

    # 3. Approval resume completes execution
    pid = "22222222-3333-4444-5555-666666666666"
    job_resume = _make_job(
        job_kind=JOB_KIND_APPROVAL_RESUME,
        payload={"proposal_id": pid, "status": "approved", "operator_ids": ["op-1"]},
    )
    assert await dispatcher.dispatch(job_resume) == "resumed"
    assert len(writer.adjustments) == 1

    # 4. Duplicate approval_resume / approval_expire on completed thread are idempotent no-ops
    assert await dispatcher.dispatch(job_resume) == "noop_terminal"
    job_expire = _make_job(
        job_kind=JOB_KIND_APPROVAL_EXPIRE,
        payload={"proposal_id": pid, "status": "expired"},
    )
    assert await dispatcher.dispatch(job_expire) == "noop_terminal"

    # 5. Control job on never_run thread is idempotent no-op
    job_never = _make_job(
        account_id=99,
        conversation_id=999,
        job_kind=JOB_KIND_APPROVAL_EXPIRE,
        payload={"proposal_id": pid, "status": "expired"},
    )
    assert await dispatcher.dispatch(job_never) == "noop_terminal"


@pytest.mark.asyncio
async def test_dispatcher_fencing_error_and_runner_skip_fail_and_complete() -> None:
    fail_calls: list[str] = []
    complete_calls: list[str] = []

    class _FakeQueue:
        async def claim_next_job(
            self, worker_id: str, lease_seconds: float | None = None
        ) -> JobRecord | None:
            _ = (worker_id, lease_seconds)
            return _make_job()

        async def renew_lease(self, *args: Any, **kwargs: Any) -> bool:
            _ = (args, kwargs)
            return True

        async def fail_job(self, job_id: uuid.UUID, *args: Any, **kwargs: Any) -> bool:
            _ = (args, kwargs)
            fail_calls.append(str(job_id))
            return True

        async def complete_job(self, job_id: uuid.UUID, *args: Any, **kwargs: Any) -> bool:
            _ = (args, kwargs)
            complete_calls.append(str(job_id))
            return True

    async def _raise_fencing(_job: JobRecord) -> None:
        raise FencingError("stale_epoch")

    from typing import cast

    worker = AsyncJobWorker(
        cast(Any, _FakeQueue()),
        _raise_fencing,
        concurrency=1,
        lease_seconds=10.0,
        heartbeat_seconds=2.0,
    )
    assert await worker.run_once() is True
    assert fail_calls == []
    assert complete_calls == []

    # Dispatcher also absorbs FencingError cleanly
    class _FencingGraph:
        async def aget_state(self, _cfg: Any) -> Any:
            raise FencingError("epoch_superseded")

    dispatcher = DisputeJobDispatcher(graph=_FencingGraph())
    assert await dispatcher.dispatch(_make_job()) == "fenced"


@pytest.mark.asyncio
async def test_worker_two_phase_drain_completes_inflight_and_keeps_heartbeat() -> None:
    claimed_once = False
    completed = asyncio.Event()
    in_flight = asyncio.Event()
    heartbeats = 0

    class _DrainQueue:
        async def claim_next_job(
            self, worker_id: str, lease_seconds: float | None = None
        ) -> JobRecord | None:
            nonlocal claimed_once
            _ = (worker_id, lease_seconds)
            if claimed_once:
                return None
            claimed_once = True
            return _make_job()

        async def renew_lease(self, *args: Any, **kwargs: Any) -> bool:
            nonlocal heartbeats
            _ = (args, kwargs)
            heartbeats += 1
            return True

        async def complete_job(self, *args: Any, **kwargs: Any) -> bool:
            _ = (args, kwargs)
            completed.set()
            return True

        async def fail_job(self, *args: Any, **kwargs: Any) -> bool:
            _ = (args, kwargs)
            return True

    async def _slow_handler(_job: JobRecord) -> None:
        in_flight.set()
        await asyncio.sleep(0.35)

    from typing import cast

    worker = AsyncJobWorker(
        cast(Any, _DrainQueue()),
        _slow_handler,
        concurrency=2,
        lease_seconds=1.0,
        heartbeat_seconds=0.1,
        poll_interval_seconds=0.05,
        drain_timeout_seconds=2.0,
    )
    await worker.start()
    await asyncio.wait_for(in_flight.wait(), timeout=2.0)

    # Trigger two-phase drain: must allow in-flight job to complete without cancelling it
    await worker.stop(drain_timeout_seconds=2.0)
    assert completed.is_set()
    assert heartbeats >= 1

    # Straggler cancellation when drain timeout expires before job finishes
    never_done = asyncio.Event()
    straggler_started = asyncio.Event()
    claimed_straggler = False

    class _StragglerQueue(_DrainQueue):
        async def claim_next_job(
            self, worker_id: str, lease_seconds: float | None = None
        ) -> JobRecord | None:
            nonlocal claimed_straggler
            _ = (worker_id, lease_seconds)
            if claimed_straggler:
                return None
            claimed_straggler = True
            return _make_job()

    async def _hanging_handler(_job: JobRecord) -> None:
        straggler_started.set()
        await never_done.wait()

    worker2 = AsyncJobWorker(
        cast(Any, _StragglerQueue()),
        _hanging_handler,
        concurrency=1,
        lease_seconds=2.0,
        heartbeat_seconds=0.5,
        poll_interval_seconds=0.05,
    )
    await worker2.start()
    await asyncio.wait_for(straggler_started.wait(), timeout=2.0)
    await asyncio.wait_for(worker2.stop(drain_timeout_seconds=0.1), timeout=2.0)


@pytest.mark.asyncio
async def test_adjudicate_propagates_risk_classifier_infra_errors_without_burning_retries() -> None:
    settings = _unit_settings()
    valid_adj_json = json.dumps(
        {
            "action_type": "issue_dispute_adjustment",
            "amount_cents": 150_000,
            "merchant_name": "MERCH",
            "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
            "draft_note": "L2 adjustment",
        }
    )

    for infra_exc in (
        ConnectionError("pg_down"),
        FencingError("epoch_lost"),
        GovernanceConfigError("bad_config"),
    ):
        llm = DeterministicFakeChatModel(
            script=[
                LLMResponse(
                    content="get acct",
                    model="m",
                    provider="p",
                    tool_calls=(
                        {
                            "id": "t1",
                            "name": "get_account_summary",
                            "args": {"core_account_id": "ACC-U1"},
                        },
                    ),
                ),
                LLMResponse(content="done", model="m", provider="p"),
                LLMResponse(content=valid_adj_json, model="m", provider="p"),
            ]
        )

        async def _boom(
            _s: Any, _d: Any, exc: Exception = infra_exc
        ) -> tuple[Any, int, tuple[str, ...]]:
            raise exc

        graph = build_dispute_graph(
            llm_router=LLMRouter(primary=llm),
            read_executor=_UnitReadExec(),
            write_executor=_UnitWriteExec(),
            proposal_persister=_UnitPersister(settings),
            settings=settings,
            checkpointer=MemorySaver(),
            risk_classifier=_boom,
        )
        with pytest.raises(type(infra_exc)):
            await graph.ainvoke(
                {
                    "account_id": 1,
                    "conversation_id": 1,
                    "thread_id": f"conv:1:{type(infra_exc).__name__}",
                    "customer_query": "q",
                },
                config={"configurable": {"thread_id": f"conv:1:{type(infra_exc).__name__}"}},
            )
        # LLM adjudicate was invoked only once; infrastructure error did not burn retries.
        assert len(llm.calls) == 3

    # InvalidStateTransitionError increments consecutive_policy_denials instead of crashing
    llm_den = DeterministicFakeChatModel(
        script=[
            LLMResponse(content="done", model="m", provider="p"),
            LLMResponse(content=valid_adj_json, model="m", provider="p"),
        ]
    )

    async def _bad_transition(_s: Any, _d: Any) -> tuple[Any, int, tuple[str, ...]]:
        raise InvalidStateTransitionError("closed->active")

    graph_den = build_dispute_graph(
        llm_router=LLMRouter(primary=llm_den),
        read_executor=_UnitReadExec(),
        write_executor=_UnitWriteExec(),
        proposal_persister=_UnitPersister(settings),
        settings=settings,
        checkpointer=MemorySaver(),
        risk_classifier=_bad_transition,
    )
    out_den = await graph_den.ainvoke(
        {
            "account_id": 1,
            "conversation_id": 2,
            "thread_id": "conv:1:bad-trans",
            "customer_query": "q",
        },
        config={"configurable": {"thread_id": "conv:1:bad-trans"}},
    )
    assert out_den["consecutive_policy_denials"] == 3
    assert out_den["escalated_to_human"] is True
    assert out_den["structured_retries"] == 0


@pytest.mark.asyncio
async def test_watchdog_loop_survives_transient_error(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0
    stop_event = asyncio.Event()

    async def _flaky_expire(*args: Any, **kwargs: Any) -> list[str]:
        nonlocal calls
        _ = (args, kwargs)
        calls += 1
        if calls == 1:
            raise RuntimeError("transient db error")
        stop_event.set()
        return ["p-1"]

    import finops_agent.worker.main as worker_main

    monkeypatch.setattr(worker_main, "expire_overdue_proposals", _flaky_expire)
    from typing import cast

    await asyncio.wait_for(
        run_watchdog_loop(
            cast(Any, object()),
            cast(Any, object()),
            stop_event=stop_event,
            interval_seconds=0.01,
        ),
        timeout=2.0,
    )
    assert calls == 2


def test_docker_compose_agent_worker_hardening_and_env_wiring() -> None:
    compose_path = Path(__file__).resolve().parents[1] / "infra" / "docker-compose.yml"
    data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    services = data["services"]
    assert "agent" in services
    assert "agent-worker" in services

    worker = services["agent-worker"]
    assert worker["command"] == ["python", "-m", "finops_agent.worker"]
    assert worker["user"] == "10001:10001"
    assert worker["read_only"] is True
    assert any(entry == "/tmp" or entry.startswith("/tmp:") for entry in worker["tmpfs"])  # noqa: S108
    assert set(worker["networks"]) == {"db_internal", "app_ingress"}
    assert worker["depends_on"]["postgres"]["condition"] == "service_healthy"
    assert worker["depends_on"]["agent"]["condition"] == "service_healthy"

    # Credential isolation: worker must never hold Chatwoot token or mock_core password
    worker_env = worker["environment"]
    assert "CHATWOOT_SERVICE_TOKEN" not in worker_env
    assert "MCP_CORE_DB_PASSWORD" not in worker_env

    required_shared_keys = {
        "MCP_INTERNAL_BASE_URL",
        "LLM_PRIMARY_BASE_URL",
        "LLM_PRIMARY_MODEL",
        "LLM_PRIMARY_API_KEY",
        "LLM_FALLBACK_BASE_URL",
        "LLM_FALLBACK_MODEL",
        "LLM_FALLBACK_API_KEY",
        "LLM_TIMEOUT_SECONDS",
        "LLM_MAX_RETRIES",
        "LANGFUSE_ENABLED",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
        "LANGFUSE_MASK_OTEL_SPANS",
        "WORKER_LEASE_SECONDS",
        "WORKER_HEARTBEAT_SECONDS",
    }
    assert required_shared_keys.issubset(set(services["agent"]["environment"].keys()))
    assert required_shared_keys.issubset(set(worker_env.keys()))
