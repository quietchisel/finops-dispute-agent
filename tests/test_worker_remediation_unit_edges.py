"""Unit adversarial regression tests for worker/MCP red-team findings F-01 through F-06."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import httpx2
import pytest
import yaml
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import CheckpointMetadata
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import PregelTask, StateSnapshot
from pydantic import SecretStr

import finops_agent.mcp.client as mcp_client_mod
from finops_agent.agent.graph import (
    build_dispute_graph,
    inspect_thread_state,
)
from finops_agent.agent.proposals import PersistedProposal, ProposalDraft
from finops_agent.config import Settings
from finops_agent.llm.router import DeterministicFakeChatModel, LLMResponse, LLMRouter
from finops_agent.mcp.client import MCPReadClient
from finops_agent.mcp.context import FinOpsContext
from finops_agent.mcp.governance import compute_proposal_hash
from finops_agent.worker.dispatcher import DisputeJobDispatcher
from finops_agent.worker.queue import (
    JOB_KIND_APPROVAL_RESUME,
    JOB_KIND_CHATWOOT_MESSAGE,
    DeferJobError,
    FencingError,
    JobRecord,
)
from finops_agent.worker.runner import AsyncJobWorker


def _make_job(
    *,
    job_id: uuid.UUID | None = None,
    account_id: int = 10,
    conversation_id: int = 42,
    job_kind: str = JOB_KIND_CHATWOOT_MESSAGE,
    payload: dict[str, Any] | None = None,
    fencing_epoch: int = 3,
    message_id: int | None = 100,
) -> JobRecord:
    now = datetime.now(UTC)
    return JobRecord(
        job_id=job_id or uuid.uuid4(),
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


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        proposal_hmac_secret=SecretStr("unit-remediation-proposal-secret-32"),
        hitl_l1_max_amount_cents=50_000,
        hitl_l2_max_amount_cents=500_000,
    )


class _ReadExec:
    async def search_policies(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {"chunks": [{"chunk_id": "FINOPS-POL-001:v2:c0", "policy_version": "v2"}]}

    async def get_account_summary(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {
            "found": True,
            "account": {
                "core_account_id": "ACC-R1",
                "ledger_version": 1,
                "status": "active",
                "currency": "CNY",
                "balance_cents": 500_000,
            },
        }

    async def list_transactions(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {"core_account_id": "ACC-R1", "transactions": []}

    async def get_dispute_status(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        return {"disputes": []}


class _WriteExec:
    def __init__(self) -> None:
        self.calls: int = 0
        self.notes: list[str] = []

    async def issue_dispute_adjustment(self, **kwargs: Any) -> Mapping[str, Any]:
        _ = kwargs
        self.calls += 1
        return {"ok": True, "transaction_id": f"TX-{self.calls}"}

    async def update_account_status(self, **kwargs: Any) -> Mapping[str, Any]:
        return {"ok": True, "status": kwargs.get("target_status")}

    async def post_private_note(self, **kwargs: Any) -> Mapping[str, Any]:
        self.notes.append(str(kwargs.get("idempotency_key", "")))
        return {"ok": True, "message_id": 2001}


class _Persister:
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
            proposal_id=uuid.UUID("33333333-4444-5555-6666-777777777777"),
            proposal_hash=phash,
            risk_level="L2",
            required_approvals=1,
            expires_at=datetime.now(UTC) + timedelta(hours=24),
            reused=False,
            pii_vault_rows_extended=0,
            risk_reasons=("amount_exceeds_l1_max",),
        )


class _StubQueue:
    def __init__(self, job: JobRecord | None = None, events: list[str] | None = None) -> None:
        self._job = job
        self.events: list[str] = events if events is not None else []

    async def claim_next_job(self, *_args: Any, **_kwargs: Any) -> JobRecord:
        return self._job if self._job is not None else _make_job()

    async def renew_lease(self, *_args: Any, **_kwargs: Any) -> bool:
        return True

    async def complete_job(self, *_args: Any, **_kwargs: Any) -> bool:
        self.events.append("complete")
        return True

    async def fail_job(self, *_args: Any, **_kwargs: Any) -> bool:
        self.events.append("fail")
        return True

    async def requeue_deferred_job(self, *_args: Any, **_kwargs: Any) -> bool:
        self.events.append("requeue")
        return True


@pytest.mark.asyncio
async def test_f01_dispatcher_call_raises_fencing_error_and_worker_skips_complete_fail() -> None:
    events: list[str] = []

    class _FencingGraph:
        async def aget_state(self, _cfg: Any) -> Any:
            raise FencingError("epoch_superseded")

    dispatcher = DisputeJobDispatcher(graph=_FencingGraph())
    job = _make_job()
    # Direct dispatch() keeps returning "fenced" for direct callers.
    assert await dispatcher.dispatch(job) == "fenced"
    # __call__() raises FencingError so AsyncJobWorker skips complete_job/fail_job.
    with pytest.raises(FencingError):
        await dispatcher(job)

    worker = AsyncJobWorker(
        cast(Any, _StubQueue(events=events)),
        dispatcher,
        concurrency=1,
        lease_seconds=10.0,
        heartbeat_seconds=2.0,
    )
    assert await worker.run_once() is True
    assert events == []


@pytest.mark.asyncio
async def test_f02_defer_job_error_validation_and_worker_requeue_fencing_absorb() -> None:
    for bad in (True, False, 0.0, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            DeferJobError(delay_seconds=cast(float, bad), reason="bad")

    events: list[str] = []

    class _Queue:
        def __init__(self, *, raise_fencing: bool = False) -> None:
            self._raise_fencing = raise_fencing

        async def claim_next_job(self, *_args: Any, **_kwargs: Any) -> JobRecord:
            return _make_job()

        async def renew_lease(self, *_args: Any, **_kwargs: Any) -> bool:
            return True

        async def complete_job(self, *_args: Any, **_kwargs: Any) -> bool:
            events.append("complete")
            return True

        async def fail_job(self, *_args: Any, **_kwargs: Any) -> bool:
            events.append("fail")
            return True

        async def requeue_deferred_job(
            self,
            _job_id: uuid.UUID,
            _worker_id: str,
            _epoch: int,
            *,
            delay_seconds: float,
            reason: str | None = None,
        ) -> bool:
            if self._raise_fencing:
                events.append("requeue_fenced")
                raise FencingError("lost_lease")
            events.append(f"requeue:{delay_seconds}:{reason}")
            return True

    async def _defer_handler(_job: JobRecord) -> None:
        raise DeferJobError(delay_seconds=7.5, reason="thread_interrupted")

    w1 = AsyncJobWorker(
        cast(Any, _Queue()),
        _defer_handler,
        concurrency=1,
        lease_seconds=10.0,
        heartbeat_seconds=2.0,
    )
    assert await w1.run_once() is True
    assert events == ["requeue:7.5:thread_interrupted"]

    events.clear()
    w2 = AsyncJobWorker(
        cast(Any, _Queue(raise_fencing=True)),
        _defer_handler,
        concurrency=1,
        lease_seconds=10.0,
        heartbeat_seconds=2.0,
    )
    assert await w2.run_once() is True
    assert events == ["requeue_fenced"]


@pytest.mark.asyncio
async def test_f03_inspect_thread_state_non_empty_tasks_is_in_progress() -> None:
    snap = StateSnapshot(
        values={},
        next=(),
        config={"configurable": {"thread_id": "t-aput-gap"}},
        metadata={"step": 4},
        created_at=None,
        parent_config=None,
        tasks=(
            PregelTask(
                id="task-aput-gap",
                name="execute_action",
                path=("__pregel_pull", "execute_action"),
                error=None,
                interrupts=(),
            ),
        ),
        interrupts=(),
    )

    class _GapGraph:
        async def aget_state(self, _cfg: RunnableConfig) -> StateSnapshot:
            return snap

    insp = await inspect_thread_state(_GapGraph(), {"configurable": {"thread_id": "t-aput-gap"}})
    assert insp.status == "in_progress"


class _FailNextAputSaver(MemorySaver):
    """MemorySaver wrapper that fails matching ``aput`` calls after ``aput_writes`` succeeds."""

    fail_next_aput: bool = False
    fail_on_step: int | None = None
    aput_writes_seen: int = 0

    async def aput_writes(
        self, config: RunnableConfig, writes: Any, task_id: str, task_path: str = ""
    ) -> None:
        self.aput_writes_seen += 1
        await super().aput_writes(config, writes, task_id, task_path)

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Any,
        metadata: CheckpointMetadata,
        new_versions: Any,
    ) -> RunnableConfig:
        step = metadata.get("step")
        if self.fail_on_step is not None and step == self.fail_on_step:
            self.fail_on_step = None
            raise RuntimeError("simulated_aput_failure_after_adjudicate")
        if self.fail_next_aput and self.aput_writes_seen > 0:
            self.fail_next_aput = False
            raise RuntimeError("simulated_aput_failure_after_writes")
        return await super().aput(config, checkpoint, metadata, new_versions)


def _build_l2_graph(
    saver: MemorySaver,
) -> tuple[Any, _WriteExec, DeterministicFakeChatModel]:
    settings = _settings()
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
                        "args": {"core_account_id": "ACC-R1"},
                    },
                    {"id": "tc2", "name": "search_policies", "args": {"query": "调账"}},
                ),
            ),
            LLMResponse(content="done", model="m", provider="p"),
            LLMResponse(content=l2_json, model="m", provider="p"),
        ]
    )
    writer = _WriteExec()
    graph = build_dispute_graph(
        llm_router=LLMRouter(primary=llm),
        read_executor=_ReadExec(),
        write_executor=writer,
        proposal_persister=_Persister(settings),
        settings=settings,
        checkpointer=saver,
    )
    return graph, writer, llm


@pytest.mark.asyncio
async def test_f03_aput_failure_after_aput_writes_recovers_execute_action_once() -> None:
    saver = _FailNextAputSaver()
    graph, writer, _ = _build_l2_graph(saver)
    dispatcher = DisputeJobDispatcher(graph=graph)

    job_msg = _make_job(job_kind=JOB_KIND_CHATWOOT_MESSAGE)
    assert await dispatcher.dispatch(job_msg) == "completed"
    assert writer.calls == 0

    pid = "33333333-4444-5555-6666-777777777777"
    job_resume = _make_job(
        job_kind=JOB_KIND_APPROVAL_RESUME,
        payload={"proposal_id": pid, "status": "approved", "operator_ids": ["op-1"]},
    )
    cfg = dispatcher.build_run_config(job_resume)

    saver.aput_writes_seen = 0
    saver.fail_next_aput = True
    with pytest.raises(RuntimeError, match="simulated_aput_failure_after_writes"):
        await dispatcher.dispatch(job_resume)

    insp = await inspect_thread_state(graph, cfg)
    assert insp.status == "in_progress"
    assert insp.status != "completed"

    # Retry resumes cleanly without duplicating execute_action.
    assert await dispatcher.dispatch(job_resume) == "noop_terminal"
    assert writer.calls == 1


@pytest.mark.asyncio
async def test_f04_new_message_recovers_earlier_crashed_job_and_executes_or_defers() -> None:
    settings = _settings()
    l1_json = json.dumps(
        {
            "action_type": "none",
            "cited_chunk_ids": ["FINOPS-POL-001:v2:c0"],
            "draft_note": "已依据 FINOPS-POL-001:v2:c0 完成核验。",
        },
        ensure_ascii=False,
    )

    # Case A: job_1 crashed before completing -> job_2 recovers job_1 AND executes job_2.
    llm_a = DeterministicFakeChatModel(
        script=[
            LLMResponse(content="j1-inv", model="m", provider="p"),
            LLMResponse(content=l1_json, model="m", provider="p"),
            LLMResponse(content="j2-inv", model="m", provider="p"),
            LLMResponse(content=l1_json, model="m", provider="p"),
        ]
    )
    saver_a = _FailNextAputSaver()
    writer_a = _WriteExec()
    graph_a = build_dispute_graph(
        llm_router=LLMRouter(primary=llm_a),
        read_executor=_ReadExec(),
        write_executor=writer_a,
        proposal_persister=_Persister(settings),
        settings=settings,
        checkpointer=saver_a,
    )
    dispatcher_a = DisputeJobDispatcher(graph=graph_a)

    job1 = _make_job(message_id=101, payload={"redacted_content": "msg-one"})
    saver_a.aput_writes_seen = 0
    saver_a.fail_next_aput = True
    with pytest.raises(RuntimeError, match="simulated_aput_failure_after_writes"):
        await dispatcher_a.dispatch(job1)

    job2 = _make_job(message_id=102, payload={"redacted_content": "msg-two"})
    assert await dispatcher_a.dispatch(job2) == "completed"
    # Both job_1 and job_2 posted their own distinct private notes.
    assert len(writer_a.notes) == 2
    assert any(f"job-{job1.job_id.hex}" in k for k in writer_a.notes)
    assert any(f"job-{job2.job_id.hex}" in k for k in writer_a.notes)

    # Case B: job_1 crashed before HITL interrupt -> job_2 recovers job_1 into interrupt
    # and returns "deferred_interrupted" (DeferJobError via __call__).
    saver_b = _FailNextAputSaver()
    graph_b, _, _ = _build_l2_graph(saver_b)
    dispatcher_b = DisputeJobDispatcher(graph=graph_b, defer_delay_seconds=3.0)
    j1b = _make_job(message_id=201, payload={"redacted_content": "l2-one"})
    saver_b.aput_writes_seen = 0
    saver_b.fail_next_aput = True
    with pytest.raises(RuntimeError, match="simulated_aput_failure_after_writes"):
        await dispatcher_b.dispatch(j1b)

    j2b = _make_job(message_id=202, payload={"redacted_content": "msg-after-l2"})
    with pytest.raises(DeferJobError) as exc_info:
        await dispatcher_b(j2b)
    assert exc_info.value.delay_seconds == 3.0
    assert exc_info.value.reason == "thread_interrupted"

    # Case C: replay of same job_1 after adjudicate wiped messages still matches via trace_id.
    saver_c = _FailNextAputSaver()
    writer_c = _WriteExec()
    llm_c = DeterministicFakeChatModel(
        script=[
            LLMResponse(content="done", model="m", provider="p"),
            LLMResponse(content=l1_json, model="m", provider="p"),
        ]
    )
    graph_c = build_dispute_graph(
        llm_router=LLMRouter(primary=llm_c),
        read_executor=_ReadExec(),
        write_executor=writer_c,
        proposal_persister=_Persister(settings),
        settings=settings,
        checkpointer=saver_c,
    )
    j1c = _make_job(message_id=301, payload={"redacted_content": "same-job"})
    disp_c = DisputeJobDispatcher(graph=graph_c)
    saver_c.fail_on_step = 3  # fail checkpoint commit right after adjudicate cleared messages
    with pytest.raises(RuntimeError, match="simulated_aput_failure_after_adjudicate"):
        await disp_c.dispatch(j1c)
    assert await disp_c.dispatch(j1c) == "recovered"
    assert len(writer_c.notes) == 1
    assert f"job-{j1c.job_id.hex}" in writer_c.notes[0]


@pytest.mark.asyncio
async def test_f05_mcp_http_client_disables_trust_env_with_proxy_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://evil-proxy.invalid:8888")
    monkeypatch.setenv("ALL_PROXY", "http://evil-proxy.invalid:8888")

    captured_kwargs: list[dict[str, Any]] = []
    real_async_client = httpx2.AsyncClient

    def _spy_client(*args: Any, **kwargs: Any) -> httpx2.AsyncClient:
        captured_kwargs.append(dict(kwargs))
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(mcp_client_mod.httpx2, "AsyncClient", _spy_client)

    ctx = FinOpsContext(
        account_id=1,
        conversation_id=2,
        thread_id="conv:1:2",
        job_id=uuid.uuid4(),
        fencing_epoch=1,
        operator_role="agent_worker",
        clearance_level=1,
        ts=int(time.time()),
    )
    client = MCPReadClient(
        base_url="http://127.0.0.1:9",
        hmac_secret="x" * 64,
        context=ctx,
        timeout_seconds=0.5,
    )
    res = await client.get_account_summary(core_account_id="ACC-1")
    assert res["ok"] is False
    assert len(captured_kwargs) >= 1
    assert captured_kwargs[0]["trust_env"] is False


def test_f06_docker_compose_agent_worker_tmpfs_and_pii_vault_ttl() -> None:
    compose_path = Path(__file__).resolve().parents[1] / "infra" / "docker-compose.yml"
    data = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    services = data["services"]

    assert services["agent-migrate"]["tmpfs"] == ["/tmp:rw,noexec,nosuid,size=32m"]  # noqa: S108
    assert services["agent"]["tmpfs"] == ["/tmp:rw,noexec,nosuid,size=64m"]  # noqa: S108
    assert services["agent-worker"]["tmpfs"] == ["/tmp:rw,noexec,nosuid,size=64m"]  # noqa: S108
    assert (
        services["agent-worker"]["environment"]["PII_VAULT_TTL_HOURS"]
        == "${PII_VAULT_TTL_HOURS:-72}"
    )


@pytest.mark.asyncio
async def test_p1_1_same_job_interrupted_completes_without_replay_after_approval() -> None:
    graph, writer, llm = _build_l2_graph(MemorySaver())
    dispatcher = DisputeJobDispatcher(graph=graph)
    job_msg = _make_job(job_kind=JOB_KIND_CHATWOOT_MESSAGE, message_id=501)
    assert await dispatcher.dispatch(job_msg) == "completed"
    assert (await inspect_thread_state(graph, dispatcher.build_run_config(job_msg))).status == (
        "interrupted"
    )
    calls_before_replay = len(llm.calls)
    # Replaying the exact same job returns "already_interrupted" and completes cleanly via worker.
    assert await dispatcher.dispatch(job_msg) == "already_interrupted"
    queue = _StubQueue(job=job_msg)
    worker = AsyncJobWorker(
        cast(Any, queue), dispatcher, concurrency=1, lease_seconds=10.0, heartbeat_seconds=2.0
    )
    assert await worker.run_once() is True
    assert queue.events == ["complete"]
    # A genuinely newer message on the same interrupted thread still defers.
    newer_job = _make_job(job_kind=JOB_KIND_CHATWOOT_MESSAGE, message_id=502)
    with pytest.raises(DeferJobError):
        await dispatcher(newer_job)
    # After approval finishes, job_msg was neither deferred nor re-executed.
    pid = "33333333-4444-5555-6666-777777777777"
    job_resume = _make_job(
        job_kind=JOB_KIND_APPROVAL_RESUME,
        payload={"proposal_id": pid, "status": "approved", "operator_ids": ["op-1"]},
    )
    assert await dispatcher.dispatch(job_resume) == "resumed"
    assert writer.calls == 1
    assert len(llm.calls) == calls_before_replay


def test_p2_3_dispatcher_rejects_defer_delay_above_upper_bound() -> None:
    with pytest.raises(ValueError, match="defer_delay_seconds"):
        DisputeJobDispatcher(graph=object(), defer_delay_seconds=90000.0)
    assert DisputeJobDispatcher(graph=object(), defer_delay_seconds=86400.0) is not None
