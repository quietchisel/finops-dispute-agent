"""LangGraph job dispatcher mapping PG16 queue jobs to graph turns and HITL resumes."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any, cast

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langfuse import Langfuse

from finops_agent.agent import state as st
from finops_agent.agent.graph import (
    InvalidResumeStateError,
    inspect_thread_state,
    resume_dispute_turn,
    run_dispute_turn,
)
from finops_agent.db.checkpointer import FENCING_EPOCH_KEY, FENCING_JOB_ID_KEY
from finops_agent.llm.cache import format_frozen_date_header
from finops_agent.mcp.client import bind_mcp_client_context, reset_mcp_client_context
from finops_agent.mcp.context import FinOpsContext, OperatorRole
from finops_agent.observability.langfuse_client import create_session_callback_handler
from finops_agent.worker.queue import (
    JOB_KIND_APPROVAL_EXPIRE,
    JOB_KIND_APPROVAL_RESUME,
    JOB_KIND_CHATWOOT_MESSAGE,
    DeferJobError,
    FencingError,
    JobRecord,
)

logger = logging.getLogger(__name__)

ClockFn = Callable[[], float]
_MAX_DEFER_DELAY_SECONDS = 86400.0


def _extract_proposal_id(payload: Mapping[str, Any]) -> str | None:
    raw = payload.get("proposal_id")
    if raw is None:
        return None
    cleaned = str(raw).strip()
    return cleaned if cleaned else None


def _extract_customer_query(payload: Mapping[str, Any]) -> str:
    raw = payload.get("redacted_content")
    if isinstance(raw, str):
        return raw.strip()
    fallback = payload.get("content")
    if isinstance(fallback, str):
        return fallback.strip()
    return ""


def _checkpoint_belongs_to_job(snapshot: Any, job: JobRecord) -> bool:
    """Return True when the persisted checkpoint belongs to ``job`` (replay/takeover)."""
    values = getattr(snapshot, "values", None)
    if not isinstance(values, Mapping):
        return False
    vals = cast(Mapping[str, Any], values)
    expected_trace_id = f"job-{job.job_id.hex}"
    if vals.get("trace_id") == expected_trace_id:
        return True
    msg_key: int | str = job.message_id if job.message_id is not None else job.delivery_id
    expected_msg_id = st.make_inbound_message_id(job.account_id, msg_key)
    raw_messages = vals.get("messages")
    if isinstance(raw_messages, list):
        for msg in cast(list[Any], raw_messages):
            if getattr(msg, "id", None) == expected_msg_id:
                return True
    return False


class DisputeJobDispatcher:
    """Dispatch claimed ``audit.agent_jobs`` records across the LangGraph dispute machine.

    Handles all three ``job_kind`` variants (``chatwoot_message``, ``approval_resume``,
    ``approval_expire``), binds per-job ``FinOpsContext`` into a task-scoped ``ContextVar``
    for shared MCP HTTP clients, attaches optional Langfuse session callbacks, and treats
    ``FencingError`` as a clean superseded exit without overwriting a newer lease epoch.
    """

    def __init__(
        self,
        *,
        graph: Any,
        langfuse_client: Langfuse | None = None,
        caller_clearance: int = 1,
        operator_role: OperatorRole = "agent_worker",
        clock: ClockFn = time.time,
        recursion_limit: int = st.DEFAULT_RECURSION_LIMIT,
        defer_delay_seconds: float = 5.0,
    ) -> None:
        if isinstance(caller_clearance, bool) or caller_clearance < 0:
            raise ValueError("caller_clearance must be a non-negative integer.")
        if isinstance(recursion_limit, bool) or recursion_limit < 2:
            raise ValueError("recursion_limit must be an integer >= 2.")
        if (
            isinstance(defer_delay_seconds, bool)
            or not math.isfinite(defer_delay_seconds)
            or defer_delay_seconds <= 0.0
            or defer_delay_seconds > _MAX_DEFER_DELAY_SECONDS
        ):
            raise ValueError(
                "defer_delay_seconds must be a finite positive number "
                f"<= {_MAX_DEFER_DELAY_SECONDS:g} seconds."
            )
        self._graph = graph
        self._langfuse_client = langfuse_client
        self._caller_clearance = caller_clearance
        self._operator_role: OperatorRole = operator_role
        self._clock = clock
        self._recursion_limit = recursion_limit
        self._defer_delay_seconds = float(defer_delay_seconds)

    def build_run_config(self, job: JobRecord) -> RunnableConfig:
        """Build the LangGraph ``RunnableConfig`` with fencing keys and optional callbacks."""
        thread_id = f"conv:{job.account_id}:{job.conversation_id}"
        config: dict[str, Any] = {
            "configurable": {
                "thread_id": thread_id,
                "job_id": str(job.job_id),
                "fencing_epoch": job.fencing_epoch,
                "account_id": job.account_id,
                "conversation_id": job.conversation_id,
                FENCING_JOB_ID_KEY: str(job.job_id),
                FENCING_EPOCH_KEY: job.fencing_epoch,
            }
        }
        if self._langfuse_client is not None:
            handler = create_session_callback_handler(
                self._langfuse_client,
                seed=thread_id,
            )
            config["callbacks"] = [handler]
        return cast(RunnableConfig, config)

    def build_finops_context(self, job: JobRecord) -> FinOpsContext:
        """Build the ``FinOpsContext`` template for outbound MCP calls during ``job``."""
        thread_id = f"conv:{job.account_id}:{job.conversation_id}"
        return FinOpsContext(
            account_id=job.account_id,
            conversation_id=job.conversation_id,
            thread_id=thread_id,
            job_id=job.job_id,
            fencing_epoch=job.fencing_epoch,
            operator_role=self._operator_role,
            clearance_level=self._caller_clearance,
            ts=int(self._clock()),
        )

    def _build_initial_state(self, job: JobRecord) -> st.DisputeAgentState:
        thread_id = f"conv:{job.account_id}:{job.conversation_id}"
        query = _extract_customer_query(job.redacted_payload)
        msg_key: int | str = job.message_id if job.message_id is not None else job.delivery_id
        now_utc = datetime.fromtimestamp(self._clock(), tz=UTC)
        return {
            "account_id": job.account_id,
            "conversation_id": job.conversation_id,
            "thread_id": thread_id,
            "trace_id": f"job-{job.job_id.hex}",
            "caller_clearance": self._caller_clearance,
            "operator_role": self._operator_role,
            "frozen_date_header": format_frozen_date_header(now_utc),
            "customer_query": query,
            "messages": [
                HumanMessage(
                    id=st.make_inbound_message_id(job.account_id, msg_key),
                    content=query,
                )
            ],
        }

    async def __call__(self, job: JobRecord) -> None:
        outcome = await self.dispatch(job)
        if outcome == "fenced":
            raise FencingError(
                f"Job {job.job_id} on thread {job.thread_id} was fenced at epoch {job.fencing_epoch}."
            )
        if outcome == "deferred_interrupted":
            raise DeferJobError(
                delay_seconds=self._defer_delay_seconds,
                reason="thread_interrupted",
            )

    async def dispatch(self, job: JobRecord) -> str:
        """Execute a single ``JobRecord`` and return the dispatch outcome label."""
        config = self.build_run_config(job)
        ctx = self.build_finops_context(job)
        token = bind_mcp_client_context(ctx)
        try:
            if job.job_kind == JOB_KIND_CHATWOOT_MESSAGE:
                return await self._dispatch_message(job, config)
            if job.job_kind == JOB_KIND_APPROVAL_RESUME:
                return await self._dispatch_control(
                    job,
                    config,
                    resume_payload=dict(job.redacted_payload),
                )
            if job.job_kind == JOB_KIND_APPROVAL_EXPIRE:
                proposal_id = _extract_proposal_id(job.redacted_payload)
                expire_payload: dict[str, Any] = {"status": "expired"}
                if proposal_id is not None:
                    expire_payload["proposal_id"] = proposal_id
                return await self._dispatch_control(
                    job,
                    config,
                    resume_payload=expire_payload,
                )
            raise ValueError(f"Unsupported job_kind: {job.job_kind!r}")
        except FencingError:
            logger.warning(
                "Superseded job hit FencingError; exiting cleanly job=%s thread=%s epoch=%d",
                job.job_id,
                job.thread_id,
                job.fencing_epoch,
            )
            return "fenced"
        finally:
            reset_mcp_client_context(token)

    async def _dispatch_message(self, job: JobRecord, config: RunnableConfig) -> str:
        inspection = await inspect_thread_state(self._graph, config)
        if inspection.status == "interrupted":
            if _checkpoint_belongs_to_job(inspection.snapshot, job):
                logger.info(
                    "chatwoot_message job=%s thread=%s already reached pending HITL interrupt; completing",
                    job.job_id,
                    job.thread_id,
                )
                return "already_interrupted"
            logger.info(
                "Deferring chatwoot_message job=%s thread=%s due to pending HITL interrupt",
                job.job_id,
                job.thread_id,
            )
            return "deferred_interrupted"
        if inspection.status in ("crashed", "in_progress"):
            same_job = _checkpoint_belongs_to_job(inspection.snapshot, job)
            logger.info(
                "Recovering thread=%s from status=%s for job=%s (same_job=%s)",
                job.thread_id,
                inspection.status,
                job.job_id,
                same_job,
            )
            await run_dispute_turn(
                self._graph,
                None,
                config,
                recursion_limit=self._recursion_limit,
            )
            if same_job:
                return "recovered"

            settled = await inspect_thread_state(self._graph, config)
            if settled.status == "interrupted":
                logger.info(
                    "Deferring chatwoot_message job=%s thread=%s after recovering prior job into interrupt",
                    job.job_id,
                    job.thread_id,
                )
                return "deferred_interrupted"
            if settled.status not in ("completed", "never_run"):
                raise RuntimeError(
                    f"Recovering prior job on thread {job.thread_id} left unexpected status "
                    f"{settled.status!r} before running job {job.job_id}."
                )

        initial_state = self._build_initial_state(job)
        await run_dispute_turn(
            self._graph,
            initial_state,
            config,
            recursion_limit=self._recursion_limit,
        )
        return "completed"

    async def _dispatch_control(
        self,
        job: JobRecord,
        config: RunnableConfig,
        *,
        resume_payload: Mapping[str, Any],
    ) -> str:
        proposal_id = _extract_proposal_id(job.redacted_payload)
        inspection = await inspect_thread_state(self._graph, config)
        if inspection.status in ("never_run", "completed"):
            logger.info(
                "Control job=%s kind=%s on thread=%s is idempotent no-op (status=%s)",
                job.job_id,
                job.job_kind,
                job.thread_id,
                inspection.status,
            )
            return "noop_terminal"

        if inspection.status in ("crashed", "in_progress"):
            logger.info(
                "Recovering thread=%s from status=%s before control job=%s kind=%s",
                job.thread_id,
                inspection.status,
                job.job_id,
                job.job_kind,
            )
            await run_dispute_turn(
                self._graph,
                None,
                config,
                recursion_limit=self._recursion_limit,
            )
            inspection = await inspect_thread_state(self._graph, config)
            if inspection.status in ("never_run", "completed"):
                logger.info(
                    "Thread=%s reached terminal status=%s after crash recovery for job=%s",
                    job.thread_id,
                    inspection.status,
                    job.job_id,
                )
                return "noop_terminal"
            if inspection.status != "interrupted":
                raise RuntimeError(
                    f"Control job {job.job_kind} recovery left thread {job.thread_id} "
                    f"in unexpected status {inspection.status!r}."
                )

        try:
            await resume_dispute_turn(
                self._graph,
                config,
                resume_payload,
                expected_proposal_id=proposal_id,
                recursion_limit=self._recursion_limit,
            )
        except InvalidResumeStateError:
            # Handle race where another path resolved/completed the thread between inspect and resume.
            recheck = await inspect_thread_state(self._graph, config)
            if recheck.status in ("never_run", "completed"):
                return "noop_terminal"
            raise
        return "resumed"


__all__ = ["DisputeJobDispatcher"]
