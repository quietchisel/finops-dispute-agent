"""24-hour HITL proposal expiration watchdog running under ``agent_app`` (ADR-0003)."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, cast

from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from finops_agent.worker.queue import JOB_KIND_APPROVAL_EXPIRE, PGJobQueue


async def expire_overdue_proposals(
    pool: AsyncConnectionPool[Any],
    queue: PGJobQueue,
    *,
    batch_size: int = 50,
    now: datetime | None = None,
) -> list[str]:
    """Expire overdue pending HITL proposals and atomically enqueue ``approval_expire`` jobs.

    Uses ``SELECT ... FOR UPDATE SKIP LOCKED`` so concurrent watchdog ticks or
    concurrent operator approval transactions serialize cleanly without double
    enqueuing control jobs.
    """
    if isinstance(batch_size, bool) or batch_size < 1 or batch_size > 1000:
        raise ValueError("batch_size must be an integer between 1 and 1000.")
    if now is not None and (now.tzinfo is None or now.utcoffset() is None):
        raise ValueError("now must be timezone-aware.")

    expired_ids: list[str] = []

    async with pool.connection() as conn, conn.transaction():
        async with conn.cursor() as cur:
            await cur.execute(
                """
                SELECT
                    proposal_id,
                    account_id,
                    conversation_id,
                    risk_level,
                    expires_at
                FROM audit.hitl_proposals
                WHERE status = 'pending'
                  AND expires_at <= COALESCE(%s, NOW())
                ORDER BY expires_at ASC, proposal_id ASC
                LIMIT %s
                FOR UPDATE SKIP LOCKED
                """,
                (now, batch_size),
            )
            rows = await cur.fetchall()

        for row in rows:
            raw_pid = row[0]
            proposal_uuid = raw_pid if isinstance(raw_pid, uuid.UUID) else uuid.UUID(str(raw_pid))
            proposal_id_str = str(proposal_uuid)
            account_id = int(row[1])
            conversation_id = int(row[2])
            risk_level = str(row[3])
            expires_at = cast(datetime, row[4])
            delivery_id = f"approval_expire:{proposal_id_str}"
            thread_id = f"conv:{account_id}:{conversation_id}"

            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE audit.hitl_proposals
                    SET status = 'expired',
                        updated_at = NOW()
                    WHERE proposal_id = %s
                      AND status = 'pending'
                    """,
                    (proposal_uuid,),
                )
                if int(cur.rowcount or 0) != 1:
                    continue

            job_id = await queue.enqueue_control_job(
                account_id=account_id,
                conversation_id=conversation_id,
                job_kind=JOB_KIND_APPROVAL_EXPIRE,
                delivery_id=delivery_id,
                payload={
                    "proposal_id": proposal_id_str,
                    "status": "expired",
                    "risk_level": risk_level,
                },
                conn=conn,
            )

            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO audit.audit_events (
                        job_id,
                        trace_id,
                        thread_id,
                        event_type,
                        actor,
                        payload
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    """,
                    (
                        job_id,
                        str(uuid.uuid4()),
                        thread_id,
                        "hitl.proposal_expired",
                        "hitl_watchdog",
                        Jsonb(
                            {
                                "proposal_id": proposal_id_str,
                                "account_id": account_id,
                                "conversation_id": conversation_id,
                                "risk_level": risk_level,
                                "delivery_id": delivery_id,
                                "expires_at": expires_at.isoformat(),
                                "expire_job_id": str(job_id) if job_id is not None else None,
                            }
                        ),
                    ),
                )

            expired_ids.append(proposal_id_str)

    return expired_ids


__all__ = ["expire_overdue_proposals"]
