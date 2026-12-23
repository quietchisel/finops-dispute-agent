# ADR-0001: Single PG16 Instance, Four-Schema Isolation, and Pure-PG Job Serialization

- **Status**: Accepted (Frozen)
- **Date**: 2026-12-19
- **Decisions**: `DEC-02`, `DEC-07`

## Context

`finops-dispute-agent` runs alongside Chatwoot (`v4.21.0-ce`) under a strict local development memory budget (≤ 3.65 GB peak on 16 GB WSL2) and deploys to compact single-node or small-cluster environments. The agent requires transactional persistence for LangGraph checkpoints, permission-filtered hybrid RAG, encrypted PII vaulting, audit trails, webhook deduplication, and simulated core banking tables—while remaining strictly isolated from Chatwoot's operational database and Redis broker.

## Decision

### 1. Single PostgreSQL 16 Instance with Database & Role Isolation

Standardize on **`pgvector/pgvector:0.8.7-pg16`** (`DEC-07`) hosting two separate databases with least-privilege roles:

- `chatwoot_production` owned by `chatwoot_app`.
- `finops_agent` owned by `agent_app`, explicitly revoked from `CONNECT` on `chatwoot_production`.

Inside `finops_agent`, enforce four logical schemas:

| Schema | Contents | Key Constraints |
| :--- | :--- | :--- |
| `langgraph` | `AsyncPostgresSaver 3.3.0` checkpoints | Holds pointers and `<PII:...>` tokens only; never raw PII |
| `rag` | `policy_chunks` (vectors, `jieba` tokens, `pg_trgm`, `clearance_level`) | Pre-filter ACL (`clearance_level <= $role`); every query sets `SET LOCAL hnsw.iterative_scan = relaxed_order;` to prevent filtered HNSW starvation |
| `audit` | `agent_jobs`, `audit_events`, `pii_vault`, `tool_artifacts`, `mcp_idempotency_ledger` | Synchronous transactional writes; `pii_vault` uses Fernet encryption and is physically purged on ticket closure/expiry alongside `adelete_thread` |
| `mock_core` | Simulated accounts, transactions, and dispute ledgers | Accessible only via `CoreBankingAdapter` inside the MCP gateway |

### 2. No Shared Redis with Chatwoot

The agent MUST NOT connect to Chatwoot's `redis:7.4-alpine` instance:

- Chatwoot runs tight `128MB` + `noeviction` memory limits; sharing Redis couples OOM failure domains across host helpdesk and agent workloads.
- Keeping webhook deduplication, job leasing, idempotency, and encrypted PII inside `finops_agent` eliminates dual-store non-atomicity: ingress enqueues `audit.agent_jobs` and records `audit.audit_events` in one atomic transaction within `< 200ms`.

### 3. `audit.agent_jobs` Conversation Serialization & Fencing

Row-level `SELECT ... FOR UPDATE SKIP LOCKED` alone is **insufficient** for conversation serialization: when a customer double-texts, two distinct rows with the same `conversation_id` exist in `audit.agent_jobs`, allowing two workers to lock different rows and execute the same conversation concurrently.

To guarantee strict per-conversation serialization and block stale-worker ghost writes:

1. **Conversation-Level Mutual Exclusion**: Pair `SKIP LOCKED` claim queries with either:
   - A partial unique index enforcing at most one active job per conversation:
     ```sql
     CREATE UNIQUE INDEX uq_agent_jobs_active_conversation
       ON audit.agent_jobs (conversation_id)
       WHERE status = 'running';
     ```
   - Or a transaction-scoped advisory lock `pg_advisory_xact_lock(hashtext(conversation_id))` during claim/transition.
2. **Monotonic Fencing Epoch**: Add `fencing_epoch BIGINT NOT NULL DEFAULT 0` to `audit.agent_jobs`. Every claim or lease renewal increments `fencing_epoch`, and every checkpoint commit, lock release, or writeback verifies `WHERE job_id = $1 AND fencing_epoch = $2`.

## Consequences

- **Positive**: Zero extra infrastructure services; atomic ACID guarantees across queueing, idempotency, and audit trails; smooth future upgrade path to `pgvector:1.0.0-pg16`.
- **Trade-offs**: Polling/NOTIFY throughput is bounded by PostgreSQL IOPS, which is well above target enterprise dispute volume; high-throughput deployments can later separate `finops_agent` onto a dedicated PG cluster without schema redesign.
