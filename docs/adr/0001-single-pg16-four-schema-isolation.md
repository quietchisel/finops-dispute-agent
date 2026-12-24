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
- `finops_agent` owned by `postgres`, with least-privilege application role `agent_app` granted `CONNECT`/`TEMP` only and explicitly revoked from `CONNECT` on `chatwoot_production`.

Inside `finops_agent`, enforce four logical schemas:

| Schema | Contents | Key Constraints |
| :--- | :--- | :--- |
| `langgraph` | `AsyncPostgresSaver 3.3.0` checkpoints | Holds pointers and `PII:<TYPE>_<N>` tokens only; never raw PII |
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

## Amendments

### 2026-12-24 — Multi-Account Queue Scoping, Token Format, Ownership & Fencing Clarification

1. **Database & Schema Ownership**: `finops_agent`, all four logical schemas (`langgraph`, `rag`, `audit`, `mock_core`), and all DDL objects created by `audit.schema_migrations` remain owned by `postgres`. Runtime role `agent_app` holds `CONNECT`/`TEMP` plus asymmetric table-level DML grants only (never DDL ownership or `TRUNCATE`).
2. **Angle-Bracket-Free PII Placeholders**: Redacted tokens in `langgraph` checkpoints, `audit.agent_jobs`, and `audit.pii_vault` standardize on `PII:<TYPE>_<N>` (e.g., `PII:ID_CARD_1`) instead of `<PII:...>` so Markdown/HTML sanitizers never strip placeholders.
3. **Multi-Account Serialization, Dedup & Lease Invariant**:
   - `uq_agent_jobs_active_conversation` is scoped to `(account_id, conversation_id) WHERE status = 'running'` and paired with 64-bit `pg_advisory_xact_lock(hashtextextended('finops:conv:<account_id>:<conversation_id>', 0))` so distinct Chatwoot accounts with identical conversation IDs never block each other.
   - `audit.agent_jobs` enforces both `delivery_id UNIQUE` and `UNIQUE (account_id, message_id, event_type)` to deduplicate replayed deliveries with fresh `X-Chatwoot-Delivery` headers, plus `CHECK (status <> 'running' OR (lease_owner IS NOT NULL AND lease_until IS NOT NULL))`.
4. **Claim/Takeover-Scoped `fencing_epoch` & Non-Resurrecting Renewal**: `fencing_epoch` is incremented strictly on claim, expired-lease takeover, and poison-pill dead-letter transition—NOT on healthy heartbeat renewals—so workers retain a stable epoch across normal lease extensions. `renew_lease` requires `AND lease_until >= NOW()` alongside `lease_owner` and `fencing_epoch` to reject resurrection of already-expired leases.

## Amendments (2026-12-25)

Red-team reconciliation and YAGNI simplifications; prior text and the `2026-12-24` amendment above remain preserved as historical context, with superseded clauses explicitly noted below.

### 1. Hybrid RAG Schema & Chinese FTS Contract (`P1-3`, `YAGNI #6`, `P2-3`)

> **Supersedes**: `pg_trgm` in Decision §1 (`rag` schema row).

- **Drop `pg_trgm`** from Hybrid RRF (ineffective for 2-character Chinese financial keywords such as `盗刷`、`拒付`、`挂失`、`冻结`).
- **Locked `rag.policy_chunks` Schema**:
  - `chunk_id TEXT PRIMARY KEY` (deterministic `{doc_id}:v{ver}:c{idx}`)
  - `doc_id`, `policy_version`, `effective_from`, `effective_to`, `is_active BOOLEAN`
  - `account_id BIGINT NULL` (`NULL` = global policy)
  - `clearance_level SMALLINT`
  - `content TEXT`, `tokenized_content TEXT`
  - `tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('simple', tokenized_content)) STORED`
  - `embedding vector(1024)`
- **Indexes**: HNSW (`vector_cosine_ops`) + GIN (`tsv`).
- **Runtime Invariants**:
  - `agent_app` holds `SELECT`-only grant on `rag.policy_chunks`; offline CLI/migrations ingest as admin.
  - Every vector query MUST execute inside `async with conn.transaction():` setting `SET LOCAL hnsw.iterative_scan = relaxed_order;`.
  - Preload Python `jieba` with the FinOps domain dictionary at startup via `asyncio.to_thread()` using a controlled cache path/budget so the 64 MB `/tmp` tmpfs is never exhausted.
  - Bound cloud rerank (`gte-rerank-v2`) to a 3s timeout with Fail-Open fallback to RRF top-K.
  - Map `PII:<TYPE>_<N>` tokens to generic Chinese domain nouns inside the RAG query builder before tokenization/embedding (never exposing plaintext PII).

### 2. LangGraph Checkpoint Provisioning & Fencing (`P1-1`)

> **Supersedes**: Any implicit runtime `AsyncPostgresSaver.setup()` usage; operationalizes Decision §3.2 checkpoint fencing.

- Provision `langgraph.checkpoints`, `langgraph.checkpoint_blobs`, `langgraph.checkpoint_writes`, and `langgraph.checkpoint_migrations` (pre-seeded `v = 0..9`) via explicit admin SQL migration with `SET LOCAL search_path TO langgraph;` and non-`CONCURRENTLY` indexes.
- Grant `agent_app` DML (`SELECT, INSERT, UPDATE, DELETE`) only; NEVER call `AsyncPostgresSaver.setup()` at runtime.
- Wrap `AsyncPostgresSaver` in a lightweight `FencedAsyncPostgresSaver` whose `aput()` / `aput_writes()` verifies `(job_id, fencing_epoch)` against `audit.agent_jobs` (`status = 'running' AND lease_until >= NOW() FOR SHARE`), raising `FencingError` on lease/epoch loss.

### 3. Role Ownership, `audit` Table Inventory & PII Lifecycle (`P0-1`, `P0-2`, `P1-4`, `C-03`, `C-10`, `C-11`, `YAGNI #1`)

> **Supersedes**: Decision §1 `audit` table list (removes `tool_artifacts`), Decision §1 single-role `mock_core` phrasing (adds `mcp_core_app`), and the `2026-12-24` amendment clause enforcing unconditional `UNIQUE (account_id, message_id, event_type)` (replaced by nullable `message_id` with partial unique index `WHERE message_id IS NOT NULL`).

- **Role Ownership (`mcp_core_app` + `agent_app`)**: Document `mcp_core_app` (`mock_core`-only, zero access to `audit`, `rag`, or `langgraph`) alongside the `agent_app` dual-pool boundary inside the MCP gateway (see [ADR-0002](0002-dual-mcp-gateway-and-credential-isolation.md)).
- **`audit` Schema Inventory**:
  - **Add**: `audit.hitl_proposals`, `audit.hitl_approvals`, and `audit.system_controls`.
  - **Remove**: `audit.tool_artifacts` (cut via `YAGNI #1`; see [ADR-0004](0004-context-pointerization-and-cache-boundary.md)).
  - **Retain**: `audit.agent_jobs`, `audit.audit_events`, `audit.pii_vault`, `audit.mcp_idempotency_ledger` (plus `audit.schema_migrations`).
  - **Planned Additive `audit.agent_jobs` Extensions**: `job_kind`, nullable `message_id` with partial unique index on `(account_id, message_id, event_type) WHERE message_id IS NOT NULL`, `priority`, and `available_at` retry backoff (see [ADR-0003](0003-deterministic-l1-l3-hitl-and-anti-toctou.md)).
- **PII Vault Lifecycle**:
  - Default `PII_VAULT_TTL_HOURS >= 48` (strictly `>= APPROVAL_TIMEOUT_HOURS + 24`, validated in `Settings`).
  - On pending HITL proposal creation, extend `audit.pii_vault.expires_at = GREATEST(expires_at, proposal.expires_at + INTERVAL '2 hours')`.
  - Trigger `purge_session` + `adelete_thread` on `conversation_status_changed` (`status == "resolved"`) in addition to the scheduled TTL sweep.
