# ADR-0002: Dual MCP Gateway, Manifest Hash Lock, Anti-IDOR Context, and Credential Isolation

- **Status**: Accepted (Frozen)
- **Date**: 2026-12-19
- **Decisions**: `DEC-03`, `DEC-08`

## Context

In financial dispute workflows, tool-calling agents face three high-severity failure modes: (1) cross-tenant IDOR when LLMs supply or manipulate `conversation_id` / `account_id`, (2) tool poisoning via mutated MCP tool descriptions or schemas, and (3) credential leakage or unintended writes when read and write tools share trust boundaries or direct database access.

## Decision

### 1. Same-Process Dual-Isolated MCP v2.4 Gateway

Mount two independent `mcp >= 2.4.0` (`MCPServer`, Streamable HTTP) ASGI sub-applications inside the FastAPI process with properly wired `lifespan` and `transport_security`:

- **`/internal/mcp/read`**: Read-only retrieval, artifact lookup, and core-banking query tools. Supports bounded `asyncio.gather` concurrency; sole toolset exposed to the read-only retrieval subgraph.
- **`/internal/mcp/write`**: Strictly serialized state-mutating tools (dispute payouts, account status updates, Chatwoot Private Note writebacks). Protected by `audit.mcp_idempotency_ledger` plus Chatwoot `source_id` remote reconciliation.

Security invariants:
- Bind internal MCP routes to loopback/private network only (external ingress returns `403`).
- Never trust client- or server-advertised `readOnlyHint`; read vs. write authority is enforced solely by gateway mount path.
- Zero shell, zero filesystem, and zero arbitrary URL tools; container runs non-root (`USER finops:10001`) with `read_only: true` root filesystem.

### 2. Manifest-as-Code SHA-256 Lock

To mitigate tool poisoning (OWASP `ASI02`/`ASI04`):

- Strip control characters from all tool descriptions and cap length at **2,048 characters**.
- Serialize canonical `{name, description, inputSchema}` definitions into a version-controlled manifest hash (`SHA-256`).
- Enforce hash verification in CI and at gateway startup; any unapproved schema or description drift fails closed.

### 3. HMAC Header `X-FinOps-Context` Anti-IDOR & Strict Validation

- **Pre-Tool Middleware**: Unconditionally checks `FINOPS_AGENT_EMERGENCY_STOP` first, then strips any LLM-provided tenant or conversation identifiers. Trusted `conversation_id`, `operator_role`, and `clearance_level` are injected exclusively from an HMAC-SHA256-signed `X-FinOps-Context` header verified in constant time.
- **Input/Error Discipline**: All tool schemas enforce Pydantic `extra="forbid"`. Validation failures are normalized into concise missing/extra/type-mismatch feedback (long tracebacks head/tail truncated at 1,500 chars) to enable deterministic single-turn self-correction.
- **Post-Tool PII Gate**: Every MCP response passes synchronously through 6-class checksum PII redaction (`audit.pii_vault` Fernet ciphertext) before entering LangGraph state.

### 4. Credential Isolation & `CoreBankingAdapter` Abstraction

- Only the MCP gateway process holds the low-privilege Chatwoot Service User token (`Authorization: Bearer`, defaulting to `private: true` Private Notes) and `mock_core` database credentials.
- LangGraph nodes have **zero direct database connections** and **zero access to plaintext credentials**.
- All core-banking reads and writes route through an explicit `CoreBankingAdapter` interface backed initially by the `mock_core` schema (`DEC-08`).

## Consequences

- **Positive**: Eliminates cross-conversation IDOR, tool-description injection, and secret exposure in LLM context; swapping `mock_core` for a production core-banking HTTP API requires zero LangGraph or policy-engine changes.
- **Trade-offs**: Same-process ASGI mounting avoids `stdio` subprocess fragility and multi-service latency while preserving clean HTTP boundaries for future microservice extraction if scaling requires it.

## Amendments (2026-12-25)

Red-team reconciliation and YAGNI simplifications; the original decision above remains preserved as historical context, with superseded clauses explicitly noted below.

### 1. True Process-Level Secret Isolation & Stateless MCP Wiring (`P1-2`, `YAGNI #5`)

> **Supersedes**: Decision §1 same-process worker/gateway co-location and Decision §2 runtime gateway-startup Manifest SHA-256 crash-lock.

- **Option A — Dedicated `agent-worker` Service**: Split background execution into a dedicated `agent-worker` container (`mem_limit: 256m`, `read_only: true`) communicating with the MCP gateway over a private `agent_internal` (`internal: true`) Docker network.
- **Process-Level Secret Boundary**:
  - Only `agent` (API + MCP gateway) holds `MCP_CORE_DB_PASSWORD`, `CHATWOOT_SERVICE_TOKEN`, and `PII_VAULT_FERNET_KEY`.
  - `agent-worker` holds `agent_app` DB credentials, LLM API keys, and `MCP_CONTEXT_HMAC_SECRET`.
- **Ingress Hardening**: Reject `/internal/mcp/*` requests containing `X-Forwarded-For` or `Forwarded` headers, or failing mandatory `X-FinOps-Context` HMAC validation.
- **Stateless MCP v2.4 Wiring**: Retain dual `/internal/mcp/read` and `/internal/mcp/write` endpoints. Configure `mcp` 2.4.x `MCPServer.streamable_http_app()` with `stateless_http=True, json_response=True`, `streamable_http_path="/"`, and wire `session_manager.run()` explicitly inside the parent FastAPI `lifespan`.
- **Manifest Lock Downgrade**: Downgrade the Manifest SHA-256 startup crash-lock to a CI schema-snapshot test (control-character stripping and the 2,048-character description cap remain enforced).

### 2. Gateway-Side PII Vault-Bridge & Schema-Typed Redaction (`P0-1`, `C-08`)

> **Supersedes**: Decision §3 generic post-tool redaction wording and clarifies Decision §4 credential ownership.

- **Dual DB Pools in MCP Gateway**: The MCP gateway holds both the `agent_app` pool (`audit.pii_vault`, `rag`, `audit.mcp_idempotency_ledger`, `audit.hitl_proposals`, `audit.system_controls`) and the `mcp_core_app` pool (`mock_core`).
- **Pre-Tool Detokenization Bridge**: Pre-tool middleware detokenizes declared PII inputs via `session_id = conv:{account_id}:{conversation_id}` and normalizes them to canonical form for `mock_core` lookups.
- **Opaque Surrogate Key**: Standardize `mock_core` to expose a non-PII opaque surrogate key (`core_account_id`, e.g., `ACC-UUID`) used across downstream reads, `verified_ledger`, and `proposal_hash`.
- **Schema-Typed Response Redaction**: Mandate Pydantic schema-field-level PII redaction on MCP JSON responses (`holder_name`, `counterparty_name`, `account_no`, `card_no`, `id_card`, `phone`, `email`) BEFORE running regex safety sweeps.

### 3. Hardened `X-FinOps-Context` HMAC Header (`P0-5`, `C-01`)

> **Supersedes**: Decision §3 abbreviated `{conversation_id, operator_role, clearance_level}` header claim set.

- Sign canonical JSON `{account_id, conversation_id, thread_id, job_id, fencing_epoch, operator_role, clearance_level, ts}` with HMAC-SHA256 and enforce `abs(now - ts) <= 30s`.
- `/internal/mcp/write` MUST verify `(job_id, fencing_epoch)` is still actively `'running'` with an unexpired lease in `audit.agent_jobs` before executing any write.

### 4. Server-Side HITL Authorization, Atomic Anti-TOCTOU & Hot Emergency Stop (`P0-3`, `P1-5`, `C-06`)

> **Supersedes**: Decision §3 env-var-only `FINOPS_AGENT_EMERGENCY_STOP` check and any caller-side-only write authorization assumption.

- **Server-Side L1–L3 Write Gate**: Move L1–L3 write authorization into `/internal/mcp/write`. Any write above `HITL_L1_MAX_AMOUNT_CENTS` (or matching L2/L3 flags) MUST supply `proposal_id` + `proposal_hash`, verified server-side against `audit.hitl_proposals` (`status = 'approved'`, `expires_at > NOW()`, quorum met, distinct L3 operators) and atomically transitioned to `'executed'` / claimed in `audit.mcp_idempotency_ledger`.
- **Atomic SQL Anti-TOCTOU**: Enforce anti-TOCTOU atomically inside `mock_core` SQL:
  ```sql
  UPDATE mock_core.accounts
  SET balance_cents = balance_cents + $1,
      ledger_version = ledger_version + 1
  WHERE core_account_id = $2
    AND ledger_version = $expected_version
    AND status <> 'frozen'
  RETURNING ...;
  ```
  Fail with `409 Conflict` if `rowcount == 0`.
- **Hot Emergency Stop**: Back `FINOPS_AGENT_EMERGENCY_STOP` with `audit.system_controls(key TEXT PRIMARY KEY, value_bool BOOLEAN)` OR'd with the env var, checked on every `/internal/mcp/write` call for `<1s` hot stop without container restart.

### 5. Idempotency Ledger & Chatwoot Display Masking (`P1-4`)

- Define `audit.mcp_idempotency_ledger` alongside Chatwoot `source_id` reconciliation as the authoritative idempotency boundary for mutating writes and outbound Chatwoot messages.
- Strictly forbid detokenizing raw PII into LLM-generated Chatwoot private notes; render either `PII:<TYPE>_<N>` tokens or deterministic masked formats (`6222****3453`, `138****8000`) computed strictly from structured vault metadata.
