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
