# AGENTS.md — finops-dispute-agent Repository Map

Concise architecture map and engineering contract for automated and human contributors.
Authoritative rationale lives in [docs/adr/](docs/adr/); keep this file strictly under 120 lines.

## 1. Repository Layout & Ownership Boundaries

| Path | Responsibility | Strict Boundary |
| :--- | :--- | :--- |
| `src/finops_agent/api/` | FastAPI ingress, Chatwoot webhook verification, approval REST endpoints | Return `< 200ms`; enqueue atomically to `audit.agent_jobs`; no LLM calls in request path |
| `src/finops_agent/worker/` | Dedicated `agent-worker` PG16 job consumer, lease/fencing manager, 24h watchdog | Pure PG16 coordination; never connect to Chatwoot Redis |
| `src/finops_agent/privacy/` | 6-class checksum PII redaction, Fernet `audit.pii_vault`, OTel span masking | Run synchronously before data enters LangGraph state or telemetry |
| `src/finops_agent/rag/` | `rag.policy_chunks` ingestion (`jieba`), ACL pre-filter, hybrid RRF + cloud rerank | Always set `SET LOCAL hnsw.iterative_scan = relaxed_order;`; zero local model weights |
| `src/finops_agent/mcp/` | Dual ASGI `MCPServer` (`/internal/mcp/read`, `/write`), `CoreBankingAdapter` | Sole holder of Chatwoot token and `mock_core` DB access; Pydantic `extra="forbid"` |
| `src/finops_agent/agent/` | LangGraph 1.3.5 main graph (`src/finops_agent/agent/graph.py`, bounded `investigate` node), deterministic L1–L3 policy, HITL proposals | Zero direct `mock_core` access; `hitl_approval_gate` has zero side effects prior to `interrupt()` |
| `src/finops_agent/agent/guardrails.py` | Post-generation compliance checks (`FIN-OUT-01`..`05`), GB 45438-2025 labeling | Deterministic Python enforcement synchronously; LLM judge in offline `evals/` |
| `src/finops_agent/db/` | Idempotent SQL migration runner, fenced PG16 checkpointer | Admin-only migrations; verify job lease and fencing epoch on every checkpoint write |
| `src/finops_agent/llm/` | Primary-to-fallback LLM router and implicit prefix-cache helpers | Static prompt prefix first; never send `cache_control` to DeepSeek/DashScope |
| `src/finops_agent/observability/` | Langfuse v5 client wiring and synchronous dual-layer PII/credential masking | Keep `langfuse` `mask_otel_spans` enabled; zero plaintext PII in telemetry |
| `docs/adr/` | Frozen architectural decisions (`0001`–`0004`) | Update or supersede ADRs before altering frozen boundaries |
| `tests/` & `evals/` | Unit, integration, schema-snapshot, red-team (`RT-01`..`RT-10`), and golden-set evaluation suites | Must pass against real `pgvector/pgvector:0.8.7-pg16` |
| `infra/` | Compose stack, `Dockerfile`, PG16 init script, and SQL migrations | Non-root container (`USER finops:10001`) with `read_only: true` rootfs |

## 2. Hard Architectural Prohibitions

1. **Database & Cache Isolation**: Single PG16 instance (`pgvector/pgvector:0.8.7-pg16`), two DBs (`chatwoot_production` vs `finops_agent`). Role `agent_app` MUST NOT connect to `chatwoot_production`. NEVER share Chatwoot's Redis (`redis:7.4-alpine`).
2. **No Direct Core DB Access from Graph**: LangGraph nodes MUST call MCP endpoints only. All `mock_core` reads/writes go exclusively through `CoreBankingAdapter` inside `src/finops_agent/mcp/`.
3. **Read/Write Gateway Separation**: Never rely on external `readOnlyHint`. Enforce read vs write strictly via `/internal/mcp/read` vs `/internal/mcp/write`, internal bind only (reject forwarded headers), with CI manifest schema-snapshot verification.
4. **Anti-IDOR Context Binding**: Strip LLM-supplied tenant/conversation IDs; inject `conversation_id`, role, and clearance strictly from HMAC-verified `X-FinOps-Context` headers.
5. **Zero Plaintext PII in State/Logs**: Redact all inbound messages and MCP tool responses into `audit.pii_vault` before writing LangGraph state; keep `langfuse` `mask_otel_spans` enabled.
6. **Zero-Side-Effect `interrupt()` & Anti-TOCTOU**: `hitl_approval_gate` MUST NOT perform DB writes or HTTP calls before `interrupt()`. Persist `proposal_hash` upstream; re-verify live account state and `ledger_version` before executing any write.
7. **No LLM Financial Summarization**: Store transaction IDs, `Decimal` amounts, account status, and cited `chunk_id`s in deterministic `verified_ledger`; never let LLM summaries overwrite ledger facts.
8. **No Local ML Weights & No Disk Artifacts**: Embedding/rerank calls are 100% cloud API. Enforce MCP pagination limits and 10K-char truncation (`truncated: true`); no disk artifacts or `audit.tool_artifacts`.
9. **Implicit Prefix Cache Discipline**: Static prompt + sorted cached tool schemas first; frozen `YYYY-MM-DD` header; append dynamic data at tail. Never send Anthropic-specific `cache_control` headers to DeepSeek/DashScope.
10. **Strict Non-Resetting Circuit Breakers**: Never reset `structured_retries` or `consecutive_policy_denials` on validation/approval retries. Keep `recursion_limit=24` (per-stage caps below it) and respect `FINOPS_AGENT_EMERGENCY_STOP` (env OR `audit.system_controls`).
11. **Minimal Topology**: Only one main LangGraph state machine with a bounded `investigate` node (`/internal/mcp/read` only). No shell/filesystem/arbitrary-URL tools, no cross-case auto-memory, no probabilistic payout classifiers.

## 3. Verification Commands

Run locally via `make` (or invoke the identical `uv run` / `docker compose` recipes directly on macOS, Linux, or Windows PowerShell):

```bash
make lint          # ruff check + ruff format --check
make typecheck     # pyright (strict mode)
make test          # pytest against PG16 + pgvector
make eval          # golden-set & red-team compliance evaluation
make check         # lint + typecheck + test
make up            # start local Compose stack (Chatwoot + PG16 + Agent)
make down          # stop local Compose stack
```

## 4. Architecture Decision Records (ADRs)

- [ADR-0001](docs/adr/0001-single-pg16-four-schema-isolation.md) — Single PG16 instance, four-schema isolation, no shared Redis, and `audit.agent_jobs` conversation serialization.
- [ADR-0002](docs/adr/0002-dual-mcp-gateway-and-credential-isolation.md) — Dual MCP gateway (`/read` vs `/write`), isolated `agent-worker`, CI manifest snapshot test, `X-FinOps-Context` HMAC anti-IDOR, and `CoreBankingAdapter`.
- [ADR-0003](docs/adr/0003-deterministic-l1-l3-hitl-and-anti-toctou.md) — Deterministic L1–L3 HITL matrix, zero-side-effect `interrupt()`, proposal hashing, and anti-TOCTOU re-verification.
- [ADR-0004](docs/adr/0004-context-pointerization-and-cache-boundary.md) — Pagination/10K truncation guard, immutable `verified_ledger`, simplified implicit prefix cache boundary, and Langfuse PII masking.
