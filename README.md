# finops-dispute-agent

> **Status: Work in Progress / Architecture Frozen**  
> Engineering foundation and core ADRs are frozen (`PR-0`). Runtime modules are being delivered incrementally under strict CI, compliance, and deterministic testing gates.

[English](README.md) | [简体中文](README.zh-CN.md)

Enterprise financial operations dispute-resolution agent built on **LangGraph 1.3.5**, **PostgreSQL 16 + pgvector**, **MCP v2.4 (Streamable HTTP)**, and **Chatwoot v4.21.0-ce**. Designed for internal banking/fintech dispute specialists with deterministic human-in-the-loop (HITL) risk controls, zero-trust tool isolation, and end-to-end auditability.

---

## System Architecture

```mermaid
flowchart LR
    CW["Chatwoot v4.21.0-ce\n(Webhook & Private Notes)"] -->|HMAC Webhook <200ms| API["FastAPI Ingress\n& Approval REST"]
    API -->|Atomic Tx| PG_AUDIT[("PG16: audit schema\nagent_jobs / pii_vault\ntool_artifacts / idempotency")]
    CW_REDIS[("Chatwoot Redis 7.4\n(Isolated, Not Shared)")] --- CW

    PG_AUDIT -->|SKIP LOCKED + Conv Lock\n+ fencing_epoch| WORKER["Agent Worker\n(Non-Root Read-Only)"]
    WORKER -->|Pre-State PII Redaction| LG["LangGraph 1.3.5 Main Graph\n(AsyncPostgresSaver 3.3.0)"]
    LG <-->|Checkpoints| PG_LG[("PG16: langgraph schema")]
    LG -->|Read-Only Subgraph\nrecursion_limit=6| MCP_R["MCP Gateway\n/internal/mcp/read"]
    LG -->|HITL Gate -> interrupt\nAnti-TOCTOU Re-check| MCP_W["MCP Gateway\n/internal/mcp/write"]

    MCP_R -->|Pre-filter ACL + RRF\nhnsw.iterative_scan| PG_RAG[("PG16: rag schema\npolicy_chunks")]
    MCP_R -->|CoreBankingAdapter| PG_CORE[("PG16: mock_core schema")]
    MCP_W -->|CoreBankingAdapter\n+ Idempotency Ledger| PG_CORE
    MCP_W -->|Service User Bearer\n+ source_id Reconcile| CW

    LG -->|OpenAI-Compatible\nImplicit Prefix Cache| LLM["Primary: DeepSeek-V4.1-Flash\nFallback: Qwen4-Max"]
    MCP_R -->|Cloud API Only| EMB["Cloud Embedding & Rerank"]
    LG -->|OTel + mask_otel_spans| LF["Langfuse v5.3\n(Cloud or Self-Hosted)"]
```

---

## Four-Schema Data Boundary (Single PG16 Instance)

A single `pgvector/pgvector:0.8.7-pg16` instance hosts two isolated databases with least-privilege roles: `chatwoot_production` (`chatwoot_app`) and `finops_agent` (`agent_app`, explicitly denied access to Chatwoot's database). The agent never shares Chatwoot's Redis instance; all queueing, conversation locking, idempotency, and encrypted PII live transactionally inside `finops_agent`:

| Schema | Primary Tables / State | Access Path & Constraints |
| :--- | :--- | :--- |
| `langgraph` | LangGraph checkpoints & thread metadata | Accessed solely by `AsyncPostgresSaver 3.3.0`; state stores pointers and redacted tokens, never raw PII |
| `rag` | `policy_chunks` (`vector`, `jieba` tokens, `pg_trgm`, `clearance_level`) | Read-only via `/internal/mcp/read`; enforces pre-filter ACL and `SET LOCAL hnsw.iterative_scan = relaxed_order;` |
| `audit` | `agent_jobs`, `audit_events`, `pii_vault` (Fernet), `tool_artifacts`, `mcp_idempotency_ledger` | Synchronous transactional writes; conversation serialization via partial unique index / advisory lock + `fencing_epoch` |
| `mock_core` | Simulated core banking accounts, ledgers, dispute records | Accessed strictly through `CoreBankingAdapter` inside the MCP gateway; zero direct access from LangGraph nodes |

See [ADR-0001](docs/adr/0001-single-pg16-four-schema-isolation.md) for full rationale.

---

## Deterministic L1–L3 Approval Matrix

High-risk financial operations are governed by deterministic Python policy rules aligned with the verified regulatory mandate domains of NFRA Jinfa `[2026]` No. 8 (银行业保险业人工智能安全开发应用指导意见), TC260-PG-20266A, OWASP Agentic Security (`ASI01`–`ASI10`), and GB 45438-2025 AI content labeling:

| Tier | Deterministic Trigger Conditions | Execution Path | Mandatory Safeguards |
| :--- | :--- | :--- | :--- |
| **L1** | Read-only investigation, policy citation, internal Private Note draft, or routine adjustment within `HITL_L1_MAX_AMOUNT_CENTS` and normal frequency | Automated execution with full audit record | Pre-state PII redaction, mandatory `chunk_id` grounding (`FIN-OUT-04`), GB 45438-2025 explicit + metadata AI labeling |
| **L2** | Monetary adjustment in `(L1_MAX, L2_MAX]`, policy exception, or single-policy warning | Pauses at zero-side-effect `hitl_approval_gate` (`interrupt()`) for single-operator approval | Upstream `proposal_hash` persistence, live anti-TOCTOU re-check before write, 24h fail-closed expiration, stripped-cot semantic verifier (5–8s timeout, fail-closed) |
| **L3** | Payout above `HITL_L2_MAX_AMOUNT_CENTS`, split-transaction / structuring pattern, `consecutive_policy_denials >= 3`, or frozen-account override | Pauses at `hitl_approval_gate` for mandatory dual-control (four-eyes) approval | All L2 safeguards + dual distinct operator signatures, `mcp_idempotency_ledger` + `source_id` reconciliation, `FINOPS_AGENT_EMERGENCY_STOP` kill switch |

See [ADR-0003](docs/adr/0003-deterministic-l1-l3-hitl-and-anti-toctou.md) for state-machine and anti-TOCTOU specifications.

---

## Honest Non-Goals

To keep operational risk, memory footprint (≤ 3.65 GB local WSL2 budget), and regulatory auditability strictly bounded, the following capabilities are **explicitly out of scope**:

1. **No Speculative Streaming Tool Execution**: Tools never fire mid-token before message completion and policy verification; read tools run under bounded concurrency while write tools serialize strictly behind the idempotency ledger.
2. **No Free-Form Multi-Agent Swarms**: Topology is fixed to one main LangGraph state machine plus one read-only retrieval subgraph to guarantee a deterministic regulatory audit chain.
3. **No Cross-Case Auto-Memory or Background Consolidation**: Automated cross-ticket memory risks multi-tenant data leakage and turning one-off exceptions into unauthorized policy. Knowledge updates follow offline human review and versioned ingestion into `rag.policy_chunks`.
4. **No Probabilistic Approval Classifiers or Permanent Allow-Rules**: Fund release decisions never rely on LLM classifiers, and single-case human approvals are never persisted as permanent auto-approve policies.
5. **No OS Sandbox Pools, Shell/File Tools, or Local Model Weights**: The agent exposes only strongly typed business MCP tools (zero shell/filesystem/arbitrary URL access), runs in a non-root read-only container, and delegates all LLM, embedding, and reranking inference to compliant cloud APIs.
6. **No Foundation Model Pretraining Governance**: As an internal enterprise application consuming commercial APIs, foundation model pretraining corpus compliance is outside scope.

---

## Architecture Decision Records

| ADR | Topic |
| :--- | :--- |
| [0001](docs/adr/0001-single-pg16-four-schema-isolation.md) | Single PG16 four-schema isolation, no shared Redis, and `audit.agent_jobs` conversation serialization |
| [0002](docs/adr/0002-dual-mcp-gateway-and-credential-isolation.md) | Dual MCP gateway (`/internal/mcp/read` vs `/write`), Manifest SHA-256 lock, `X-FinOps-Context` HMAC anti-IDOR, and `CoreBankingAdapter` |
| [0003](docs/adr/0003-deterministic-l1-l3-hitl-and-anti-toctou.md) | Deterministic L1–L3 HITL approval matrix, zero-side-effect `interrupt()`, and anti-TOCTOU re-verification |
| [0004](docs/adr/0004-context-pointerization-and-cache-boundary.md) | Large-output pointerization (`audit.tool_artifacts`), immutable `verified_ledger`, and implicit prefix cache boundary |

---

## Development Quickstart

Requires **Python 3.12**, **uv**, and **Docker** (for PostgreSQL 16 + pgvector and Chatwoot).

```bash
cp .env.example .env
uv sync --all-groups
make lint
make typecheck
make test
```

See [AGENTS.md](AGENTS.md) for repository boundaries and [Makefile](Makefile) for all automation targets.

## License

Released under the [MIT License](LICENSE).
