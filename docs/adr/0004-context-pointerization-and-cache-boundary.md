# ADR-0004: Context Pointerization, Immutable Ledger, and Implicit Prefix Cache Boundary

- **Status**: Accepted (Frozen)
- **Date**: 2026-12-19
- **Decisions**: `DEC-01`, `DEC-05`, `DEC-06`

## Context

Long transaction histories and multi-chunk RAG outputs bloat LangGraph PostgreSQL checkpoints (WAL write amplification), degrade LLM reasoning, and—if retroactively mutated—destroy provider prefix caches. Conversely, allowing LLMs to summarize raw financial figures risks hallucinated transaction IDs or rounded monetary amounts.

## Decision

### 1. Large-Output Pointerization into `audit.tool_artifacts` & Freeze-on-Pass

Every MCP tool wrapper enforces three deterministic rules:

1. **Empty-Output Placeholder**: Empty responses emit `f"({tool_name} completed with no output)"` to prevent malformed tool-result sequences.
2. **PG16 Artifact Offloading**: Any single tool result exceeding **10,000 characters** (or cumulative turn output exceeding **32,000 characters**) is idempotently persisted to `audit.tool_artifacts(artifact_id, thread_id, tool_call_id UNIQUE, payload, sha256)`—never local disk (`read_only: true` rootfs and multi-replica safety). The message history receives only a `<persisted-output>` pointer handle plus a **1.5 KB newline-aligned preview**, inspectable on demand via read-only `query_artifact(artifact_id, keyword, offset)`.
3. **Freeze-on-Pass**: When a tool output stays inline in message history, `artifact_decisions[tool_call_id]` is permanently recorded as `None`. Subsequent turns MUST NEVER retroactively truncate previously passed messages, preserving both checkpoint stability and prompt cache prefixes.

### 2. Immutable `verified_ledger` & Phase Context Reset

- Maintain a strongly typed `verified_ledger` in `DisputeState` storing transaction IDs, `Decimal`-string exact amounts, account states, and cited `chunk_id`s. It is populated **exclusively by deterministic tool-wrapper code** and is never mutated or summarized by an LLM.
- Before every `llm_node` invocation, run `repair_orphan_tool_calls()` to patch any orphaned `tool_calls` left by interrupts or retries, preventing permanent `400` API errors on resume.
- When transitioning from investigation to adjudication, execute a clean **Phase Context Reset**: discard exploratory tool chatter and deterministically re-inject the serialized `verified_ledger` JSON.

### 3. Implicit Prefix Cache Byte-Lock & Cold-Start Exempt Alerting

Primary routing uses `DeepSeek-V4.1-Flash` with DashScope `Qwen4-Max` fallback via the OpenAI-compatible protocol (`DEC-06`; cloud-only embedding/rerank per `DEC-05`). Both providers use **implicit prefix caching**:

- **Strict Static-Before-Dynamic Layout**: Place static system instructions and alphabetically sorted, process-cached tool JSON Schemas first; freeze per-session ticket headers using date-only `YYYY-MM-DD` (never seconds); append dynamic RAG chunks and approval feedback strictly at the tail.
- **No Proprietary Cache Headers**: Never inject Anthropic-specific `cache_control` or `cache_edits` fields (which trigger `400` errors on DeepSeek/DashScope).
- **Cold-Start Exempt Drift Sentinel**: Pre-call, hash `(system_hash, per_tool_hashes, model)` via `blake2b`. Post-call, compare `prompt_cache_hit_tokens` strictly between consecutive turns of the same `thread_id`. **Skip cold-start turns (`prev_hit == 0`)**; on non-reset drops exceeding **5%** and **≥ 2,000 tokens**, log a field-level diff alert to Langfuse (`langfuse 5.3.0`, with `mask_otel_spans` active).

## Consequences

- **Positive**: Bounds PostgreSQL checkpoint growth, eliminates financial-figure summarization hallucinations, and sustains high implicit prefix-cache hit rates without false cold-start alerts.
- **Trade-offs**: Adds a lightweight `audit.tool_artifacts` table and explicit phase-reset orchestration, keeping prompt complexity minimal while maximizing determinism and FinOps efficiency.

## Amendments (2026-12-25)

Red-team reconciliation and YAGNI simplifications; the original decision above remains preserved as historical context, with superseded clauses explicitly noted below.

### 1. Cut Pointerization & Angle-Bracket Tags (`YAGNI #1`, `P0-4`, `C-10`)

> **Supersedes**: Decision §1 items 2–3 (`audit.tool_artifacts` PG16 offloading, `<persisted-output>` pointer handle, 1.5 KB preview, `query_artifact`, and `artifact_decisions` freeze-on-pass). Decision §1 item 1 (empty-output placeholder) remains in effect.

- **Remove for v1**: Cut `audit.tool_artifacts`, `query_artifact`, freeze-on-pass `artifact_decisions`, and `<persisted-output>` tags, eliminating cross-tenant `tool_call_id` collision risk and angle-bracket policy drift.
- **Replacement**: Enforce strict Pydantic pagination limits on first-party MCP tools (`limit <= 20` transactions, `top_k <= 5` chunks) paired with a deterministic 10K-char truncation guard setting `truncated: true`.

### 2. Simplify Prefix-Cache Governance & Fix Provider Usage Parsing (`YAGNI #2`, `P2-1`)

> **Supersedes**: Decision §3 stateful runtime cold-start-exempt drift sentinel and field-level Langfuse diff alerter. Static-before-dynamic layout, frozen `YYYY-MM-DD` headers, and banning proprietary `cache_control`/`cache_edits` headers remain in effect.

- **Remove**: Drop the stateful runtime prefix-cache drift sentinel (`blake2b` pre-call hash tracker) and field-level Langfuse diff alerter.
- **Retain & Fix**:
  - Keep static-before-dynamic prompt layout, frozen `YYYY-MM-DD` header, and CI byte-identical prefix determinism unit tests.
  - Log `cache_read_tokens` passively, normalized from `usage_metadata.input_token_details.cache_read` with fallback to `response_metadata.token_usage.prompt_cache_hit_tokens`.
  - Treat `(provider, model)` switches as cache reset boundaries.

### 3. Langfuse 5.3.0 Explicit PII Masking Callables (`P2-2`)

> **Refines**: Decision §3 `langfuse 5.3.0` `mask_otel_spans` requirement.

- When `LANGFUSE_MASK_OTEL_SPANS=true`, wire a deterministic `PIIRedactor`-backed `MaskOtelSpansFunction` plus the SDK `mask` callable into `Langfuse.__init__`.
- Fail closed at startup if `LANGFUSE_MASK_OTEL_SPANS` is disabled when `APP_ENV=production`.
