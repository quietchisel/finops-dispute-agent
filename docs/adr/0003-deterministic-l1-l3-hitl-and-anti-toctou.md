# ADR-0003: Deterministic L1–L3 HITL Approval Matrix, Zero-Side-Effect `interrupt()`, and Anti-TOCTOU

- **Status**: Accepted (Frozen)
- **Date**: 2026-12-19
- **Regulatory Alignment**: Verified mandate domains of NFRA Jinfa `[2026]` No. 8 (`金发〔2026〕8号`, without fabricating unverified article numbers), TC260-PG-20266A, OWASP `ASI08`/`ASI10`, GB 45438-2025

## Context

Automated financial dispute resolution must guarantee that high-risk fund movements remain under human final authority, never double-execute upon workflow resume, and never act on stale account state after an approval wait window. Probabilistic LLM classifiers and speculative streaming tool execution introduce unacceptable false-negative and duplicate-payout risks.

## Decision

### 1. Deterministic L1–L3 Risk Tiering Matrix

Risk classification is implemented **100% in deterministic Python**—never delegated to an LLM classifier, and single-case human approvals are never persisted as permanent auto-allow rules:

| Tier | Deterministic Conditions | Approval Requirement |
| :--- | :--- | :--- |
| **L1** | Read-only lookup, Private Note draft, or routine adjustment `<= HITL_L1_MAX_AMOUNT_CENTS` within daily frequency limits | Automated execution with full `audit.audit_events` trail |
| **L2** | Adjustment in `(L1_MAX, L2_MAX]`, policy exception, or single compliance warning | Mandatory single-operator approval via HITL gate |
| **L3** | Payout `> L2_MAX`, structuring/split-transaction pattern across rolling 24h window, `consecutive_policy_denials >= 3`, or frozen-account override | Mandatory dual-control (four-eyes) approval by two distinct operators |

### 2. Zero-Side-Effect LangGraph `interrupt()` Node

Because LangGraph replays the interrupted node from its entry point upon `Command(resume=...)`:

- **`prepare_proposal` (Upstream Node)**: Computes deterministic tiering, builds an HMAC-SHA256 `proposal_hash` over `(dispute_id, account_id, amount_cents, ledger_version)`, and persists the pending proposal to `audit` *before* transitioning.
- **`hitl_approval_gate` (Pure Pause Node)**: Performs **zero database writes, zero HTTP calls, and zero external side effects** prior to calling `interrupt(proposal_summary)`.

### 3. Proposal Integrity & Anti-TOCTOU Real-Time Re-Verification

Approval waits can span hours, during which an account may be frozen or modified out-of-band:

1. Upon `Command(resume=...)`, the post-approval execution node verifies operator signatures, `proposal_hash`, and `FINOPS_AGENT_EMERGENCY_STOP`.
2. Immediately before calling `/internal/mcp/write`, it re-queries live account freeze status, balance, and `ledger_version` through `CoreBankingAdapter`.
3. Any state drift, hash mismatch, or expiration beyond **24 hours** (enforced by a background PG watchdog) fails closed, cancels execution, and logs an audit event.

### 4. Bounded Loops & Post-Generation Guardrails

- **Non-Resetting Circuit Breakers**: `DisputeState` tracks `compact_failures >= 3` (halt compaction), `structured_retries >= 3` (fallback to `Qwen4-Max` or human escalation), and `consecutive_policy_denials >= 3` (force L3 escalation). Counters MUST NOT reset on validation or approval rejections.
- **Hard Execution Caps**: Main graph `recursion_limit=12`; read-only retrieval subgraph `recursion_limit=6` with 30s timeout.
- **Output Guardrails**: Deterministic Python rules enforce `FIN-OUT-01`..`05` (anti-guarantee, anti-discrimination, mandatory `chunk_id` citations, GB 45438-2025 explicit text and `content_attributes` AI labeling). L2/L3 drafts run one stateless stripped-CoT semantic verifier (`PASS`/`FAIL`, 5–8s hard timeout, fail-closed to human review).

## Consequences

- **Positive**: Eliminates duplicate payouts on resume replay, prevents TOCTOU race conditions during approval delays, and satisfies human-final-decision regulatory mandates.
- **Trade-offs**: Adds one synchronous core-banking read immediately before write execution and slight latency for L2/L3 semantic verification—negligible compared to financial loss prevention.

## Amendments (2026-12-25)

Red-team reconciliation and YAGNI simplifications; the original decision above remains preserved as historical context, with superseded clauses explicitly noted below.

### 1. Complete `interrupt()` -> `audit.hitl_proposals` -> `audit.agent_jobs` Resume/Expire Lifecycle (`P0-2`, `P1-6`, `C-01`, `C-02`)

> **Supersedes**: Decision §2 `proposal_hash` key tuple (disambiguating `account_id` vs `core_account_id`) and implicit queue/resume wiring.

- **Key Disambiguation in `proposal_hash`**: Explicitly distinguish `account_id` (Chatwoot tenant) from `core_account_id` (opaque bank account surrogate from `mock_core`) inside `proposal_hash`.
- **Proposal & Approval Tables**: Define `audit.hitl_proposals` and `audit.hitl_approvals(proposal_id, operator_id)` with `UNIQUE (proposal_id, operator_id)` enforcing L3 four-eyes distinct-operator control.
- **`audit.agent_jobs` Extensions**:
  - `job_kind IN ('chatwoot_message', 'approval_resume', 'approval_expire')`
  - Nullable `message_id` with partial unique index `WHERE message_id IS NOT NULL` (on `(account_id, message_id, event_type)`)
  - `priority SMALLINT DEFAULT 10` (`0` for `approval_resume` / `approval_expire`)
- **Paused-Thread Policy & Crash Recovery**: Defer `chatwoot_message` dequeue while a `pending` proposal exists for that thread (while still allowing `priority = 0` resume/expire jobs). On post-interrupt crash recovery, perform an `await graph.aget_state(config)` idempotency check before resuming or re-issuing actions.
- **Serialized State Transitions**: Serialize operator approvals and 24h watchdog scans with `SELECT ... FOR UPDATE` on `audit.hitl_proposals`, atomically enqueueing a `priority = 0` resume/expire job only on the exact transition into `approved`, `rejected`, or `expired` so expired threads cleanly reach `END`.

### 2. Circuit Breakers, Topology & YAGNI Simplifications (`P0-3`, `P1-5`, `C-06`, `C-09`, `YAGNI #3`, `YAGNI #4`, `YAGNI #7`)

> **Supersedes**: Decision §3.2 (post-approval LangGraph `CoreBankingAdapter` access), Decision §4 `compact_failures >= 3`, Decision §4 `recursion_limit=12` / retrieval subgraph `recursion_limit=6`, and Decision §4 runtime L2/L3 synchronous semantic verifier.

- **No Direct `CoreBankingAdapter` in Graph Nodes (`P0-3`, `P1-5`, `C-06`)**: Remove direct `CoreBankingAdapter` access from post-approval LangGraph nodes; atomic anti-TOCTOU and HITL verification execute server-side inside `/internal/mcp/write` (see [ADR-0002](0002-dual-mcp-gateway-and-credential-isolation.md)).
- **Raised Recursion Limit (`C-09`)**: Raise main-graph `recursion_limit` to `24`, enforcing explicit per-stage counters (e.g., `max_investigate_turns=4`, `structured_retries=3`) strictly below the safety net.
- **Delete Dead Compaction Breaker (`YAGNI #3`)**: Remove the unused `compact_failures >= 3` counter.
- **Remove Runtime Semantic Verifier (`YAGNI #4`)**: Remove the runtime L2/L3 synchronous LLM semantic verifier. Keep deterministic `FIN-OUT-01`..`05` and GB 45438-2025 checks synchronous; move LLM-as-judge semantic evaluation to offline `evals/`.
- **Fold Retrieval Subgraph (`YAGNI #7`)**: Fold the nested retrieval subgraph into a bounded `investigate` node in the main graph bound exclusively to `/internal/mcp/read` tools. Write tools under `/internal/mcp/write` are never bound to any LLM node.
- `recursion_limit=24` remains the configured runtime value, yielding up to 23 user supersteps before `GraphRecursionError` is raised under locked `langgraph` `1.3.x` step-counting behavior (verified by unit tests).
- Online LLM semantic judge remains intentionally removed; residual soft-promise phrasing risk is mitigated via static system-prompt negative constraints and offline evals, with future adoption of a `<100ms` dedicated classifier + safe template fallback triggered only if L1 auto-payout expands or regulatory rules mandate it.
