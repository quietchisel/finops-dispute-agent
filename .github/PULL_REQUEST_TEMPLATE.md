## Why

<!-- Explain the problem, compliance requirement, or ADR constraint motivating this change. Link related issues or ADRs. -->

- Motivation:
- Related ADR / Issue:

## Changes

<!-- Summarize concrete code, schema, configuration, or documentation changes by module boundary. -->

-
-

## Trade-offs & Risks

<!-- Document architectural trade-offs, failure modes (fail-closed behavior), memory/latency impact, and rollback steps. -->

- Trade-offs:
- Risks & Mitigations:
- Rollback Plan:

## Verification

<!-- Provide reproducible evidence that all quality, security, and compliance gates pass. -->

- [ ] `make lint` (`ruff check` + `ruff format --check`) passes
- [ ] `make typecheck` (`pyright` strict mode) passes
- [ ] `make test` (unit & PG16 + pgvector integration tests) passes
- [ ] Architectural boundaries in `AGENTS.md` and `docs/adr/` preserved (no direct DB access from graph nodes, no shared Chatwoot Redis, no raw PII in state/traces)
- [ ] If touching HITL / write tools: verified zero side effects before `interrupt()`, anti-TOCTOU re-check, idempotency ledger, and Manifest SHA-256 lock
- [ ] If touching prompts / schemas: verified static-prefix ordering and cache-hit stability

```text
# Paste concise verification output or test summary here
```
