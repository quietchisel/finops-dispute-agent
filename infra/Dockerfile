# syntax=docker/dockerfile:1.7
FROM python:3.12-slim AS builder

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:0.12.22 /uv /uvx /bin/

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY README.md LICENSE ./
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable
RUN /app/.venv/bin/python -c "from finops_agent.rag.tokenizer import FinOpsTokenizer; FinOpsTokenizer(cache_file='/app/jieba.cache').preload()" \
    && chmod 0444 /app/jieba.cache

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:${PATH}" \
    JIEBA_CACHE_FILE="/app/jieba.cache"

WORKDIR /app

RUN groupadd --gid 10001 finops \
    && useradd --uid 10001 --gid 10001 --home-dir /app --shell /usr/sbin/nologin --no-create-home finops

# Keep .venv and pre-baked jieba cache owned by root:root (read-only for non-root runtime user).
COPY --from=builder /app/.venv /app/.venv
COPY --from=builder --chmod=0444 /app/jieba.cache /app/jieba.cache

# Bundle SQL migrations read-only (0555 dir / 0444 files) so agent-migrate runs without host bind mounts.
COPY --chmod=0555 infra/postgres/migrations /app/migrations
RUN chmod 0555 /app/migrations && chmod 0444 /app/migrations/*.sql

USER 10001:10001

EXPOSE 8000

CMD ["uvicorn", "--factory", "finops_agent.api.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
