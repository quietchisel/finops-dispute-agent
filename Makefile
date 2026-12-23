.PHONY: help sync lint format typecheck test eval check up up-observability down clean

UV ?= uv
COMPOSE ?= docker compose
COMPOSE_FILE ?= infra/docker-compose.yml
ENV_FILE ?= .env

help:
	@echo "finops-dispute-agent targets:"
	@echo "  make sync              Install all Python dependencies via uv"
	@echo "  make lint              Run ruff lint and format checks"
	@echo "  make format            Auto-format code with ruff"
	@echo "  make typecheck         Run strict pyright type checks"
	@echo "  make test              Run unit and integration tests via pytest"
	@echo "  make eval              Run golden-set and red-team compliance evals"
	@echo "  make check             Run lint + typecheck + test"
	@echo "  make up                Start local Chatwoot + PG16 + Agent stack"
	@echo "  make up-observability  Start stack with optional self-hosted Langfuse profile"
	@echo "  make down              Stop and remove local Compose containers"
	@echo "  make clean             Remove local caches and build artifacts"

sync:
	$(UV) sync --all-groups

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff check --fix .
	$(UV) run ruff format .

typecheck:
	$(UV) run pyright

test:
	$(UV) run pytest -v

eval:
	$(UV) run pytest -v -m "eval or redteam" evals/

check: lint typecheck test

up:
	$(COMPOSE) -f $(COMPOSE_FILE) --env-file $(ENV_FILE) up -d --build

up-observability:
	$(COMPOSE) -f $(COMPOSE_FILE) --env-file $(ENV_FILE) --profile observability up -d --build

down:
	$(COMPOSE) -f $(COMPOSE_FILE) --env-file $(ENV_FILE) down

clean:
	$(UV) run python -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in map(pathlib.Path, ['.pytest_cache', '.ruff_cache', '.mypy_cache', 'htmlcov', 'dist', 'build'])]"
