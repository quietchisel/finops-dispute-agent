#!/usr/bin/env bash
# Idempotent, re-entrant PG16 initialization script (ADR-0001).
# Wrapped in a subshell so sourcing without +x in /docker-entrypoint-initdb.d/
# never leaks `set -u`, variables, functions, or `exit` into the parent shell.
# Compatible with both local container init and remote CI execution via
# PGHOST/PGPORT/PGUSER/PGPASSWORD.
(
set -euo pipefail

SUPERUSER="${POSTGRES_USER:-${PGUSER:-postgres}}"
CHATWOOT_DB_NAME="${CHATWOOT_DB_NAME:-chatwoot_production}"
CHATWOOT_DB_USER="${CHATWOOT_DB_USER:-chatwoot_app}"
AGENT_DB_NAME="${AGENT_DB_NAME:-finops_agent}"
AGENT_DB_USER="${AGENT_DB_USER:-agent_app}"
MCP_CORE_DB_USER="${MCP_CORE_DB_USER:-mcp_core_app}"

# Password env vars use the POSTGRES_ prefix so the official PG entrypoint
# automatically unsets them via `unset "${!POSTGRES_@}"` before exec'ing postgres.
: "${POSTGRES_CHATWOOT_DB_PASSWORD:?POSTGRES_CHATWOOT_DB_PASSWORD must be set}"
: "${POSTGRES_AGENT_DB_PASSWORD:?POSTGRES_AGENT_DB_PASSWORD must be set}"
: "${POSTGRES_MCP_CORE_DB_PASSWORD:?POSTGRES_MCP_CORE_DB_PASSWORD must be set}"

psql_super() {
  psql -v ON_ERROR_STOP=1 --username "${SUPERUSER}" "$@"
}

echo "[pg-init] Provisioning least-privilege roles..."
psql_super --dbname postgres \
  -v chatwoot_user="${CHATWOOT_DB_USER}" \
  -v chatwoot_pass="${POSTGRES_CHATWOOT_DB_PASSWORD}" \
  -v agent_user="${AGENT_DB_USER}" \
  -v agent_pass="${POSTGRES_AGENT_DB_PASSWORD}" \
  -v mcp_core_user="${MCP_CORE_DB_USER}" \
  -v mcp_core_pass="${POSTGRES_MCP_CORE_DB_PASSWORD}" <<'SQL'
SELECT format(
  'CREATE ROLE %I WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT PASSWORD %L',
  :'chatwoot_user', :'chatwoot_pass'
)
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'chatwoot_user')
\gexec

SELECT format(
  'ALTER ROLE %I WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT PASSWORD %L',
  :'chatwoot_user', :'chatwoot_pass'
)
\gexec

SELECT format(
  'CREATE ROLE %I WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT PASSWORD %L',
  :'agent_user', :'agent_pass'
)
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'agent_user')
\gexec

SELECT format(
  'ALTER ROLE %I WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT PASSWORD %L',
  :'agent_user', :'agent_pass'
)
\gexec

SELECT format(
  'CREATE ROLE %I WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT PASSWORD %L',
  :'mcp_core_user', :'mcp_core_pass'
)
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'mcp_core_user')
\gexec

SELECT format(
  'ALTER ROLE %I WITH LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT PASSWORD %L',
  :'mcp_core_user', :'mcp_core_pass'
)
\gexec
SQL

echo "[pg-init] Provisioning isolated databases (${CHATWOOT_DB_NAME}, ${AGENT_DB_NAME})..."
psql_super --dbname postgres \
  -v superuser="${SUPERUSER}" \
  -v chatwoot_db="${CHATWOOT_DB_NAME}" \
  -v chatwoot_user="${CHATWOOT_DB_USER}" \
  -v agent_db="${AGENT_DB_NAME}" \
  -v agent_user="${AGENT_DB_USER}" \
  -v mcp_core_user="${MCP_CORE_DB_USER}" <<'SQL'
-- Lock down default system databases from unprivileged probing.
REVOKE ALL ON DATABASE postgres FROM PUBLIC;
REVOKE ALL ON DATABASE template1 FROM PUBLIC;

-- Chatwoot owns its own database so Rails migrations can manage its schema.
SELECT format('CREATE DATABASE %I OWNER %I', :'chatwoot_db', :'chatwoot_user')
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = :'chatwoot_db')
\gexec
SELECT format('ALTER DATABASE %I OWNER TO %I', :'chatwoot_db', :'chatwoot_user') \gexec

-- finops_agent is owned strictly by superuser (never agent_app) so agent_app
-- cannot acquire pg_database_owner privileges (CREATE on public, DROP SCHEMA).
SELECT format('CREATE DATABASE %I OWNER %I', :'agent_db', :'superuser')
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = :'agent_db')
\gexec
SELECT format('ALTER DATABASE %I OWNER TO %I', :'agent_db', :'superuser') \gexec

SELECT format('REVOKE ALL ON DATABASE %I FROM PUBLIC', :'chatwoot_db') \gexec
SELECT format('REVOKE ALL ON DATABASE %I FROM %I', :'chatwoot_db', :'agent_user') \gexec
SELECT format('REVOKE ALL ON DATABASE %I FROM %I', :'chatwoot_db', :'mcp_core_user') \gexec
SELECT format('GRANT CONNECT, TEMP ON DATABASE %I TO %I', :'chatwoot_db', :'chatwoot_user') \gexec

SELECT format('REVOKE ALL ON DATABASE %I FROM PUBLIC', :'agent_db') \gexec
SELECT format('REVOKE ALL ON DATABASE %I FROM %I', :'agent_db', :'chatwoot_user') \gexec
SELECT format('GRANT CONNECT, TEMP ON DATABASE %I TO %I', :'agent_db', :'agent_user') \gexec
SELECT format('GRANT CONNECT ON DATABASE %I TO %I', :'agent_db', :'mcp_core_user') \gexec
SQL

echo "[pg-init] Installing extensions in ${CHATWOOT_DB_NAME}..."
psql_super --dbname "${CHATWOOT_DB_NAME}" \
  -v chatwoot_user="${CHATWOOT_DB_USER}" <<'SQL'
CREATE EXTENSION IF NOT EXISTS pg_stat_statements;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;
SELECT format('GRANT USAGE, CREATE ON SCHEMA public TO %I', :'chatwoot_user') \gexec
SQL

echo "[pg-init] Installing extensions and four isolated schemas in ${AGENT_DB_NAME}..."
psql_super --dbname "${AGENT_DB_NAME}" \
  -v superuser="${SUPERUSER}" \
  -v agent_db="${AGENT_DB_NAME}" \
  -v agent_user="${AGENT_DB_USER}" \
  -v mcp_core_user="${MCP_CORE_DB_USER}" <<'SQL'
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- Explicitly strip CREATE on public from PUBLIC and all application roles.
SELECT format(
  'REVOKE CREATE ON SCHEMA public FROM PUBLIC, %I, %I',
  :'agent_user', :'mcp_core_user'
) \gexec

-- All four ADR-0001 schemas are owned by superuser (not application roles).
SELECT format('CREATE SCHEMA IF NOT EXISTS langgraph AUTHORIZATION %I', :'superuser') \gexec
SELECT format('CREATE SCHEMA IF NOT EXISTS rag AUTHORIZATION %I', :'superuser') \gexec
SELECT format('CREATE SCHEMA IF NOT EXISTS audit AUTHORIZATION %I', :'superuser') \gexec
SELECT format('CREATE SCHEMA IF NOT EXISTS mock_core AUTHORIZATION %I', :'superuser') \gexec

SELECT format('ALTER SCHEMA langgraph OWNER TO %I', :'superuser') \gexec
SELECT format('ALTER SCHEMA rag OWNER TO %I', :'superuser') \gexec
SELECT format('ALTER SCHEMA audit OWNER TO %I', :'superuser') \gexec
SELECT format('ALTER SCHEMA mock_core OWNER TO %I', :'superuser') \gexec

-- Least-privilege schema grants:
--   - agent_app: USAGE only on langgraph, rag, audit (no DDL/write grants here;
--     table-level DML and LangGraph checkpoint setup are provisioned by migrations).
--     Explicitly denied all access to mock_core.
--   - mcp_core_app: USAGE only on mock_core (sole CoreBankingAdapter role).
REVOKE ALL ON SCHEMA langgraph, rag, audit, mock_core FROM PUBLIC;
SELECT format('REVOKE ALL ON SCHEMA mock_core FROM %I', :'agent_user') \gexec
SELECT format('REVOKE ALL ON SCHEMA langgraph, rag, audit FROM %I', :'mcp_core_user') \gexec

SELECT format('GRANT USAGE ON SCHEMA langgraph, rag, audit TO %I', :'agent_user') \gexec
SELECT format('GRANT USAGE ON SCHEMA mock_core TO %I', :'mcp_core_user') \gexec

SELECT format(
  'ALTER ROLE %I IN DATABASE %I SET search_path TO langgraph, rag, audit',
  :'agent_user', :'agent_db'
) \gexec
SELECT format(
  'ALTER ROLE %I IN DATABASE %I SET search_path TO mock_core',
  :'mcp_core_user', :'agent_db'
) \gexec
SQL

echo "[pg-init] Initialization complete."
)
