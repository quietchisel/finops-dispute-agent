#!/usr/bin/env bash
set -euo pipefail

# Idempotent, re-entrant PG16 initialization script (ADR-0001).
# Runs strictly as superuser during container init to provision:
#   - Roles: chatwoot_app, agent_app (non-superuser, least privilege)
#   - Databases: chatwoot_production, finops_agent (cross-DB CONNECT revoked)
#   - Extensions: vector, pg_trgm (superuser-only install)
#   - Schemas in finops_agent: langgraph, rag, audit, mock_core

CHATWOOT_DB_NAME="${CHATWOOT_DB_NAME:-chatwoot_production}"
CHATWOOT_DB_USER="${CHATWOOT_DB_USER:-chatwoot_app}"
AGENT_DB_NAME="${AGENT_DB_NAME:-finops_agent}"
AGENT_DB_USER="${AGENT_DB_USER:-agent_app}"

: "${CHATWOOT_DB_PASSWORD:?CHATWOOT_DB_PASSWORD must be set}"
: "${AGENT_DB_PASSWORD:?AGENT_DB_PASSWORD must be set}"

psql_super() {
  psql -v ON_ERROR_STOP=1 --username "${POSTGRES_USER}" "$@"
}

echo "[pg-init] Provisioning least-privilege roles..."
psql_super --dbname postgres \
  -v chatwoot_user="${CHATWOOT_DB_USER}" \
  -v chatwoot_pass="${CHATWOOT_DB_PASSWORD}" \
  -v agent_user="${AGENT_DB_USER}" \
  -v agent_pass="${AGENT_DB_PASSWORD}" <<'SQL'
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
SQL

echo "[pg-init] Provisioning isolated databases (${CHATWOOT_DB_NAME}, ${AGENT_DB_NAME})..."
psql_super --dbname postgres \
  -v chatwoot_db="${CHATWOOT_DB_NAME}" \
  -v chatwoot_user="${CHATWOOT_DB_USER}" \
  -v agent_db="${AGENT_DB_NAME}" \
  -v agent_user="${AGENT_DB_USER}" <<'SQL'
SELECT format('CREATE DATABASE %I OWNER %I', :'chatwoot_db', :'chatwoot_user')
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = :'chatwoot_db')
\gexec

SELECT format('CREATE DATABASE %I OWNER %I', :'agent_db', :'agent_user')
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = :'agent_db')
\gexec

SELECT format('REVOKE ALL ON DATABASE %I FROM PUBLIC', :'chatwoot_db') \gexec
SELECT format('REVOKE ALL ON DATABASE %I FROM %I', :'chatwoot_db', :'agent_user') \gexec
SELECT format('GRANT CONNECT, TEMP ON DATABASE %I TO %I', :'chatwoot_db', :'chatwoot_user') \gexec

SELECT format('REVOKE ALL ON DATABASE %I FROM PUBLIC', :'agent_db') \gexec
SELECT format('REVOKE ALL ON DATABASE %I FROM %I', :'agent_db', :'chatwoot_user') \gexec
SELECT format('GRANT CONNECT, TEMP ON DATABASE %I TO %I', :'agent_db', :'agent_user') \gexec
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

echo "[pg-init] Installing extensions and four schemas in ${AGENT_DB_NAME}..."
psql_super --dbname "${AGENT_DB_NAME}" \
  -v agent_db="${AGENT_DB_NAME}" \
  -v agent_user="${AGENT_DB_USER}" <<'SQL'
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

REVOKE CREATE ON SCHEMA public FROM PUBLIC;
SELECT format('GRANT USAGE ON SCHEMA public TO %I', :'agent_user') \gexec

SELECT format('CREATE SCHEMA IF NOT EXISTS langgraph AUTHORIZATION %I', :'agent_user') \gexec
SELECT format('CREATE SCHEMA IF NOT EXISTS rag AUTHORIZATION %I', :'agent_user') \gexec
SELECT format('CREATE SCHEMA IF NOT EXISTS audit AUTHORIZATION %I', :'agent_user') \gexec
SELECT format('CREATE SCHEMA IF NOT EXISTS mock_core AUTHORIZATION %I', :'agent_user') \gexec

SELECT format(
  'ALTER ROLE %I IN DATABASE %I SET search_path TO audit, rag, langgraph, mock_core, public',
  :'agent_user', :'agent_db'
) \gexec
SQL

echo "[pg-init] Initialization complete."
