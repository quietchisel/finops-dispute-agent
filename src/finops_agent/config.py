"""Minimal runtime configuration for the FinOps dispute agent."""

from __future__ import annotations

from typing import Any, Literal

from psycopg.conninfo import make_conninfo
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    finops_agent_emergency_stop: bool = Field(
        default=False,
        alias="FINOPS_AGENT_EMERGENCY_STOP",
    )
    database_url: SecretStr = Field(default=SecretStr(""), alias="DATABASE_URL")
    postgres_host: str = Field(default="", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, ge=1, le=65535, alias="POSTGRES_PORT")
    postgres_db: str = Field(default="", alias="POSTGRES_DB")
    postgres_user: str = Field(default="", alias="POSTGRES_USER")
    postgres_password: SecretStr = Field(default=SecretStr(""), alias="POSTGRES_PASSWORD")
    mcp_core_db_user: str = Field(default="mcp_core_app", alias="MCP_CORE_DB_USER")
    mcp_core_db_password: SecretStr = Field(
        default=SecretStr(""),
        alias="MCP_CORE_DB_PASSWORD",
    )
    core_banking_adapter: Literal["mock_core"] = Field(
        default="mock_core",
        alias="CORE_BANKING_ADAPTER",
    )
    mcp_context_hmac_secret: SecretStr | None = Field(
        default=None,
        alias="MCP_CONTEXT_HMAC_SECRET",
    )
    proposal_hmac_secret: SecretStr | None = Field(
        default=None,
        alias="PROPOSAL_HMAC_SECRET",
    )
    db_connect_timeout_seconds: int = Field(
        default=2,
        ge=1,
        le=30,
        alias="DB_CONNECT_TIMEOUT_SECONDS",
    )
    pii_vault_fernet_key: SecretStr | None = Field(
        default=None,
        alias="PII_VAULT_FERNET_KEY",
    )
    pii_vault_ttl_hours: int = Field(
        default=72,
        ge=48,
        le=24 * 30,
        alias="PII_VAULT_TTL_HOURS",
    )
    approval_timeout_hours: int = Field(
        default=24,
        ge=1,
        alias="APPROVAL_TIMEOUT_HOURS",
    )
    hitl_l1_max_amount_cents: int = Field(
        default=50_000,
        ge=0,
        alias="HITL_L1_MAX_AMOUNT_CENTS",
    )
    hitl_l2_max_amount_cents: int = Field(
        default=500_000,
        ge=0,
        alias="HITL_L2_MAX_AMOUNT_CENTS",
    )
    hitl_daily_frequency_limit: int = Field(
        default=3,
        ge=1,
        alias="HITL_DAILY_FREQUENCY_LIMIT",
    )
    hitl_split_window_hours: int = Field(
        default=24,
        ge=1,
        alias="HITL_SPLIT_WINDOW_HOURS",
    )
    tool_output_inline_max_chars: int = Field(
        default=10_000,
        ge=1000,
        alias="TOOL_OUTPUT_INLINE_MAX_CHARS",
    )
    chatwoot_base_url: str = Field(
        default="http://127.0.0.1:3000",
        alias="CHATWOOT_BASE_URL",
    )
    chatwoot_service_token: SecretStr | None = Field(
        default=None,
        alias="CHATWOOT_SERVICE_TOKEN",
    )
    chatwoot_account_id: int | None = Field(
        default=None,
        ge=1,
        alias="CHATWOOT_ACCOUNT_ID",
    )
    chatwoot_webhook_secret: SecretStr | None = Field(
        default=None,
        alias="CHATWOOT_WEBHOOK_SECRET",
    )
    chatwoot_webhook_max_skew_seconds: int = Field(
        default=300,
        ge=1,
        le=3600,
        alias="CHATWOOT_WEBHOOK_MAX_SKEW_SECONDS",
    )
    agent_service_user_id: int | None = Field(
        default=None,
        ge=1,
        alias="AGENT_SERVICE_USER_ID",
    )
    webhook_max_body_bytes: int = Field(
        default=262_144,
        ge=1024,
        le=10_485_760,
        alias="WEBHOOK_MAX_BODY_BYTES",
    )
    worker_lease_seconds: int = Field(
        default=90,
        ge=1,
        le=3600,
        alias="WORKER_LEASE_SECONDS",
    )
    worker_heartbeat_seconds: int = Field(
        default=30,
        ge=1,
        le=1800,
        alias="WORKER_HEARTBEAT_SECONDS",
    )
    pgvector_iterative_scan: Literal["relaxed_order", "strict_order"] = Field(
        default="relaxed_order",
        alias="PGVECTOR_ITERATIVE_SCAN",
    )
    embedding_base_url: str = Field(
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        alias="EMBEDDING_BASE_URL",
    )
    embedding_model: str = Field(
        default="text-embedding-v3",
        alias="EMBEDDING_MODEL",
    )
    embedding_api_key: SecretStr = Field(
        default=SecretStr(""),
        alias="EMBEDDING_API_KEY",
    )
    embedding_dimensions: int = Field(
        default=1024,
        ge=1,
        le=4096,
        alias="EMBEDDING_DIMENSIONS",
    )
    rerank_base_url: str = Field(
        default="https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
        alias="RERANK_BASE_URL",
    )
    rerank_model: str = Field(
        default="gte-rerank-v2",
        alias="RERANK_MODEL",
    )
    rerank_api_key: SecretStr = Field(
        default=SecretStr(""),
        alias="RERANK_API_KEY",
    )
    jieba_cache_file: str = Field(
        default="/tmp/finops_jieba/finops_jieba.cache",  # noqa: S108 - private 0o700 cache subdir
        alias="JIEBA_CACHE_FILE",
    )

    @field_validator("agent_service_user_id", "chatwoot_account_id", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator(
        "postgres_port",
        "db_connect_timeout_seconds",
        "pii_vault_ttl_hours",
        "approval_timeout_hours",
        "hitl_l1_max_amount_cents",
        "hitl_l2_max_amount_cents",
        "hitl_daily_frequency_limit",
        "hitl_split_window_hours",
        "tool_output_inline_max_chars",
        "chatwoot_account_id",
        "chatwoot_webhook_max_skew_seconds",
        "agent_service_user_id",
        "webhook_max_body_bytes",
        "worker_lease_seconds",
        "worker_heartbeat_seconds",
        "embedding_dimensions",
        mode="before",
    )
    @classmethod
    def _reject_bool_for_int(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Boolean values are not allowed for integer configuration fields.")
        return value

    @model_validator(mode="after")
    def _validate_cross_field_invariants(self) -> Settings:
        if self.pii_vault_ttl_hours < self.approval_timeout_hours + 24:
            raise ValueError(
                "pii_vault_ttl_hours must be >= approval_timeout_hours + 24 "
                f"(got pii_vault_ttl_hours={self.pii_vault_ttl_hours}, "
                f"approval_timeout_hours={self.approval_timeout_hours})."
            )
        if self.hitl_l2_max_amount_cents < self.hitl_l1_max_amount_cents:
            raise ValueError(
                "hitl_l2_max_amount_cents must be >= hitl_l1_max_amount_cents "
                f"(got l1={self.hitl_l1_max_amount_cents}, l2={self.hitl_l2_max_amount_cents})."
            )
        return self

    def build_db_conninfo(self) -> str:
        """Return a PostgreSQL conninfo string safely handling special characters in passwords."""
        raw_url = self.database_url.get_secret_value().strip()
        if raw_url:
            return raw_url

        host = self.postgres_host.strip()
        dbname = self.postgres_db.strip()
        user = self.postgres_user.strip()
        if not (host and dbname and user):
            return ""

        return make_conninfo(
            host=host,
            port=self.postgres_port,
            dbname=dbname,
            user=user,
            password=self.postgres_password.get_secret_value(),
            connect_timeout=self.db_connect_timeout_seconds,
        )

    def build_mcp_core_db_conninfo(self) -> str:
        """Return a PostgreSQL conninfo string for the isolated ``mcp_core_app`` role."""
        host = self.postgres_host.strip()
        dbname = self.postgres_db.strip()
        user = self.mcp_core_db_user.strip()
        if not (host and dbname and user):
            return ""

        return make_conninfo(
            host=host,
            port=self.postgres_port,
            dbname=dbname,
            user=user,
            password=self.mcp_core_db_password.get_secret_value(),
            connect_timeout=self.db_connect_timeout_seconds,
        )
