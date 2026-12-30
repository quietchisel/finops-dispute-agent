"""Minimal runtime configuration for the FinOps dispute agent."""

from __future__ import annotations

import math
from typing import Any, Final, Literal, cast

from psycopg.conninfo import make_conninfo
from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict
from pydantic_settings.sources import DotEnvSettingsSource, EnvSettingsSource, InitSettingsSource

PRODUCTION_ENV_NAMES: Final[frozenset[str]] = frozenset({"production", "prod"})


def is_production_env(app_env: str) -> bool:
    """Return ``True`` when ``app_env`` represents a production deployment."""
    return app_env.strip().lower() in PRODUCTION_ENV_NAMES


def _is_blank_setting_value(value: Any) -> bool:
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, SecretStr):
        return not value.get_secret_value().strip()
    return False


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
    worker_concurrency: int = Field(
        default=4,
        ge=1,
        le=64,
        alias="WORKER_CONCURRENCY",
    )
    worker_poll_interval_seconds: float = Field(
        default=0.2,
        gt=0.0,
        le=60.0,
        alias="WORKER_POLL_INTERVAL_SECONDS",
    )
    worker_drain_timeout_seconds: float = Field(
        default=25.0,
        ge=0.0,
        le=300.0,
        alias="WORKER_DRAIN_TIMEOUT_SECONDS",
    )
    worker_watchdog_interval_seconds: float = Field(
        default=60.0,
        gt=0.0,
        le=3600.0,
        alias="WORKER_WATCHDOG_INTERVAL_SECONDS",
    )
    worker_max_attempts: int = Field(
        default=3,
        ge=1,
        le=20,
        alias="WORKER_MAX_ATTEMPTS",
    )
    mcp_internal_base_url: str = Field(
        default="http://127.0.0.1:8000",
        alias="MCP_INTERNAL_BASE_URL",
    )
    mcp_http_timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        le=300.0,
        alias="MCP_HTTP_TIMEOUT_SECONDS",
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
    llm_primary_base_url: str = Field(
        default="https://api.deepseek.com/v1",
        validation_alias=AliasChoices("LLM_PRIMARY_BASE_URL", "PRIMARY_LLM_BASE_URL"),
    )
    llm_primary_model: str = Field(
        default="DeepSeek-V4.1-Flash",
        validation_alias=AliasChoices("LLM_PRIMARY_MODEL", "PRIMARY_LLM_MODEL"),
    )
    llm_primary_api_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices("LLM_PRIMARY_API_KEY", "PRIMARY_LLM_API_KEY"),
    )
    llm_fallback_base_url: str = Field(
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        validation_alias=AliasChoices("LLM_FALLBACK_BASE_URL", "FALLBACK_LLM_BASE_URL"),
    )
    llm_fallback_model: str = Field(
        default="Qwen4-Max",
        validation_alias=AliasChoices("LLM_FALLBACK_MODEL", "FALLBACK_LLM_MODEL"),
    )
    llm_fallback_api_key: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices("LLM_FALLBACK_API_KEY", "FALLBACK_LLM_API_KEY"),
    )
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0, le=300.0, alias="LLM_TIMEOUT_SECONDS")
    llm_max_retries: int = Field(default=2, ge=0, le=5, alias="LLM_MAX_RETRIES")
    langfuse_enabled: bool = Field(default=False, alias="LANGFUSE_ENABLED")
    langfuse_public_key: str = Field(default="", alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr = Field(default=SecretStr(""), alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com",
        validation_alias=AliasChoices("LANGFUSE_HOST", "LANGFUSE_BASE_URL"),
    )
    langfuse_mask_otel_spans: bool = Field(default=True, alias="LANGFUSE_MASK_OTEL_SPANS")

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
        "worker_concurrency",
        "worker_max_attempts",
        "embedding_dimensions",
        "llm_max_retries",
        mode="before",
    )
    @classmethod
    def _reject_bool_for_int(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Boolean values are not allowed for integer configuration fields.")
        return value

    @field_validator(
        "llm_timeout_seconds",
        "worker_poll_interval_seconds",
        "worker_drain_timeout_seconds",
        "worker_watchdog_interval_seconds",
        "mcp_http_timeout_seconds",
        mode="before",
    )
    @classmethod
    def _reject_bool_for_float(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Boolean values are not allowed for float configuration fields.")
        return value

    @field_validator(
        "llm_timeout_seconds",
        "worker_poll_interval_seconds",
        "worker_drain_timeout_seconds",
        "worker_watchdog_interval_seconds",
        "mcp_http_timeout_seconds",
    )
    @classmethod
    def _validate_finite_timeout(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(f"Timeout/interval setting must be finite, got {value!r}.")
        return float(value)

    @classmethod
    def _alias_choice_keys(cls) -> frozenset[str]:
        keys: set[str] = set()
        for field_info in cls.model_fields.values():
            if isinstance(field_info.validation_alias, AliasChoices):
                for choice in field_info.validation_alias.choices:
                    if isinstance(choice, str):
                        keys.add(choice.lower())
        return frozenset(keys)

    def __init__(self, **values: Any) -> None:
        alias_keys = self._alias_choice_keys()
        filtered = {
            key: val
            for key, val in values.items()
            if not (key.lower() in alias_keys and _is_blank_setting_value(val))
        }
        super().__init__(**filtered)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        alias_keys = cls._alias_choice_keys()
        if isinstance(init_settings, InitSettingsSource):
            raw_init_obj: object = getattr(init_settings, "init_kwargs", None)
            if isinstance(raw_init_obj, dict):
                filtered_init = {
                    key: val
                    for key, val in cast(dict[str, Any], raw_init_obj).items()
                    if not (key.lower() in alias_keys and _is_blank_setting_value(val))
                }
                init_settings.init_kwargs = filtered_init
        for source in (env_settings, dotenv_settings):
            if isinstance(source, (EnvSettingsSource, DotEnvSettingsSource)):
                source.env_vars = {
                    key: val
                    for key, val in source.env_vars.items()
                    if not (key.lower() in alias_keys and _is_blank_setting_value(val))
                }
        return (init_settings, env_settings, dotenv_settings, file_secret_settings)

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
        if is_production_env(self.app_env) and not self.langfuse_mask_otel_spans:
            raise ValueError(
                "langfuse_mask_otel_spans must be True when app_env is 'production' or 'prod'."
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
