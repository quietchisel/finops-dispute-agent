"""Minimal runtime configuration for the FinOps dispute agent."""

from __future__ import annotations

from psycopg.conninfo import make_conninfo
from pydantic import Field, SecretStr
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
    database_url: SecretStr = Field(default=SecretStr(""), alias="DATABASE_URL")
    postgres_host: str = Field(default="", alias="POSTGRES_HOST")
    postgres_port: int = Field(default=5432, ge=1, le=65535, alias="POSTGRES_PORT")
    postgres_db: str = Field(default="", alias="POSTGRES_DB")
    postgres_user: str = Field(default="", alias="POSTGRES_USER")
    postgres_password: SecretStr = Field(default=SecretStr(""), alias="POSTGRES_PASSWORD")
    db_connect_timeout_seconds: int = Field(
        default=2,
        ge=1,
        le=30,
        alias="DB_CONNECT_TIMEOUT_SECONDS",
    )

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
