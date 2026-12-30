"""Langfuse v5 client initialization, per-session CallbackHandler, and metadata validation."""

from __future__ import annotations

import atexit
import importlib
import json
import logging
import math
import threading
from collections.abc import Mapping, Sequence
from typing import Any, Final, cast

from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from langfuse.types import TraceContext

from finops_agent.config import Settings, is_production_env
from finops_agent.observability.masking import build_langfuse_mask_fn, build_mask_otel_spans_fn
from finops_agent.privacy.redactor import PIIRedactor

logger = logging.getLogger(__name__)

MAX_LANGFUSE_METADATA_VALUE_CHARS: Final[int] = 200
_RESERVED_KEYS: Final[frozenset[str]] = frozenset(
    {
        "langfuse_session_id",
        "langfuse_user_id",
        "langfuse_tags",
        "langfuse_trace_name",
        "langfuse_prompt",
    }
)


def _assert_no_unmasked_global_singleton() -> None:
    rm_module = importlib.import_module("langfuse._client.resource_manager")
    rm_cls: object = getattr(rm_module, "LangfuseResourceManager", None)
    instances_obj: object = getattr(rm_cls, "_instances", None)
    if not isinstance(instances_obj, Mapping):
        return
    for existing_pk, existing_res in cast(Mapping[Any, Any], instances_obj).items():
        if getattr(existing_res, "mask_otel_spans", None) is None:
            raise RuntimeError(
                "An active Langfuse singleton already exists without mask_otel_spans "
                f"(public_key={existing_pk!r}); refusing to share the global TracerProvider."
            )


def init_langfuse_client(
    settings: Settings,
    redactor: PIIRedactor | None = None,
    *,
    tracing_enabled: bool = True,
    span_exporter: Any | None = None,
) -> Langfuse | None:
    """Initialize a Langfuse v5 client with verified dual-layer PII masking hooks."""
    if is_production_env(settings.app_env) and not settings.langfuse_mask_otel_spans:
        raise ValueError(
            "langfuse_mask_otel_spans must be True when app_env is 'production' or 'prod'."
        )
    if not settings.langfuse_enabled:
        return None

    public_key = settings.langfuse_public_key.strip()
    secret_key = settings.langfuse_secret_key.get_secret_value().strip()
    if not public_key or not secret_key:
        raise ValueError(
            "langfuse_public_key and langfuse_secret_key are required when langfuse_enabled=True."
        )

    if settings.langfuse_mask_otel_spans:
        _assert_no_unmasked_global_singleton()

    resolved = redactor if redactor is not None else PIIRedactor()
    sdk_mask = build_langfuse_mask_fn(resolved)
    otel_mask = build_mask_otel_spans_fn(resolved) if settings.langfuse_mask_otel_spans else None
    client = Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        base_url=settings.langfuse_host.strip(),
        environment=settings.app_env.strip().lower(),
        mask=sdk_mask,
        mask_otel_spans=otel_mask,
        tracing_enabled=tracing_enabled,
        span_exporter=span_exporter,
    )

    resources: object = getattr(client, "_resources", None)
    if resources is None:
        raise RuntimeError("Langfuse client initialized without an active resource manager.")
    if settings.langfuse_mask_otel_spans:
        if getattr(resources, "mask_otel_spans", None) is not otel_mask:
            raise RuntimeError(
                "Langfuse singleton already existed without the expected mask_otel_spans hook."
            )
        if getattr(resources, "mask", None) is not sdk_mask:
            raise RuntimeError(
                "Langfuse singleton already existed without the expected SDK mask hook."
            )
        _assert_no_unmasked_global_singleton()
    return client


def _unregister_langfuse_atexit(client: Any) -> None:
    """Unregister Langfuse's synchronous atexit shutdown handler if present."""
    resources: object = getattr(client, "_resources", None)
    if resources is None:
        return
    shutdown_hook: object = getattr(resources, "shutdown", None)
    if callable(shutdown_hook):
        atexit.unregister(shutdown_hook)


def _deregister_langfuse_resources(client: Any) -> None:
    """Remove a shut-down client's resource manager from Langfuse's singleton registry."""
    resources: object = getattr(client, "_resources", None)
    if resources is None:
        return
    instances_obj: object = getattr(type(resources), "_instances", None)
    if not isinstance(instances_obj, dict):
        return
    instances = cast(dict[Any, Any], instances_obj)

    def _remove() -> None:
        raw_pk: object = getattr(resources, "public_key", None)
        if raw_pk is not None and instances.get(raw_pk) is resources:
            instances.pop(raw_pk, None)
            return
        for key, value in list(instances.items()):
            if value is resources:
                instances.pop(key, None)

    lock: object = getattr(type(resources), "_lock", None)
    if lock is not None and hasattr(lock, "__enter__") and hasattr(lock, "__exit__"):
        with cast(Any, lock):
            _remove()
    else:
        _remove()


def shutdown_langfuse_client(
    client: Any | None,
    *,
    timeout_seconds: float = 3.0,
) -> bool:
    """Flush and shut down a Langfuse client within a hard timeout without hanging exit."""
    if isinstance(timeout_seconds, bool) or not math.isfinite(float(timeout_seconds)):
        raise ValueError("timeout_seconds must be a finite positive number.")
    effective_timeout = float(timeout_seconds)
    if effective_timeout <= 0.0:
        raise ValueError("timeout_seconds must be positive.")

    if client is None:
        return True

    _unregister_langfuse_atexit(client)
    errors: list[BaseException] = []

    def _run_shutdown() -> None:
        try:
            flush_fn: object = getattr(client, "flush", None)
            if callable(flush_fn):
                flush_fn()
        except Exception as exc:
            errors.append(exc)
        finally:
            try:
                shutdown_fn: object = getattr(client, "shutdown", None)
                if callable(shutdown_fn):
                    shutdown_fn()
            except Exception as exc:
                errors.append(exc)

    worker = threading.Thread(
        target=_run_shutdown,
        name="langfuse-bounded-shutdown",
        daemon=True,
    )
    try:
        worker.start()
        worker.join(timeout=effective_timeout)
    finally:
        _unregister_langfuse_atexit(client)
        _deregister_langfuse_resources(client)

    if worker.is_alive():
        logger.warning(
            "langfuse_shutdown_timeout timeout_seconds=%.2f",
            effective_timeout,
        )
        return False

    if errors:
        logger.warning(
            "langfuse_shutdown_error error_type=%s",
            type(errors[0]).__name__,
        )
        return False

    return True


def create_session_callback_handler(
    client: Langfuse,
    *,
    seed: str,
    require_masking: bool = True,
) -> CallbackHandler:
    """Create a fresh per-session ``CallbackHandler`` with fail-closed resource/masking checks."""
    normalized_seed = seed.strip()
    if not normalized_seed:
        raise ValueError("seed must not be empty when creating a session CallbackHandler.")

    resources: object = getattr(client, "_resources", None)
    if resources is None:
        raise RuntimeError("Langfuse client is missing an active resource manager (_resources).")

    raw_pk: object = getattr(resources, "public_key", None)
    if not isinstance(raw_pk, str) or not raw_pk.strip():
        raise RuntimeError("Langfuse client resource manager is missing a non-empty public_key.")
    public_key = raw_pk.strip()

    if require_masking:
        if not callable(getattr(resources, "mask_otel_spans", None)):
            raise RuntimeError("Langfuse client is missing a callable mask_otel_spans hook.")
        if not callable(getattr(resources, "mask", None)):
            raise RuntimeError("Langfuse client is missing a callable SDK mask hook.")

    trace_id = Langfuse.create_trace_id(seed=normalized_seed)
    trace_context: TraceContext = {"trace_id": trace_id}
    return CallbackHandler(public_key=public_key, trace_context=trace_context)


def _bound_metadata_value(key: str, raw_value: Any, *, max_chars: int, truncate: bool) -> str:
    if raw_value is None:
        raise ValueError(f"Langfuse metadata key {key!r} must not be None.")
    text = (
        raw_value
        if isinstance(raw_value, str)
        else json.dumps(raw_value, ensure_ascii=False, sort_keys=True)
    )
    serialized_len = len(json.dumps(text, ensure_ascii=False))
    if serialized_len <= max_chars:
        return text
    if not truncate:
        raise ValueError(
            f"Langfuse metadata value for {key!r} exceeds {max_chars} JSON-serialized characters "
            f"(got {serialized_len})."
        )
    trimmed = text[: max(0, max_chars - 2)]
    while trimmed and len(json.dumps(trimmed, ensure_ascii=False)) > max_chars:
        trimmed = trimmed[:-1]
    return trimmed


def build_langfuse_trace_metadata(
    *,
    session_id: str,
    user_id: str | None = None,
    tags: Sequence[str] | None = None,
    trace_name: str | None = None,
    extra: Mapping[str, Any] | None = None,
    max_value_chars: int = MAX_LANGFUSE_METADATA_VALUE_CHARS,
    truncate: bool = False,
) -> dict[str, str | list[str]]:
    """Build Langfuse v5 trace metadata enforcing <= 200 JSON-serialized chars per value."""
    if isinstance(max_value_chars, bool) or max_value_chars < 2:
        raise ValueError("max_value_chars must be an integer >= 2.")
    normalized_session = session_id.strip()
    if not normalized_session:
        raise ValueError("session_id must not be empty.")

    metadata: dict[str, str | list[str]] = {
        "langfuse_session_id": _bound_metadata_value(
            "langfuse_session_id", normalized_session, max_chars=max_value_chars, truncate=truncate
        )
    }
    if user_id is not None:
        normalized_user = user_id.strip()
        if not normalized_user:
            raise ValueError("user_id must not be blank when provided.")
        metadata["langfuse_user_id"] = _bound_metadata_value(
            "langfuse_user_id", normalized_user, max_chars=max_value_chars, truncate=truncate
        )
    if trace_name is not None:
        normalized_trace_name = trace_name.strip()
        if not normalized_trace_name:
            raise ValueError("trace_name must not be blank when provided.")
        metadata["langfuse_trace_name"] = _bound_metadata_value(
            "langfuse_trace_name",
            normalized_trace_name,
            max_chars=max_value_chars,
            truncate=truncate,
        )
    if tags is not None:
        if isinstance(tags, (str, bytes, bytearray)):
            raise ValueError("tags must be a sequence of non-empty strings, not a single string.")
        cleaned_tags: list[str] = []
        for raw_tag in tags:
            normalized_tag = raw_tag.strip()
            if not normalized_tag:
                raise ValueError("Each Langfuse tag must be a non-empty string.")
            cleaned_tags.append(
                _bound_metadata_value(
                    "langfuse_tags",
                    normalized_tag,
                    max_chars=max_value_chars,
                    truncate=truncate,
                )
            )
        metadata["langfuse_tags"] = cleaned_tags
    if extra is not None:
        for raw_key, raw_value in extra.items():
            key = raw_key.strip()
            if not key or key in _RESERVED_KEYS:
                raise ValueError(f"Invalid or reserved metadata key: {raw_key!r}.")
            metadata[key] = _bound_metadata_value(
                key, raw_value, max_chars=max_value_chars, truncate=truncate
            )
    return metadata
