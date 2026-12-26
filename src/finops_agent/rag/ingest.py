"""Deterministic, idempotent admin ingestion pipeline for ``rag.policy_chunks``.

Provides strict Pydantic corpus validation, finite-float embedding validation,
an offline ``DeterministicHashEmbedder`` for zero-cost dry-run/stub ingestion,
deadlock-safe sorted transactional upserts, and a CLI entry point.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import struct
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, cast

import httpx
import psycopg
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from finops_agent.config import Settings
from finops_agent.db.migrate import MigrationConfigError, MigrationSettings
from finops_agent.rag.tokenizer import DEFAULT_JIEBA_CACHE_FILE, FinOpsTokenizer
from finops_agent.rag.vectors import (
    DEFAULT_EMBEDDING_DIMENSIONS,
    format_vector_literal,
    validate_embedding,
)

logger = logging.getLogger(__name__)

DEFAULT_LIVE_MAX_CHUNKS = 50
_LIVE_EMBEDDING_BATCH_SIZE = 10
MAX_PG_BIGINT = 9_223_372_036_854_775_807

_UPSERT_POLICY_CHUNK_SQL = """
INSERT INTO rag.policy_chunks (
    chunk_id,
    doc_id,
    policy_version,
    effective_from,
    effective_to,
    is_active,
    account_id,
    clearance_level,
    content,
    tokenized_content,
    embedding
)
VALUES (
    %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::public.vector
)
ON CONFLICT (chunk_id) DO UPDATE SET
    doc_id = EXCLUDED.doc_id,
    policy_version = EXCLUDED.policy_version,
    effective_from = EXCLUDED.effective_from,
    effective_to = EXCLUDED.effective_to,
    is_active = EXCLUDED.is_active,
    account_id = EXCLUDED.account_id,
    clearance_level = EXCLUDED.clearance_level,
    content = EXCLUDED.content,
    tokenized_content = EXCLUDED.tokenized_content,
    embedding = EXCLUDED.embedding,
    updated_at = NOW()
RETURNING (xmax = 0) AS inserted
"""


def format_chunk_id(doc_id: str, policy_version: str, chunk_index: int) -> str:
    """Format the canonical deterministic ``rag.policy_chunks.chunk_id``."""
    return f"{doc_id}:v{policy_version}:c{chunk_index}"


class PolicyDocumentRecord(BaseModel):
    """Input schema for a single compliance policy chunk in a JSON corpus file."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    effective_from: datetime
    effective_to: datetime | None = None
    is_active: bool = True
    account_id: int | None = Field(default=None, ge=0, le=MAX_PG_BIGINT)
    clearance_level: int = Field(default=1, ge=0, le=32767)
    content: str = Field(min_length=1)

    @field_validator("chunk_index", "account_id", "clearance_level", mode="before")
    @classmethod
    def _reject_bool_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Integer field must not be a bool.")
        return value

    @field_validator("doc_id", "policy_version")
    @classmethod
    def _validate_identifier(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Identifier field must not be blank.")
        if ":" in stripped or any(ch.isspace() for ch in stripped):
            raise ValueError("Identifier field must not contain ':' or whitespace.")
        return stripped

    @field_validator("content")
    @classmethod
    def _validate_content(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Policy content must not be blank.")
        return stripped

    @field_validator("effective_from", "effective_to")
    @classmethod
    def _validate_timezone_aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("Policy timestamps must be timezone-aware ISO-8601 values.")
        return value

    @model_validator(mode="after")
    def _validate_validity_window(self) -> PolicyDocumentRecord:
        if self.effective_to is not None and self.effective_to <= self.effective_from:
            raise ValueError("effective_to must be strictly greater than effective_from.")
        return self

    @property
    def chunk_id(self) -> str:
        """Return the deterministic primary key ``{doc_id}:v{policy_version}:c{chunk_index}``."""
        return format_chunk_id(self.doc_id, self.policy_version, self.chunk_index)


class PreparedPolicyChunk(BaseModel):
    """Validated, tokenized, and embedded policy chunk ready for DB upsert."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    effective_from: datetime
    effective_to: datetime | None = None
    is_active: bool = True
    account_id: int | None = Field(default=None, ge=0, le=MAX_PG_BIGINT)
    clearance_level: int = Field(default=1, ge=0, le=32767)
    content: str = Field(min_length=1)
    tokenized_content: str = Field(min_length=1)
    embedding: list[float]

    @field_validator("chunk_index", "account_id", "clearance_level", mode="before")
    @classmethod
    def _reject_bool_ints(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Integer field must not be a bool.")
        return value

    @field_validator("content", "tokenized_content")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be blank.")
        return stripped

    @field_validator("effective_from", "effective_to")
    @classmethod
    def _validate_timezone_aware(cls, value: datetime | None) -> datetime | None:
        if value is not None and value.tzinfo is None:
            raise ValueError("Policy timestamps must be timezone-aware ISO-8601 values.")
        return value

    @field_validator("embedding")
    @classmethod
    def _validate_finite_embedding(cls, value: list[float]) -> list[float]:
        if not value:
            raise ValueError("Embedding must not be empty.")
        return validate_embedding(value, expected_dimensions=len(value))

    @model_validator(mode="after")
    def _validate_invariants(self) -> PreparedPolicyChunk:
        expected_id = format_chunk_id(self.doc_id, self.policy_version, self.chunk_index)
        if self.chunk_id != expected_id:
            raise ValueError(
                f"chunk_id '{self.chunk_id}' does not match deterministic key '{expected_id}'."
            )
        if self.effective_to is not None and self.effective_to <= self.effective_from:
            raise ValueError("effective_to must be strictly greater than effective_from.")
        return self


class EmbeddingProvider(Protocol):
    """Protocol for synchronous batch text embedding providers."""

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]: ...


class DeterministicHashEmbedder:
    """Pure-Python deterministic L2-normalized embedder for offline dry-run/CI tests."""

    def __init__(self, dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be a positive integer.")
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_text(self, text: str) -> list[float]:
        """Deterministically project text into an L2-normalized vector of fixed dimension."""
        vector = [0.0] * self._dimensions
        tokens = text.split()
        features: list[str] = tokens if tokens else [text or "__empty__"]

        for feature in features:
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            for slot in range(0, len(digest), 4):
                raw_int = struct.unpack(">I", digest[slot : slot + 4])[0]
                idx = (raw_int >> 1) % self._dimensions
                sign = 1.0 if (raw_int & 1) == 0 else -1.0
                vector[idx] += sign

        # Add a tiny deterministic document-level tie-breaker so distinct texts never collapse.
        doc_seed = hashlib.sha256(f"doc:{text}".encode()).digest()
        for dim in range(self._dimensions):
            byte_val = doc_seed[dim % len(doc_seed)]
            signed_unit = ((byte_val / 255.0) * 2.0) - 1.0
            vector[dim] += 1e-3 * signed_unit

        norm = math.sqrt(sum(component * component for component in vector))
        if norm == 0.0 or not math.isfinite(norm):  # pragma: no cover - mathematically unreachable
            vector[0] = 1.0
            return vector
        return [component / norm for component in vector]

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of texts deterministically."""
        return [self.embed_text(text) for text in texts]


@dataclass(frozen=True, slots=True)
class IngestResult:
    """Summary returned by ``ingest_policy_chunks``."""

    total: int
    inserted: int
    updated: int
    chunk_ids: tuple[str, ...]


def load_policy_corpus(corpus_path: Path) -> list[PolicyDocumentRecord]:
    """Load, schema-validate, and deterministically sort a JSON policy corpus file."""
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Policy corpus file not found: {corpus_path}")

    raw_data: Any = json.loads(corpus_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, list) or not raw_data:
        raise ValueError("Policy corpus JSON must be a non-empty list of policy chunk objects.")

    raw_items = cast(list[Any], raw_data)
    records: list[PolicyDocumentRecord] = []
    seen_chunk_ids: set[str] = set()
    for item in raw_items:
        record = PolicyDocumentRecord.model_validate(item)
        if record.chunk_id in seen_chunk_ids:
            raise ValueError(f"Duplicate chunk_id in corpus: {record.chunk_id}")
        seen_chunk_ids.add(record.chunk_id)
        records.append(record)

    records.sort(key=lambda rec: rec.chunk_id)
    return records


def prepare_policy_chunks(
    records: Sequence[PolicyDocumentRecord],
    *,
    tokenizer: FinOpsTokenizer,
    embedder: EmbeddingProvider,
    expected_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
    embed_raw_content: bool = False,
) -> list[PreparedPolicyChunk]:
    """Tokenize, embed, validate, and sort policy records by ``chunk_id`` ascending."""
    if not records:
        return []

    sorted_records = sorted(records, key=lambda rec: rec.chunk_id)
    seen_ids: set[str] = set()
    for rec in sorted_records:
        if rec.chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk_id in input batch: {rec.chunk_id}")
        seen_ids.add(rec.chunk_id)

    tokenizer.preload()
    tokenized_texts: list[str] = []
    for rec in sorted_records:
        tokenized = tokenizer.tokenize_for_fts(rec.content)
        if not tokenized:
            raise ValueError(f"Chunk '{rec.chunk_id}' produced empty tokenized_content.")
        tokenized_texts.append(tokenized)

    embed_inputs = [rec.content for rec in sorted_records] if embed_raw_content else tokenized_texts
    embeddings = embedder.embed_texts(embed_inputs)
    if len(embeddings) != len(sorted_records):
        raise ValueError(
            f"Embedder returned {len(embeddings)} vectors for {len(sorted_records)} chunks."
        )

    prepared: list[PreparedPolicyChunk] = []
    for rec, tokenized, raw_embedding in zip(
        sorted_records, tokenized_texts, embeddings, strict=True
    ):
        validated_embedding = validate_embedding(
            raw_embedding,
            expected_dimensions=expected_dimensions,
        )
        prepared.append(
            PreparedPolicyChunk(
                chunk_id=rec.chunk_id,
                doc_id=rec.doc_id,
                policy_version=rec.policy_version,
                chunk_index=rec.chunk_index,
                effective_from=rec.effective_from,
                effective_to=rec.effective_to,
                is_active=rec.is_active,
                account_id=rec.account_id,
                clearance_level=rec.clearance_level,
                content=rec.content,
                tokenized_content=tokenized,
                embedding=validated_embedding,
            )
        )

    return prepared


def ingest_policy_chunks(
    conn: psycopg.Connection[Any],
    chunks: Sequence[PreparedPolicyChunk],
    *,
    expected_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
) -> IngestResult:
    """Validate, sort by ``chunk_id`` ascending, and idempotently upsert policy chunks."""
    if not chunks:
        return IngestResult(total=0, inserted=0, updated=0, chunk_ids=())

    # Validate all chunks upfront before starting the database transaction.
    sorted_chunks = sorted(chunks, key=lambda item: item.chunk_id)
    seen_ids: set[str] = set()
    prepared_params: list[tuple[Any, ...]] = []
    for chunk in sorted_chunks:
        if chunk.chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk_id in upsert batch: {chunk.chunk_id}")
        seen_ids.add(chunk.chunk_id)

        vector_literal = format_vector_literal(
            chunk.embedding,
            expected_dimensions=expected_dimensions,
        )
        prepared_params.append(
            (
                chunk.chunk_id,
                chunk.doc_id,
                chunk.policy_version,
                chunk.effective_from,
                chunk.effective_to,
                chunk.is_active,
                chunk.account_id,
                chunk.clearance_level,
                chunk.content,
                chunk.tokenized_content,
                vector_literal,
            )
        )

    inserted_count = 0
    updated_count = 0
    with conn.transaction(), conn.cursor() as cur:
        for params in prepared_params:
            cur.execute(_UPSERT_POLICY_CHUNK_SQL, params)
            row = cur.fetchone()
            if row is not None and bool(row[0]):
                inserted_count += 1
            else:
                updated_count += 1

    return IngestResult(
        total=len(sorted_chunks),
        inserted=inserted_count,
        updated=updated_count,
        chunk_ids=tuple(chunk.chunk_id for chunk in sorted_chunks),
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m finops_agent.rag.ingest",
        description="Idempotent admin ingestion CLI for rag.policy_chunks.",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        required=True,
        help="Path to the JSON policy corpus file.",
    )
    parser.add_argument(
        "--mode",
        choices=("dry-run", "stub", "live"),
        default="dry-run",
        help=(
            "Ingestion mode: dry-run (validate/tokenize only), stub (deterministic hash DB "
            "upsert), or live (opt-in DashScope cloud embeddings guarded by --max-chunks)."
        ),
    )
    parser.add_argument(
        "--dimensions",
        type=int,
        default=DEFAULT_EMBEDDING_DIMENSIONS,
        help=f"Expected embedding vector dimensions (default: {DEFAULT_EMBEDDING_DIMENSIONS}).",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=DEFAULT_LIVE_MAX_CHUNKS,
        help=(
            "Spend safety cap for --mode live: refuse ingestion if corpus exceeds this count "
            f"unless explicitly overridden (default: {DEFAULT_LIVE_MAX_CHUNKS})."
        ),
    )
    parser.add_argument(
        "--cache-file",
        type=str,
        default=None,
        help=f"Optional jieba cache file path (default from Settings: {DEFAULT_JIEBA_CACHE_FILE}).",
    )
    return parser


class _SyncLiveDashScopeEmbedder:
    """Bounded batch synchronous adapter over ``DashScopeEmbeddingClient`` for admin CLI."""

    def __init__(self, *, settings: Settings, dimensions: int) -> None:
        self._settings = settings
        self._dimensions = dimensions

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        from finops_agent.rag.clients import DashScopeEmbeddingClient

        async def _run() -> list[list[float]]:
            all_vectors: list[list[float]] = []
            async with httpx.AsyncClient() as http_client:
                client = DashScopeEmbeddingClient(
                    http_client=http_client,
                    base_url=self._settings.embedding_base_url,
                    model=self._settings.embedding_model,
                    api_key=self._settings.embedding_api_key,
                    dimensions=self._dimensions,
                )
                for start in range(0, len(texts), _LIVE_EMBEDDING_BATCH_SIZE):
                    batch = list(texts[start : start + _LIVE_EMBEDDING_BATCH_SIZE])
                    vectors = await client.embed_texts(batch)
                    all_vectors.extend(vectors)
            return all_vectors

        return asyncio.run(_run())


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m finops_agent.rag.ingest``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.max_chunks <= 0:
        logger.error("--max-chunks must be a positive integer.")
        return 2

    settings = Settings()

    try:
        cache_file = args.cache_file or settings.jieba_cache_file
        records = load_policy_corpus(args.corpus)
    except (OSError, ValueError) as exc:
        logger.error("Corpus loading failed: %s", exc)
        return 1

    if args.mode == "live":
        from finops_agent.rag.clients import (
            CircuitOpenError,
            EmbeddingUnavailableError,
            is_placeholder_or_missing_api_key,
        )

        if is_placeholder_or_missing_api_key(settings.embedding_api_key):
            logger.error(
                "Refusing '--mode live': EMBEDDING_API_KEY is missing or a placeholder value."
            )
            return 2
        if len(records) > args.max_chunks:
            logger.error(
                "Refusing '--mode live': corpus has %d chunks, exceeding --max-chunks=%d safety cap.",
                len(records),
                args.max_chunks,
            )
            return 2

        try:
            tokenizer = FinOpsTokenizer(cache_file=cache_file)
            live_embedder = _SyncLiveDashScopeEmbedder(
                settings=settings,
                dimensions=args.dimensions,
            )
            prepared = prepare_policy_chunks(
                records,
                tokenizer=tokenizer,
                embedder=live_embedder,
                expected_dimensions=args.dimensions,
                embed_raw_content=True,
            )
            conninfo = MigrationSettings().build_conninfo()
            with psycopg.connect(conninfo, autocommit=False) as conn:
                result = ingest_policy_chunks(
                    conn,
                    prepared,
                    expected_dimensions=args.dimensions,
                )
        except (
            CircuitOpenError,
            EmbeddingUnavailableError,
            MigrationConfigError,
            OSError,
            psycopg.Error,
            ValueError,
        ) as exc:
            logger.error("Live ingestion failed: %s", exc)
            return 1

        logger.info(
            "Live ingestion complete: total=%d, inserted=%d, updated=%d",
            result.total,
            result.inserted,
            result.updated,
        )
        return 0

    try:
        tokenizer = FinOpsTokenizer(cache_file=cache_file)
        embedder = DeterministicHashEmbedder(dimensions=args.dimensions)
        prepared = prepare_policy_chunks(
            records,
            tokenizer=tokenizer,
            embedder=embedder,
            expected_dimensions=args.dimensions,
        )
    except (OSError, ValueError) as exc:
        logger.error("Corpus preparation failed: %s", exc)
        return 1

    active_count = sum(1 for chunk in prepared if chunk.is_active)
    tenant_count = sum(1 for chunk in prepared if chunk.account_id is not None)
    high_clearance_count = sum(1 for chunk in prepared if chunk.clearance_level > 1)

    if args.mode == "dry-run":
        logger.info(
            "Dry-run validated %d chunks (active=%d, inactive=%d, tenant_scoped=%d, "
            "high_clearance=%d, dimensions=%d). No database writes performed.",
            len(prepared),
            active_count,
            len(prepared) - active_count,
            tenant_count,
            high_clearance_count,
            args.dimensions,
        )
        for chunk in prepared:
            logger.info(
                "  %s [active=%s account_id=%s clearance=%d] tokens=%d",
                chunk.chunk_id,
                chunk.is_active,
                chunk.account_id,
                chunk.clearance_level,
                len(chunk.tokenized_content.split()),
            )
        return 0

    # --mode stub: write using admin MigrationSettings credentials
    try:
        conninfo = MigrationSettings().build_conninfo()
        with psycopg.connect(conninfo, autocommit=False) as conn:
            result = ingest_policy_chunks(
                conn,
                prepared,
                expected_dimensions=args.dimensions,
            )
    except (MigrationConfigError, psycopg.Error, ValueError) as exc:
        logger.error("Stub ingestion failed: %s", exc)
        return 1

    logger.info(
        "Stub ingestion complete: total=%d, inserted=%d, updated=%d",
        result.total,
        result.inserted,
        result.updated,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
