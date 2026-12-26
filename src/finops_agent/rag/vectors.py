"""Pure-Python embedding vector validation and PostgreSQL vector literal formatting."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Final

DEFAULT_EMBEDDING_DIMENSIONS: Final[int] = 1024


def validate_embedding(
    embedding: Sequence[float],
    *,
    expected_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
) -> list[float]:
    """Validate embedding length and ensure every component is a finite float."""
    if expected_dimensions <= 0:
        raise ValueError("expected_dimensions must be a positive integer.")
    if len(embedding) != expected_dimensions:
        raise ValueError(
            f"Embedding dimension mismatch: expected {expected_dimensions}, got {len(embedding)}."
        )

    validated: list[float] = []
    for idx, value in enumerate(embedding):
        if isinstance(value, bool):
            raise ValueError(f"Embedding element at index {idx} must be float, not bool.")
        as_float = float(value)
        if not math.isfinite(as_float):
            raise ValueError(f"Embedding element at index {idx} is non-finite: {value!r}.")
        validated.append(as_float)

    if sum(val * val for val in validated) <= 0.0:
        raise ValueError("Embedding vector must have non-zero norm.")
    return validated


def format_vector_literal(
    embedding: Sequence[float],
    *,
    expected_dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
) -> str:
    """Format a validated embedding into a PostgreSQL ``vector`` text literal."""
    validated = validate_embedding(embedding, expected_dimensions=expected_dimensions)
    return "[" + ",".join(f"{val:.8f}" for val in validated) + "]"
