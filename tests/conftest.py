"""Pytest configuration ensuring psycopg async compatibility on Windows."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path


def pytest_configure() -> None:
    """Configure SelectorEventLoop policy on Windows and ensure repo root is importable."""
    repo_root = str(Path(__file__).resolve().parents[1])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    if sys.platform == "win32":
        policy_cls = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
        if policy_cls is not None:
            asyncio.set_event_loop_policy(policy_cls())  # pyright: ignore[reportDeprecated]
