"""Pytest configuration ensuring psycopg async compatibility on Windows."""

from __future__ import annotations

import asyncio
import sys


def pytest_configure() -> None:
    """Configure SelectorEventLoop policy on Windows for psycopg3 async support."""
    if sys.platform == "win32":
        policy_cls = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
        if policy_cls is not None:
            asyncio.set_event_loop_policy(policy_cls())  # pyright: ignore[reportDeprecated]
