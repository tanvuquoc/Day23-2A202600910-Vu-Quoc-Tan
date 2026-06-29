"""Checkpointer adapter."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


def _sqlite_path_from_url(database_url: str | None) -> str:
    if not database_url:
        return "outputs/langgraph_checkpoints.sqlite"

    if database_url.startswith("sqlite:///"):
        return database_url.replace("sqlite:///", "", 1)

    return database_url


def build_checkpointer(kind: str = "memory", database_url: str | None = None) -> Any | None:
    """Return a LangGraph checkpointer."""

    if kind == "none":
        return None

    if kind == "memory":
        from langgraph.checkpoint.memory import MemorySaver

        return MemorySaver()

    if kind == "sqlite":
        from langgraph.checkpoint.sqlite import SqliteSaver

        db_path = _sqlite_path_from_url(database_url)
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(db_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")

        saver = SqliteSaver(conn=conn)

        if hasattr(saver, "setup"):
            saver.setup()

        return saver

    if kind == "postgres":
        raise NotImplementedError(
            "Postgres checkpointer is optional. Use memory or sqlite for this lab."
        )

    raise ValueError(f"Unknown checkpointer kind: {kind}")