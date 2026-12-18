"""Durable, content-free claims for non-idempotent ARIA permission continuations."""

import hashlib
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Protocol


class DecisionStore(Protocol):
    def reserve(self, key: str) -> bool: ...
    def child(self, key: str) -> str | None: ...
    def complete(self, key: str, child: str) -> None: ...


class LocalDecisionStore:
    """For a single installation. Multiple processes can share the same SQLite file."""

    def __init__(self, database: Path):
        self.database = database

    def _connect(self) -> sqlite3.Connection:
        self.database.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        conn = sqlite3.connect(self.database, timeout=3)
        conn.execute("CREATE TABLE IF NOT EXISTS decisions (key TEXT PRIMARY KEY, child TEXT)")
        return conn

    def reserve(self, key: str) -> bool:
        with closing(self._connect()) as conn, conn:
            return conn.execute("INSERT OR IGNORE INTO decisions(key) VALUES (?)", (key,)).rowcount == 1

    def child(self, key: str) -> str | None:
        with closing(self._connect()) as conn, conn:
            row = conn.execute("SELECT child FROM decisions WHERE key = ?", (key,)).fetchone()
            return row[0] if row else None

    def complete(self, key: str, child: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("UPDATE decisions SET child = ? WHERE key = ? AND child IS NULL", (child, key))


_store: DecisionStore | None = None


def configure_decision_store(store: DecisionStore) -> None:
    """Install a shared conditional-write store before registering hosted tools."""
    global _store
    _store = store


def decision_store() -> DecisionStore:
    if _store is not None:
        return _store
    if os.environ.get("K_SERVICE") or os.environ.get("MCP_WORKLOAD_PROFILE", "local") != "local":
        raise RuntimeError("A shared permission-decision store is required for this deployment")
    path = os.environ.get("MCP_ARIA_DECISION_DB")
    return LocalDecisionStore(Path(path) if path else Path.home() / ".local/state/wandb-mcp/aria-decisions.sqlite3")


def decision_key(origin: str, parent: str) -> str:
    return hashlib.sha256(f"{origin}\0{parent}".encode()).hexdigest()
