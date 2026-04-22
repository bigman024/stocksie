"""
SQLite-backed TTL cache shared between local dev and Render deploy.

Values are pickled, so any picklable Python object (dicts, ValuationResult
dataclasses, pandas DataFrames) can be stored. TTLs are enforced on read.

Location
--------
- Respects CACHE_DIR env var if set.
- Default: <project_root>/.stock_predictor_cache/cache.db (gitignored).
- On Render: the service writes to ephemeral disk; cache rebuilds after deploys.
  Mount a Render Disk at /var/data and set CACHE_DIR=/var/data to persist.

Thread-safety
-------------
SQLite connections are per-thread. A module-level lock serializes writes to
avoid "database is locked" with multiple uvicorn workers hitting the same file.

Public API
----------
    cache.get(namespace, key)          -> value or None
    cache.set(namespace, key, value, ttl_seconds)
    cache.delete(namespace, key=None)  -> drop one key or whole namespace
    cache.stats()                      -> {"entries": N, "namespaces": [...]}
"""
from __future__ import annotations

import logging
import os
import pickle
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("cache")

_DEFAULT_DIR = Path(__file__).resolve().parent / ".stock_predictor_cache"
_DIR = Path(os.environ.get("CACHE_DIR", _DEFAULT_DIR))
_DB_PATH = _DIR / "cache.db"

_write_lock = threading.Lock()
_local = threading.local()
_initialized = False
_init_lock = threading.Lock()


def _conn() -> sqlite3.Connection:
    global _initialized
    if not _initialized:
        with _init_lock:
            if not _initialized:
                _DIR.mkdir(parents=True, exist_ok=True)
                _initialized = True
    c = getattr(_local, "conn", None)
    if c is None:
        c = sqlite3.connect(str(_DB_PATH), timeout=5.0, isolation_level=None)
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS cache (
                namespace TEXT NOT NULL,
                key TEXT NOT NULL,
                value BLOB NOT NULL,
                expires_at REAL NOT NULL,
                PRIMARY KEY (namespace, key)
            )
            """
        )
        c.execute("CREATE INDEX IF NOT EXISTS idx_expires ON cache(expires_at)")
        _local.conn = c
    return c


def get(namespace: str, key: str) -> Optional[Any]:
    try:
        c = _conn()
        row = c.execute(
            "SELECT value, expires_at FROM cache WHERE namespace=? AND key=?",
            (namespace, key),
        ).fetchone()
    except sqlite3.Error as e:
        logger.warning("cache.get failed (%s/%s): %s", namespace, key, e)
        return None
    if not row:
        return None
    value_blob, expires_at = row
    if expires_at < time.time():
        return None
    try:
        return pickle.loads(value_blob)
    except Exception as e:
        logger.warning("cache decode failed (%s/%s): %s", namespace, key, e)
        return None


def set(namespace: str, key: str, value: Any, ttl_seconds: float) -> None:
    try:
        blob = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception as e:
        logger.warning("cache encode failed (%s/%s): %s", namespace, key, e)
        return
    expires_at = time.time() + max(1.0, float(ttl_seconds))
    try:
        with _write_lock:
            c = _conn()
            c.execute(
                "INSERT OR REPLACE INTO cache(namespace,key,value,expires_at) VALUES(?,?,?,?)",
                (namespace, key, blob, expires_at),
            )
    except sqlite3.Error as e:
        logger.warning("cache.set failed (%s/%s): %s", namespace, key, e)


def delete(namespace: str, key: Optional[str] = None) -> int:
    try:
        with _write_lock:
            c = _conn()
            if key is None:
                cur = c.execute("DELETE FROM cache WHERE namespace=?", (namespace,))
            else:
                cur = c.execute(
                    "DELETE FROM cache WHERE namespace=? AND key=?", (namespace, key)
                )
            return cur.rowcount or 0
    except sqlite3.Error as e:
        logger.warning("cache.delete failed (%s/%s): %s", namespace, key, e)
        return 0


def purge_expired() -> int:
    try:
        with _write_lock:
            c = _conn()
            cur = c.execute("DELETE FROM cache WHERE expires_at < ?", (time.time(),))
            return cur.rowcount or 0
    except sqlite3.Error as e:
        logger.warning("cache.purge_expired failed: %s", e)
        return 0


def stats() -> dict:
    try:
        c = _conn()
        total = c.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
        ns_rows = c.execute(
            "SELECT namespace, COUNT(*) FROM cache GROUP BY namespace"
        ).fetchall()
        return {
            "path": str(_DB_PATH),
            "entries": int(total),
            "namespaces": {ns: int(n) for ns, n in ns_rows},
        }
    except sqlite3.Error as e:
        return {"path": str(_DB_PATH), "error": str(e)}
