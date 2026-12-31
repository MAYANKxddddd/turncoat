"""SQLite storage: sessions, human reviews, and an audit log in which every entry commits to the one before it."""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (id INTEGER PRIMARY KEY, session TEXT NOT NULL, kind TEXT NOT NULL, body TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS turns_session ON turns (session, id);
CREATE TABLE IF NOT EXISTS reviews (
    id TEXT PRIMARY KEY, session TEXT NOT NULL, call_hash TEXT NOT NULL, tool TEXT NOT NULL, args TEXT NOT NULL,
    score REAL, reasons TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', created REAL NOT NULL, reviewer TEXT);
CREATE INDEX IF NOT EXISTS reviews_call ON reviews (session, call_hash);
CREATE TABLE IF NOT EXISTS audit (seq INTEGER PRIMARY KEY, prev TEXT NOT NULL, entry TEXT NOT NULL, digest TEXT NOT NULL);
"""
GENESIS = "0" * 64


class Store:
    def __init__(self, path: str | Path = ":memory:", audit_key: bytes = b"") -> None:
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None, timeout=10)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._lock = threading.RLock()
        self._key = audit_key

    def close(self) -> None:
        self._db.close()

    # sessions -----------------------------------------------------------------------------------------------------

    def add_turn(self, session: str, kind: str, body: str) -> None:
        with self._lock:
            self._db.execute("INSERT INTO turns (session, kind, body) VALUES (?, ?, ?)", (session, kind, body))

    def turns(self, session: str) -> list[tuple[str, str]]:
        with self._lock:
            rows = self._db.execute("SELECT kind, body FROM turns WHERE session = ? ORDER BY id", (session,)).fetchall()
        return [(r["kind"], r["body"]) for r in rows]

    # reviews ------------------------------------------------------------------------------------------------------

    def open_review(
        self, rid: str, session: str, call_hash: str, tool: str, args: Any, score: float | None, reasons: list[str]
    ) -> str:
        """Return the id of the pending review for this exact call, creating it if needed."""
        with self._lock:
            row = self._db.execute(
                "SELECT id FROM reviews WHERE session = ? AND call_hash = ? AND status = 'pending'", (session, call_hash)
            ).fetchone()
            if row:
                return str(row["id"])
            self._db.execute(
                "INSERT INTO reviews (id, session, call_hash, tool, args, score, reasons, created) VALUES (?,?,?,?,?,?,?,?)",
                (rid, session, call_hash, tool, json.dumps(args), score, json.dumps(reasons), time.time()),
            )
            return rid

    def use_answer(self, session: str, call_hash: str) -> str | None:
        """'approved' at most once per approval; 'denied' for good; None if nobody has answered."""
        with self._lock:
            if self._db.execute(
                "SELECT 1 FROM reviews WHERE session = ? AND call_hash = ? AND status = 'denied'", (session, call_hash)
            ).fetchone():
                return "denied"
            spent = self._db.execute(
                "UPDATE reviews SET status = 'used' WHERE id = (SELECT id FROM reviews WHERE session = ? AND call_hash = ? "
                "AND status = 'approved' LIMIT 1)",
                (session, call_hash),
            )
            return "approved" if spent.rowcount else None

    def answer(self, rid: str, approve: bool, reviewer: str) -> bool:
        with self._lock:
            done = self._db.execute(
                "UPDATE reviews SET status = ?, reviewer = ? WHERE id = ? AND status = 'pending'",
                ("approved" if approve else "denied", reviewer, rid),
            )
            if done.rowcount:
                self.log({"event": "review", "review": rid, "approved": approve, "reviewer": reviewer})
            return bool(done.rowcount)

    def pending(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM reviews WHERE status = 'pending' ORDER BY created LIMIT 200").fetchall()
        return [
            {"id": r["id"], "session": r["session"], "tool": r["tool"], "args": json.loads(r["args"]), "score": r["score"],
             "reasons": json.loads(r["reasons"]), "created": r["created"]}
            for r in rows
        ]  # fmt: skip

    # audit log ----------------------------------------------------------------------------------------------------

    def _digest(self, seq: int, prev: str, entry: str) -> str:
        message = f"{seq}\n{prev}\n{entry}".encode()
        return hmac.new(self._key, message, "sha256").hexdigest() if self._key else hashlib.sha256(message).hexdigest()

    def log(self, event: dict[str, Any]) -> None:
        entry = json.dumps({"time": round(time.time(), 3), **event}, sort_keys=True)
        with self._lock:
            nested = self._db.in_transaction
            if not nested:
                self._db.execute("BEGIN IMMEDIATE")  # another process may share the file
            try:
                last = self._db.execute("SELECT seq, digest FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
                seq, prev = (last["seq"] + 1, last["digest"]) if last else (1, GENESIS)
                self._db.execute("INSERT INTO audit VALUES (?, ?, ?, ?)", (seq, prev, entry, self._digest(seq, prev, entry)))
            except BaseException:
                if not nested:
                    self._db.execute("ROLLBACK")
                raise
            if not nested:
                self._db.execute("COMMIT")

    def verify(self) -> tuple[int, int | None, str]:
        """(entries checked, first bad entry or None, last digest). Record the digest elsewhere to detect a cut tail."""
        prev, count = GENESIS, 0
        with self._lock:
            for row in self._db.execute("SELECT * FROM audit ORDER BY seq"):
                expected = self._digest(count + 1, prev, row["entry"])
                if row["seq"] != count + 1 or row["prev"] != prev or not hmac.compare_digest(row["digest"], expected):
                    return count, count + 1, prev
                prev, count = row["digest"], count + 1
        return count, None, prev
