"""SQLite persistence for the deterministic memory core."""

import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from mneme.memory import Decision, Fact, normalize


def utc_stamp(instant: datetime) -> str:
    if instant.tzinfo is None or instant.utcoffset() is None:
        raise ValueError("The clock must return a timezone-aware datetime")
    return instant.astimezone(UTC).isoformat(timespec="microseconds")


class Store:
    def __init__(self, path: str | Path):
        self.db = sqlite3.connect(str(path), isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS events (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                owner TEXT NOT NULL,
                event_id TEXT NOT NULL,
                observed_at TEXT NOT NULL,
                UNIQUE(owner, event_id)
            );
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner TEXT NOT NULL,
                subject TEXT NOT NULL,
                field TEXT NOT NULL,
                value TEXT NOT NULL,
                normalized TEXT NOT NULL,
                valid_from TEXT NOT NULL,
                valid_to TEXT,
                source_event TEXT NOT NULL,
                closed_by_event TEXT,
                start_sequence INTEGER NOT NULL,
                end_sequence INTEGER
            );
            CREATE INDEX IF NOT EXISTS memory_scope
                ON memories(owner, subject, field);
            CREATE UNIQUE INDEX IF NOT EXISTS active_value
                ON memories(owner, subject, field, normalized) WHERE valid_to IS NULL;
            CREATE UNIQUE INDEX IF NOT EXISTS active_city
                ON memories(owner, subject)
                WHERE field = 'current_city' AND valid_to IS NULL;
        """)

    def close(self) -> None:
        self.db.close()

    def event_seen(self, owner: str, event: str) -> bool:
        return (
            self.db.execute(
                "SELECT 1 FROM events WHERE owner = ? AND event_id = ?", (owner, event)
            ).fetchone()
            is not None
        )

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def record_event(self, owner: str, event: str, instant: datetime) -> int | None:
        """Call inside a transaction. Return None for an already processed event."""
        if self.db.execute(
            "SELECT 1 FROM events WHERE owner = ? AND event_id = ?", (owner, event)
        ).fetchone():
            return None
        stamp = utc_stamp(instant)
        previous = self.db.execute(
            "SELECT observed_at FROM events WHERE owner = ? ORDER BY sequence DESC LIMIT 1",
            (owner,),
        ).fetchone()
        if previous and stamp < previous["observed_at"]:
            raise ValueError("Observation time cannot move backwards")
        cursor = self.db.execute(
            "INSERT INTO events(owner, event_id, observed_at) VALUES (?, ?, ?)",
            (owner, event, stamp),
        )
        return cursor.lastrowid

    def facts(
        self,
        owner: str,
        subject: str,
        field: str,
        *,
        as_of: datetime | None = None,
        sequence: int | None = None,
    ) -> list[Fact]:
        query = "SELECT * FROM memories WHERE owner = ? AND subject = ? AND field = ?"
        parameters: list = [owner, subject, field]
        if as_of is None:
            if sequence is not None:
                raise ValueError("A sequence requires an observation time")
            query += " AND valid_to IS NULL"
        elif sequence is None:
            stamp = utc_stamp(as_of)
            query += " AND valid_from <= ? AND (valid_to IS NULL OR valid_to > ?)"
            parameters.extend([stamp, stamp])
        else:
            stamp = utc_stamp(as_of)
            query += """
                AND (valid_from, start_sequence) <= (?, ?)
                AND (valid_to IS NULL OR (valid_to, end_sequence) > (?, ?))
            """
            parameters.extend([stamp, sequence, stamp, sequence])
        rows = self.db.execute(query + " ORDER BY start_sequence, id", parameters)
        return [Fact(**dict(row)) for row in rows]

    def apply(self, decision: Decision, owner: str, event: str, stamp: str, seq: int):
        """Apply a validated decision inside the caller's transaction."""
        scope = (owner, decision.subject, decision.field)
        if decision.operation == "forget":
            self.db.execute(
                """DELETE FROM memories WHERE owner = ? AND subject = ? AND field = ?
                   AND normalized = ?""",
                (*scope, normalize(decision.value)),
            )
            return
        if decision.operation in ("replace", "retire"):
            old_value = (
                decision.target if decision.operation == "replace" else decision.value
            )
            cursor = self.db.execute(
                """UPDATE memories SET valid_to = ?, end_sequence = ?, closed_by_event = ?
                   WHERE owner = ? AND subject = ? AND field = ?
                   AND normalized = ? AND valid_to IS NULL""",
                (stamp, seq, event, *scope, normalize(old_value or "")),
            )
            if cursor.rowcount != 1:
                raise ValueError("The active target changed")
        if decision.operation in ("create", "add", "replace"):
            if (
                decision.operation == "replace"
                and self.db.execute(
                    """SELECT 1 FROM memories WHERE owner = ? AND subject = ? AND field = ?
                   AND normalized = ? AND valid_to IS NULL""",
                    (*scope, normalize(decision.value)),
                ).fetchone()
            ):
                return
            self.db.execute(
                """INSERT INTO memories
                   (owner, subject, field, value, normalized, valid_from, source_event, start_sequence)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (*scope, decision.value, normalize(decision.value), stamp, event, seq),
            )

    def has_value(self, owner: str, decision: Decision) -> bool:
        return (
            self.db.execute(
                """SELECT 1 FROM memories WHERE owner = ? AND subject = ? AND field = ?
               AND normalized = ? LIMIT 1""",
                (owner, decision.subject, decision.field, normalize(decision.value)),
            ).fetchone()
            is not None
        )

    def active_fields(self, owner: str, subject: str, value: str) -> list[str]:
        rows = self.db.execute(
            """SELECT field FROM memories WHERE owner = ? AND subject = ?
               AND normalized = ? AND valid_to IS NULL""",
            (owner, subject, normalize(value)),
        )
        return [row["field"] for row in rows]
