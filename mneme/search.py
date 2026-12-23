"""Scoped retrieval for the supported memory questions."""

import re
from dataclasses import dataclass
from datetime import datetime

from mneme.memory import Fact
from mneme.store import Store


@dataclass(frozen=True)
class Change:
    event: str
    opened: tuple[Fact, ...]
    closed: tuple[Fact, ...]


def latest_change(store: Store, owner: str, subject: str, field: str) -> Change | None:
    row = store.db.execute(
        """SELECT MAX(sequence) AS seq FROM (
             SELECT start_sequence AS sequence FROM memories
               WHERE owner = ? AND subject = ? AND field = ?
             UNION ALL
             SELECT end_sequence AS sequence FROM memories
               WHERE owner = ? AND subject = ? AND field = ?
           )""",
        (owner, subject, field, owner, subject, field),
    ).fetchone()
    if row["seq"] is None:
        return None
    sequence = row["seq"]
    event = store.db.execute(
        "SELECT event_id FROM events WHERE owner = ? AND sequence = ?",
        (owner, sequence),
    ).fetchone()["event_id"]
    rows = store.db.execute(
        """SELECT * FROM memories WHERE owner = ? AND subject = ? AND field = ?
           AND (start_sequence = ? OR end_sequence = ?) ORDER BY id""",
        (owner, subject, field, sequence, sequence),
    )
    facts = [Fact(**dict(row)) for row in rows]
    return Change(
        event,
        tuple(fact for fact in facts if fact.start_sequence == sequence),
        tuple(fact for fact in facts if fact.end_sequence == sequence),
    )


def lookup(
    store: Store,
    owner: str,
    subject: str,
    field: str,
    *,
    as_of: datetime | None = None,
) -> list[Fact]:
    """Return the complete set for a supported list question."""
    return store.facts(owner, subject, field, as_of=as_of)


def format_values(facts: list[Fact] | tuple[Fact, ...]) -> str:
    return ", ".join(fact.value for fact in facts) if facts else "Unknown."


def format_change(change: Change | None) -> str:
    if change is None:
        return "Unknown."
    if change.closed and change.opened:
        return f"Replaced {format_values(change.closed)} with {format_values(change.opened)}."
    if change.closed:
        return f"Retired {format_values(change.closed)}."
    return f"Added {format_values(change.opened)}."


def rank_lexical(facts: list[Fact], question: str, limit: int = 5) -> list[Fact]:
    """Rank already-scoped candidates by overlap with their display values."""
    tokens = set(re.findall(r"\w+", question.casefold()))
    scored = []
    for fact in facts:
        words = set(re.findall(r"\w+", fact.value.casefold()))
        score = len(tokens & words)
        if score:
            scored.append((score, fact))
    scored.sort(key=lambda item: (-item[0], item[1].id))
    return [fact for _, fact in scored[:limit]]
