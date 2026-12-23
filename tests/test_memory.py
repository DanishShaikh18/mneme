from datetime import UTC, datetime, timedelta

import pytest

from mneme.memory import Proposal
from mneme.service import MemoryService
from mneme.store import Store

NOW = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def memory(tmp_path):
    store = Store(tmp_path / "memory.db")
    service = MemoryService(store, {"u1": {"Rahul": "rahul"}, "u2": {}})
    yield service
    store.close()


def turn(
    memory,
    event,
    text,
    operation=None,
    value="",
    *,
    owner="u1",
    session="a",
    subject="self",
    field="work_location",
    target=None,
    now=NOW,
):
    proposal = None
    if operation:
        proposal = Proposal(
            operation=operation,
            subject=subject,
            field=field,
            value=value,
            target=target,
            evidence=text,
        )
    return memory.process(
        owner=owner,
        session=session,
        event=event,
        text=text,
        proposal=proposal,
        now=now,
    )


def values(memory, owner="u1", subject="self", field="work_location", **kwargs):
    return [fact.value for fact in memory.store.facts(owner, subject, field, **kwargs)]


def test_add_replace_retire_and_duplicate(memory):
    assert (
        turn(
            memory, "1", "I prefer Mumbai for work.", "create", "Mumbai"
        ).decision.operation
        == "create"
    )
    assert turn(memory, "2", "Also Pune.", "add", "Pune").decision.operation == "add"
    assert values(memory) == ["Mumbai", "Pune"]
    turn(
        memory,
        "3",
        "I prefer Delhi instead of Mumbai for work.",
        "replace",
        "Delhi",
        target="Mumbai",
    )
    assert values(memory) == ["Pune", "Delhi"]
    turn(memory, "4", "Drop Pune for now.", "retire", "Pune")
    assert values(memory) == ["Delhi"]
    assert (
        turn(
            memory,
            "3",
            "I prefer Delhi instead of Mumbai for work.",
            "replace",
            "Delhi",
            target="Mumbai",
        ).decision.operation
        == "ignore"
    )
    assert values(memory) == ["Delhi"]


def test_subject_attribution_and_ambiguity(memory):
    result = turn(memory, "1", "Rahul prefers Pune for work.", "create", "Pune")
    assert result.decision.operation == "clarify"
    assert values(memory) == []
    turn(memory, "2", "Rahul prefers Pune for work.", "create", "Pune", subject="rahul")
    assert values(memory, subject="rahul") == ["Pune"]
    turn(memory, "3", "I prefer Mumbai for work.", "create", "Mumbai")
    turn(memory, "4", "Also Pune.", "add", "Pune")
    result = turn(
        memory,
        "5",
        "Delhi instead of Mumbai.",
        "replace",
        "Delhi",
        target="Mumbai",
        session="new",
    )
    assert result.decision.operation == "clarify"
    assert values(memory) == ["Mumbai", "Pune"]
    result = turn(
        memory, "6", 'The example says "I prefer Delhi for work."', "create", "Delhi"
    )
    assert result.decision.operation == "clarify"
    assert values(memory) == ["Mumbai", "Pune"]


def test_city_cardinality_and_equal_time_history(memory):
    turn(memory, "1", "I live in Mumbai.", "create", "Mumbai", field="current_city")
    result = turn(
        memory, "2", "I live in Pune.", "create", "Pune", field="current_city"
    )
    assert result.decision.operation == "clarify"
    turn(memory, "3", "I moved to Pune.", "replace", "Pune", field="current_city")
    assert values(memory, field="current_city") == ["Pune"]
    assert values(memory, field="current_city", as_of=NOW) == ["Pune"]
    first = memory.store.facts("u1", "self", "current_city", as_of=NOW, sequence=1)
    assert [fact.value for fact in first] == ["Mumbai"]
    assert first[0].closed_by_event == "3"
    assert values(memory, field="current_city", as_of=NOW, sequence=3) == ["Pune"]
    assert values(memory, field="current_city", as_of=NOW - timedelta(seconds=1)) == []


def test_forget_history_replay_and_owner_separation(memory):
    turn(memory, "1", "I prefer Mumbai for work.", "create", "Mumbai")
    turn(memory, "1", "I prefer Mumbai for work.", "create", "Mumbai", owner="u2")
    turn(
        memory,
        "2",
        "I prefer Pune instead of Mumbai for work.",
        "replace",
        "Pune",
        target="Mumbai",
    )
    result = turn(
        memory, "3", "Forget that I preferred Mumbai for work.", "forget", "Mumbai"
    )
    assert result.decision.operation == "clarify"
    assert not result.reset_owner_sessions
    assert values(memory, as_of=NOW, sequence=1) == ["Mumbai"]
    result = turn(memory, "4", "Yes, forget it.")
    assert result.reset_owner_sessions
    assert values(memory) == ["Pune"]
    assert values(memory, as_of=NOW, sequence=1) == []
    assert values(memory, owner="u2") == ["Mumbai"]
    turn(memory, "1", "I prefer Mumbai for work.", "create", "Mumbai")
    assert values(memory) == ["Pune"]


def test_confirmation_expires_on_next_turn_and_is_session_scoped(memory):
    turn(memory, "1", "I prefer Mumbai for work.", "create", "Mumbai")
    turn(memory, "2", "Forget that I prefer Mumbai for work.", "forget", "Mumbai")
    assert not turn(memory, "3", "Yes.", session="b").reset_owner_sessions
    turn(memory, "4", "What do I prefer?")
    assert not turn(memory, "5", "Yes.").reset_owner_sessions
    assert values(memory) == ["Mumbai"]


def test_failed_replacement_rolls_back_and_can_retry(memory, monkeypatch):
    turn(memory, "1", "I prefer Mumbai for work.", "create", "Mumbai")
    original = memory.store.apply

    def fail_after_write(*args):
        original(*args)
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(memory.store, "apply", fail_after_write)
    with pytest.raises(RuntimeError):
        turn(
            memory,
            "2",
            "I prefer Pune instead of Mumbai for work.",
            "replace",
            "Pune",
            target="Mumbai",
        )
    assert values(memory) == ["Mumbai"]
    monkeypatch.setattr(memory.store, "apply", original)
    turn(
        memory,
        "2",
        "I prefer Pune instead of Mumbai for work.",
        "replace",
        "Pune",
        target="Mumbai",
    )
    assert values(memory) == ["Pune"]


def test_role_retirement_and_persistence(memory, tmp_path):
    turn(
        memory,
        "1",
        "I prefer backend roles.",
        "create",
        "backend",
        field="preferred_role",
    )
    turn(
        memory,
        "2",
        "I prefer frontend roles.",
        "add",
        "frontend",
        field="preferred_role",
    )
    turn(
        memory,
        "3",
        "I no longer want backend roles.",
        "retire",
        "backend",
        field="preferred_role",
    )
    reopened = Store(tmp_path / "memory.db")
    try:
        assert [f.value for f in reopened.facts("u1", "self", "preferred_role")] == [
            "frontend"
        ]
    finally:
        reopened.close()


def test_replace_with_existing_value_retires_only_target(memory):
    turn(memory, "1", "I prefer Mumbai for work.", "create", "Mumbai")
    turn(memory, "2", "Also Pune.", "add", "Pune")
    turn(
        memory,
        "3",
        "I prefer Pune instead of Mumbai for work.",
        "replace",
        "Pune",
        target="Mumbai",
    )
    assert values(memory) == ["Pune"]
    old = memory.store.facts("u1", "self", "work_location", as_of=NOW, sequence=2)
    assert [fact.value for fact in old] == ["Mumbai", "Pune"]


def test_fresh_session_retirement_requires_unique_target(memory):
    turn(memory, "1", "I prefer Pune for work.", "create", "Pune")
    turn(memory, "2", "I prefer Pune roles.", "create", "Pune", field="preferred_role")
    result = turn(memory, "3", "Drop Pune for now.", "retire", "Pune", session="b")
    assert result.decision.operation == "clarify"
    turn(
        memory,
        "4",
        "I no longer want Pune roles.",
        "retire",
        "Pune",
        field="preferred_role",
    )
    result = turn(memory, "5", "Drop Pune for now.", "retire", "Pune", session="c")
    assert result.decision.operation == "retire"
    assert values(memory) == []
