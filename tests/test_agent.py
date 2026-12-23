import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from mneme.agent import MnemeAgent, ScriptedModel
from mneme.search import latest_change
from mneme.service import MemoryService
from mneme.store import Store

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def test_acceptance_and_live_session_reset(tmp_path):
    async def scenario():
        store = Store(tmp_path / "memory.db")
        service = MemoryService(store, {"u1": {}, "u2": {}})
        agent = MnemeAgent(service, ScriptedModel(model="scripted"))
        cases = Path(__file__).resolve().parents[1] / "cases.jsonl"
        case = next(
            row
            for line in cases.read_text(encoding="utf-8").splitlines()
            if (row := json.loads(line))["id"] == "ACCEPTANCE"
        )
        try:
            answers = []
            for index, turn in enumerate(case["turns"]):
                decision, answer = await agent.turn(
                    owner=turn.get("owner", "u1"),
                    session=str(turn["session"]),
                    event=f"event-{index}",
                    text=turn["text"],
                    now=NOW + timedelta(seconds=index),
                )
                answers.append(answer)
                if index == 3:
                    assert decision.operation == "replace"
                if index == 6:
                    assert decision.operation == "forget"
                    assert not any(owner == "u1" for owner, _ in agent.sessions)
                    assert ("u2", "1") in agent.sessions
            assert answers[2] == "Mumbai"
            assert answers[4] == "Replaced Mumbai with Pune."
            assert answers[7] == "Unknown."
            _, answer = await agent.turn(
                owner="u1",
                session="1",
                event="later",
                text="Which work locations do I prefer?",
                now=NOW + timedelta(seconds=9),
            )
            assert answer == "Pune"
            assert [f.value for f in store.facts("u2", "self", "work_location")] == [
                "Mumbai"
            ]
            change = latest_change(store, "u1", "self", "work_location")
            assert [f.value for f in change.opened] == ["Pune"]
            assert not change.closed
        finally:
            store.close()

    asyncio.run(scenario())


def test_complete_list_and_event_replay():
    async def scenario():
        store = Store(":memory:")
        agent = MnemeAgent(
            MemoryService(store, {"u1": {}}), ScriptedModel(model="scripted")
        )
        try:
            for index, city in enumerate(
                ["Mumbai", "Pune", "Delhi", "Goa", "Jaipur", "Kolkata"]
            ):
                await agent.turn(
                    owner="u1",
                    session="a",
                    event=str(index),
                    text=f"I {'also ' if index else ''}prefer {city} for work.",
                    now=NOW,
                )
            _, answer = await agent.turn(
                owner="u1",
                session="b",
                event="q",
                text="Which work locations do I prefer?",
                now=NOW,
            )
            assert answer.split(", ") == [
                "Mumbai",
                "Pune",
                "Delhi",
                "Goa",
                "Jaipur",
                "Kolkata",
            ]
            calls = agent.calls
            await agent.turn(
                owner="u1",
                session="a",
                event="0",
                text="I prefer Mumbai for work.",
                now=NOW,
            )
            assert agent.calls == calls
        finally:
            store.close()

    asyncio.run(scenario())


def test_invalid_model_output_never_writes():
    class InvalidModel(ScriptedModel):
        async def generate_content_async(self, llm_request, stream=False):
            yield LlmResponse(
                content=types.Content(
                    role="model", parts=[types.Part(text="invalid JSON")]
                )
            )

    async def scenario():
        store = Store(":memory:")
        agent = MnemeAgent(
            MemoryService(store, {"u1": {}}), InvalidModel(model="invalid")
        )
        try:
            decision, _ = await agent.turn(
                owner="u1",
                session="a",
                event="1",
                text="I prefer Mumbai for work.",
                now=NOW,
            )
            assert decision.operation == "clarify"
            assert agent.calls == 2
            assert not store.facts("u1", "self", "work_location")
        finally:
            store.close()

    asyncio.run(scenario())


def test_query_attribution_and_history():
    with pytest.raises(ValueError):
        MnemeAgent.parse_route(
            '{"action":"query","query":{"subject":"self","field":"work_location","mode":"current"}}',
            {
                "user_text": "Which work locations does Rahul prefer?",
                "known_subjects": {"Rahul": "rahul"},
            },
        )

    async def scenario():
        store = Store(":memory:")
        agent = MnemeAgent(
            MemoryService(store, {"u1": {}}), ScriptedModel(model="scripted")
        )
        try:
            await agent.turn(
                owner="u1",
                session="a",
                event="1",
                text="I prefer Mumbai for work.",
                now=NOW,
            )
            await agent.turn(
                owner="u1",
                session="a",
                event="2",
                text="I prefer Pune instead of Mumbai for work.",
                now=NOW + timedelta(seconds=1),
            )
            _, answer = await agent.turn(
                owner="u1",
                session="b",
                event="3",
                text="Which work locations did I prefer as of 2026-01-01T00:00:00+00:00?",
                now=NOW + timedelta(seconds=2),
            )
            assert answer == "Mumbai"
        finally:
            store.close()

    asyncio.run(scenario())
