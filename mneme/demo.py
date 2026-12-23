"""Run a scripted case or interact with the single ADK agent."""

import argparse
import asyncio
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from mneme.agent import MnemeAgent, ScriptedModel
from mneme.probe import OllamaModel
from mneme.service import MemoryService
from mneme.store import Store

ROOT = Path(__file__).resolve().parents[1]


async def run(args):
    if args.model == "local":
        model = OllamaModel(
            model=os.environ["MODEL_ID"],
            api_base=os.environ["MODEL_URL"],
            json_mode=True,
        )
    else:
        model = ScriptedModel(model="scripted")
    path = args.db or ("local/mneme.db" if args.interactive else ":memory:")
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    store = Store(path)
    service = MemoryService(store, {"u1": {"Rahul": "rahul"}, "u2": {"Rahul": "rahul"}})
    agent = MnemeAgent(service, model)
    clock = datetime(2026, 1, 1, tzinfo=UTC)
    try:
        if args.interactive:
            while True:
                text = input("You (quit to exit)> ").strip()
                if text == "quit":
                    break
                _, answer = await agent.turn(
                    owner="u1",
                    session="interactive",
                    event=uuid4().hex,
                    text=text,
                    now=datetime.now(UTC),
                )
                print(f"Mneme> {answer}")
            return
        cases = (
            json.loads(line)
            for line in (ROOT / "cases.jsonl").read_text(encoding="utf-8").splitlines()
        )
        case = next((case for case in cases if case["id"] == args.case), None)
        if case is None:
            raise ValueError(f"Unknown case: {args.case}")
        for index, turn in enumerate(case["turns"]):
            owner = turn.get("owner", case["owner"])
            decision, answer = await agent.turn(
                owner=owner,
                session=str(turn["session"]),
                event=f"turn-{index}",
                text=turn["text"],
                now=clock + timedelta(seconds=index),
            )
            print(f"[{owner} / session {turn['session']}] {turn['text']}")
            print(f"  {decision.operation} · {answer}")
        print(f"Model calls: {agent.calls}")
    finally:
        store.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="ACCEPTANCE")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument(
        "--db", help="SQLite path (interactive defaults to local/mneme.db)"
    )
    parser.add_argument("--model", choices=["scripted", "local"], default="scripted")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
