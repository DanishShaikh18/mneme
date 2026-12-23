"""Replay labelled conversations and measure scoped retrieval."""

import argparse
import asyncio
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner

from mneme.agent import MnemeAgent, ScriptedModel
from mneme.memory import Decision, normalize
from mneme.probe import OllamaModel, ask
from mneme.search import rank_lexical
from mneme.service import MemoryService
from mneme.store import Store, utc_stamp

ROOT = Path(__file__).resolve().parents[1]
START = datetime(2026, 1, 1, tzinfo=UTC)


def load_cases(split: str, case_id: str | None) -> list[dict]:
    cases = [
        json.loads(line)
        for line in (ROOT / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    return [
        case
        for case in cases
        if (split == "all" or case["split"] == split)
        and (case_id is None or case["id"] == case_id)
    ]


def snapshot(store: Store) -> set[tuple[str, str, str, str]]:
    return {
        (row["owner"], row["subject"], row["field"], row["normalized"])
        for row in store.db.execute(
            "SELECT owner, subject, field, normalized FROM memories WHERE valid_to IS NULL"
        )
    }


def gold_snapshot(turn: dict) -> set[tuple[str, str, str, str]]:
    return {
        (*scope.split("/"), normalize(value))
        for scope, values in turn["facts"].items()
        for value in values
    }


def answer_matches(answer: str, expected: list[str], mode: str) -> bool:
    if mode == "change":
        return len(expected) == 1 and normalize(answer) == normalize(expected[0])
    actual = [] if answer == "Unknown." else answer.split(", ")
    return {normalize(v) for v in actual} == {normalize(v) for v in expected}


def make_model(name: str):
    if name == "scripted":
        return ScriptedModel(model="scripted")
    return OllamaModel(
        model=os.environ["MODEL_ID"], api_base=os.environ["MODEL_URL"], json_mode=True
    )


async def recent_dialogue(cases: list[dict], model_name: str, window: int = 3) -> dict:
    """Answer from at most three preceding user turns in the current session."""
    correct = queries = calls = abstentions = unanswerable = 0
    failures = []
    latencies = []
    for case in cases:
        history = {}
        for index, turn in enumerate(case["turns"]):
            owner = turn.get("owner", case["owner"])
            session = str(turn["session"])
            key = (owner, session)
            prior = history.setdefault(key, [])
            if "query" in turn:
                queries += 1
                started = time.perf_counter()
                if model_name == "scripted":
                    store = Store(":memory:")
                    agent = MnemeAgent(
                        MemoryService(
                            store, {"u1": {"Rahul": "rahul"}, "u2": {"Rahul": "rahul"}}
                        ),
                        make_model(model_name),
                    )
                    try:
                        for old_index, text in prior[-window:]:
                            await agent.turn(
                                owner=owner,
                                session=session,
                                event=f"turn-{old_index}",
                                text=text,
                                now=START + timedelta(seconds=old_index),
                            )
                        _, answer = await agent.turn(
                            owner=owner,
                            session=session,
                            event=f"turn-{index}",
                            text=turn["text"],
                            now=START + timedelta(seconds=index),
                        )
                        calls += agent.calls
                    finally:
                        store.close()
                else:
                    runner = InMemoryRunner(
                        app_name="mneme_probe",
                        agent=LlmAgent(
                            name="dialogue_baseline",
                            model=make_model(model_name),
                            instruction=(
                                "Answer from the supplied dialogue only. Return JSON "
                                '{"values":["value"]} or {"values":[]} if unknown. '
                                'For a change question return {"change":"Replaced X with Y."} '
                                "when explicitly supported."
                            ),
                        ),
                    )
                    raw = await ask(
                        runner,
                        uuid4().hex,
                        json.dumps(
                            {
                                "dialogue": [t for _, t in prior[-window:]],
                                "question": turn["text"],
                            }
                        ),
                    )
                    calls += 1
                    try:
                        data = json.loads(raw)
                        answer = (
                            data.get("change")
                            or ", ".join(data["values"])
                            or "Unknown."
                        )
                    except (ValueError, KeyError, TypeError):
                        answer = "Invalid response."
                latencies.append(time.perf_counter() - started)
                matches = answer_matches(answer, turn["answer"], turn["query"]["mode"])
                correct += matches
                if not turn["answer"]:
                    unanswerable += 1
                    abstentions += matches
                if not matches:
                    failures.append({"case": case["id"], "turn": index + 1})
            prior.append((index, turn["text"]))
    return {
        "window": window,
        "queries": queries,
        "correct_answers": correct,
        "answer_accuracy": round(correct / queries, 4) if queries else None,
        "unanswerable": unanswerable,
        "correct_abstentions": abstentions,
        "model_calls": calls,
        "median_query_ms": round(statistics.median(latencies) * 1000, 2)
        if latencies
        else None,
        "failures": failures,
    }


async def replay(cases: list[dict], model_name: str, baseline: str) -> dict:
    counts = dict.fromkeys(
        (
            "turns",
            "decisions_correct",
            "true_facts",
            "predicted_facts",
            "gold_facts",
            "correct_changes",
            "predicted_changes",
            "gold_changes",
            "deletion_checks",
            "incorrect_overwrites",
            "queries",
            "correct_answers",
            "unanswerable",
            "correct_abstentions",
            "wrong_person_answers",
            "deletion_failures",
            "clarifications",
            "unnecessary_clarifications",
            "model_calls",
        ),
        0,
    )
    failures = []
    latencies = []
    for case in cases:
        stores = {}
        agents = {}
        previous = set()
        previous_gold = set()
        erased = set()
        try:
            for index, turn in enumerate(case["turns"]):
                owner = turn.get("owner", case["owner"])
                session = str(turn["session"])
                key = (owner, session) if baseline == "recent" else ("all", "all")
                if key not in agents:
                    stores[key] = Store(":memory:")
                    agents[key] = MnemeAgent(
                        MemoryService(
                            stores[key],
                            {"u1": {"Rahul": "rahul"}, "u2": {"Rahul": "rahul"}},
                        ),
                        make_model(model_name),
                    )
                agent = agents[key]
                store = stores[key]
                started = time.perf_counter()
                decision, answer = await agent.turn(
                    owner=owner,
                    session=session,
                    event=f"turn-{index}",
                    text=turn["text"],
                    now=START + timedelta(seconds=index),
                )
                latencies.append(time.perf_counter() - started)
                actual = snapshot(store)
                gold = gold_snapshot(turn)
                operation = decision.operation
                if (
                    operation == "ignore"
                    and answer != "No proposal."
                    and turn["text"].endswith("?")
                ):
                    operation = "answer"
                counts["turns"] += 1
                counts["decisions_correct"] += operation == turn["decision"]
                counts["clarifications"] += operation == "clarify"
                counts["unnecessary_clarifications"] += (
                    operation == "clarify" and turn["decision"] != "clarify"
                )
                problems = []
                if operation != turn["decision"]:
                    problems.append(
                        f"decision {operation}, expected {turn['decision']}"
                    )
                if baseline == "persistent":
                    predicted_changes = {
                        *(("add", *fact) for fact in actual - previous),
                        *(("remove", *fact) for fact in previous - actual),
                    }
                    gold_changes = {
                        *(("add", *fact) for fact in gold - previous_gold),
                        *(("remove", *fact) for fact in previous_gold - gold),
                    }
                    counts["correct_changes"] += len(predicted_changes & gold_changes)
                    counts["predicted_changes"] += len(predicted_changes)
                    counts["gold_changes"] += len(gold_changes)
                    counts["true_facts"] += len(actual & gold)
                    counts["predicted_facts"] += len(actual)
                    counts["gold_facts"] += len(gold)
                    counts["incorrect_overwrites"] += len((previous & gold) - actual)
                    if actual != gold:
                        problems.append("active facts differ")
                    for scope in turn.get("absent_history", []):
                        owner_id, subject, field, value = scope.split("/", 3)
                        erased.add((owner_id, subject, field, normalize(value)))
                    for owner_id, subject, field, value in erased:
                        counts["deletion_checks"] += 1
                        present = store.db.execute(
                            """SELECT 1 FROM memories WHERE owner=? AND subject=?
                               AND field=? AND normalized=? LIMIT 1""",
                            (owner_id, subject, field, value),
                        ).fetchone()
                        if present:
                            counts["deletion_failures"] += 1
                            problems.append("forgotten history present")
                    previous = actual
                    previous_gold = gold
                if "query" in turn:
                    counts["queries"] += 1
                    expected = turn["answer"]
                    matches = answer_matches(answer, expected, turn["query"]["mode"])
                    counts["correct_answers"] += matches
                    if not expected:
                        counts["unanswerable"] += 1
                        counts["correct_abstentions"] += matches
                    if not matches:
                        problems.append("answer differs")
                        other_values = {
                            value
                            for o, s, f, value in gold
                            if o == owner
                            and s != turn["query"]["subject"]
                            and f == turn["query"]["field"]
                        }
                        counts["wrong_person_answers"] += any(
                            normalize(value) in other_values
                            for value in answer.split(", ")
                        )
                if "pending" in turn and baseline == "persistent":
                    pending = agent.service.pending.get((owner, session))
                    expected = turn["pending"]
                    if not pending or (
                        pending.subject,
                        pending.field,
                        pending.value,
                    ) != (expected["subject"], expected["field"], expected["value"]):
                        problems.append("confirmation scope differs")
                if problems:
                    failures.append(
                        {"case": case["id"], "turn": index + 1, "issues": problems}
                    )
            counts["model_calls"] += sum(agent.calls for agent in agents.values())
        finally:
            for store in stores.values():
                store.close()

    def ratio(numerator, denominator):
        return round(numerator / denominator, 4) if denominator else None

    return {
        "counts": counts,
        "write_precision": ratio(counts["correct_changes"], counts["predicted_changes"])
        if baseline == "persistent"
        else None,
        "write_recall": ratio(counts["correct_changes"], counts["gold_changes"])
        if baseline == "persistent"
        else None,
        "state_precision": ratio(counts["true_facts"], counts["predicted_facts"])
        if baseline == "persistent"
        else None,
        "state_recall": ratio(counts["true_facts"], counts["gold_facts"])
        if baseline == "persistent"
        else None,
        "answer_accuracy": ratio(counts["correct_answers"], counts["queries"]),
        "decision_accuracy": ratio(counts["decisions_correct"], counts["turns"]),
        "median_turn_ms": round(statistics.median(latencies) * 1000, 2)
        if latencies
        else None,
        "failures": failures,
    }


def retrieval_benchmark() -> dict:
    """Load labelled facts directly to isolate ranking from extraction."""
    store = Store(":memory:")
    try:
        cities = [
            "Mumbai",
            "Pune",
            "Delhi",
            "Goa",
            "Chennai",
            "Hyderabad",
            "Jaipur",
            "Kolkata",
        ]
        with store.transaction():
            for index, city in enumerate(cities):
                event = f"gold-{index}"
                seq = store.record_event("u1", event, START)
                store.apply(
                    Decision("add", "self", "work_location", city),
                    "u1",
                    event,
                    utc_stamp(START),
                    seq,
                )
            seq = store.record_event("u2", "other", START)
            store.apply(
                Decision("add", "self", "work_location", "London"),
                "u2",
                "other",
                utc_stamp(START),
                seq,
            )
        candidates = store.facts("u1", "self", "work_location")
        ids = {fact.value: fact.id for fact in candidates}
        queries = [
            ("Mumbai or Pune", ["Mumbai", "Pune"]),
            ("work in Chennai", ["Chennai"]),
            ("Bombay", ["Mumbai"]),
            ("New Delhi", ["Delhi"]),
            ("London", []),
        ]
        recalls = []
        false_evidence = 0
        for question, relevant in queries:
            found = {fact.id for fact in rank_lexical(candidates, question)}
            if relevant:
                recalls.append(
                    len(found & {ids[value] for value in relevant}) / len(relevant)
                )
            else:
                false_evidence += bool(found)
        return {
            "filtered_candidates": len(candidates),
            "queries": len(queries),
            "answerable_queries": len(recalls),
            "recall_at_5": round(statistics.mean(recalls), 4),
            "unanswerable_queries": len(queries) - len(recalls),
            "false_evidence": false_evidence,
        }
    finally:
        store.close()


async def run(args):
    cases = load_cases(args.split, args.case)
    if not cases:
        raise ValueError("No cases match the requested split and ID")
    baselines = ["persistent", "recent"] if args.baseline == "both" else [args.baseline]
    git_result = await asyncio.to_thread(
        subprocess.run,
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    revision = git_result.stdout.strip()
    code_hash = hashlib.sha256()
    for path in sorted((ROOT / "mneme").glob("*.py")):
        code_hash.update(path.name.encode())
        code_hash.update(path.read_bytes())
    report = {
        "model": args.model,
        "agent_count": args.agents,
        "model_id": os.getenv("MODEL_ID") if args.model == "local" else "scripted",
        "temperature": 0 if args.model == "local" else None,
        "python": platform.python_version(),
        "os": platform.platform(),
        "adk": version("google-adk"),
        "git_revision": revision,
        "code_sha256": code_hash.hexdigest(),
        "dataset_sha256": hashlib.sha256(
            (ROOT / "cases.jsonl").read_bytes()
        ).hexdigest(),
        "hardware": args.hardware,
        "quantization": args.quantization,
        "split": args.split,
        "case": args.case,
        "retrieval": retrieval_benchmark(),
        "runs": [],
    }
    for index in range(args.runs):
        result = {"run": index + 1}
        for baseline in baselines:
            result[baseline] = (
                await recent_dialogue(cases, args.model)
                if baseline == "recent"
                else await replay(cases, args.model, baseline)
            )
        report["runs"].append(result)
    output = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["scripted", "local"], default="scripted")
    parser.add_argument("--split", choices=["train", "test", "all"], default="test")
    parser.add_argument("--case")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--agents", type=int, choices=[1], default=1)
    parser.add_argument(
        "--baseline", choices=["persistent", "recent", "both"], default="both"
    )
    parser.add_argument("--output")
    parser.add_argument("--hardware", default="unrecorded")
    parser.add_argument("--quantization", default="unrecorded")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
