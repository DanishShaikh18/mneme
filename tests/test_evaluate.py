import asyncio

from mneme.evaluate import (
    answer_matches,
    load_cases,
    recent_dialogue,
    replay,
    retrieval_benchmark,
)


def test_retrieval_benchmark_and_answer_scoring():
    benchmark = retrieval_benchmark()
    assert benchmark["filtered_candidates"] == 8
    assert benchmark["recall_at_5"] == 0.75
    assert benchmark["false_evidence"] == 0
    assert answer_matches("Pune, Mumbai", ["Mumbai", "Pune"], "current")
    assert answer_matches("Unknown.", [], "as_of")
    assert not answer_matches("Mumbai", [], "current")


def test_replay_and_dialogue_baseline():
    async def scenario():
        cases = load_cases("train", "ACCEPTANCE")
        persistent = await replay(cases, "scripted", "persistent")
        recent = await recent_dialogue(cases, "scripted")
        assert persistent["write_precision"] == 1
        assert persistent["write_recall"] == 1
        assert persistent["answer_accuracy"] == 1
        assert persistent["counts"]["deletion_failures"] == 0
        assert recent["queries"] == persistent["counts"]["queries"]

    asyncio.run(scenario())
