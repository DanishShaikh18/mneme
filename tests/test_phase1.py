import json
import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from mneme.probe import apply_proposal

ROOT = Path(__file__).resolve().parents[1]


def test_fixture_inventory():
    cases = [
        json.loads(line)
        for line in (ROOT / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(cases) == 30
    assert len({case["id"] for case in cases}) == 30
    assert sum(case["split"] == "test" for case in cases) == 10
    family_splits = {}
    for case in cases:
        family_splits.setdefault(case["family"], set()).add(case["split"])
        for turn in case["turns"]:
            assert {"text", "session", "decision", "facts"} <= turn.keys()
    assert all(len(splits) == 1 for splits in family_splits.values())
    acceptance = next(case for case in cases if case["id"] == "ACCEPTANCE")
    assert acceptance["turns"][-1]["absent_history"] == ["u1/self/work_location/Mumbai"]


def test_probe_rejects_invalid_proposals_without_writing():
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE facts (value TEXT NOT NULL)")
        with pytest.raises(ValidationError):
            apply_proposal(db, '{"operation":"invalid"}', "I prefer Mumbai for work.")
        proposal = json.dumps(
            {
                "operation": "create",
                "subject": "self",
                "field": "work_location",
                "value": "Pune",
                "evidence": "I prefer Mumbai for work.",
            }
        )
        with pytest.raises(ValueError):
            apply_proposal(db, proposal, "I prefer Mumbai for work.")
        assert db.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 0
