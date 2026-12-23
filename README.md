# Mneme

Mneme explores durable career preferences across Google ADK sessions. The portfolio goal is a reproducible lifecycle covering corrections, history, forgetting and separation of people and owners.

## Phase 1

This phase contains the acceptance fixtures, a minimal local-model integration probe and fixture checks. The full memory core and demo are planned for later phases.

The probe uses ADK's `BaseLlm` interface with Ollama's text chat endpoint. Python validates the proposal and writes the single supported assertion to SQLite. A new ADK session receives the stored fact and answers a question. The probe also checks that malformed proposals leave storage unchanged.

## Setup

Use Python 3.11. From the repository root in PowerShell run

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

Start an Ollama server with a locally available model. Set the endpoint to the server actually running on your machine.

```powershell
$env:MODEL_ID = "qwen3-vl:2b-instruct"
$env:MODEL_URL = "http://127.0.0.1:11434"
python -m mneme.probe
```

The tested Windows installation used port 11435 because the server on 11434 could not locate its llama-server executable. Starting the installed Ollama executable with `OLLAMA_HOST=127.0.0.1:11435` and `serve` worked.

## Fixtures

`cases.jsonl` contains 30 synthetic conversations. Each turn includes a decision and a snapshot of all active facts keyed by owner, subject and field. The default owner is `u1` and each turn can override it. Session IDs are scoped to the owner. `pending`, `expected_change`, `expected_history`, `absent_history` and `answer` describe additional expected outcomes. The named ACCEPTANCE case spans eight turns to cover the complete lifecycle. Other cases have three or four turns.

The split reserves ten conversations by family for final testing. Send only user text and session context to the model. Keep labels in the evaluator. M04 covers addition and retirement.

## Phase 1 results

Windows, Python 3.11.18, google-adk 2.17.1, Ollama 0.40.18, qwen3-vl:2b-instruct, Q4_K_M, temperature 0. The probe returned a valid Mumbai proposal and a fresh-session answer of Mumbai. The malformed proposal was rejected with storage unchanged. This is one smoke run.

The initial LiteLLM adapter could not load its native DLL under Windows Application Control. The text-only HTTP adapter uses the standard library and the ADK model interface.

## Build sequence

1. Acceptance cases and local integration
2. Deterministic memory core
3. Single-agent demo
4. Evaluation and focused experiments
5. Reproducible portfolio release

See the implementation plan for exit checks. After each phase run the checks, review the diff, commit the phase and push the branch to the configured remote. Keep local databases and environment files out of Git.

## Phase 2 · Deterministic memory core

`mneme.memory` defines proposals and validates the supported assertion patterns. `mneme.store` owns SQLite persistence, observation-time intervals and event deduplication. `mneme.service` processes sequential turns and manages session-local confirmation and follow-up context.

The host supplies owner, session, stable event ID and a timezone-aware observation time. A replacement and its event marker commit together. Queries at a timestamp include all events at that time. Supply the event sequence as well to inspect a particular boundary. Observation time must move forward or stay equal for each owner.

```python
from datetime import datetime, timezone
from mneme.memory import Proposal
from mneme.service import MemoryService
from mneme.store import Store

store = Store("local/memory.db")  # Create local/ first.
service = MemoryService(store, {"u1": {"Rahul": "rahul"}})
text = "I prefer Mumbai for work."
proposal = Proposal(
    operation="create",
    subject="self",
    field="work_location",
    value="Mumbai",
    evidence=text,
)
result = service.process(
    owner="u1",
    session="a",
    event="event-1",
    text=text,
    proposal=proposal,
    now=datetime.now(timezone.utc),
)
print(result.decision.operation)
print(store.facts("u1", "self", "work_location"))
store.close()
```

Forgetting requires a scoped request followed by confirmation on the next turn in the same session. The returned `reset_owner_sessions` flag tells the host to invalidate that owner's live dialogue sessions before responding. Phase 3 will connect this flag to ADK session handling. Pending confirmations and follow-up context live in the service instance and expire on restart.

The supported language is a small set of direct assertions and explicit changes. Unrecognized or ambiguous proposals request clarification. Run `python -m pytest -q` for persistence, interval, attribution, rollback, replay and confirmation checks.

## Phase 3 · Single-agent demo

Run the acceptance transcript or a smaller add/retire case through the ADK runner.

```powershell
python -m mneme.demo --case ACCEPTANCE --model scripted
python -m mneme.demo --case M04 --model scripted
python -m mneme.demo --interactive --model scripted
python -m mneme.demo --case ACCEPTANCE --model local
```

Set `MODEL_ID` and `MODEL_URL` as in the setup section for local mode. Scripted cases use an in-memory database by default. Interactive mode persists facts in `local/mneme.db`. Use `--db` to choose a different path.

The agent routes turns to typed proposals or scoped queries. The host validates writes and uses read-only lookup for current, observation-time and latest-change questions. List answers include every matching fact. Confirmation deletes the matching rows and invalidates all live ADK sessions for that owner. A later turn starts a fresh session.

The local adapter requests JSON and permits one schema repair. The host supplies the exact user text as evidence when omitted and checks the assertion grammar before writing. Explicit work-location replacements and timestamp questions receive host validation of their targets and times.

The Phase 3 acceptance transcript passed in scripted mode and in one Qwen3-VL 2B Instruct Q4_K_M run at temperature 0. Earlier local runs exposed schema copying and missed replacement targets. The compact prompt and explicit target handling resolved those failures on the final run. Broader model quality remains for Phase 4 evaluation.

## Phase 4 · Evaluation

Run the full scripted suite or the held-out local comparison.

```powershell
python -m mneme.evaluate --model scripted --split all --output reports/phase4-scripted.json
python -m mneme.evaluate --model local --agents 1 --split test --quantization Q4_K_M --output reports/phase4-local.json
python -m mneme.evaluate --model local --case M23 --runs 3 --baseline persistent
```

Supply `--hardware` to record the machine. Local mode uses the same environment variables as the demo. Reports record the dataset and code hashes, the starting Git revision, model settings, counts and failures.

The persistent run measures changes to fact sets after each turn. Write precision and recall compare added and removed facts against the labels. State precision and recall compare complete active sets. Query accuracy compares normalized answer sets or the explicit change description. Deletion checks inspect active and historical rows after a labelled purge. The recent-dialogue baseline sees up to three preceding user turns in the same owner/session and receives no durable facts. Its local mode answers directly from that dialogue. Its scripted mode reconstructs the supported grammar from the window. Query latency and full-turn latency measure different workloads.

### Recorded results

The scripted run covered 100 turns and 18 queries across all 30 cases. Persistent memory matched 100 decisions, all 68 fact changes and all 18 answers. The recent-dialogue baseline answered 15 of 18 queries correctly. Three labelled deletion checks passed.

The held-out Qwen3-VL 2B Instruct Q4_K_M run covered 32 turns and four queries. Persistent memory matched 22 decisions, 12 of 26 fact changes and four answers. Write precision was 1.00 and recall was 0.46. Six of ten clarifications were unnecessary. The dialogue baseline answered four of four queries correctly. This split contained no labelled deletion checks. The three selected cases M21, M23 and M27 were each repeated three times. Their individual results are in `reports/`.

The local model missed third-person assertions and short follow-ups in several cases. These errors remain visible in the held-out report. Use the scripted suite for deterministic lifecycle checks and the local reports for model behavior.

### Retrieval and agent experiments

The isolated lexical benchmark loads eight scoped facts directly. Recall@5 was 0.75 across four answerable queries. The unanswerable query returned no evidence. The benchmark includes a synonym miss for Bombay and Mumbai. The conversation fixtures use complete list and change lookups, with small candidate sets. Ranking has no role in their answer selection, so dense retrieval and a curator experiment were deferred. The single-agent path remains the default.
