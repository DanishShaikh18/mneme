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

The initial LiteLLM adapter could not load its native DLL under Windows Application Control. The text-only HTTP adapter uses the standard library and the ADK model interface. The full memory lifecycle remains to be implemented.

## Build sequence

1. Acceptance cases and local integration
2. Deterministic memory core
3. Single-agent demo
4. Evaluation and focused experiments
5. Reproducible portfolio release

See the implementation plan for exit checks. After each phase run the checks, review the diff, commit the phase and push the branch to the configured remote. Keep local databases and environment files out of Git.
