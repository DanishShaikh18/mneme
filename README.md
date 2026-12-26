# Mneme

Mneme is a Google ADK assistant that remembers career preferences across conversations. It records explicit changes, answers questions about current and past preferences, and forgets selected memories after confirmation. Deterministic Python rules validate changes, while SQLite keeps facts across sessions.

## Quick start

Use Python 3.11 from the repository root. In PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m mneme.demo --case ACCEPTANCE --model scripted
```

If activation is unavailable, run `.\.venv\Scripts\python.exe` in place of `python`. On macOS or Linux, create the environment with `python3.11 -m venv .venv` and activate it with `source .venv/bin/activate`.

The acceptance run remembers Mumbai, recalls it in a new session, replaces it with Pune, explains the change, confirms forgetting Mumbai and checks history. A second owner's Mumbai preference remains available. Scripted mode runs offline.

## ADK Web

Mneme includes an entry point for Google's built-in ADK Web playground. From the repository root, with the virtual environment active, run

```powershell
python -m google.adk.cli web adk_apps
```

Open the URL printed in the terminal and select `mneme_web`. The default scripted model works offline. Facts persist in `local/adk-web.db`. Set `MNEME_WEB_DB` to choose a different database. Set `MNEME_MODEL=local` alongside `MODEL_ID` and `MODEL_URL` before starting the server to use Ollama.

The screenshots show the built-in ADK Web interface running the scripted model.

### Correction and change history

![ADK Web showing Mumbai replaced with Pune](docs/screenshots/01-correction.png)

### Recall in a new session

![ADK Web recalling Pune in a new session](docs/screenshots/02-fresh-session.png)

### Confirm forgetting

![ADK Web asking for confirmation to forget Mumbai](docs/screenshots/03-forget-confirmation.png)

![ADK Web recalling Pune after confirmed forgetting](docs/screenshots/04-after-forgetting.png)

The bridge invalidates Mneme's internal agent sessions after forgetting. ADK Web retains its own displayed conversation history until its session is removed. Use synthetic data in the playground.

## Local model

Start Ollama with a locally available model. Set the endpoint and model name for your installation.

```powershell
$env:MODEL_ID = "qwen3-vl:2b-instruct"
$env:MODEL_URL = "http://127.0.0.1:11434"
python -m mneme.probe
python -m mneme.demo --case ACCEPTANCE --model local
```

The tested Windows installation used port 11435 because the server on 11434 could not locate its llama-server executable. Starting the installed Ollama executable with `OLLAMA_HOST=127.0.0.1:11435` and `serve` worked. Set `MODEL_URL` to that port when using it.

For an interactive session

```powershell
python -m mneme.demo --interactive --model scripted
python -m mneme.demo --interactive --model local
```

Try `I prefer Mumbai for work.`, `Also Pune.` and `Which work locations do I prefer?`. Type `quit` to exit. Interactive mode stores facts in `local/mneme.db`. Use `--db path/to/file.db` to choose another database. Case demos use an in-memory database by default.

## Architecture

```text
User turn
  -> ADK agent proposes a memory operation or query
  -> Python validates attribution, evidence and the operation
  -> MemoryService applies the decision in a SQLite transaction
  -> Scoped lookup returns current, historical or change evidence
  -> Host formats the answer
```

| Module | Responsibility |
|---|---|
| `mneme/agent.py` | ADK runner, proposal routing, scripted model and session lifecycle |
| `mneme/memory.py` | Typed proposals, normalization and deterministic decisions |
| `mneme/service.py` | Sequential turn processing and pending confirmation |
| `mneme/store.py` | SQLite transactions, event deduplication and time intervals |
| `mneme/search.py` | Scoped lookup, change formatting and lexical ranking |
| `mneme/probe.py` | Ollama HTTP adapter and integration smoke test |
| `mneme/demo.py` | Case replay and interactive CLI |
| `mneme/evaluate.py` | Labelled replay, dialogue comparison and retrieval benchmark |
| `adk_apps/mneme_web/` | Entry point for the built-in ADK Web playground |
| `cases.jsonl` | Thirty synthetic conversations with turn-level labels |
| `tests/` | Deterministic and ADK integration checks |
| `reports/` | Recorded scripted and local benchmark results |

A session contains short-lived ADK dialogue. Durable facts live in SQLite and are retrieved using the host-supplied owner, subject, field and observation time. A replacement closes the previous interval and opens the new value in one transaction. Event IDs make retries idempotent. Equal timestamps can be distinguished by event sequence.

Forgetting requires confirmation of the exact subject, field and value on the next turn in that session. Mneme removes matching active and historical rows and invalidates that owner's live ADK sessions. Event IDs remain for replay deduplication. This deletion behavior covers Mneme's stored facts and live sessions. External model logs and backups are outside its deletion scope.

## Evaluation

```powershell
python -m mneme.demo --case M04 --model scripted
python -m mneme.evaluate --model scripted --split all --output reports/phase4-scripted.json
python -m mneme.evaluate --model local --agents 1 --split test --quantization Q4_K_M --output reports/phase4-local.json
python -m mneme.evaluate --model local --case M23 --runs 3 --baseline persistent
```

Pass `--hardware` to record the machine. Reports include the starting Git revision, code and dataset hashes, model settings, counts, latency and failures. The held-out split contains ten conversations grouped by scenario family. Write metrics compare fact additions and removals after each turn. Query scoring compares normalized answer sets or change descriptions. The recent-dialogue baseline sees up to three preceding user turns in the same session.

| Measured run | Decisions | Write precision | Write recall | Query answers |
|---|---:|---:|---:|---:|
| Scripted, all cases | 100/100 | 68/68 | 68/68 | 18/18 |
| Qwen3-VL 2B, held-out | 22/32 | 12/12 | 12/26 | 4/4 |

The scripted dialogue baseline answered 15/18 queries. The local dialogue baseline answered 4/4. The local run made six unnecessary clarifications and missed valid writes. The held-out run contained zero labelled deletion checks. The scripted run passed three labelled deletion checks. Three repeats each of M21, M23 and M27 are recorded in `reports/`.

The tested machine used Windows, Python 3.11.18, Google ADK 2.17.1, Ollama 0.40.18, a Ryzen 5 7535HS and an RTX 3050 6 GB. The local model used Q4_K_M and temperature 0. The model can miss third-person assertions and short follow-ups.

An isolated eight-fact lexical benchmark achieved Recall@5 of 0.75 across four answerable queries and returned no evidence for one unanswerable query. The synonym Bombay was missed. Supported list and change questions use complete scoped lookups. Dense retrieval and a second agent were deferred because the conversation cases provide little evidence that either would improve answers.

## Scope

Mneme supports current city, preferred role and preferred work location. It handles direct assertions and explicit corrections using validated patterns. Temporary travel, hypothetical moves and quoted claims do not create durable facts. Ambiguous changes require clarification. Historical questions use observation time. Turns are processed sequentially using synthetic data for the included cases.

## Release verification

A fresh Windows Python 3.11.18 environment installed from `requirements.txt` and passed dependency checks, Ruff and all 18 tests. The scripted acceptance and M04 runs passed. The full scripted evaluation reproduced 100/100 decisions and 18/18 answers. A separate interactive process recalled a fact from the same SQLite file. The local-model probe and acceptance run also passed on the tested Ollama setup.
