"""Phase 1 smoke test for ADK, a local model, and a fresh session."""

import asyncio
import json
import os
import sqlite3
from urllib.request import Request, urlopen

from google.adk.agents import LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class OllamaModel(BaseLlm):
    """Text-only Ollama adapter for the Phase 1 ADK probe."""

    api_base: str
    json_mode: bool = False

    async def generate_content_async(self, llm_request, stream=False):
        instruction = llm_request.config.system_instruction or ""
        messages = [{"role": "system", "content": str(instruction)}]
        for content in llm_request.contents:
            messages.append(
                {
                    "role": "assistant" if content.role == "model" else "user",
                    "content": "".join(part.text or "" for part in content.parts or []),
                }
            )
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0},
        }
        if self.json_mode:
            body["format"] = "json"
            body["options"]["num_predict"] = 350
        payload = json.dumps(body).encode()

        def request():
            req = Request(
                f"{self.api_base.rstrip('/')}/api/chat",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urlopen(req, timeout=180) as response:
                return json.load(response)["message"]["content"]

        answer = await asyncio.to_thread(request)
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text=answer)])
        )


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: str = Field(pattern="^create$")
    subject: str = Field(pattern="^self$")
    field: str = Field(pattern="^work_location$")
    value: str = Field(min_length=1)
    evidence: str = Field(min_length=1)


def apply_proposal(db: sqlite3.Connection, raw: str, user_text: str) -> None:
    """Minimal Phase 1 host decision for the single supported assertion."""
    proposal = Proposal.model_validate_json(raw)
    if (
        proposal.evidence != user_text
        or user_text != f"I prefer {proposal.value} for work."
    ):
        raise ValueError("Proposal does not match the supported assertion")
    with db:
        db.execute("INSERT INTO facts (value) VALUES (?)", (proposal.value,))


async def ask(runner: InMemoryRunner, session_id: str, message: str) -> str:
    await runner.session_service.create_session(
        app_name="mneme_probe", user_id="demo", session_id=session_id
    )
    content = types.Content(role="user", parts=[types.Part(text=message)])
    response = ""
    async for event in runner.run_async(
        user_id="demo", session_id=session_id, new_message=content
    ):
        if event.is_final_response() and event.content:
            response = "".join(part.text or "" for part in event.content.parts or [])
    return response


async def main() -> None:
    model_id = os.environ["MODEL_ID"]
    model_url = os.environ["MODEL_URL"]
    model = OllamaModel(model=model_id, api_base=model_url)
    agent = LlmAgent(
        name="proposal_probe",
        model=model,
        instruction=(
            "For the user assertion, return a JSON proposal with operation create, "
            "subject self, field work_location, value the city, and evidence the exact "
            "user sentence. Return only JSON with keys operation, subject, field, value, evidence."
        ),
    )
    runner = InMemoryRunner(agent=agent, app_name="mneme_probe")
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE facts (value TEXT NOT NULL)")
        assertion = "I prefer Mumbai for work."
        raw = await ask(runner, "first", assertion)
        apply_proposal(db, raw, assertion)
        before = db.execute("SELECT value FROM facts").fetchall()
        try:
            apply_proposal(db, '{"operation":"invalid"}', assertion)
        except (ValidationError, ValueError):
            pass
        else:
            raise AssertionError("Malformed proposal was accepted")
        if db.execute("SELECT value FROM facts").fetchall() != before:
            raise AssertionError("Malformed proposal changed storage")
        answer_agent = LlmAgent(
            name="answer_probe",
            model=model,
            instruction="Use the supplied stored facts. Return only the city name.",
        )
        fresh_runner = InMemoryRunner(agent=answer_agent, app_name="mneme_probe")
        facts = [row[0] for row in before]
        answer = await ask(
            fresh_runner,
            "fresh",
            f"User's preferred work locations: {facts}. Return the city name.",
        )
        if answer.strip().lower().rstrip(".") != "mumbai":
            raise AssertionError(f"Unexpected answer: {answer}")
        print(f"Model: {model_id}\nProposal: {raw}\nFresh session answer: {answer}")
        print("Malformed proposal rejected; storage unchanged.")


if __name__ == "__main__":
    asyncio.run(main())
