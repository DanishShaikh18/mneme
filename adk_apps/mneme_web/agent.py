"""ADK Web entry point for the Mneme memory assistant."""

import os
from datetime import UTC, datetime
from pathlib import Path

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.genai import types

from mneme.agent import MnemeAgent, ScriptedModel
from mneme.probe import OllamaModel
from mneme.service import MemoryService
from mneme.store import Store

_runtime: MnemeAgent | None = None


def runtime() -> MnemeAgent:
    """Initialize the local demo runtime on its first turn."""
    global _runtime
    if _runtime is None:
        path = Path(os.getenv("MNEME_WEB_DB", "local/adk-web.db"))
        path.parent.mkdir(parents=True, exist_ok=True)
        mode = os.getenv("MNEME_MODEL", "scripted")
        if mode == "local":
            model = OllamaModel(
                model=os.environ["MODEL_ID"],
                api_base=os.environ["MODEL_URL"],
                json_mode=True,
            )
        elif mode == "scripted":
            model = ScriptedModel(model="scripted")
        else:
            raise ValueError("MNEME_MODEL must be scripted or local")
        _runtime = MnemeAgent(MemoryService(Store(path), {}), model)
    return _runtime


class MnemeWebAgent(BaseAgent):
    """Bridge ADK Web turns to the existing Mneme session runner."""

    async def _run_async_impl(self, ctx: InvocationContext):
        owner = ctx.session.user_id
        agent = runtime()
        agent.service.subjects.setdefault(owner, {"Rahul": "rahul"})
        text = "".join(part.text or "" for part in (ctx.user_content.parts or []))
        _, answer = await agent.turn(
            owner=owner,
            session=ctx.session.id,
            event=ctx.invocation_id,
            text=text,
            now=datetime.now(UTC),
        )
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            content=types.Content(role="model", parts=[types.Part(text=answer)]),
        )


root_agent = MnemeWebAgent(
    name="mneme_web",
    description="Career preference memory across ADK sessions.",
)
