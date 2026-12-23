import asyncio

from google.adk.runners import InMemoryRunner
from google.genai import types

from adk_apps.mneme_web import agent as web
from mneme.agent import MnemeAgent, ScriptedModel
from mneme.service import MemoryService
from mneme.store import Store


def test_adk_web_entry_reuses_memory_across_sessions(monkeypatch):
    async def scenario():
        store = Store(":memory:")
        runtime = MnemeAgent(MemoryService(store, {}), ScriptedModel(model="scripted"))
        monkeypatch.setattr(web, "_runtime", runtime)
        runner = InMemoryRunner(app_name="web_test", agent=web.root_agent)

        async def send(session, text):
            message = types.Content(role="user", parts=[types.Part(text=text)])
            answer = ""
            async for event in runner.run_async(
                user_id="user", session_id=session, new_message=message
            ):
                if event.is_final_response() and event.content:
                    answer = "".join(part.text or "" for part in event.content.parts)
            return answer

        try:
            for session in ("first", "second"):
                await runner.session_service.create_session(
                    app_name="web_test", user_id="user", session_id=session
                )
            assert await send("first", "I prefer Mumbai for work.") == "Recorded."
            assert await send("second", "Which work locations do I prefer?") == "Mumbai"
            assert "Forget" in await send(
                "second", "Forget that I prefer Mumbai for work."
            )
            assert await send("second", "Yes.") == "Forgot the confirmed value."
            assert (
                await send("first", "Which work locations do I prefer?") == "Unknown."
            )
        finally:
            store.close()

    asyncio.run(scenario())
