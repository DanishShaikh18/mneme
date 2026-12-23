"""Single ADK agent with host-controlled memory decisions and retrieval."""

import json
import re
from datetime import datetime
from typing import Literal
from uuid import uuid4

from google.adk.agents import LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types
from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from mneme.memory import Decision, FieldName, Proposal
from mneme.search import format_change, format_values, latest_change, lookup
from mneme.service import MemoryService


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str
    field: FieldName
    mode: Literal["current", "as_of", "change"]
    at: datetime | None = None

    @model_validator(mode="after")
    def check_time(self):
        if self.mode == "as_of" and (
            self.at is None or self.at.tzinfo is None or self.at.utcoffset() is None
        ):
            raise ValueError("Historical queries require a timezone-aware time")
        return self


class Route(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["memory", "query", "none", "clarify"]
    proposal: Proposal | None = None
    query: Query | None = None

    @model_validator(mode="after")
    def check_action(self):
        if (self.action == "memory") != (self.proposal is not None):
            raise ValueError("Memory action requires exactly one proposal")
        if (self.action == "query") != (self.query is not None):
            raise ValueError("Query action requires exactly one query")
        return self


INSTRUCTION = (
    "Classify the current user_text in the input JSON. Return one JSON object. "
    'For an explicit preference return {"action":"memory","proposal":'
    '{"operation":"create","subject":"self","field":"work_location",'
    '"value":"Mumbai"}}. '
    "Omit evidence. The host checks the entire user_text against the proposal. "
    "Operations are create, add, replace, retire, forget, clarify, ignore. "
    "For replace include target with the old value. Fields are work_location, "
    "preferred_role, current_city. I means self; use known_subjects for names. "
    'For a question return {"action":"query","query":{"subject":"self",'
    '"field":"work_location","mode":"current"}}. '
    "Use mode change for what changed, or as_of with at as an ISO timestamp. "
    'For ambiguous changes return {"action":"clarify"}. '
    'For hypotheticals, quoted claims or unrelated text return {"action":"none"}. '
    "Use followup for short same-session references. A statement such as "
    "'I prefer Mumbai for work.' is a memory action with operation create. "
    "A question such as 'Which cities do I prefer?' is a query action. "
    "Follow the task in the input. Output only the JSON object."
)


class ScriptedModel(BaseLlm):
    """Deterministic text parser for the supported demo grammar."""

    async def generate_content_async(self, llm_request, stream=False):
        payload = json.loads(llm_request.contents[-1].parts[0].text)
        route = scripted_route(payload)
        yield LlmResponse(
            content=types.Content(
                role="model", parts=[types.Part(text=route.model_dump_json())]
            )
        )


def scripted_route(payload: dict) -> Route:
    text = payload["user_text"]
    sentence = text.strip().rstrip(".")
    subjects = {"I": "self", **payload["known_subjects"]}
    followup = payload.get("followup")
    if sentence.casefold().startswith(("actually, change that", "change that")):
        return Route(action="clarify")
    if sentence.casefold().startswith(("would ", "could ", "might ")):
        return Route(action="none")

    def proposal(operation, subject, field, value, target=None):
        return Route(
            action="memory",
            proposal=Proposal(
                operation=operation,
                subject=subject,
                field=field,
                value=value,
                target=target,
                evidence=text,
            ),
        )

    for name, subject in subjects.items():
        prefix = re.escape(name)
        for field, suffix, verb in (
            ("work_location", " for work", "prefer" if name == "I" else "prefers"),
            ("preferred_role", " roles", "prefer" if name == "I" else "prefers"),
        ):
            match = re.fullmatch(
                rf"{prefix} {verb} (.+) instead of (.+){suffix}",
                sentence,
                re.IGNORECASE,
            )
            if match:
                return proposal("replace", subject, field, match[1], match[2])
            match = re.fullmatch(
                rf"{prefix} (also )?{verb} (.+){suffix}", sentence, re.IGNORECASE
            )
            if match:
                return proposal(
                    "add" if match[1] else "create", subject, field, match[2]
                )
            match = re.fullmatch(
                rf"Forget that {prefix} (?:{verb}|preferred) (.+){suffix}",
                sentence,
                re.IGNORECASE,
            )
            if match:
                return proposal("forget", subject, field, match[1])
        verb = "live" if name == "I" else "lives"
        match = re.fullmatch(rf"{prefix} {verb} in (.+)", sentence, re.IGNORECASE)
        if match:
            return proposal("create", subject, "current_city", match[1])
        match = re.fullmatch(rf"{prefix} moved to (.+)", sentence, re.IGNORECASE)
        if match:
            return proposal("replace", subject, "current_city", match[1])
        match = re.fullmatch(
            rf"Forget that {prefix} lived in (.+)", sentence, re.IGNORECASE
        )
        if match:
            return proposal("forget", subject, "current_city", match[1])
    match = re.fullmatch(r"Also (.+)", sentence, re.IGNORECASE)
    if match and followup:
        return proposal("add", followup[0], followup[1], match[1])
    match = re.fullmatch(r"(.+) instead of (.+)", sentence, re.IGNORECASE)
    if match and followup:
        return proposal("replace", followup[0], followup[1], match[1], match[2])
    match = re.fullmatch(r"Drop (.+) for now", sentence, re.IGNORECASE)
    if match:
        field = followup[1] if followup and followup[0] == "self" else "work_location"
        return proposal("retire", "self", field, match[1])
    match = re.fullmatch(r"I no longer want (.+) roles", sentence, re.IGNORECASE)
    if match:
        return proposal("retire", "self", "preferred_role", match[1])
    if text.strip().endswith("?"):
        lower = text.casefold()
        field = (
            "preferred_role"
            if "role" in lower
            else "current_city"
            if "live" in lower or "city" in lower
            else "work_location"
        )
        timestamp = re.search(r"\bas of ([^\s?]+)", text, re.IGNORECASE)
        mode = "as_of" if timestamp else "change" if "changed" in lower else "current"
        subject = next(
            (
                sid
                for name, sid in subjects.items()
                if name != "I" and name.casefold() in lower
            ),
            "self",
        )
        return Route(
            action="query",
            query=Query(
                subject=subject,
                field=field,
                mode=mode,
                at=timestamp[1] if timestamp else None,
            ),
        )
    return Route(action="none")


class MnemeAgent:
    def __init__(self, service: MemoryService, model: BaseLlm):
        self.service = service
        self.runner = InMemoryRunner(
            app_name="mneme",
            agent=LlmAgent(name="memory_agent", model=model, instruction=INSTRUCTION),
        )
        self.sessions: dict[tuple[str, str], str] = {}
        self.calls = 0

    async def reset_owner(self, owner: str) -> None:
        session_ids = [
            self.sessions.pop(key) for key in list(self.sessions) if key[0] == owner
        ]
        for session_id in session_ids:
            await self.runner.session_service.delete_session(
                app_name="mneme", user_id=owner, session_id=session_id
            )

    async def route(self, owner: str, session: str, payload: dict) -> Route:
        key = (owner, session)
        session_id = self.sessions.get(key)
        if session_id is None:
            session_id = uuid4().hex
            await self.runner.session_service.create_session(
                app_name="mneme", user_id=owner, session_id=session_id
            )
            self.sessions[key] = session_id
        raw = await self.invoke(owner, session_id, payload)
        try:
            return self.parse_route(raw, payload)
        except (ValidationError, ValueError):
            repair_id = uuid4().hex
            await self.runner.session_service.create_session(
                app_name="mneme", user_id=owner, session_id=repair_id
            )
            try:
                repaired = await self.invoke(
                    owner,
                    repair_id,
                    {**payload, "repair": "Return valid schema JSON only."},
                )
                return self.parse_route(repaired, payload)
            finally:
                await self.runner.session_service.delete_session(
                    app_name="mneme", user_id=owner, session_id=repair_id
                )

    @staticmethod
    def parse_route(raw: str, payload: dict) -> Route:
        data = json.loads(raw)
        text = payload["user_text"]
        if isinstance(data, dict) and isinstance(data.get("proposal"), dict):
            # The host supplies the exact text; the memory grammar checks the claim.
            proposal = data["proposal"]
            proposal.setdefault("evidence", text)
            replacement = re.fullmatch(
                r".+? prefer(?:s)? (.+?) instead of (.+?) for work\.",
                text,
                re.IGNORECASE,
            )
            if (
                replacement
                and proposal.get("operation") in ("create", "add", "replace")
                and str(proposal.get("value", "")).casefold()
                == replacement[1].casefold()
            ):
                if (
                    proposal.get("target")
                    and proposal["target"].casefold() != replacement[2].casefold()
                ):
                    raise ValueError("Replacement target disagrees with the user")
                proposal["operation"] = "replace"
                proposal["target"] = replacement[2]
        if isinstance(data, dict) and isinstance(data.get("query"), dict):
            query = data["query"]
            timestamp = re.search(r"\bas of ([^\s?]+)", text, re.IGNORECASE)
            if timestamp:
                query.pop("as_of", None)
                query["mode"] = "as_of"
                query["at"] = timestamp[1]
            elif "changed" in text.casefold():
                query["mode"] = "change"
        route = Route.model_validate(data)
        if route.query and not payload["user_text"].strip().endswith("?"):
            raise ValueError("A query requires a question")
        if route.query:
            mentioned = {
                subject
                for name, subject in payload["known_subjects"].items()
                if re.search(rf"\b{re.escape(name)}\b", text, re.IGNORECASE)
            }
            if re.search(r"\b(I|my|me)\b", text, re.IGNORECASE):
                mentioned.add("self")
            if mentioned != {route.query.subject}:
                raise ValueError("The question must identify one known subject")
        return route

    async def invoke(self, owner: str, session_id: str, payload: dict) -> str:
        message = types.Content(
            role="user", parts=[types.Part(text=json.dumps(payload))]
        )
        raw = ""
        self.calls += 1
        async for event in self.runner.run_async(
            user_id=owner, session_id=session_id, new_message=message
        ):
            if event.is_final_response() and event.content:
                raw = "".join(part.text or "" for part in event.content.parts or [])
        return raw

    async def turn(
        self, *, owner: str, session: str, event: str, text: str, now: datetime
    ):
        if self.service.store.event_seen(owner, event):
            return Decision(
                "ignore", reason="Event already processed."
            ), "Already processed."
        key = (owner, session)
        confirming = key in self.service.pending and text.strip().casefold().rstrip(
            ".!"
        ) in (
            "yes",
            "yes, forget it",
        )
        route = Route(action="none")
        invalid = False
        if not confirming:
            payload = {
                "user_text": text,
                "task": (
                    "Route a question about stored facts."
                    if text.strip().endswith("?")
                    else "Extract the explicit memory proposal from user_text, or return none."
                ),
                "known_subjects": self.service.subjects.get(owner, {}),
                "followup": self.service.context.get(key),
            }
            try:
                route = await self.route(owner, session, payload)
            except (ValidationError, ValueError):
                # An invalid model response cannot change durable memory.
                route = Route(action="none")
                invalid = True
        outcome = self.service.process(
            owner=owner,
            session=session,
            event=event,
            text=text,
            proposal=route.proposal,
            now=now,
        )
        if invalid:
            return Decision(
                "clarify", reason="Please restate the request."
            ), "Please restate the request."
        if route.action == "clarify":
            return Decision(
                "clarify", reason="Which value should change?"
            ), "Which value should change?"
        if outcome.reset_owner_sessions:
            await self.reset_owner(owner)
            return outcome.decision, "Forgot the confirmed value."
        if route.query:
            query = route.query
            known = {"self", *self.service.subjects.get(owner, {}).values()}
            if query.subject not in known:
                return outcome.decision, "Which person do you mean?"
            if query.mode == "change":
                answer = format_change(
                    latest_change(self.service.store, owner, query.subject, query.field)
                )
            else:
                answer = format_values(
                    lookup(
                        self.service.store,
                        owner,
                        query.subject,
                        query.field,
                        as_of=query.at if query.mode == "as_of" else None,
                    )
                )
            return outcome.decision, answer
        if outcome.decision.reason:
            return outcome.decision, outcome.decision.reason
        return (
            outcome.decision,
            "Recorded." if outcome.decision.operation != "ignore" else "No change.",
        )
