"""Typed proposals and deterministic decisions for the supported assertions."""

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

FieldName = Literal["current_city", "preferred_role", "work_location"]
Operation = Literal["create", "add", "replace", "retire", "ignore", "clarify", "forget"]


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation: Operation
    subject: str
    field: FieldName
    value: str = Field(min_length=1, max_length=100)
    target: str | None = Field(default=None, max_length=100)
    evidence: str = Field(min_length=1)


def normalize(value: str) -> str:
    return " ".join(value.casefold().split())


@dataclass(frozen=True)
class Fact:
    id: int
    owner: str
    subject: str
    field: str
    value: str
    normalized: str
    valid_from: str
    valid_to: str | None
    source_event: str
    closed_by_event: str | None
    start_sequence: int
    end_sequence: int | None


@dataclass(frozen=True)
class Decision:
    operation: Operation
    subject: str = ""
    field: str = ""
    value: str = ""
    target: str | None = None
    reason: str = ""


def decide(
    proposal: Proposal,
    text: str,
    subjects: dict[str, str],
    active: list[Fact],
    followup: tuple[str, str] | None = None,
    unique_target: bool = False,
) -> Decision:
    """Validate attribution and operation against a small assertion grammar.

    subjects maps displayed names to IDs. followup is host-provided session context.
    """
    if proposal.operation in ("ignore", "clarify"):
        return Decision(proposal.operation, reason="No durable change requested.")
    names = {normalize(name): subject for name, subject in subjects.items()}
    names["i"] = "self"
    if proposal.subject not in names.values():
        return Decision("clarify", reason="Which person do you mean?")
    if proposal.evidence != text:
        return Decision("clarify", reason="Please state the preference directly.")
    value = " ".join(proposal.value.split())
    target = " ".join(proposal.target.split()) if proposal.target else None
    if not value or not re.fullmatch(r"[\w][\w .'-]{0,99}", value):
        return Decision("clarify", reason="Please provide a clear value.")
    if target and not re.fullmatch(r"[\w][\w .'-]{0,99}", target):
        return Decision("clarify", reason="Which previous value do you mean?")

    sentence = normalize(text).rstrip(".")
    operation = proposal.operation
    subject = proposal.subject
    field = proposal.field
    matches = False
    for name, subject_id in names.items():
        if subject_id != subject:
            continue
        prefer = "prefer" if name == "i" else "prefers"
        live = "live" if name == "i" else "lives"
        moved = "moved"
        if field == "work_location":
            assertion = f"{name} {prefer} {normalize(value)} for work"
        elif field == "preferred_role":
            assertion = f"{name} {prefer} {normalize(value)} roles"
        else:
            assertion = f"{name} {live} in {normalize(value)}"

        if operation in ("create", "add"):
            matches |= sentence == assertion
            if operation == "add":
                matches |= sentence == assertion.replace(
                    f"{name} {prefer} ", f"{name} also {prefer} ", 1
                )
        elif operation == "replace":
            if field == "current_city":
                matches |= sentence == f"{name} {moved} to {normalize(value)}"
            elif target:
                suffix = " for work" if field == "work_location" else " roles"
                matches |= sentence in (
                    f"{name} {prefer} {normalize(value)} instead of {normalize(target)}{suffix}",
                    f"{normalize(value)} instead of {normalize(target)}",
                )
        elif operation == "retire" and target is None:
            if field == "preferred_role":
                matches |= (
                    sentence == f"{name} no longer want {normalize(value)} roles"
                    and name == "i"
                )
            matches |= sentence == f"drop {normalize(value)} for now" and (
                followup == (subject, field) or (unique_target and subject == "self")
            )
        elif operation == "forget":
            if field == "current_city":
                verb = "lived in"
                suffix = ""
            else:
                verb = "preferred"
                suffix = " for work" if field == "work_location" else " roles"
            verbs = (verb,) if field == "current_city" else (prefer, verb)
            matches |= sentence in {
                f"forget that {name} {form} {normalize(value)}{suffix}"
                for form in verbs
            }
    if operation == "add" and sentence == f"also {normalize(value)}":
        matches |= followup == (subject, field)
    if operation == "replace" and sentence.startswith(
        normalize(value) + " instead of "
    ):
        matches = matches and followup == (subject, field)
    if not matches:
        return Decision("clarify", reason="Please clarify the person, value or change.")

    values = {fact.normalized for fact in active}
    if operation == "replace" and field == "current_city":
        target = active[0].value if active else None
        if not target:
            operation = "create"
    if operation == "replace" and (not target or normalize(target) not in values):
        return Decision("clarify", reason="Which existing value should be replaced?")
    if operation == "retire" and normalize(value) not in values:
        return Decision("clarify", reason="That active value was not found.")
    if operation == "replace" and target and normalize(target) == normalize(value):
        return Decision("ignore", reason="Already recorded.")
    if operation in ("create", "add") and normalize(value) in values:
        return Decision("ignore", reason="Already recorded.")
    if field == "current_city" and active and operation in ("create", "add"):
        return Decision(
            "clarify", reason="Please confirm the move from the current city."
        )
    return Decision(operation, subject, field, value, target)
