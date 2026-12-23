"""Coordinate one sequential user turn with the memory store."""

from dataclasses import dataclass
from datetime import datetime

from mneme.memory import Decision, Proposal, decide, normalize
from mneme.store import Store, utc_stamp


@dataclass(frozen=True)
class Outcome:
    decision: Decision
    reset_owner_sessions: bool = False


class MemoryService:
    def __init__(self, store: Store, subjects: dict[str, dict[str, str]]):
        self.store = store
        self.subjects = subjects
        self.pending: dict[tuple[str, str], Decision] = {}
        self.context: dict[tuple[str, str], tuple[str, str]] = {}

    def process(
        self,
        *,
        owner: str,
        session: str,
        event: str,
        text: str,
        proposal: Proposal | None,
        now: datetime,
    ) -> Outcome:
        """Process a turn once. The host supplies identity and observation time."""
        key = (owner, session)
        pending = self.pending.get(key)
        next_pending = None
        next_context = None
        reset = False
        with self.store.transaction():
            sequence = self.store.record_event(owner, event, now)
            if sequence is None:
                return Outcome(Decision("ignore", reason="Event already processed."))
            if pending and normalize(text).rstrip(".!") in ("yes", "yes, forget it"):
                decision = Decision(
                    "forget", pending.subject, pending.field, pending.value
                )
                self.store.apply(decision, owner, event, utc_stamp(now), sequence)
                reset = True
            elif proposal is None:
                decision = Decision("ignore", reason="No proposal.")
            else:
                active = self.store.facts(owner, proposal.subject, proposal.field)
                fields = self.store.active_fields(
                    owner, proposal.subject, proposal.value
                )
                decision = decide(
                    proposal,
                    text,
                    self.subjects.get(owner, {}),
                    active,
                    self.context.get(key),
                    fields == [proposal.field],
                )
                if decision.operation == "forget":
                    if self.store.has_value(owner, decision):
                        next_pending = decision
                        decision = Decision(
                            "clarify",
                            decision.subject,
                            decision.field,
                            decision.value,
                            reason=(
                                f"Forget {decision.subject}'s {decision.field} "
                                f"value {decision.value} from all history?"
                            ),
                        )
                    else:
                        decision = Decision(
                            "clarify", reason="No matching memory found."
                        )
                else:
                    self.store.apply(decision, owner, event, utc_stamp(now), sequence)
                if decision.operation in ("create", "add", "replace", "retire"):
                    next_context = (decision.subject, decision.field)
        # Update session state only after the database commit succeeds.
        if reset:
            self.pending = {k: v for k, v in self.pending.items() if k[0] != owner}
            self.context = {k: v for k, v in self.context.items() if k[0] != owner}
        else:
            self.pending.pop(key, None)
            self.context.pop(key, None)
            if next_pending:
                self.pending[key] = next_pending
            if next_context:
                self.context[key] = next_context
        return Outcome(decision, reset)
