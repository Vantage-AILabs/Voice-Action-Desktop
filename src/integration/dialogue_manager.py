"""In-memory voice clarification state machine; never executes actions."""
from __future__ import annotations
from dataclasses import asdict, dataclass
import re
import time
from typing import Callable
from src.integration.decision_engine import DialogueDecision


@dataclass(frozen=True)
class DialogueReply:
    status: str
    reason_code: str
    request_id: str = ""
    field: str | None = None
    selected_entity_id: str | None = None
    clarified_text: str | None = None
    question: str | None = None
    execution_authorized: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Pending:
    decision: DialogueDecision
    since: float
    attempts: int = 0


_YES = {"yes", "yes please", "correct", "that's right"}
_NO = {"no", "no thanks", "cancel", "stop", "never mind"}
_OPTIONS = {
    "one": 0, "first": 0, "1": 0,
    "two": 1, "second": 1, "2": 1,
    "three": 2, "third": 2, "3": 2,
    "four": 3, "fourth": 3, "4": 3,
    "five": 4, "fifth": 4, "5": 4,
    "six": 5, "sixth": 5, "6": 5,
    "seven": 6, "seventh": 6, "7": 6,
    "eight": 7, "eighth": 7, "8": 7,
    "nine": 8, "ninth": 8, "9": 8,
    "ten": 9, "tenth": 9, "10": 9,
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", text.casefold())).strip()


class DialogueManager:
    """One active clarification, exact bound request/version/fingerprint, TTL.

    An answer never executes an action. After confirmation or selection, the
    entire proposal and all OS checks MUST be recomputed from fresh evidence.
    """

    def __init__(self, *, ttl_seconds: float = 60.0, max_attempts: int = 2,
                 clock: Callable[[], float] = time.monotonic):
        if ttl_seconds <= 0 or max_attempts < 1:
            raise ValueError("Invalid dialogue limits")
        self.ttl_seconds = ttl_seconds
        self.max_attempts = max_attempts
        self.clock = clock
        self._pending: _Pending | None = None

    def begin(self, decision: DialogueDecision) -> DialogueReply:
        if self._pending is not None:
            return DialogueReply("blocked", "pending_request_must_finish_first",
                                 self._pending.decision.request_id)
        if decision.route not in {"confirm", "choose", "clarify"}:
            return DialogueReply(decision.route, decision.reason_code,
                                 decision.request_id, question=decision.question)
        if not decision.request_id or not decision.proposal_fingerprint or not decision.workspace_version:
            return DialogueReply("blocked", "invalid_dialogue_binding", decision.request_id)
        if decision.route in {"confirm", "choose"} and not decision.candidates:
            return DialogueReply("blocked", "ungrounded_options", decision.request_id)
        self._pending = _Pending(decision, self.clock())
        return DialogueReply("awaiting_reply", decision.reason_code,
                             decision.request_id, field=decision.clarification_field,
                             question=decision.question)

    def cancel(self) -> DialogueReply:
        if self._pending is None:
            return DialogueReply("no_action", "nothing_pending")
        original = self._pending.decision.request_id
        self._pending = None
        return DialogueReply("cancelled", "user_cancelled", original)

    def reply(self, text: str, *, request_id: str, proposal_fingerprint: str,
              current_workspace_version: str, selected_entity_id: str | None = None,
              offered_entity_ids: tuple[str, ...] = (),
              accept_exact_answer: bool = False) -> DialogueReply:
        if self._pending is None:
            return DialogueReply("no_action", "no_pending_question")
        state = self._pending
        pending = state.decision
        if self.clock() - state.since > self.ttl_seconds:
            self._pending = None
            return DialogueReply("expired", "dialogue_timeout", pending.request_id)
        if (request_id != pending.request_id
                or proposal_fingerprint != pending.proposal_fingerprint
                or current_workspace_version != pending.workspace_version):
            self._pending = None
            return DialogueReply("blocked", "stale_or_mismatched_dialogue", pending.request_id)
        if not isinstance(text, str):
            return DialogueReply("blocked", "invalid_response", pending.request_id)
        if selected_entity_id is not None:
            bound_ids = {item.entity_id for item in pending.candidates}
            if selected_entity_id not in bound_ids and selected_entity_id not in offered_entity_ids:
                return DialogueReply("blocked", "selection_not_grounded", pending.request_id)
            self._pending = None
            return DialogueReply("revalidate", "user_selected_candidate_revalidate_all",
                                 pending.request_id, pending.clarification_field,
                                 selected_entity_id=selected_entity_id)
        answer = _normalize(text)
        if answer in _NO:
            return self.cancel()

        if pending.route == "confirm" and answer in _YES:
            self._pending = None
            return DialogueReply("revalidate", "user_confirmed_candidate_revalidate_all",
                                 pending.request_id, pending.clarification_field,
                                 selected_entity_id=pending.candidates[0].entity_id)
        if pending.route == "choose":
            # Accept a single option word or a simple voice form ("option two").
            token = answer.removeprefix("option ").removeprefix("number ")
            i = _OPTIONS.get(token)
            if i is None and re.fullmatch(r'[0-9]{1,5}', token):
                i = int(token) - 1
            if i is not None and 0 <= i < len(pending.candidates):
                self._pending = None
                return DialogueReply("revalidate", "user_selected_candidate_revalidate_all",
                                     pending.request_id, pending.clarification_field,
                                     selected_entity_id=pending.candidates[i].entity_id)
        exact_answer = (accept_exact_answer and pending.route == "choose"
                        and not answer.startswith(("option ", "number "))
                        and answer not in _OPTIONS and not answer.isdecimal())
        if (pending.route == "clarify" or exact_answer) and text.strip() and answer not in _YES:
            self._pending = None
            return DialogueReply("reparse", "user_supplied_clarification_reparse",
                                 pending.request_id, pending.clarification_field,
                                 clarified_text=text.strip())
        state.attempts += 1
        if state.attempts >= self.max_attempts:
            self._pending = None
            return DialogueReply("cancelled", "clarification_attempts_exhausted",
                                 pending.request_id)
        return DialogueReply("awaiting_reply", "reply_not_understood",
                             pending.request_id, pending.clarification_field,
                             question=pending.question)
