"""Fail-closed, observational ASR -> NLU -> Resolver -> Verifier -> Policy wiring.

All downstream proposals come from the same UnifiedNLURuntime resolution call.
No hard checks or execution authorizations are synthesized by this module.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from typing import Protocol

from src.nlu.unified_runtime import UnifiedNLURuntime
from src.policy.rules import _SCHEMA, decide, proposal_fingerprint
from src.shared.contracts import (
    ASRResult, ActionArguments, ActionProposal, Ambiguity, ParseResult,
    SlotSpan, VerifierResult,
)


class SemanticScorer(Protocol):
    def score(
        self, asr: ASRResult, parse: ParseResult, proposal: ActionProposal,
        resolution_evidence: dict, *, resolver_config_id: str,
    ) -> VerifierResult: ...


def _adapt_proposal(raw: dict) -> ActionProposal:
    """Do not permit partial or extra fields to enter the verifier/policy."""
    if not isinstance(raw, dict) or not _SCHEMA.is_valid(raw):
        raise ValueError("NLU proposal does not satisfy the shared action schema")
    return ActionProposal(
        schema_version=raw["schema_version"],
        request_id=raw["request_id"],
        workspace_version=raw["workspace_version"],
        intent=raw["intent"],
        arguments=ActionArguments(**raw["arguments"]),
        resolution_status=raw["resolution_status"],
        missing_fields=list(raw["missing_fields"]),
        ambiguities=[Ambiguity(**item) for item in raw["ambiguities"]],
    )


def _adapt_parse(text: str, canonical: dict, *, request_id: str, producer: str) -> ParseResult:
    """Recover spans only when each mention has one unique, nonoverlapping offset.

    Unified NLU currently drops model-provided offsets during normalization.
    Inventing offsets for repeated substrings would make semantic scoring unsafe.
    """
    spans = []
    aligned = True
    for slot in canonical["slots"]:
        value = slot["value"]
        first = text.find(value)
        if first < 0 or text.find(value, first + 1) != -1:
            aligned = False
            break
        spans.append(SlotSpan(slot["role"], first, first + len(value), value))
    spans.sort(key=lambda item: item.start)
    if any(left.end > right.start for left, right in zip(spans, spans[1:])):
        aligned = False
    return ParseResult(
        schema_version="0.1",
        request_id=request_id,
        recognized_text=text,
        intent=canonical["intent"],
        intent_probabilities={},
        slot_spans=spans if aligned else [],
        parser_producer=producer,
        status="ok" if aligned else "slot_alignment_ambiguous",
    )


@dataclass
class DesktopDryRun:
    nlu: UnifiedNLURuntime
    verifier: SemanticScorer | None = None

    def _resolver_id(self) -> str:
        registry = self.nlu.resolver.registry
        serialized = json.dumps(
            {"workspace_version": registry.workspace_version, "entities": registry.records},
            sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        )
        return "er-v1:" + sha256(serialized.encode("utf-8")).hexdigest()[:20]

    def run_asr(
        self, asr: ASRResult, *, current_workspace_version: str | None = None,
    ) -> dict:
        """Consume a genuine ASRResult (or explicitly labeled text fixture).

        This is NOT an executor. Even a positive policy route cannot authorize
        desktop actions without separate, trusted, state-bound hard checks.
        """
        workspace = current_workspace_version or self.nlu.resolver.registry.workspace_version
        output = {
            "schema_version": "0.1", "request_id": asr.request_id,
            "asr_result": asdict(asr), "nlu_result": None,
            "parse_result": None, "action_proposal": None,
            "resolver_evidence": None, "verifier_result": None,
            "verifier_state": "not_requested", "decision": None,
            "pipeline_status": "blocked", "execution_authorized": False,
        }
        if (
            asr.schema_version != "0.1" or not asr.request_id
            or asr.status != "ok" or not asr.asr_producer
            or not isinstance(asr.recognized_text, str)
            or not asr.recognized_text.strip()
            or len(asr.recognized_text) > 4096
        ):
            output["pipeline_status"] = "asr_not_usable"
            return output

        nlu_output = self.nlu.run(asr.recognized_text, request_id=asr.request_id)
        output["nlu_result"] = nlu_output
        raw = nlu_output["action_proposal"]
        if raw is None or nlu_output["nlu"] is None:
            # Read-only model comparison deliberately has no selected NLU
            # proposal; that is not the same as an unavailable NLU model.
            output["pipeline_status"] = (
                "observed_comparison_no_execution"
                if nlu_output.get("next_step") == "comparison_only_no_execution"
                else "nlu_unavailable")
            return output
        try:
            proposal = _adapt_proposal(raw)
            if proposal.request_id != asr.request_id:
                raise ValueError("Request identity mismatch")
            parse = _adapt_parse(
                asr.recognized_text, nlu_output["nlu"], request_id=asr.request_id,
                producer=nlu_output["backend"],
            )
        except (KeyError, TypeError, ValueError):
            output["pipeline_status"] = "invalid_contract"
            return output

        output["action_proposal"] = asdict(proposal)
        output["parse_result"] = asdict(parse)
        evidence = nlu_output["resolver_evidence"]
        output["resolver_evidence"] = evidence

        if (
            self.verifier is not None and parse.status == "ok"
            and proposal.resolution_status == "complete"
            and proposal.workspace_version == workspace
            and isinstance(evidence, dict)
        ):
            try:
                score = self.verifier.score(
                    asr, parse, proposal, evidence, resolver_config_id=self._resolver_id(),
                )
                if (score.request_id != proposal.request_id
                        or score.proposal_fingerprint != proposal_fingerprint(proposal)):
                    output["verifier_state"] = "invalid_verifier_binding"
                else:
                    output["verifier_result"] = asdict(score)
                    output["verifier_state"] = score.status
            except Exception as exc:
                output["verifier_state"] = "scoring_error:" + type(exc).__name__
        elif self.verifier is None:
            output["verifier_state"] = "not_configured"
        else:
            output["verifier_state"] = "not_eligible"

        # Never pass checked_fingerprint: no trusted OS hard checks occur here.
        decision = decide(
            proposal, current_workspace_version=workspace, checked_fingerprint=None,
        )
        output["decision"] = asdict(decision)
        output["pipeline_status"] = "observed_" + decision.route
        return output

    def run_text(self, text: str, *, request_id: str) -> dict:
        """Text-only fixture: useful for adapter tests, NOT an ASR benchmark."""
        return self.run_asr(ASRResult(
            "0.1", request_id, text, "ok", "manual-text-fixture-not-audio", 0.0,
        ))
