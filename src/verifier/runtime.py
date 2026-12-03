"""Read-only Desktop semantic scoring for the current checkpoint format."""
import hashlib
import json
from dataclasses import asdict
from math import isfinite
from pathlib import Path

import torch
from safetensors.torch import load
from transformers import AutoConfig, AutoModel, AutoTokenizer

from src.policy.rules import _REQUIRED, _SCHEMA, proposal_fingerprint
from src.shared.contracts import ActionProposal, ASRResult, ParseResult, VerifierResult
from src.shared.rename_target import canonical_rename_target
from src.verifier.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, pack_features
from src.verifier.model import Verifier

_SLOT_FIELDS = {
    "APP": "app_id", "SOURCE": "source_id", "DESTINATION": "destination_id",
    "NEW_NAME": "new_name", "QUERY": "query",
}


class SemanticRuntime:
    def __init__(self, checkpoint: Path, expected_sha256: str, device: str = "cpu"):
        checkpoint = Path(checkpoint)
        payload = (checkpoint / "model.safetensors").read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected_sha256:
            raise ValueError("Verifier checkpoint checksum mismatch.")
        config = AutoConfig.from_pretrained(
            checkpoint / "encoder_config", local_files_only=True
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            checkpoint / "tokenizer", local_files_only=True
        )
        self.model = Verifier(AutoModel.from_config(config))
        self.model.load_state_dict(load(payload), strict=True)
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.model_id = f"sha256:{expected_sha256}"

    @torch.inference_mode()
    def score(
        self, asr: ASRResult, parse: ParseResult, proposal: ActionProposal,
        resolution_evidence: dict, *, resolver_config_id: str,
    ) -> VerifierResult:
        """Pass the proposal and evidence from the same trusted builder call."""
        result = VerifierResult(
            request_id=proposal.request_id,
            proposal_fingerprint=proposal_fingerprint(proposal),
            feature_schema_version=FEATURE_SCHEMA_VERSION,
            producer_config_ids={
                "asr": asr.asr_producer, "nlu": parse.parser_producer,
                "resolver": resolver_config_id,
            },
            missing_mask=[True] * len(FEATURE_NAMES),
            model_id=self.model_id,
            status="unscored",
        )
        if (
            not _SCHEMA.is_valid(asdict(proposal))
            or asr.schema_version != "0.1" or parse.schema_version != "0.1"
            or not asr.request_id == parse.request_id == proposal.request_id
            or asr.status != "ok" or parse.status != "ok"
            or not asr.recognized_text.strip()
            or parse.recognized_text != asr.recognized_text
            or parse.intent != proposal.intent
            or proposal.resolution_status != "complete"
            or not all(result.producer_config_ids.values())
        ):
            return result

        arguments = asdict(proposal.arguments)
        required = _REQUIRED[proposal.intent]
        if {field for field, value in arguments.items() if value is not None} != required:
            return result
        lookups = resolution_evidence.get("entity_lookups", [])
        slots, seen = [], set()
        previous_end = 0
        for span in sorted(parse.slot_spans, key=lambda item: item.start):
            field = _SLOT_FIELDS.get(span.slot_type)
            if (
                field not in required or field in seen
                or not previous_end <= span.start < span.end <= len(asr.recognized_text)
                or not span.value.strip()
                or asr.recognized_text[span.start:span.end] != span.value
            ):
                return result
            if field in {"new_name", "query"}:
                expected = span.value
                if proposal.intent == "RENAME_FILE" and field == "new_name":
                    expected = canonical_rename_target(expected)
                if arguments[field] != expected:
                    return result
            else:
                matches = [item for item in lookups if item.get("field") == field]
                if len(matches) != 1:
                    return result
                lookup = matches[0]
                if (
                    lookup.get("candidate_ids") != [arguments[field]]
                    or lookup.get("mention") != span.value
                    or lookup.get("resolver_status") != "unique_exact"
                    or lookup.get("method") != "exact"
                ):
                    return result
            slots.append({"slot_type": span.slot_type, "value": span.value})
            seen.add(field)
            previous_end = span.end
        if seen != required:
            return result

        serialized = "Desktop proposal: " + json.dumps(
            {"intent": proposal.intent, "slots": slots},
            ensure_ascii=False, sort_keys=True,
        )
        inputs = self.tokenizer(
            asr.recognized_text, serialized, truncation=False, return_tensors="pt"
        ).to(self.device)
        if inputs["input_ids"].shape[1] > 512:
            return result
        features = torch.tensor([pack_features({})], device=self.device)
        semantic, _ = self.model(inputs["input_ids"], inputs["attention_mask"], features)
        logit = float(semantic.item())
        if isfinite(logit):
            result.semantic_logit = logit
            result.status = "uncalibrated"
        return result
