"""V3 full Colab two-head checkpoint loader for the current Windows research UI.

This accepts the COMPLETE, newly trained model.safetensors (no old task overlay).
It returns synthetic-domain scores for both heads on *the actual current
transcript, proposal and resolver evidence*. It NEVER treats them as verified
Windows task probabilities, OS permission or acceptance authority.

The old V3.1 overlay/production paths remain supported and unchanged.
"""
from __future__ import annotations

from dataclasses import asdict
from hashlib import sha256
import json
from math import exp, isfinite
from pathlib import Path

from v33_integration.dual_head import ResearchScore, data, registry_id
from v33_integration.v32_guard import validate_registry_proof, fingerprint
from src.verifier.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, pack_features
from src.shared.rename_target import canonical_rename_target

REQUIRED = {
    "OPEN_APP": {"app_id": "APP"},
    "COPY_FILE": {"source_id": "SOURCE", "destination_id": "DESTINATION"},
    "MOVE_FILE": {"source_id": "SOURCE", "destination_id": "DESTINATION"},
    "RENAME_FILE": {"source_id": "SOURCE", "new_name": "NEW_NAME"},
    "CREATE_FOLDER": {"destination_id": "DESTINATION", "new_name": "NEW_NAME"},
}
MUTATIONS = {"COPY_FILE", "MOVE_FILE", "RENAME_FILE", "CREATE_FOLDER"}
ENTITY_FIELDS = {"app_id", "source_id", "destination_id"}
EXPECTED_SCHEMA = "v3-full-trained-synthetic-two-head-1"


def _digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _temperature(value):
    return type(value) in (int, float) and isfinite(value) and 0 < value < 100


def _sigmoid(z):
    z = max(-40.0, min(40.0, float(z)))
    return 1. / (1. + exp(-z))


def inspect_full_release(path):
    """Read-only verification, including checkpoint hash and training/reload flags.

    Does not execute torch, load any model, or modify the old Windows setup.
    """
    root = Path(path).expanduser().resolve(strict=True)
    for p in ("model.safetensors", "FINAL_REPORT.json", "TRAINING_COMPLETE.json",
              "TWO_HEAD_RELOAD_VERIFIED.json", "SYNTHETIC_CALIBRATION_ONLY.json",
              "tokenizer/tokenizer_config.json", "encoder_config/config.json"):
        if not (root / p).is_file():
            raise ValueError("Missing full dual-head release file: " + p)
    final = json.loads((root / "FINAL_REPORT.json").read_text(encoding="utf-8"))
    trained = json.loads((root / "TRAINING_COMPLETE.json").read_text(encoding="utf-8"))
    verified = json.loads((root / "TWO_HEAD_RELOAD_VERIFIED.json").read_text(encoding="utf-8"))
    calibration = json.loads((root / "SYNTHETIC_CALIBRATION_ONLY.json").read_text(encoding="utf-8"))
    # R3 is opt-in: a companion scope file is mandatory to enable FIND_FILE
    # semantic scoring. R2 and all earlier full releases remain unchanged.
    find_file_semantic_trained = final.get("find_file_semantic_trained") is True
    scope_path = root / "FIND_FILE_SCOPE.json"
    if find_file_semantic_trained:
        if not scope_path.is_file():
            raise ValueError("Missing R3 FIND_FILE_SCOPE.json")
        scope = json.loads(scope_path.read_text(encoding="utf-8"))
        if (scope.get("schema") != "v3-find-file-r3-semantics-1"
                or scope.get("semantic_eligible") is not True
                or scope.get("task_eligible") is not False
                or scope.get("production_deployment_authorized") is not False
                or final.get("find_file_task_head_trained") is not False
                or scope.get("training_data_manifest_sha256")
                   != final.get("r3_data_manifest_sha256")
                or calibration.get("find_file_task_head_eligible") is not False
                or final.get("r3_evaluation_gate") != "RESEARCH_CANDIDATE_REVIEW"):
            # An experimental model that failed its synthetic non-regression
            # gate must never become selectable just by changing file paths.
            raise ValueError("Invalid R3 FIND_FILE semantic-only scope")
    elif scope_path.exists() or final.get("find_file_semantic_trained") is not None:
        raise ValueError("Unexpected FIND_FILE capability metadata")
    checkpoint_sha = _digest(root / "model.safetensors")
    if (final.get("schema") != EXPECTED_SCHEMA
            or final.get("full_model_sha256") != checkpoint_sha
            or trained.get("model_sha256") != checkpoint_sha
            or verified.get("best_model_sha256") != checkpoint_sha
            or final.get("selected_best_epoch") != trained.get("best_epoch")
            or final.get("training_epochs_completed") != trained.get("epochs_completed")
            or final.get("both_heads_retrained") is not True
            or final.get("trainable_encoder") is not True
            or trained.get("trained_semantic_head") is not True
            or trained.get("trained_task_head") is not True
            or trained.get("trained_encoder") is not True
            or verified.get("both_heads_weight_changed") is not True
            or verified.get("encoder_weight_changed") is not True
            or verified.get("reload_logits_identical") is not True
            or final.get("feature_order") != list(FEATURE_NAMES)
            or final.get("numeric_feature_count") != 2 * len(FEATURE_NAMES)
            or final.get("actual_qwen_proposals_in_training") != 0
            or final.get("deployment_task_head_validated") is not False
            or final.get("execution_authorized") is not False
            or calibration.get("calibration_eligible_for_real_windows") is not False
            or calibration.get("production_deployment_authorized") is not False
            or calibration.get("risk_domain") != "programmatic_synthetic_virtual_workspace_only"):
        raise ValueError("Invalid or incompatible research-only full dual-head release")
    temperatures = calibration.get("temperatures", {})
    if not all(_temperature(temperatures.get(x)) for x in ("sem", "task")):
        raise ValueError("Research-only calibration temperatures unavailable")
    for head in ("sem", "task"):
        if abs(float(temperatures[head]) - float(final["head_results"][head]["temperature"])) > 1e-8:
            raise ValueError("Calibration temperature and model report disagree")
    return {
        "checkpoint_sha256": checkpoint_sha,
        "base_sha256": final["base_weight_sha256"],
        "calibration_sha256": _digest(root / "SYNTHETIC_CALIBRATION_ONLY.json"),
        "temperatures": {k: float(temperatures[k]) for k in ("sem", "task")},
        "training_epochs_completed": final["training_epochs_completed"],
        "selected_best_epoch": final["selected_best_epoch"],
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "deployable": False,
        "find_file_semantic_trained": find_file_semantic_trained,
    }


def extract_numeric_evidence(asr, parse, proposal, resolution_evidence):
    """The EXACT 12-value evidence used by the full neural Verifier.

    This pure helper is shared by inference and the Stage-01 evidence recorder.
    Missing values stay missing; synthetic registry identities cannot prove
    that a Windows file exists. It does not load any model or gold label.
    """
    ad, nd, pd = data(asr), data(parse), data(proposal)
    evidence = {"is_mutation": float(pd["intent"] in MUTATIONS),
                "asr_avg_logprob": ad.get("avg_logprob"),
                "asr_no_speech_prob": ad.get("no_speech_prob"),
                "asr_min_predicted_critical_word_prob": ad.get("critical_word_confidence")}
    probs = nd.get("intent_probabilities") or {}
    if isinstance(probs, dict) and pd["intent"] in probs:
        evidence["nlu_intent_prob"] = probs[pd["intent"]]
        other = [v for k, v in probs.items()
                 if k != pd["intent"] and type(v) in (int, float) and isfinite(v)]
        if other:
            evidence["nlu_intent_margin"] = probs[pd["intent"]] - max(other)
    conf = [x.get("confidence") for x in nd.get("slot_spans", ())]
    if conf and all(type(x) in (float, int) and isfinite(x) for x in conf):
        evidence["nlu_min_slot_confidence"] = min(conf)
    aggregate = resolution_evidence.get("feature_aggregation", {})
    if isinstance(aggregate, dict):
        for k, source in (("entity_top_score", "entity_top_score"),
                          ("entity_margin", "entity_margin"),
                          ("entity_candidate_count", "largest_candidate_count")):
            if aggregate.get(source) is not None:
                evidence[k] = aggregate[source]
    # The actual current Windows file existence remains UNKNOWN.
    return evidence


class FullDualHeadResearchScorer:
    """Registry-bound whole-checkpoint scorer; both heads produce advisory logits."""

    def __init__(self, *, registry, model, tokenizer, details, device="cpu"):
        self.registry, self.model, self.tokenizer = registry, model, tokenizer
        self.details, self.device = details, device
        self.base_sha256 = details["base_sha256"]
        self.model_id = "sha256:" + details["checkpoint_sha256"]
        self.calibration_id = "sha256:" + details["calibration_sha256"]
        self.temperatures = details["temperatures"]
        if hasattr(model, "eval"):
            model.eval()

    @classmethod
    def from_release(cls, *, checkpoint_dir, registry, device="cpu"):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        from src.verifier.model import Verifier

        root = Path(checkpoint_dir).expanduser().resolve(strict=True)
        details = inspect_full_release(root)
        config = AutoConfig.from_pretrained(root / "encoder_config", local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
        model = Verifier(AutoModel.from_config(config))
        model.load_state_dict(load_file(str(root / "model.safetensors"), device="cpu"),
                              strict=True)
        model.to(device).eval()
        return cls(registry=registry, model=model, tokenizer=tokenizer,
                   details=details, device=device)

    def with_registry(self, registry):
        """Reuse 266 MB model weights while binding exact NEW request registry."""
        return type(self)(registry=registry, model=self.model,
                          tokenizer=self.tokenizer, details=self.details,
                          device=self.device)

    def score(self, asr, parse, proposal, resolution_evidence, *, resolver_config_id):
        import torch
        try:
            ad, nd, pd = data(asr), data(parse), data(proposal)
            rid = pd["request_id"]
            fp = fingerprint(pd)
        except (ValueError, KeyError, TypeError, AttributeError):
            return ResearchScore("", "", FEATURE_SCHEMA_VERSION, {},
                                 status="invalid_contract")
        producer = {
            "asr": ad.get("asr_producer", ""),
            "nlu": nd.get("parser_producer", ""),
            "resolver": resolver_config_id,
        }
        result = ResearchScore(rid, fp, FEATURE_SCHEMA_VERSION, producer,
                               model_id=self.model_id, calibration_id=self.calibration_id)
        try:
            # R2 never scores FIND_FILE. R3 only opts into semantic scoring;
            # the Task head remains unavailable until independently verified
            # search-result evidence and labels exist.
            eligible = dict(REQUIRED)
            if self.details.get("find_file_semantic_trained") is True:
                eligible["FIND_FILE"] = {"query": "QUERY"}
            text = ad.get("recognized_text")
            if (not isinstance(text, str) or not text.strip()
                    or ad.get("schema_version") != "0.1"
                    or nd.get("schema_version") != "0.1"
                    or ad.get("status") != "ok" or nd.get("status") != "ok"
                    or ad.get("request_id") != rid or nd.get("request_id") != rid
                    or nd.get("recognized_text") != text
                    or nd.get("intent") != pd.get("intent")
                    or not all(producer.values())
                    or registry_id(self.registry) != resolver_config_id
                    or pd.get("intent") not in eligible):
                result.status = "invalid_identity_or_non_scoring_intent"
                return result
            from v33_integration.dual_head import as_registry
            registry = as_registry(self.registry)
            proof = validate_registry_proof(
                pd, resolution_evidence, registry,
                expected_request_id=rid, expected_fingerprint=fp,
                expected_workspace_version=registry["workspace_version"])
            if proof.get("state") != "registry_verified":
                result.status = "unresolved_or_unverified_registry"
                return result
            required = eligible[pd["intent"]]
            spans = sorted([data(s) for s in nd.get("slot_spans", ())],
                           key=lambda x: x["start"])
            if len(spans) != len(required):
                result.status = "missing_or_extra_spans"
                return result
            fields = {}
            slots = []
            last_end = 0
            for span in spans:
                role, start, end, value = (
                    span["slot_type"], span["start"], span["end"], span["value"])
                if (type(start) is not int or type(end) is not int
                        or start < last_end or not start < end <= len(text)
                        or text[start:end] != value or not value.strip()
                        or role in fields):
                    result.status = "span_alignment_failed"
                    return result
                field = next((k for k, v in required.items() if v == role), None)
                if field is None:
                    result.status = "unexpected_slot_type"
                    return result
                if field in ENTITY_FIELDS:
                    lookups = [x for x in resolution_evidence.get("entity_lookups", [])
                               if x.get("field") == field]
                    if len(lookups) != 1 or lookups[0].get("mention") != value:
                        result.status = "unbound_resolver_mention"
                        return result
                else:
                    expected = canonical_rename_target(value) if field == "new_name" and pd["intent"] == "RENAME_FILE" else value
                    if pd["arguments"][field] != expected:
                        result.status = "literal_slot_mismatch"
                        return result
                fields[role] = value
                slots.append({"slot_type": role, "value": value})
                last_end = end
            if set(fields) != set(required.values()):
                result.status = "missing_required_roles"
                return result
            packed = pack_features(extract_numeric_evidence(
                ad, nd, pd, resolution_evidence))
            result.missing_mask = [bool(v) for v in packed[len(FEATURE_NAMES):]]
            candidate = "Desktop proposal: " + json.dumps(
                {"intent": pd["intent"], "slots": slots},
                ensure_ascii=False, sort_keys=True)
            tokens = self.tokenizer(text, candidate, truncation=False,
                                    return_tensors="pt")
            if tokens["input_ids"].shape[1] > 512:
                result.status = "too_long"
                return result
            with torch.inference_mode():
                sem, task = self.model(
                    tokens["input_ids"].to(self.device),
                    tokens["attention_mask"].to(self.device),
                    torch.tensor([packed], device=self.device, dtype=torch.float32))
            sl, tl = float(sem.item()), float(task.item())
            if not isfinite(sl) or not isfinite(tl):
                result.status = "invalid_model_logits"
                return result
            is_find = pd["intent"] == "FIND_FILE"
            result.semantic_logit = sl
            result.task_logit = None if is_find else tl
            result.q_sem = _sigmoid(sl / self.temperatures["sem"])
            result.q_task = None if is_find else _sigmoid(tl / self.temperatures["task"])
            # They are real neural outputs on current input, but TRAINED /
            # CALIBRATED ONLY against synthetic proxies. No deployable Q_task.
            # Q_task is ON for five original intents only; FIND_FILE remains UNKNOWN.
            # The legacy validated flag represents deployment, not availability.
            result.task_head_enabled = not is_find
            result.task_head_synthetic_evaluated = not is_find
            result.validation_scope = ("synthetic_find_file_semantic_only"
                                       if is_find else "synthetic_full_colab_v3_both_heads")
            result.task_head_validated = False
            result.status = ("research_semantic_only_find_file"
                             if is_find else "research_dual_calibrated")
            return result
        except (TypeError, ValueError, KeyError, IndexError, AttributeError):
            result.status = "invalid_or_incomplete_runtime_evidence"
            return result
