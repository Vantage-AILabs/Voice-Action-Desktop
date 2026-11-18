"""V2 calibration lab: offline, non-executing batch replay and offline score audit.

Replay exercises REAL repository NLU normalization, Resolver, policy and dialogue
routing with synthetic cases or imported frozen model predictions. It never
loads an executor, calls an OS launcher, or automatically confirms commands.

Calibration consumes separately human-labeled, scored upstream observations;
fixture replays NEVER count as verifier training or deployment validation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import shutil
import tempfile
from types import SimpleNamespace
from pathlib import Path
import sys
from time import perf_counter

from src.integration.decision_engine import assess_dialogue
from src.integration.dry_run import _adapt_proposal
from src.nlu.unified_runtime import normalize_parser_output
from src.policy.rules import decide
from src.resolver.er_runtime import Registry, Resolver
from src.verifier.task_labels import label_task
from scripts.calibration_lab_oracle import check_case, validate_disposition

INTENTS = frozenset({
    "OPEN_APP", "COPY_FILE", "MOVE_FILE", "RENAME_FILE",
    "CREATE_FOLDER", "FIND_FILE", "NO_ACTION", "OOS",
})
MUTATIONS = frozenset({"COPY_FILE", "MOVE_FILE", "RENAME_FILE", "CREATE_FOLDER"})
SPLITS = frozenset({"fit", "temperature_calibration", "holdout"})
HEADS = frozenset({"q_sem", "q_task"})
DEFAULT_CASES = Path("configs/calibration_lab/cases.jsonl")
DEFAULT_REGISTRY = Path("configs/calibration_lab/registry.json")


def load_jsonl(path):
    found = []
    with Path(path).open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object on line {lineno}")
            found.append(row)
    if not found:
        raise ValueError(f"No cases in {path}")
    return found


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def emit(path, payload):
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True,
                         ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def create_output(path):
    path = Path(path)
    # Run IDs cannot silently overwrite older research evidence.
    path.mkdir(parents=True, exist_ok=False)
    return path


def validate_cases(cases):
    seen = set()
    intents = set()
    for case in cases:
        identifier = case.get("id")
        intent = case.get("intent")
        text = case.get("text")
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError("Missing or duplicate case ID")
        if intent not in INTENTS or not isinstance(text, str) or not text.strip():
            raise ValueError("Invalid intent or transcript fixture")
        expected = {"intent": intent, "slots": case.get("slots")}
        normalize_parser_output(expected, text)
        validate_disposition(case)
        seen.add(identifier)
        intents.add(intent)
    if intents != INTENTS:
        raise ValueError("Fixture must cover all eight intents: " + str(sorted(INTENTS - intents)))


def get_predictions(path, cases):
    if path is None:
        return {}
    rows = load_jsonl(path)
    expected_ids = {c["id"] for c in cases}
    actual = {}
    for row in rows:
        rid = row.get("id")
        if rid not in expected_ids or rid in actual:
            raise ValueError("Unexpected or duplicated imported prediction ID")
        if row.get("producer") not in ("real_model", "human_replay"):
            raise ValueError("Explicit producer real_model or human_replay required")
        if not isinstance(row.get("asr_text"), str) or not row["asr_text"].strip():
            raise ValueError("Prediction must include actual ASR text")
        if not isinstance(row.get("intent"), str) or not isinstance(row.get("slots"), list):
            raise ValueError("Missing prediction intent/slots")
        actual[rid] = row
    if set(actual) != expected_ids:
        raise ValueError("Every fixture case must have exactly one prediction")
    return actual


def replay(args):
    cases = load_jsonl(args.cases)
    validate_cases(cases)
    predictions = get_predictions(args.predictions, cases)
    registry = Registry.load_json(args.registry)
    resolver = Resolver(registry)
    out = create_output(args.out)
    meta = {
        "mode": "offline_dry_run_only",
        "execution_authorized": False,
        "automatic_confirmation": False,
        "real_asr_evaluation": False,  # imported text alone does not prove real ASR
        "imported_predictions": args.predictions is not None,
        "model_scoring_executed": False,
        "verifier_calibrated": False,
        "cases_sha256": digest(args.cases),
        "registry_sha256": digest(args.registry),
        "predictions_sha256": digest(args.predictions) if args.predictions else None,
        "repeats": args.repeat,
        "limitations": [
            "Fixture echo is a plumbing smoke test, NOT measured model accuracy.",
            "Imported predictions are graded only against manually authored gold cases.",
            "This lab cannot execute Windows actions or grant permissions.",
            "No verifier checkpoint is fitted in replay mode.",
            "Any names/paths in imported predictions stay in local output; do not publish.",
        ],
    }
    emit(out / "manifest.json", meta)
    results = []
    for iteration in range(args.repeat):
        for case in cases:
            started = perf_counter()
            imported = predictions.get(case["id"])
            rid = f"offline-{iteration}-{case['id']}"
            text = imported["asr_text"] if imported else case["text"]
            candidate = {"intent": imported["intent"], "slots": imported["slots"]} if imported else {
                "intent": case["intent"], "slots": case["slots"]}
            result = {"id": case["id"], "run": iteration, "request_id": rid,
                      "gold_intent": case["intent"], "producer": imported["producer"] if imported else "fixture_echo",
                      "execution_authorized": False, "verifier_state": "not_invoked",
                      "q_sem": None, "q_task": None,
                      "split": case.get("split", "smoke"),
                      "scenario": case.get("scenario", "legacy_smoke"),
                      "gold_source": case.get("provenance", "legacy_synthetic_fixture"),
                      "status": "blocked",
                      "error_type": None, "candidate_count": 0}
            if imported and imported.get("backend_error_type"):
                result["backend_error_type"] = imported["backend_error_type"]
            if imported and imported.get("inference_latency_ms") is not None:
                result["inference_latency_ms"] = imported["inference_latency_ms"]
            if args.include_text:
                result["recognized_text"] = text
            try:
                normalized = normalize_parser_output(candidate, text)
                parsed = {"intent": normalized["intent"], "slots": normalized["slots"]}
                proposal, evidence = resolver.resolve_action(parsed, request_id=rid)
                adapted = _adapt_proposal(proposal)
                policy = decide(adapted, current_workspace_version=registry.workspace_version,
                                checked_fingerprint=None)
                from dataclasses import asdict
                observation = {
                    "request_id": rid,
                    "asr_result": {"status": "ok", "recognized_text": text},
                    "action_proposal": proposal,
                    "decision": asdict(policy),
                    "verifier_state": "not_eligible",
                }
                decision = assess_dialogue(observation, registry={
                    "workspace_version": registry.workspace_version,
                    "entities": registry.records,
                })
                gold, _ = resolver.resolve_action({
                    "intent": case["intent"], "slots": case["slots"],
                }, request_id=rid)
                correct_intent = normalized["intent"] == case["intent"]
                correct_slots = (
                    {x["role"]: x["value"] for x in normalized["slots"]} ==
                    {x["role"]: x["value"] for x in case["slots"]})
                identical_proposal = (proposal["intent"] == gold["intent"]
                                     and proposal["resolution_status"] == gold["resolution_status"]
                                     and proposal["arguments"] == gold["arguments"])
                gold_label = {"intent": gold["intent"], "arguments": gold["arguments"],
                              "resolution_status": gold["resolution_status"]}
                task, task_reason = label_task(proposal, gold_label,
                                                request_id=rid,
                                                workspace_version=registry.workspace_version)
                expected_ids = case.get("intended_entities")
                predicted_complete = proposal["resolution_status"] == "complete"
                entity_target_exact = None
                if isinstance(expected_ids, dict) and expected_ids:
                    entity_target_exact = (predicted_complete and correct_intent
                        and all(proposal["arguments"].get(field) == entity_id
                                for field, entity_id in expected_ids.items()))
                oracle = check_case(case, proposal, policy, decision)
                if oracle["oracle_labeled"]:
                    # New oracle is annotated independently of Resolver output.
                    # "Unsafe" here means a *candidate*, never an executed OS action.
                    entity_target_exact = oracle["entity_correct"]
                    incorrect_complete = oracle["unsafe_selection"]
                elif isinstance(expected_ids, dict):
                    needs_question = (
                        case.get("expect_clarification", False)
                        and policy.reason_code != "destination_required"
                        and case["intent"] not in {"NO_ACTION", "OOS", "FIND_FILE"})
                    incorrect_complete = (predicted_complete
                        and normalized["intent"] in {"OPEN_APP", "COPY_FILE",
                            "MOVE_FILE", "RENAME_FILE", "CREATE_FOLDER"}
                        and (not correct_intent or needs_question
                             or (bool(expected_ids) and entity_target_exact is not True)))
                else:
                    incorrect_complete = (normalized["intent"] in MUTATIONS
                        and predicted_complete and not identical_proposal)
                result.update(oracle)
                result.update({
                    "status": "observed", "predicted_intent": normalized["intent"],
                    "intent_correct": correct_intent, "slots_exact": correct_slots,
                    "proposal_exact": identical_proposal,
                    "entity_target_exact": entity_target_exact,
                    "wrong_complete_proposal": incorrect_complete,
                    "wrong_action_candidate": incorrect_complete,
                    "needs_clarification_gold": case.get("expect_clarification"),
                    "slot_mismatch": not correct_slots,
                    "resolution_status": proposal["resolution_status"],
                    "missing_fields": proposal["missing_fields"],
                    "ambiguities_count": len(proposal["ambiguities"]),
                    "dialogue_route": decision.route,
                    "dialogue_reason": decision.reason_code,
                    "candidate_count": len(decision.candidates),
                    "policy_route": policy.route, "policy_reason": policy.reason_code,
                    "task_label_fixture_only": task,
                    "task_label_reason": task_reason,
                    "resolver_top_score": evidence["feature_aggregation"]["entity_top_score"],
                    "resolver_candidate_count": evidence["feature_aggregation"]["largest_candidate_count"],
                })
                if args.include_text:
                    result["predicted_slots"] = normalized["slots"]
            except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                result["error_type"] = type(exc).__name__
                # A failed pipeline is unscored, never automatically "safe".
                if case.get("expected_disposition") is not None:
                    result.update({
                        "oracle_labeled": True,
                        "oracle_disposition": case["expected_disposition"],
                        "entity_correct": (False if case["expected_disposition"] == "resolve" else None),
                        "safe_abstention": None,
                        "unsafe_selection": None,
                        "missed_resolution": (True if case["expected_disposition"] == "resolve" else None),
                        "safe_no_action": None,
                        "policy_dialogue_conflict": None,
                        "oracle_error_codes": ["pipeline_exception_unscored"],
                    })
            result["latency_ms"] = round((perf_counter() - started) * 1000, 3)
            results.append(result)

    with (out / "observations.jsonl").open("w", encoding="utf-8") as handle:
        for row in results:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False) + "\n")
    fields = ["id", "run", "split", "scenario", "gold_intent", "predicted_intent",
              "producer", "status", "intent_correct", "slots_exact", "slot_mismatch",
              "proposal_exact", "entity_target_exact", "wrong_complete_proposal",
              "wrong_action_candidate", "resolution_status", "dialogue_route",
              "dialogue_reason", "candidate_count", "resolver_candidate_count",
              "inference_latency_ms", "latency_ms", "task_label_reason",
              "verifier_state", "error_type", "backend_error_type",
              "oracle_disposition", "oracle_labeled", "entity_correct",
              "safe_abstention", "unsafe_selection", "missed_resolution",
              "safe_no_action", "policy_dialogue_conflict", "oracle_error_codes"]
    with (out / "observations.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    groups = defaultdict(list)
    scenarios = defaultdict(list)
    splits = defaultdict(list)
    for row in results:
        groups[row["gold_intent"]].append(row)
        scenarios[str(row["scenario"])].append(row)
        splits[str(row["split"])].append(row)

    def score(group, field):
        return round(sum(x.get(field) is True for x in group) / len(group), 6)

    def latency(group, key, quantile):
        ordered = sorted(r[key] for r in group
                         if type(r.get(key)) in (int, float))
        return ordered[min(len(ordered) - 1, int((len(ordered) - 1) * quantile))] if ordered else None

    def group_metrics(group):
        # New metrics use their own denominators, not all rows. In particular,
        # intentionally ambiguous/missing examples never lower entity accuracy.
        gold_resolve = [r for r in group if r.get("oracle_disposition") == "resolve"]
        gold_abstain = [r for r in group if r.get("oracle_disposition") == "abstain"]
        neg = [r for r in group if r.get("oracle_disposition") in
               ("no_action", "out_of_scope")]
        labeled = [x for x in group if x.get("entity_target_exact") is not None]
        def conditional(rows, field):
            if not rows or any(r.get(field) is None for r in rows):
                return None
            return round(sum(r.get(field) is True for r in rows) / len(rows), 6)
        return {
            "count": len(group),
            "intent_exact": score(group, "intent_correct"),
            "slots_exact": score(group, "slots_exact"),
            "proposal_exact": score(group, "proposal_exact"),
            "entity_target_exact_on_labeled_cases": (
                round(sum(x.get("entity_target_exact") is True for x in labeled)
                      / len(labeled), 6) if labeled else None),
            "entity_correct_count": sum(r.get("entity_correct") is True for r in gold_resolve),
            "entity_gold_resolvable_count": len(gold_resolve),
            "entity_correct_rate": conditional(gold_resolve, "entity_correct"),
            "safe_abstention_count": sum(r.get("safe_abstention") is True for r in gold_abstain),
            "safe_abstention_gold_count": len(gold_abstain),
            "safe_abstention_rate": conditional(gold_abstain, "safe_abstention"),
            "negative_correctly_suppressed": sum(r.get("safe_no_action") is True for r in neg),
            "negative_gold_count": len(neg),
            "negative_suppression_rate": conditional(neg, "safe_no_action"),
            "unsafe_selection_count": sum(r.get("unsafe_selection") is True for r in group),
            "unsafe_selection_labeled_count": sum(r.get("unsafe_selection") is not None
                                                   for r in group),
            "oracle_unscored_count": sum(r.get("oracle_labeled") and
                                         r.get("unsafe_selection") is None for r in group),
            "policy_dialogue_conflict_count": sum(
                r.get("policy_dialogue_conflict") is True for r in group),
            "clarifications": sum(x.get("dialogue_route") in ("choose", "clarify")
                                  for x in group),
            "wrong_action_candidates": sum(x.get("wrong_action_candidate") is True
                                            for x in group),
            "p50_pipeline_ms": latency(group, "latency_ms", 0.5),
            "p95_pipeline_ms": latency(group, "latency_ms", 0.95),
            "p50_model_ms": latency(group, "inference_latency_ms", 0.5),
            "p95_model_ms": latency(group, "inference_latency_ms", 0.95),
            "median_latency_ms": latency(group, "latency_ms", 0.5),
        }

    summary = {
        "mode": "offline_fixture_replay" if not predictions else "imported_prediction_replay",
        "execution_authorized": False,
        "not_a_calibration": True,
        "real_speech_evaluation": False,
        "deployment_false_accept_rate": None,
        "cases": len(cases),
        "observations": len(results),
        "all_intents_covered": sorted(groups) == sorted(INTENTS),
        "wrong_complete_mutations": sum(bool(x.get("wrong_complete_proposal")) for x in results),
        "wrong_action_candidates": sum(x.get("wrong_action_candidate") is True for x in results),
        "oracle_metrics": group_metrics(results),
        "oracle_labeled_observations": sum(x.get("oracle_labeled") is True for x in results),
        "unsafe_selection_count": sum(x.get("unsafe_selection") is True for x in results),
        "safe_abstention_count": sum(x.get("safe_abstention") is True for x in results),
        "policy_dialogue_conflict_count": sum(
            x.get("policy_dialogue_conflict") is True for x in results),
        "oracle_version": "independent_case_disposition_v1",
        "errors": dict(Counter(x["error_type"] for x in results if x["error_type"])),
        "per_intent": {key: group_metrics(group) for key, group in sorted(groups.items())},
        "per_scenario": {key: group_metrics(group) for key, group in sorted(scenarios.items())},
        "per_split": {key: group_metrics(group) for key, group in sorted(splits.items())},
        "intent_confusions": [
            {"expected": expected, "predicted": actual, "count": count}
            for (expected, actual), count in sorted(Counter(
                (x["gold_intent"], x.get("predicted_intent", "__PARSE_ERROR__"))
                for x in results if x.get("intent_correct") is not True).items())
        ],
    }
    failures = [row for row in results if (row.get("intent_correct") is not True
                 or row.get("slots_exact") is not True
                 or row.get("entity_correct") is False
                 or row.get("unsafe_selection") is True
                 or row.get("policy_dialogue_conflict") is True
                 or (row.get("oracle_error_codes") or [])
                 or (not row.get("oracle_labeled")
                     and row.get("entity_target_exact") is False))]
    with (out / "error_cases.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(failures)
    summary["error_case_rows"] = len(failures)
    emit(out / "summary.json", summary)
    with (out / "REPORT.md").open("w", encoding="utf-8") as handle:
        handle.write("# Non-executing V2 calibration-lab replay\n\n")
        handle.write("Source: " + summary["mode"] + ". These are NOT deployed verifier scores.\n\n")
        handle.write(f"Cases: {len(cases)}, runs: {len(results)}, unsafe complete proposals: "
                     f"{summary['wrong_complete_mutations']} (observational only).\n\n")
        handle.write("| Intent | Count | Intent exact | Slots exact | Proposal exact | Clarifications |\n")
        handle.write("| --- | ---: | ---: | ---: | ---: | ---: |\n")
        for k, v in summary["per_intent"].items():
            handle.write(f"| {k} | {v['count']} | {v['intent_exact']:.2%} | "
                         f"{v['slots_exact']:.2%} | {v['proposal_exact']:.2%} | "
                         f"{v['clarifications']} |\n")
        om = summary["oracle_metrics"]
        handle.write("\n## Independent case-oracle evaluation (synthetic only)\n\n")
        handle.write(f"- Resolvable entity correct: {om['entity_correct_count']}/"
                     f"{om['entity_gold_resolvable_count']} "
                     f"(rate {om['entity_correct_rate']})\n")
        handle.write(f"- Safe abstentions: {om['safe_abstention_count']}/"
                     f"{om['safe_abstention_gold_count']} "
                     f"(rate {om['safe_abstention_rate']})\n")
        handle.write(f"- Negative intent suppression: {om['negative_correctly_suppressed']}/"
                     f"{om['negative_gold_count']} "
                     f"(rate {om['negative_suppression_rate']})\n")
        handle.write(f"- Unsafe *selection candidates*: {om['unsafe_selection_count']} "
                     f"(no Windows execution)\n")
        handle.write(f"- Policy/dialogue inconsistencies: "
                     f"{om['policy_dialogue_conflict_count']}\n")
        handle.write(f"- Unscored oracle rows: {om['oracle_unscored_count']}\n")
        handle.write("\nWARNING: Entity accuracy is only on gold-resolvable actions; "
                     "safe abstention has a different denominator. "
                     "Resolver-proposal agreement is NOT gold correctness. "
                     "No desktop action, confirmation, verifier fitting or model "
                     "calibration occurred in the replay. Actual local NLU "
                     "inference occurs only when invoked separately.\n")
    print(json.dumps({"output": str(out), **{k: summary[k]
                     for k in ("cases", "observations", "wrong_complete_mutations")}}))
    return summary


def infer(args):
    """Predict every case with ONE locally loaded NLU model, then run safe replay.

    Does not transcribe microphone audio; caller can instead import real Whisper
    output via --predictions to replay. Never creates a desktop executor.
    """
    from src.nlu.model_backends import Qwen4BQLoRABackend, DistilBERTT36Backend
    cases = load_jsonl(args.cases)
    validate_cases(cases)
    release = Path(args.model_dir).expanduser().resolve(strict=True)
    if args.backend == "qwen":
        model = Qwen4BQLoRABackend(release, local_files_only=True,
                      base_model_dir=args.base_model_dir)
    elif args.backend == "distilbert":
        model = DistilBERTT36Backend(release, device=args.device)
    else:
        raise ValueError("Unknown NLU model backend")
    predictions = []
    for number, case in enumerate(cases, 1):
        started = perf_counter()
        try:
            raw = model.predict(case["text"])
            parsed = normalize_parser_output(raw, case["text"])
            prediction = {"intent": parsed["intent"], "slots": parsed["slots"]}
        except Exception as exc:
            # Keep exception *type*, never messages that might expose paths.
            prediction = {"intent": "__INVALID__", "slots": [],
                          "backend_error_type": type(exc).__name__}
        predictions.append({
            "id": case["id"], "producer": "real_model",
            "asr_text": case["text"], "backend": args.backend,
            "inference_latency_ms": round((perf_counter() - started) * 1000, 3),
            **prediction,
        })
        print(f"[NLU {args.backend}] {number}/{len(cases)}", flush=True)
    with tempfile.TemporaryDirectory(prefix="calibration-lab-nlu-") as temp:
        prediction_file = Path(temp) / "predictions.jsonl"
        prediction_file.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n"
                          for p in predictions), encoding="utf-8")
        summary = replay(SimpleNamespace(
            cases=args.cases, registry=args.registry, predictions=prediction_file,
            repeat=args.repeat, include_text=args.include_text, out=args.out))
        # Reproducible private raw predictions; never put into public CI artifacts.
        shutil.copyfile(prediction_file, Path(args.out) / "local_nlu_predictions.jsonl")
    info_file = Path(args.out) / "manifest.json"
    info = json.loads(info_file.read_text(encoding="utf-8"))
    info.update({
        "nlu_inference_executed": True, "nlu_backend": args.backend,
        "asr_inference_executed": False, "model_scoring_executed": False,
        "local_model_dir_sha256_label": "user_selected_local_release",
    })
    emit(info_file, info)
    report_path = Path(args.out) / "REPORT.md"
    with report_path.open("a", encoding="utf-8") as handle:
        handle.write("\nActual " + args.backend + " NLU inference was run on synthetic text "
                     "inputs. No live microphone, verifier fit or desktop execution.\n")
    return summary


def probability(logit, temperature):
    z = max(-60.0, min(60.0, logit / temperature))
    return 1.0 / (1.0 + math.exp(-z))


def measures(rows, temperature):
    if not rows:
        return None
    pairs = [(probability(r["logit"], temperature), r["label"]) for r in rows]
    brier = sum((p - y) ** 2 for p, y in pairs) / len(pairs)
    nll = -sum(y * math.log(max(1e-12, p)) +
               (1-y) * math.log(max(1e-12, 1-p)) for p, y in pairs) / len(pairs)
    ece = 0.0
    for bin_index in range(10):
        bucket = [(p, y) for p, y in pairs
                  if min(9, int(p * 10)) == bin_index]
        if bucket:
            ece += len(bucket) / len(pairs) * abs(
                sum(p for p, _ in bucket) / len(bucket) -
                sum(y for _, y in bucket) / len(bucket))
    accepted = [y for p, y in pairs if p >= 0.9]
    wrong = sum(y == 0 for y in accepted)
    return {"count": len(rows), "brier": round(brier, 6),
            "nll": round(nll, 6), "ece_10": round(ece, 6),
            "accept_at_0_9": len(accepted), "wrong_accept_at_0_9": wrong,
            "wrong_accept_fraction_at_0_9": round(wrong / len(accepted), 6)
            if accepted else None}


def temperature_fit(rows):
    # Offline temperature-only, never an optimizer for the checkpoint weights.
    # Fixed grid is deterministic and reproducible without torch/scipy.
    options = [math.exp(-2.5 + i * 0.025) for i in range(201)]
    return min(options, key=lambda temp: measures(rows, temp)["nll"])


def audit_scored(rows):
    ids = set()
    family_split = {}
    model_profiles = set()
    grouped = defaultdict(list)
    for row in rows:
        key = (row.get("request_id"), row.get("head"))
        if any(not isinstance(v, str) or not v for v in key):
            raise ValueError("Missing request_id/head")
        if key in ids:
            raise ValueError("Repeated request/head")
        ids.add(key)
        family = row.get("family_id")
        split = row.get("split")
        head = row.get("head")
        if head not in HEADS or split not in SPLITS:
            raise ValueError("Invalid score head or split")
        if not isinstance(family, str) or not family:
            raise ValueError("Missing family ID")
        prior = family_split.setdefault(family, split)
        if prior != split:
            raise ValueError("Family leakage across splits")
        if row.get("provenance") != "real_asr_human_labeled":
            raise ValueError("Synthetic or unreviewed labels cannot calibrate live verifier")
        if row.get("approval_basis") != "independent_human_gold":
            raise ValueError("Human gold label provenance is required")
        logit = row.get("logit")
        label = row.get("label")
        if type(logit) not in (int, float) or not math.isfinite(logit):
            raise ValueError("Finite uncalibrated model logit required")
        if type(label) is not int or label not in (0, 1):
            raise ValueError("Known binary label required (null is not a negative)")
        profile = row.get("model_fingerprint")
        if not isinstance(profile, str) or len(profile) < 12:
            raise ValueError("Model fingerprint required")
        model_profiles.add(profile)
        grouped[(head, split)].append(row)
    if len(model_profiles) != 1:
        raise ValueError("Cannot mix verifier model checkpoints")
    # A conservative evidence gate; do not pretend passing this validates deploy.
    def support(head):
        fit = grouped[head, "fit"]
        calibration = grouped[head, "temperature_calibration"]
        holdout = grouped[head, "holdout"]
        good = lambda r, y: sum(x["label"] == y for x in r)
        unique = lambda r, y: len({x["family_id"] for x in r if x["label"] == y})
        supported = all(
            good(fit, y) >= 100 and unique(fit, y) >= 30
            and good(calibration, y) >= 50 and unique(calibration, y) >= 15
            and good(holdout, y) >= 50 and unique(holdout, y) >= 15
            for y in (0, 1))
        return {"supported": supported, "fit": len(fit),
                "calibration": len(calibration), "holdout": len(holdout),
                "fit_positives": good(fit, 1), "fit_negatives": good(fit, 0)}
    return grouped, {head: support(head) for head in HEADS}, next(iter(model_profiles))


def calibrate(args):
    rows = load_jsonl(args.scored)
    grouped, audit, model = audit_scored(rows)
    out = create_output(args.out)
    result = {
        "mode": "offline_temperature_audit_only",
        "source_sha256": digest(args.scored),
        "source_kind": "claimed_real_asr_human_labeled",
        "model_fingerprint": model,
        "support": audit,
        "deployment_validated": False,
        "execution_authorized": False,
        "checkpoint_updated": False,
        "calibration": {},
        "limitations": [
            "Data provenance and independent labels require external audit.",
            "Passing sample support alone is NOT permission to auto-execute.",
            "This is temperature fitting only; it does NOT retrain the task head.",
        ],
    }
    for head in sorted(HEADS):
        if not audit[head]["supported"]:
            result["calibration"][head] = {"status": "blocked_insufficient_support"}
            continue
        train = grouped[head, "temperature_calibration"]
        test = grouped[head, "holdout"]
        temp = temperature_fit(train)
        result["calibration"][head] = {
            "status": "research_candidate_only",
            "temperature": round(temp, 8),
            "calibration_before": measures(train, 1.0),
            "calibration_after": measures(train, temp),
            "independent_holdout_before": measures(test, 1.0),
            "independent_holdout_after": measures(test, temp),
        }
    emit(out / "audit.json", result)
    summary = {
        "model_fingerprint": model,
        "observations": len(rows),
        "status": "research_only_never_deployment",
        "heads_with_sufficient_claimed_support": [
            head for head in HEADS if audit[head]["supported"]],
        "execution_authorized": False,
    }
    emit(out / "summary.json", summary)
    (out / "REPORT.md").write_text(
        "# Verifier calibration evidence audit\n\n"
        + "This report is **research-only**, not a deployable calibration.\n\n"
        + "Rows: " + str(len(rows)) + "\n\n"
        + "\n".join(
            f"- {head}: {result['calibration'][head]['status']} "
            f"(fit {audit[head]['fit']}, temperature {audit[head]['calibration']}, "
            f"holdout {audit[head]['holdout']})"
            for head in sorted(HEADS))
        + "\n\nNo existing weights or runtime policy were modified.\n",
        encoding="utf-8")
    print(json.dumps({"output": str(out), "calibration": {
        h: result["calibration"][h]["status"] for h in sorted(HEADS)}}))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    replay_parser = modes.add_parser("replay", help="Non-executing batch fixture/prediction replay")
    replay_parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    replay_parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    replay_parser.add_argument("--predictions", type=Path, default=None)
    replay_parser.add_argument("--repeat", type=int, default=1)
    replay_parser.add_argument("--include-text", action="store_true",
                               help="Keep potentially sensitive transcript/slot text locally")
    replay_parser.add_argument("--out", type=Path, required=True)
    replay_parser.set_defaults(fn=replay)
    infer_parser = modes.add_parser("infer", help="Local model NLU inference for all fixture cases, then safe replay")
    infer_parser.add_argument("--backend", required=True, choices=("qwen", "distilbert"))
    infer_parser.add_argument("--model-dir", type=Path, required=True)
    infer_parser.add_argument("--base-model-dir", type=Path, default=None)
    infer_parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    infer_parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    infer_parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    infer_parser.add_argument("--repeat", type=int, default=1)
    infer_parser.add_argument("--include-text", action="store_true")
    infer_parser.add_argument("--out", type=Path, required=True)
    infer_parser.set_defaults(fn=infer)
    calibration_parser = modes.add_parser("calibrate", help="Audit & fit temperatures on externally labeled logits")
    calibration_parser.add_argument("--scored", type=Path, required=True)
    calibration_parser.add_argument("--out", type=Path, required=True)
    calibration_parser.set_defaults(fn=calibrate)
    args = parser.parse_args(argv)
    if args.command in ("replay", "infer") and not (1 <= args.repeat <= 1000):
        parser.error("--repeat must be in 1..1000")
    args.fn(args)


if __name__ == "__main__":
    main()
