"""Stage 01: immutable read-only FULL Q_sem/Q_task research benchmark.

This NEW small paired, stratified benchmark never repeats the archived 6,080
Qwen/T36 calls. It can use a selected set of frozen synthetic *text* commands
and runs the ACTUAL local Qwen/T36 weights with the ACTUAL full Colab Verifier
checkpoint. Genuine output envelopes, raw neural logits, 12 numeric values +
12 missing masks, abstention reasons and synthetic-proxy oracle labels are
retained separately per backend.

This does NOT train either model, use real user audio, perform OS actions,
create independent human-original task ground truth, enable calibrated live
Q_task, promote a decision policy or use the held-out final_test split.

Two phases:
  py -3.11 -m scripts.v3_verifier_benchmark select \
    --archive artifacts/local/v3/synthetic/full-v2-001 \
    --out artifacts/local/v3/verifier/benchmark-s1-selection
  $python = (Get-Content "$env:LOCALAPPDATA\VoiceActionAssistant\runtime-location.json" -Raw | ConvertFrom-Json).python
  & $python -m scripts.v3_verifier_benchmark run \
    --archive artifacts/local/v3/synthetic/full-v2-001 \
    --selection artifacts/local/v3/verifier/benchmark-s1-selection \
    --out artifacts/local/v3/verifier/benchmark-s1-run

A crashed run can be resumed with the identical arguments and --resume.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import random

from scripts.v3_stage4_full import _private_target
from scripts.v3_nlu_archive_analysis import digest
from scripts.v3_synthetic_auto import (
    BACKENDS, SOURCE, _expected, source_audit, synthetic_registry,
)

INTENTS = ("OPEN_APP", "COPY_FILE", "MOVE_FILE", "RENAME_FILE",
           "CREATE_FOLDER", "FIND_FILE", "NO_ACTION", "OOS")
SCORED = frozenset({"OPEN_APP", "COPY_FILE", "MOVE_FILE", "RENAME_FILE", "CREATE_FOLDER"})
PROXY_THRESHOLDS = {"sem": 0.9, "task": 0.5}
PROVENANCE = "frozen_generated_desktop_v2_text_not_real_speech"
SCHEMA = "v3-verifier-frozen-proposal-research-1"


def _write(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                               sort_keys=True) + "\n", encoding="utf-8")


def _rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for raw in handle:
            if raw.strip():
                yield json.loads(raw)


def _case(backend, record_id, variant):
    return f"{backend}|{record_id}|{variant}"


def _archive(archive: Path):
    """Check complete run identity and all 6,080 source rows, no model calls."""
    archive = Path(archive).resolve(strict=True)
    report = json.loads((archive / "FINAL_REPORT.json").read_text(encoding="utf-8"))
    lock = json.loads((archive / "RUN_LOCK.json").read_text(encoding="utf-8"))
    if (report.get("schema_version") != "v3-full-existing-synthetic-eval-1"
            or report.get("all_requested_cases_completed") is not True
            or report.get("observations") != 6080
            or report.get("selected_backends") != ["qwen", "distilbert"]
            or lock.get("selected_backends") != report["selected_backends"]
            or lock.get("release_locks") != report.get("release_locks")
            or lock.get("source") != report.get("source")
            or report.get("actual_ASR_audio_evaluated") is not False
            or report.get("os_mutations_performed") != 0
            or report.get("calibration_eligible") is not False):
        raise ValueError("Frozen 6,080-case NLU source incomplete or incompatible")
    if digest(archive / "observations.jsonl") != report.get("observations_sha256"):
        raise ValueError("Frozen NLU archive observations checksum mismatch")
    goals, source = source_audit()
    if source != report["source"]:
        raise ValueError("Source generator manifest disagrees with frozen NLU archive")
    goal_map = {g["record_id"]: g for g in goals}
    seen = {}
    counters = {b: Counter() for b in BACKENDS}
    for row in _rows(archive / "observations.jsonl"):
        key = row.get("case_key")
        parts = key.split("|") if isinstance(key, str) else []
        if (len(parts) != 3 or parts[0] not in BACKENDS
                or parts[1] not in goal_map or parts[2] not in ("0", "1")
                or key in seen or row.get("source_record_id") != parts[1]
                or row.get("variant") != int(parts[2])
                or row.get("backend") != BACKENDS[parts[0]][0]
                or row.get("split") != goal_map[parts[1]]["split"]
                or row.get("family_id") != goal_map[parts[1]]["family_id"]
                or row.get("synthetic_reference_text") != goal_map[parts[1]]["reference_text_variants"][int(parts[2])]
                or row.get("human_reviewed") is not False
                or row.get("calibration_eligible") is not False
                or row.get("y_task") is not None
                or row.get("execution_authorized") is not False):
            raise ValueError("Altered or duplicate frozen NLU observation")
        seen[key] = row
        ctr = counters[parts[0]]
        ctr["recorded"] += 1
        ctr["proposal"] += int(row["proposal_reference_match_synthetic"])
        ctr["intent"] += int(row["intent_exact_synthetic"])
        ctr["slots"] += int(row["slots_exact_synthetic"])
        ctr["unavailable"] += int(row["model_status"] == "unavailable")
    for backend in BACKENDS:
        ctr = counters[backend]
        target = report["metrics"][backend]
        if (ctr["recorded"] != 3040
                or ctr["proposal"] != target["synthetic_proposal_reference_match"]
                or ctr["intent"] != target["synthetic_intent_exact"]
                or ctr["slots"] != target["synthetic_slots_exact"]
                or ctr["unavailable"] != target["unavailable_model_proposals"]):
            raise ValueError("Frozen NLU report/observation totals disagree")
    return goal_map, seen, report


def select_cases(goals, archive_rows, *, split="verifier_reserve", seed=20261120,
                 random_per_intent=6, error_per_intent=4):
    """Family-disjoint paired selection; random and error-enriched strata separate."""
    if split not in ("verifier_reserve", "final_test"):
        raise ValueError("Only reserved/test families may be evaluated")
    if random_per_intent < 1 or error_per_intent < 0:
        raise ValueError("Invalid case selection quotas")
    if split == "final_test":
        raise ValueError("The untouched final_test is reserved for final evaluation, not case mining")
    by_intent = defaultdict(list)
    for goal in goals.values():
        if goal["split"] != split:
            continue
        candidate_rows = []
        for variant in range(2):
            pair = [archive_rows.get(_case(b, goal["record_id"], variant)) for b in BACKENDS]
            if any(row is None for row in pair):
                raise ValueError("Incomplete paired source-case coverage")
            errors = sum(not row["proposal_reference_match_synthetic"] or
                         row["model_status"] == "unavailable" for row in pair)
            candidate_rows.append((errors, variant))
        # Deterministically use the variant revealing more actual NLU problems.
        # This is error-enrichment evidence, not an unbiased test metric.
        variant = sorted(candidate_rows, key=lambda item: (-item[0], item[1]))[0][1]
        by_intent[goal["offline_original_goal"]["intent"]].append(
            (goal, variant, candidate_rows[variant][0]))

    rng = random.Random(seed)
    selected = []
    used_families = set()
    for intent in INTENTS:
        choices = by_intent[intent]
        if len({g["family_id"] for g, _, _ in choices}) != len(choices):
            raise ValueError("Duplicate original family in the same source split")
        # Random sample by original family, not independently by backend.
        # Variant was preselected to expose errors and is therefore a biased
        # choice; metrics must be tagged 'diagnostic' even in random stratum.
        pool = sorted(choices, key=lambda x: x[0]["record_id"])
        rng.shuffle(pool)
        uniform = pool[:random_per_intent]
        failures = [r for r in pool[random_per_intent:] if r[2] > 0][:error_per_intent]
        for group, records in (("family_sample_diagnostic", uniform),
                               ("known_nlu_errors_enriched", failures)):
            for goal, variant, error_count in records:
                if goal["family_id"] in used_families:
                    raise ValueError("Selection reused a family")
                used_families.add(goal["family_id"])
                selected.append({
                    "case_id": goal["record_id"] + "|" + str(variant),
                    "record_id": goal["record_id"],
                    "family_id": goal["family_id"],
                    "source_split": goal["split"],
                    "source_intent": intent,
                    "variant": variant, "stratum": group,
                    "archive_error_backends": error_count,
                    "text": goal["reference_text_variants"][variant],
                })
    return sorted(selected, key=lambda r: (r["stratum"], r["source_intent"], r["case_id"]))


def all_frozen_cases(goals, archive_rows):
    """A FULL 6,080-inference census, never an 80-case sampling experiment.

    1,520 frozen source goals x TWO text variants x TWO real NLU backends.
    Each generated family remains in its already frozen training/evaluation
    split: do NOT mix fit/model-select scores with untouched holdout metrics.
    """
    items = []
    for goal in sorted(goals.values(), key=lambda x: x["record_id"]):
        for variant in (0, 1):
            for backend in BACKENDS:
                if _case(backend, goal["record_id"], variant) not in archive_rows:
                    raise ValueError("Original frozen 6,080 corpus missing a paired case")
            items.append({
                "case_id": goal["record_id"] + "|" + str(variant),
                "record_id": goal["record_id"], "family_id": goal["family_id"],
                "source_split": goal["split"],
                "source_intent": goal["offline_original_goal"]["intent"],
                "variant": variant, "stratum": "complete_frozen_corpus",
                "archive_error_backends": sum(
                    not archive_rows[_case(backend, goal["record_id"], variant)]
                        ["proposal_reference_match_synthetic"]
                    for backend in BACKENDS),
                "text": goal["reference_text_variants"][variant],
            })
    if len(items) != 3040 or len({x["case_id"] for x in items}) != 3040:
        raise ValueError("Not the complete 1,520 x 2 frozen source corpus")
    if len({x["family_id"] for x in items}) != 1520:
        raise ValueError("Incorrect globally disjoint family count")
    return items


def prepare(archive, out, *, seed=20261120, random_per_intent=6, error_per_intent=4,
            full_corpus=False):
    goals, rows, report = _archive(archive)
    selected = (all_frozen_cases(goals, rows) if full_corpus else
                select_cases(goals, rows, seed=seed,
                             random_per_intent=random_per_intent,
                             error_per_intent=error_per_intent))
    out = _private_target(Path(out))
    if out.exists():
        raise FileExistsError("Selection already exists: never overwrite a frozen sample")
    out.mkdir(parents=True)
    with (out / "SELECTION.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for row in selected:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    lock = {
        "schema": SCHEMA, "phase": "selected",
        "source_archive_report_sha256": digest(Path(archive) / "FINAL_REPORT.json"),
        "source_observations_sha256": report["observations_sha256"],
        "source_manifest_sha256": report["source"]["source_manifest_sha256"],
        "selection_sha256": digest(out / "SELECTION.jsonl"),
        "source_split": ("all_frozen_splits" if full_corpus else "verifier_reserve"),
        "selection_scope": ("complete_frozen_corpus" if full_corpus else "diagnostic"),
        "family_count": len({r["family_id"] for r in selected}),
        "case_count": len(selected), "seed": seed, "random_per_intent": random_per_intent,
        "error_per_intent": error_per_intent,
        "source_domain": PROVENANCE,
        "real_task_validation": False, "all_selected_from_pinned_source": True,
        "original_full_nlu_replayed": False, "independent_human_task_gold": 0,
    }
    _write(out / "SELECTION_LOCK.json", lock)
    return lock


def load_selection(selection, goals, report):
    selection = Path(selection)
    lock = json.loads((selection / "SELECTION_LOCK.json").read_text(encoding="utf-8"))
    full = lock.get("selection_scope") == "complete_frozen_corpus"
    if (lock.get("schema") != SCHEMA
            or lock.get("phase") != "selected"
            or lock.get("source_observations_sha256") != report["observations_sha256"]
            or lock.get("source_manifest_sha256") != report["source"]["source_manifest_sha256"]
            or lock.get("source_split") != ("all_frozen_splits" if full else "verifier_reserve")
            or lock.get("real_task_validation") is not False
            or digest(selection / "SELECTION.jsonl") != lock.get("selection_sha256")):
        raise ValueError("Selected cases not source-locked")
    rows, used_pairs, used_families = [], set(), set()
    for item in _rows(selection / "SELECTION.jsonl"):
        rid, variant = item["record_id"], item["variant"]
        if rid not in goals or type(variant) is not int or variant not in (0, 1):
            raise ValueError("Unknown source case or text variant")
        goal = goals[rid]
        pair = (rid, variant)
        if (item["case_id"] != rid + "|" + str(variant)
                or goal["family_id"] != item["family_id"]
                or goal["split"] != item["source_split"]
                or (not full and goal["split"] != "verifier_reserve")
                or goal["offline_original_goal"]["intent"] != item["source_intent"]
                or goal["reference_text_variants"][variant] != item["text"]
                or item["stratum"] not in (
                    ("complete_frozen_corpus",) if full else
                    ("family_sample_diagnostic", "known_nlu_errors_enriched"))
                or pair in used_pairs
                or (not full and item["family_id"] in used_families)):
            raise ValueError("Tampered or duplicated frozen selection")
        used_pairs.add(pair)
        used_families.add(item["family_id"])
        rows.append(item)
    if (len(rows) != lock.get("case_count", len(rows))
            or len(used_families) != lock["family_count"] or not rows):
        raise ValueError("Selection count/family mismatch")
    if full:
        expected = {(r["record_id"], variant) for r in goals.values()
                    for variant in (0, 1)}
        if used_pairs != expected or len(rows) != 3040 or len(used_families) != 1520:
            raise ValueError("Full-corpus mode must contain all 3,040 paired texts")
    return rows, lock


def _oracle_after_inference(goal, observation, registry):
    """Programmatic generated-text labels AFTER inference; NEVER fed to model."""
    pred = (observation.get("nlu_result") or {}).get("nlu")
    proposal = observation.get("action_proposal")
    expected = goal["offline_original_goal"]
    if pred is None:
        semantic = 0
    else:
        true_slots = {(s["slot_type"], s["value"]) for s in expected["slots"]}
        pred_slots = {(s["role"], s["value"]) for s in pred["slots"]}
        semantic = int(pred["intent"] == expected["intent"] and pred_slots == true_slots)
    # Task proxy cannot be inferred for FIND_FILE (actual search results are
    # unknown) or non-action safety (no Windows executor). Never pretend.
    if expected["intent"] in SCORED:
        task = int(_expected(goal, proposal, registry))
    else:
        task = None
    return semantic, task


def _one_observation(goal, item, backend, model, scorer, registry):
    from src.integration.dry_run import DesktopDryRun
    from src.nlu.unified_runtime import UnifiedNLURuntime
    from src.resolver.er_runtime import Resolver
    from src.shared.contracts import ASRResult
    from src.verifier.features import FEATURE_NAMES, pack_features
    from src.verifier.full_research_runtime import extract_numeric_evidence

    rid = sha256(("v3-verifier-benchmark|" + backend + "|" + item["case_id"]).encode()).hexdigest()[:32]
    asr = ASRResult("0.1", rid, item["text"], "ok", PROVENANCE, 0.0)
    _, mode = BACKENDS[backend]
    nlu = UnifiedNLURuntime(
        Resolver(registry),
        qwen=model if backend == "qwen" else None,
        distilbert=model if backend == "distilbert" else None, mode=mode)
    observation = DesktopDryRun(nlu, verifier=scorer).run_asr(asr)
    if observation.get("execution_authorized") is not False:
        raise ValueError("Nonexecuting benchmark unexpectedly authorized an OS action")
    # Exactly the same numeric feature extractor and 12 missing masks as the
    # current full Verifier neural runtime, NEVER using offline goal labels.
    evidence = None
    if all(observation.get(k) is not None for k in
           ("parse_result", "action_proposal", "resolver_evidence")):
        raw = extract_numeric_evidence(
            observation["asr_result"], observation["parse_result"],
            observation["action_proposal"], observation["resolver_evidence"])
        packed = pack_features(raw)
        evidence = {
            "feature_names": list(FEATURE_NAMES),
            "available_raw": raw,
            "values": packed[:len(FEATURE_NAMES)],
            "missing_mask": [bool(x) for x in packed[len(FEATURE_NAMES):]],
        }
    verifier = observation.get("verifier_result")
    if (evidence is not None and verifier is not None
            and verifier.get("status") == "research_dual_calibrated"):
        if evidence["missing_mask"] != verifier.get("missing_mask"):
            raise ValueError("Verifer result feature masks differ from inference inputs")
        if verifier.get("task_head_validated") is not False:
            raise ValueError("Synthetic research head illegally marked deployment validated")
    semantic, task = _oracle_after_inference(goal, observation, registry)
    return {
        "schema": SCHEMA, "case_id": item["case_id"],
        "family_id": item["family_id"], "stratum": item["stratum"],
        "source_split": item["source_split"], "source_intent": item["source_intent"],
        "backend": backend, "source_domain": PROVENANCE,
        "observed_text_from_real_audio": False,
        "request_id": rid, "source_record_id": item["record_id"],
        "observed_text": item["text"], "asr_result": observation.get("asr_result"),
        "nlu_result": observation.get("nlu_result"),
        "parse_result": observation.get("parse_result"),
        "action_proposal": observation.get("action_proposal"),
        "resolver_evidence": observation.get("resolver_evidence"),
        "numeric_evidence": evidence,
        "verifier_result": verifier,
        "verifier_state": observation.get("verifier_state"),
        "initial_policy_decision": observation.get("decision"),
        "synthetic_y_sem_proxy": semantic,
        "synthetic_y_task_proxy": task,
        "independently_human_reviewed": False,
        "real_windows_task_validated": False,
        "task_head_validated": False,
        "calibration_eligible_for_windows": False,
        "execution_authorized": False, "os_mutations_performed": 0,
    }


def _ece(scores, bins=10):
    total = len(scores)
    if not total:
        return None
    ece = 0.
    for k in range(bins):
        subset = [(p, y) for p, y in scores
                  if min(int(p * bins), bins - 1) == k]
        if subset:
            ece += len(subset) / total * abs(
                sum(p for p, _ in subset) / len(subset)
                - sum(y for _, y in subset) / len(subset))
    return ece


def _metrics(rows, head):
    label_name = "synthetic_y_sem_proxy" if head == "sem" else "synthetic_y_task_proxy"
    score_name = "q_sem" if head == "sem" else "q_task"
    known = [r for r in rows if r.get(label_name) in (0, 1)]
    scored = [(float(r["verifier_result"][score_name]), int(r[label_name]))
              for r in known if isinstance(r.get("verifier_result"), dict)
              and r["verifier_result"].get("status") == "research_dual_calibrated"
              and type(r["verifier_result"].get(score_name)) in (int, float)
              and math.isfinite(r["verifier_result"][score_name])
              and 0 <= r["verifier_result"][score_name] <= 1]
    threshold = PROXY_THRESHOLDS[head]
    tp = sum(p >= threshold and y == 1 for p, y in scored)
    fp = sum(p >= threshold and y == 0 for p, y in scored)
    tn = sum(p < threshold and y == 0 for p, y in scored)
    fn = sum(p < threshold and y == 1 for p, y in scored)
    def ratio(a, b): return a / b if b else None
    n = len(scored)
    accept = tp + fp
    return {
        "head": head, "input_cases": len(rows), "known_synthetic_labels": len(known),
        "unknown_labels": len(rows) - len(known),
        "neural_scores_obtained": n,
        "abstentions_or_unscored_known": len(known) - n,
        "neural_score_coverage_of_known": ratio(n, len(known)),
        "fixed_synthetic_only_threshold": threshold,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy_on_scored": ratio(tp + tn, n),
        "precision_on_scored": ratio(tp, tp + fp),
        "recall_on_scored": ratio(tp, tp + fn),
        "f1_on_scored": ratio(2 * tp, 2 * tp + fp + fn),
        "brier_on_scored": ratio(sum((p-y)**2 for p, y in scored), n),
        "nll_on_scored": ratio(sum(-y*math.log(max(1e-12,min(1-1e-12,p)))
                     -(1-y)*math.log(max(1e-12,min(1-1e-12,1-p))) for p, y in scored), n),
        "ece_10_on_scored": _ece(scored),
        "false_accepts_proxy": fp,
        "risk_on_accepted_proxy": ratio(fp, accept),
        "accepted_score_coverage": ratio(accept, n),
        "not_deployment_calibration": True,
    }


def _summarize(observations, lock):
    if lock.get("selection_scope") == "complete_frozen_corpus":
        result = {}
        by_source = defaultdict(list)
        for row in observations:
            by_source[(row["backend"], row["source_split"])].append(row)
            by_source[(row["backend"], "ALL")].append(row)
            by_source[(row["backend"], "intent:" + row["source_intent"])].append(row)
        for (backend, group), subset in sorted(by_source.items()):
            result[backend + "/" + group] = {
                "cases": len(subset),
                "scored": sum(r.get("verifier_state") == "research_dual_calibrated"
                              for r in subset),
                "semantic": _metrics(subset, "sem"),
                "task": _metrics(subset, "task"),
            }
        return {
            "schema": SCHEMA,
            "completed_utc": datetime.now(timezone.utc).isoformat(),
            "all_selected_cases_completed": True,
            "observations": len(observations),
            "expected_complete_neural_inferences": 6080,
            "source_case_count": lock["case_count"],
            "selection_scope": "complete_frozen_corpus",
            "fixed_model_sha256": lock["verifier_model_sha256"],
            "observations_sha256": lock["observations_sha256"],
            "per_backend_split_and_intent": result,
            "all_original_splits_reported_separately": True,
            "only_final_test_is_untouched_heldout": True,
            "training_split_results_not_claimed_as_heldout": True,
            "task_head_enabled": True,
            "validation_scope": "synthetic_frozen_source_only",
            "task_head_validated": False,  # preserved deployment claim, not availability
            "deployment_validated": False,
            "full_corpus_comparison_is_not_natural_speech_or_windows_task_gold": True,
            "thresholds": PROXY_THRESHOLDS,
            "real_windows_task_validated": False,
            "execution_authorized": False,
            "policy_promoted": False,
        }

    groups = {}
    for backend in BACKENDS:
        for stratum in ("family_sample_diagnostic", "known_nlu_errors_enriched"):
            subset = [r for r in observations if r["backend"] == backend and r["stratum"] == stratum]
            groups[backend + "/" + stratum] = {
                "cases": len(subset),
                "verifier_statuses": dict(Counter(r.get("verifier_state") for r in subset)),
                "semantic": _metrics(subset, "sem"),
                "task": _metrics(subset, "task"),
            }
        groups[backend + "/by_intent"] = {
            intent: {"cases": len(subset),
                     "scored": sum(r.get("verifier_state") == "research_dual_calibrated"
                                   for r in subset),
                     "missing_or_abstained": sum(r.get("verifier_state") != "research_dual_calibrated"
                                                for r in subset)}
            for intent in INTENTS
            for subset in [[r for r in observations if r["backend"] == backend
                            and r["source_intent"] == intent]]
        }
    return {
        "schema": SCHEMA, "completed_utc": datetime.now(timezone.utc).isoformat(),
        "all_selected_cases_completed": True,
        "observations": len(observations), "source_case_count": lock["case_count"],
        "selection_scope": lock.get("selection_scope", "diagnostic"),
        "task_head_enabled": True,
        "validation_scope": "synthetic_frozen_source_only",
        "fixed_model_sha256": lock["verifier_model_sha256"],
        "observations_sha256": lock["observations_sha256"],
        "sampling_strata_and_source": groups,
        "evaluation_domain": PROVENANCE,
        "random_stratum_is_not_independent_human_or_real_windows": True,
        "semantic_gold_type": "generated_exact_intent_slot_reference_proxy",
        "task_gold_type": "generated_original_goal_plus_virtual_registry_proxy_not_os",
        "q_sem_task_can_share_proxy_label_in_text_only_cases": True,
        "numeric_features_missing_are_not_imputed_with_os_facts": True,
        "predeclared_synthetic_thresholds_not_retuned": PROXY_THRESHOLDS,
        "real_windows_task_validated": False,
        "task_head_validated": False,
        "policy_promoted": False, "execution_authorized": False,
        "final_test_used_for_selection_or_calibration": False,
        "real_asr_audio_evaluated": False,
        "report_is_scientific_deployment_validation": False,
    }


def execute(archive, selection, out, *, config=None, resume=False,
            model_factory=None, inspect_release_fn=None, lock_fn=None, output_fn=print):
    """Actual selected frozen Qwen/T36 + full Verifier; no OS executor."""
    goals, archived, prior = _archive(archive)
    selected, selection_lock = load_selection(selection, goals, prior)
    selected_keys = {
        _case(b, row["record_id"], row["variant"])
        for b in BACKENDS for row in selected
    }
    if not all(key in archived for key in selected_keys):
        raise ValueError("Selected model case missing from 6,080-case archive")
    from scripts.v3_stage4_collect import _config, _release_lock
    from src.verifier.full_research_runtime import inspect_full_release
    from src.desktop_app.models import Models
    config = config if config is not None else _config()
    specs = config.get("models") or {}
    if not all(b in specs for b in BACKENDS) or "verifier" not in specs:
        raise ValueError("Qwen, T36 and full Verifier Model Lab selections required")
    inspect_release_fn = inspect_release_fn or inspect_full_release
    details = inspect_release_fn(specs["verifier"]["path"])
    if details.get("deployable") is not False:
        raise ValueError("Stage-01 only accepts non-deployable synthetic research model")
    lock_fn = lock_fn or _release_lock
    model_locks = {backend: lock_fn(backend, specs[backend]) for backend in BACKENDS}
    if model_locks != prior["release_locks"]:
        raise ValueError("Frozen Qwen/T36 model weights changed since original 6,080 run")
    lock = {
        "schema": SCHEMA,
        "selection_sha256": selection_lock["selection_sha256"],
        "source_observations_sha256": prior["observations_sha256"],
        "source_report_sha256": digest(Path(archive) / "FINAL_REPORT.json"),
        "release_locks": model_locks,
        "verifier_model_sha256": details["checkpoint_sha256"],
        "verifier_calibration_sha256": details["calibration_sha256"],
        "case_count": len(selected),
        "observations_expected": len(selected) * len(BACKENDS),
        "all_nonexecuting": True, "task_head_validated": False,
        "task_head_enabled": True,
        "selection_scope": selection_lock.get("selection_scope", "diagnostic"),
    }
    out = _private_target(Path(out))
    lock_bytes = (json.dumps(lock, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode()
    if resume:
        if not out.is_dir() or (out / "RUN_LOCK.json").read_bytes() != lock_bytes:
            raise ValueError("Resume requested with mismatched run lock")
        if (out / "FINAL_REPORT.json").exists():
            raise FileExistsError("Completed benchmark cannot be resumed")
    else:
        if out.exists():
            raise FileExistsError("Research benchmark run already exists; use --resume only if unfinished")
        out.mkdir(parents=True)
        (out / "RUN_LOCK.json").write_bytes(lock_bytes)
    completed = {}
    if (out / "CASES.jsonl").exists():
        for r in _rows(out / "CASES.jsonl"):
            key = _case(r["backend"], r["source_record_id"], r["source_variant"])
            if key in completed or key not in selected_keys or r.get("execution_authorized") is not False:
                raise ValueError("Unexpected or duplicate case in partial benchmark")
            completed[key] = r
    models = model_factory or Models
    registry = synthetic_registry(list(goals.values()))
    verifier_model = models()
    try:
        verifier_model.load("verifier", specs["verifier"])
        scorer = verifier_model.scorer(registry)
        with (out / "CASES.jsonl").open("a", encoding="utf-8", newline="\n") as stream:
            for backend in BACKENDS:
                todo = [item for item in selected
                        if _case(backend, item["record_id"], item["variant"]) not in completed]
                if not todo:
                    continue
                output_fn(f"{backend}: {len(todo)} selected actual local model+Verifier inferences; no Windows action")
                backend_models = models()
                try:
                    backend_models.load(backend, specs[backend])
                    for item in todo:
                        goal = goals[item["record_id"]]
                        row = _one_observation(
                            goal, item, backend, backend_models.loaded[backend], scorer, registry)
                        row["source_variant"] = item["variant"]
                        serialized = json.dumps(row, sort_keys=True, ensure_ascii=False)
                        stream.write(serialized + "\n")
                        stream.flush()
                        key = _case(backend, item["record_id"], item["variant"])
                        completed[key] = row
                finally:
                    backend_models.unload()
    finally:
        verifier_model.unload()
    if set(completed) != selected_keys:
        raise ValueError("Benchmark incomplete; use --resume with the same source and locks")
    lock["observations_sha256"] = digest(out / "CASES.jsonl")
    report = _summarize(list(completed.values()), lock)
    _write(out / "FINAL_REPORT.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    select = cmds.add_parser("select", help="SHA-lock paired selected cases; no model loading")
    select.add_argument("--archive", type=Path, required=True)
    select.add_argument("--out", type=Path, required=True)
    select.add_argument("--seed", type=int, default=20261120)
    select.add_argument("--full-corpus", action="store_true",
                        help="All 1,520 goals x 2 variants x 2 NLU backends = full 6,080-case neural benchmark")
    select.add_argument("--random-per-intent", type=int, default=6)
    select.add_argument("--error-per-intent", type=int, default=4)
    run = cmds.add_parser("run", help="Evaluate actual full neural verifier on selected current NLU proposals")
    run.add_argument("--archive", type=Path, required=True)
    run.add_argument("--selection", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    if args.command == "select":
        result = prepare(args.archive, args.out, seed=args.seed,
                         random_per_intent=args.random_per_intent,
                         error_per_intent=args.error_per_intent,
                         full_corpus=args.full_corpus)
        print(json.dumps({"selection_complete": True,
                          "paired_cases": result["case_count"],
                          "families": result["family_count"],
                          "full_neural_verifier_inferences_planned":
                              result["case_count"] * len(BACKENDS),
                          "model_inference_performed": False,
                          "old_archived_results_modified": False}, indent=2))
    else:
        from scripts.v3_stage4_collect import _config
        result = execute(args.archive, args.selection, args.out, config=_config(args.config),
                         resume=args.resume)
        print(json.dumps({"verifier_benchmark_complete": True,
                          "observations": result["observations"],
                          "model_sha256": result["fixed_model_sha256"],
                          "real_world_validated": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
