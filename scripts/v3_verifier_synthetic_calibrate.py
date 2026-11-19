"""Synthetic-only dual-head temperature, policy, risk-coverage research report.

Reads ONLY a completed, pinned synthetic Verifier training run. Fits temperature
on temperature_calibration, chooses RESEARCH thresholds on policy_tuning, then
scores untouched final_test exactly once. No Windows execution or deployed
calibration JSON is emitted. Unknown task labels are ALWAYS ignored, never 0.

  python -m scripts.v3_verifier_synthetic_calibrate \
    --trained artifacts/local/v3/verifier/dualhead-v1 \
    --out artifacts/local/v3/verifier/calibration-v1
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import exp, log1p, isfinite
from pathlib import Path

from scripts.v3_stage4_full import _private_target

SPLITS = ("temperature_calibration", "policy_tuning", "final_test")
CANDIDATE_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99)
HEADS = {"sem": ("semantic_logit", "synthetic_proxy_y_sem"),
         "task": ("task_logit", "synthetic_proxy_y_task")}


def _sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def sigmoid(v):
    value = max(-40., min(40., float(v)))
    return 1.0 / (1.0 + exp(-value))


def nll_at_temperature(logits, labels, temperature):
    """Finite binary logits, exact stable BCE; no scipy needed."""
    if not logits or len(logits) != len(labels) or not 0.02 < temperature < 100:
        raise ValueError("Empty/invalid temperature records")
    terms = []
    for logit, label in zip(logits, labels):
        if not isfinite(logit) or label not in (0, 1):
            raise ValueError("Invalid selected synthetic supervision")
        z = logit / temperature
        terms.append(max(z, 0.) - label * z + log1p(exp(-abs(z))))
    return sum(terms) / len(terms)


def fit_temperature(logits, labels):
    """Log-temperature bounded golden-section search, seeded deterministically."""
    import math
    lo, hi = math.log(.05), math.log(20.)
    phi = (math.sqrt(5) - 1) / 2
    a = hi - phi * (hi - lo)
    b = lo + phi * (hi - lo)
    for _ in range(100):
        fa = nll_at_temperature(logits, labels, math.exp(a))
        fb = nll_at_temperature(logits, labels, math.exp(b))
        if fa <= fb:
            hi, b = b, a
            a = hi - phi * (hi - lo)
        else:
            lo, a = a, b
            b = lo + phi * (hi - lo)
    return math.exp((lo + hi) / 2)


def _pairs(rows, head):
    logit_key, label_key = HEADS[head]
    return [(float(r[logit_key]), r[label_key]) for r in rows
            if r[label_key] is not None]


def _metrics(pairs, temperature, threshold=0.5):
    if not pairs:
        return {"count": 0, "positive": 0, "negative": 0}
    logits, labels = zip(*pairs)
    probs = [sigmoid(logit / temperature) for logit in logits]
    picked = [i for i, p in enumerate(probs) if p >= threshold]
    # Here 1 means "agrees with synthetic programmatic reference", NOT
    # "Windows action was successful" or safe to auto-execute.
    false_accepts = sum(labels[i] == 0 for i in picked)
    brier = sum((p - y)**2 for p, y in zip(probs, labels)) / len(labels)
    ece = 0.
    for j in range(10):
        inds = [i for i, p in enumerate(probs)
                if (j / 10 <= p < (j + 1) / 10 or (j == 9 and p == 1))]
        if inds:
            confidence = sum(probs[i] for i in inds) / len(inds)
            empirical = sum(labels[i] for i in inds) / len(inds)
            ece += len(inds) / len(labels) * abs(confidence - empirical)
    return {"count": len(labels), "positive": sum(labels),
            "negative": len(labels) - sum(labels),
            "threshold": threshold,
            "nll": nll_at_temperature(logits, labels, temperature),
            "brier": brier, "ece_10_bins": ece,
            "selected": len(picked),
            "coverage": len(picked) / len(labels),
            "false_accepts_on_synthetic_reference": false_accepts,
            "risk_on_selected_synthetic_reference": (
                false_accepts / len(picked) if picked else None),
            "note": "Synthetic reference agreement only; NOT permission to execute."}


def load_completed(trained):
    trained = Path(trained)
    report = json.loads((trained / "FINAL_REPORT.json").read_text(encoding="utf-8"))
    if (report.get("experiment_complete") is not True
            or report.get("schema_version") != "v3-synthetic-dualhead-training-1"
            or report.get("task_head_scope") != "synthetic_virtual_inventory_only"
            or report.get("deployment_calibration_allowed") is not False
            or report.get("human_reviewed_y_task") != 0
            or _sha(trained / "model.safetensors") != report.get("trained_model_sha256")):
        raise ValueError("Unsupported or modified synthetic-trained Verifier release")
    outputs = {}
    seen_keys, families = set(), {}
    for split in SPLITS:
        details = report["holdout_and_auxiliary"][split]
        path = trained / details["raw_logits_file"]
        if path.name != split + "_raw_logits.jsonl" or _sha(path) != details["sha256"]:
            raise ValueError("Missing or changed frozen raw logits: " + split)
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()
                if x.strip()]
        if len(rows) != details["metrics"]["sem"]["count"]:
            raise ValueError("Logit rows do not match frozen evaluation count")
        for row in rows:
            key, family = row["case_id"], row["family_id"]
            if key in seen_keys or families.setdefault(family, split) != split:
                raise ValueError("Sample/family crosses calibration, policy or final test")
            seen_keys.add(key)
            if row["split"] != split or row.get("calibration_eligible") is not False:
                raise ValueError("Leaked or invalid synthetic logits")
            for head, (value, label) in HEADS.items():
                if not isinstance(row.get(value), (int, float)) or not isfinite(row[value]):
                    raise ValueError("Missing or nonfinite head logit")
                if label == "synthetic_proxy_y_sem" and row.get(label) not in (0, 1):
                    raise ValueError("Invalid semantic reference")
                if row.get(label) not in (0, 1, None):
                    raise ValueError("Invalid task/semantic proxy target")
        outputs[split] = rows
    return report, outputs


def calibrate(trained, out, *, max_synthetic_risk=0.05):
    if not 0 <= max_synthetic_risk <= 1:
        raise ValueError("Invalid risk limit")
    report, by_split = load_completed(trained)
    fitted = {}
    for head in HEADS:
        sample = _pairs(by_split["temperature_calibration"], head)
        if len(sample) < 2 or len({y for _, y in sample}) < 2:
            raise ValueError("Both proxy label classes required to fit temperature: " + head)
        xs, ys = zip(*sample)
        fitted[head] = fit_temperature(xs, ys)
    # Thresholds optimized ONLY on policy_tuning; all tasks with null y_task
    # are excluded and cannot be counted as successes.
    thresholds, policy_checks = {}, {}
    for head in HEADS:
        pairs = _pairs(by_split["policy_tuning"], head)
        if len({y for _, y in pairs}) < 2:
            raise ValueError("Both proxy outcomes required in policy partition")
        candidates = [_metrics(pairs, fitted[head], threshold)
                      for threshold in CANDIDATE_THRESHOLDS]
        eligible = [m for m in candidates
                    if m["selected"] > 0 and m["risk_on_selected_synthetic_reference"]
                    <= max_synthetic_risk]
        choice = sorted(eligible, key=lambda m: (-m["coverage"], m["threshold"]))[0] if eligible else None
        thresholds[head] = choice["threshold"] if choice else None
        policy_checks[head] = {"grid": candidates, "chosen": choice,
                               "meets_proxy_risk_budget": choice is not None}
    # Selection above never inspected final_test; heldout scored once.
    final = {
        head: _metrics(_pairs(by_split["final_test"], head),
                       fitted[head], thresholds[head] if thresholds[head] is not None else 1.0)
        for head in HEADS
    }
    result = {
        "schema_version": "v3-synthetic-dualhead-calibration-1",
        "trained_model_sha256": report["trained_model_sha256"],
        "training_data_manifest_sha256": report["training_data_manifest_sha256"],
        "temperatures": fitted, "temperature_metrics": {
            head: _metrics(_pairs(by_split["temperature_calibration"], head), fitted[head])
            for head in HEADS
        }, "policy": policy_checks,
        "research_only_thresholds": thresholds, "held_out_final_test": final,
        "max_synthetic_reference_risk": max_synthetic_risk,
        "deployment_validated": False, "real_task_confidence_supported": False,
        "human_original_goals": 0, "executions_authorized": 0,
        "production_calibration_file": None,
        "warning": ("Synthetic candidate agreement and virtual inventory only: "
                    "NEVER use these temperatures or thresholds for Windows autoexecution."),
    }
    out = _private_target(out)
    if out.exists():
        raise FileExistsError("Calibration result must be written to a new directory")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "SYNTHETIC_RESEARCH_REPORT.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-synthetic-risk", type=float, default=0.05)
    args = parser.parse_args(argv)
    result = calibrate(args.trained, args.out, max_synthetic_risk=args.max_synthetic_risk)
    print(json.dumps({"trained_model_sha256": result["trained_model_sha256"],
                      "temperatures": result["temperatures"],
                      "synthetic_held_out": result["held_out_final_test"],
                      "deployment_validated": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
