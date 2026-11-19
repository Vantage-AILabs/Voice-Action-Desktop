"""Read-only V3 Stage-2 audit for frozen synthetic Calibration Lab datasets.

Checks SHA-256, family-disjoint splits, exact text collisions, cross-suite
reused examples, and whether synthetic proxies are incorrectly marked as
deployment calibration data. Does not import or run any model, generate data,
publish raw text, or touch Windows. Count-only report redacts local paths.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


SPLITS = frozenset({"fit", "temperature_calibration", "holdout"})
BACKENDS = ("qwen", "distilbert")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def normalize_text(text: str) -> str:
    # Conservative exact comparison, preserving punctuation and word order.
    return " ".join(text.casefold().split())


def inspect_suite(folder: Path) -> tuple[dict, dict[str, dict]]:
    folder = Path(folder)
    # Accept both the original Lab run layout (run/dataset/) and the
    # generator layout (suite/manifest.json) for reproducible CI fixtures.
    dataset = folder / "dataset" if (folder / "dataset" / "manifest.json").is_file() else folder
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    cases_path, registry_path = dataset / "cases.jsonl", dataset / "registry.json"
    for file, path in (("cases.jsonl", cases_path), ("registry.json", registry_path)):
        if digest(path) != manifest["sha256"][file]:
            raise ValueError("Dataset SHA-256 mismatch: " + file)
    if manifest.get("dataset_is_independent_real_world_test") is not False:
        raise ValueError("Expected frozen synthetic, not a real-world dataset")
    if manifest.get("deployment_calibration_allowed") is not False:
        raise ValueError("Synthetic benchmark cannot be deployment-calibration eligible")

    rows = jsonl(cases_path)
    if len(rows) != manifest["cases"]:
        raise ValueError("Manifest count mismatch")
    by_id = {}
    family_splits = defaultdict(set)
    text_splits = defaultdict(set)
    by_split = Counter()
    by_intent = Counter()
    provenance = Counter()
    for row in rows:
        ident = row["id"]
        if ident in by_id:
            raise ValueError("Duplicate case ID: " + ident)
        if row["split"] not in SPLITS:
            raise ValueError("Unexpected split")
        if row.get("real_speech") is not False or row.get("human_labeled") is not False:
            raise ValueError("Non-synthetic input detected in synthetic benchmark")
        if row.get("asr_observation_source") != "synthetic_text_only":
            raise ValueError("Unexpected ASR provenance")
        by_id[ident] = row
        family_splits[row["family_id"]].add(row["split"])
        text_splits[normalize_text(row["text"])].add(row["split"])
        by_split[row["split"]] += 1
        by_intent[row["intent"]] += 1
        provenance[row["provenance"]] += 1

    if dict(by_split) != manifest["per_split"] or dict(by_intent) != manifest["per_intent"]:
        raise ValueError("Split or intent distribution differs from frozen manifest")
    family_crossings = sum(len(v) > 1 for v in family_splits.values())
    text_crossings = sum(len(v) > 1 for v in text_splits.values())
    if family_crossings:
        raise ValueError("Family leaked between splits within one suite")

    backend_status = {}
    for backend in BACKENDS:
        model_dir = folder / backend
        model_manifest = model_dir / "manifest.json"
        predictions = model_dir / "local_nlu_predictions.jsonl"
        proxy = model_dir / "verifier_proxy_queue.jsonl"
        if not model_manifest.is_file() or not predictions.is_file():
            backend_status[backend] = {"predictions_present": False,
                                      "proxy_calibration_eligible": False}
            continue
        model_meta = json.loads(model_manifest.read_text(encoding="utf-8"))
        if digest(predictions) != model_meta["predictions_sha256"]:
            raise ValueError(backend + ": model prediction SHA-256 mismatch")
        if model_meta["cases_sha256"] != manifest["sha256"]["cases.jsonl"]:
            raise ValueError(backend + ": model dataset provenance mismatch")
        if model_meta["registry_sha256"] != manifest["sha256"]["registry.json"]:
            raise ValueError(backend + ": resolver registry mismatch")
        if model_meta.get("real_asr_evaluation") is not False:
            raise ValueError("Unexpected real-ASR evaluation flag")
        queue_rows = jsonl(proxy) if proxy.is_file() else []
        if any(row.get("calibration_eligible") is not False
               or row.get("human_reviewed") is not False
               or row.get("real_asr") is not False for row in queue_rows):
            raise ValueError("Synthetic proxy queue was incorrectly promoted")
        backend_status[backend] = {
            "predictions_present": True,
            "predictions_sha256": model_meta["predictions_sha256"],
            "nlu_inference_executed": model_meta.get("nlu_inference_executed") is True,
            "real_asr_evaluation": False,
            "proxy_rows": len(queue_rows),
            "proxy_calibration_eligible": False,
        }
    summary = {
        "suite": manifest["suite"],
        "seed": manifest["seed"],
        "cases": len(rows),
        "case_sha256": manifest["sha256"]["cases.jsonl"],
        "registry_sha256": manifest["sha256"]["registry.json"],
        "family_count": len(family_splits),
        "by_split": dict(sorted(by_split.items())),
        "by_intent": dict(sorted(by_intent.items())),
        "family_cross_split_count": family_crossings,
        "normalized_text_unique": len(text_splits),
        "normalized_text_cross_split_count": text_crossings,
        "duplicate_text_excess_rows": len(rows) - len(text_splits),
        "synthetic_text_only": True,
        "human_label_count": 0,
        "independent_real_world_holdout": False,
        "deployment_calibration_allowed": False,
        "backends": backend_status,
        "provenance": dict(provenance),
    }
    return summary, by_id


def audit(balanced: Path, stress: Path) -> dict:
    a, a_ids = inspect_suite(balanced)
    b, b_ids = inspect_suite(stress)
    if (a["suite"], b["suite"]) != ("balanced", "stress"):
        raise ValueError("Expected balanced followed by stress")
    common = set(a_ids) & set(b_ids)
    exact_rows = sum(a_ids[k]["text"] == b_ids[k]["text"] and
                     a_ids[k]["slots"] == b_ids[k]["slots"] for k in common)
    split_changes = sum(a_ids[k]["split"] != b_ids[k]["split"] for k in common)
    exact_text_intersection = len({
        normalize_text(v["text"]) for v in a_ids.values()
    } & {normalize_text(v["text"]) for v in b_ids.values()})
    return {
        "schema_version": "v3-stage2-dataset-audit-1",
        "status": "INTEGRITY_VERIFIED_WITH_LEAKAGE_WARNINGS",
        "disclosure": "Counts/hashes only; no original utterances, absolute paths or user data",
        "balanced": a,
        "stress": b,
        "cross_suite": {
            "shared_case_ids": len(common),
            "shared_identical_text_and_slots": exact_rows,
            "shared_case_ids_with_different_splits": split_changes,
            "shared_unique_normalized_texts": exact_text_intersection,
            "cross_suite_independent": len(common) == 0 and exact_text_intersection == 0,
        },
        "warnings": [
            "Family grouping is only within a suite; cross-suite case reuse is possible.",
            "Repeated exact utterance text across splits is not a blind held-out test.",
            "These are synthetic case annotations, not human y_sem/y_task gold.",
            "Never calibrate deployment Verifier Q_task from synthetic proxy rows.",
        ],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--balanced", type=Path, required=True)
    parser.add_argument("--stress", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = audit(args.balanced, args.stress)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Preserve a completed audit; runs are write-once, never overwritten.
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({
        "status": result["status"],
        "balanced_cross_split_texts": result["balanced"]["normalized_text_cross_split_count"],
        "stress_cross_split_texts": result["stress"]["normalized_text_cross_split_count"],
        "cross_suite": result["cross_suite"],
        "output": "write-once local audit file created",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
