"""One-click, repeatable, non-executing V2 research lab orchestration.

A local ignored JSON config enables independent real Qwen/T36 NLU inference
and offline verifier calibration when independently labeled score rows exist.
All outcomes remain in artifacts/local, never in a working Windows executor.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from scripts.calibration_lab import calibrate, emit, infer, replay
from scripts.calibration_lab_suites import SUITES, write_suite
from scripts.verifier_candidate_queue import write_proxy_queue

DEFAULT_CONFIG = Path("artifacts/local/calibration_lab/local_config.json")
DEFAULT_ROOT = Path("artifacts/local/calibration_lab/runs")
CASES = Path("configs/calibration_lab/cases.jsonl")
REGISTRY = Path("configs/calibration_lab/registry.json")


def _read_config(path):
    if not Path(path).exists():
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Calibration lab config must be a JSON object")
    if payload.get("schema_version") != "calibration-lab-local-1":
        raise ValueError("Unexpected local config schema")
    return payload


def batch(args):
    if not (1 <= args.repeat <= 1000):
        raise ValueError("repeat must be in 1..1000")
    suite = getattr(args, "suite", "smoke")
    seed = getattr(args, "seed", 17)
    if suite not in ("smoke", *SUITES):
        raise ValueError("Unknown benchmark suite")
    if type(seed) is not int or not (0 <= seed < 2**32):
        raise ValueError("Seed must be a nonnegative 32-bit integer")
    config = _read_config(args.config)
    directory = Path(args.out_root)
    directory.mkdir(parents=True, exist_ok=True)
    batch_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    out = directory / batch_name
    out.mkdir(exist_ok=False)
    results = {
        "mode": "automated_offline_calibration_lab",
        "run_id": batch_name,
        "configuration_sha256": (hashlib.sha256(Path(args.config).read_bytes()).hexdigest()
                                 if Path(args.config).exists() else None),
        "execution_authorized": False,
        "os_mutations_performed": 0,
        "suite": suite,
        "seed": seed,
        "dataset_manifest": None,
        "fixture_replay": None,
        "local_nlu": {},
        "verifier_calibration": "not_requested",
        "errors": {},
    }
    try:
        if suite == "smoke":
            cases, registry = CASES, REGISTRY
            case_count = 18
        else:
            result = write_suite(out / "dataset", suite, seed=seed)
            results["dataset_manifest"] = result
            cases = out / "dataset" / "cases.jsonl"
            registry = out / "dataset" / "registry.json"
            case_count = result["cases"]
        results["case_count"] = case_count
        print(f"[SUITE] {suite} {case_count} synthetic text cases; seed={seed}; no real ASR", flush=True)
        fixture = replay(SimpleNamespace(
            cases=cases, registry=registry, predictions=None,
            out=out / "fixture", repeat=args.repeat, include_text=False))
        results["fixture_replay"] = {"status": "completed",
                                    "observations": fixture["observations"],
                                    "wrong_complete_mutations": fixture["wrong_complete_mutations"]}

        nlu = config.get("nlu", {})
        if not isinstance(nlu, dict):
            raise ValueError("nlu config must be a mapping")
        for backend in ("distilbert", "qwen"):
            entry = nlu.get(backend, {})
            if not isinstance(entry, dict):
                raise ValueError("Each NLU entry must be a mapping")
            if not entry.get("enabled", False):
                results["local_nlu"][backend] = {"status": "not_enabled"}
                continue
            if not isinstance(entry.get("model_dir"), str) or not entry["model_dir"].strip():
                results["local_nlu"][backend] = {"status": "blocked_missing_local_model_dir"}
                continue
            try:
                output = infer(SimpleNamespace(
                    cases=cases, registry=registry, repeat=1,
                    out=out / backend, include_text=False,
                    backend=backend, model_dir=Path(entry["model_dir"]),
                    base_model_dir=Path(entry["base_model_dir"]) if entry.get("base_model_dir") else None,
                    device=entry.get("device", "cpu")))
                results["local_nlu"][backend] = {
                    "status": "completed", "observations": output["observations"],
                    "wrong_complete_mutations": output["wrong_complete_mutations"]}
                if suite != "smoke":
                    proxy = write_proxy_queue(
                        cases, out / backend / "observations.jsonl",
                        out / backend / "verifier_proxy_queue.jsonl", backend=backend)
                    results["local_nlu"][backend]["verifier_proxy_queue"] = proxy
            except Exception as exc:
                # Log error type only; no private model paths in reports.
                results["local_nlu"][backend] = {"status": "error",
                                                  "error_type": type(exc).__name__}
                results["errors"][backend] = type(exc).__name__

        cal = config.get("verifier_calibration", {})
        if not isinstance(cal, dict):
            raise ValueError("verifier_calibration must be a mapping")
        if cal.get("enabled", False):
            score_path = cal.get("scored_jsonl")
            if not isinstance(score_path, str) or not score_path.strip():
                results["verifier_calibration"] = "blocked_missing_labeled_scores"
            else:
                try:
                    result = calibrate(SimpleNamespace(scored=Path(score_path),
                                                       out=out / "verifier"))
                    results["verifier_calibration"] = {
                        "status": "research_only", "rows": result["observations"],
                        "heads_supported": result["heads_with_sufficient_claimed_support"],
                    }
                except Exception as exc:
                    results["verifier_calibration"] = {
                        "status": "blocked", "error_type": type(exc).__name__}
                    results["errors"]["verifier"] = type(exc).__name__
    finally:
        emit(out / "BATCH_SUMMARY.json", results)
        lines = [
            "# V2 Calibration Lab: automated report",
            "",
            "No desktop action was performed; this is not deployment validation.",
            "",
            f"- Suite: {suite} ({results.get('case_count', 'unknown')} cases), seed {seed}; templated synthetic text only",
            f"- Fixture: {results['fixture_replay']}",
            f"- DistilBERT: {results['local_nlu'].get('distilbert', {'status':'not_started'})}",
            f"- Qwen: {results['local_nlu'].get('qwen', {'status':'not_started'})}",
            f"- Verifier: {results['verifier_calibration']}",
            "",
            "Review each subfolder's REPORT.md and JSON/CSV for details.",
            "Training a new task head requires approved frozen labels and weights; this command does not retrain.",
        ]
        (out / "BATCH_REPORT.md").write_text("\n".join(lines) + "\n",
                                             encoding="utf-8")
    print(json.dumps({"batch": str(out), "errors": list(results["errors"]),
                      "execution_authorized": False}, ensure_ascii=False))
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--out-root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--suite", choices=("smoke", *sorted(SUITES)), default="smoke")
    p.add_argument("--seed", type=int, default=17)
    batch(p.parse_args(argv))


if __name__ == "__main__":
    main()
