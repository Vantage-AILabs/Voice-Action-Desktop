"""V3 Stage-4 operator-side intake: human goals -> frozen models -> blinded queues.

Use on the user's own Windows machine with already configured local model releases.
This is not an executor, a voice recording tool, or a synthetic benchmark.
No request invokes DesktopService.prepare(), ConfirmedExecutor or any OS action.

  py -3.11 -m scripts.v3_stage4_collect capture --out artifacts/local/v3/gold/my-pilot
  py -3.11 -m scripts.v3_stage4_collect infer --frozen artifacts/local/v3/gold/my-pilot/frozen --out artifacts/local/v3/gold/my-pilot/inference --backends qwen,distilbert
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from uuid import uuid4

from scripts.v3_verifier_gold import freeze_goals, load_frozen, prepare_reviews, validate_goals

ENTITY_FIELDS = {
    "OPEN_APP": {"app_id": "app"},
    "COPY_FILE": {"source_id": "file", "destination_id": "folder"},
    "MOVE_FILE": {"source_id": "file", "destination_id": "folder"},
    "RENAME_FILE": {"source_id": "file", "new_name": None},
    "CREATE_FOLDER": {"destination_id": "folder", "new_name": None},
    "FIND_FILE": {"query": None},
    "NO_ACTION": {},
    "OOS": {},
}
BACKENDS = {"qwen": ("qwen_4b_qlora", "qwen_only"),
            "distilbert": ("distilbert_t36", "distilbert_only")}
REQUIRED_RELEASE_FILES = {
    "qwen": ("adapter_config.json", "adapter_model.safetensors"),
    "distilbert": ("portable_inference.py", "model/model.pt"),
}


def _config(config_path: Path | None = None) -> dict:
    path = config_path or (Path(os.environ.get("LOCALAPPDATA") or Path.home())
                           / "VoiceActionAssistant" / "desktop-config.json")
    if not path.is_file():
        raise ValueError("Configure and save Model Lab/Approvals first; local desktop-config.json missing")
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict) or not isinstance(value.get("roots"), list) or not isinstance(value.get("apps"), dict):
        raise ValueError("Invalid saved Desktop model/approvals configuration")
    return value


def _workspace(config: dict):
    from src.desktop_app.workspace import Workspace
    workspace = Workspace(config["roots"], config["apps"])
    if workspace.truncated:
        raise ValueError("Workspace too large for Stage-4 independent goal intake")
    return workspace


def _snapshot_sha(workspace) -> str:
    canonical = json.dumps({"version": workspace.registry.workspace_version,
                            "records": workspace.registry.records}, sort_keys=True, ensure_ascii=False,
                           separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()


def _ask(prompt: str, *, input_fn=input, required=True) -> str:
    value = input_fn(prompt).strip()
    if required and not value:
        raise ValueError("Missing user-authored answer; nothing was frozen")
    return value


def _entity_choice(workspace, kind: str, *, input_fn=input, output_fn=print) -> str:
    """Require an explicit operator-selected APPROVED entity ID; never fuzzy choose."""
    records = [r for r in workspace.registry.records
               if r.get("entity_type") == kind and r.get("active", True)]
    if not records:
        raise ValueError("No approved " + kind + " in the current workspace")
    records.sort(key=lambda r: (str(r.get("name", "")).casefold(), str(r["entity_id"])))
    query = _ask("Filter approved " + kind + " name (blank shows first 20): ",
                 input_fn=input_fn, required=False).casefold()
    matches = [r for r in records if query in str(r.get("name", "")).casefold()]
    if not matches:
        raise ValueError("No matching approved " + kind + "; never invent a target")
    displayed = matches[:20]
    for i, r in enumerate(displayed, 1):
        output_fn(f"  {i:2d}. {r.get('name','')} [{r['entity_id']}]")
    if len(matches) > 20:
        output_fn("Only first 20 shown; filter by a more specific name to see others.")
    index = _ask("Select exact number from the list: ", input_fn=input_fn)
    if not index.isdecimal() or not (1 <= int(index) <= len(displayed)):
        raise ValueError("Invalid entity selection; no automatic nearest match")
    return displayed[int(index) - 1]["entity_id"]


def _new_goal(workspace, *, input_fn=input, output_fn=print) -> dict:
    """Ask original intention BEFORE running ANY model; never infer goals from predictions."""
    output_fn("One independently intended command; use only approved disposable files/apps.")
    reference = _ask("Original human instruction (English): ", input_fn=input_fn)
    output_fn("Intent: " + ", ".join(ENTITY_FIELDS))
    intent = _ask("Intended intent (exact name): ", input_fn=input_fn).upper()
    if intent not in ENTITY_FIELDS:
        raise ValueError("Unknown Desktop intent")
    split = _ask("Partition [verifier_reserve/model_selection/temperature_calibration/"
                 "policy_selection/held_out_test]: ", input_fn=input_fn)
    family = _ask("Global paraphrase/family ID (reuse ID across rewordings): ", input_fn=input_fn)
    rights = _ask("Authorship/usage permission statement (do not claim third-party consent): ",
                  input_fn=input_fn)
    fields = {}
    for name, kind in ENTITY_FIELDS[intent].items():
        if kind:
            output_fn("Select independently intended " + name + " from the approved registry:")
            fields[name] = _entity_choice(workspace, kind, input_fn=input_fn,
                                          output_fn=output_fn)
        else:
            fields[name] = _ask("Intended " + name + ": ", input_fn=input_fn)
    expected = _ask("Expected result/postcondition in disposable workspace: ",
                    input_fn=input_fn)
    return {
        "case_id": "human-" + uuid4().hex,
        "family_id": family,
        "split": split,
        "profile": "desktop",
        "provenance": "human_desktop_text",
        "captured_before_prediction": True,
        "source_license_or_consent": rights,
        "source_version": "v3-stage4-local-human-intake-1",
        "workspace_version": workspace.registry.workspace_version,
        "workspace_snapshot_id": _snapshot_sha(workspace),
        "reference_text": reference,
        "original_goal": {"intent": intent, "arguments": fields,
                          "expected_postcondition": expected},
        "audio_ref": None,
    }


def capture(config: dict, target: Path, *, input_fn=input, output_fn=print,
            max_cases=20) -> dict:
    """Interactive text-only intake; after operator finishes, freeze immediately."""
    target = Path(target)
    if target.exists():
        raise FileExistsError("Choose a new, write-once local Stage-4 session directory")
    if not (1 <= max_cases <= 500):
        raise ValueError("Capture count must be 1..500")
    workspace = _workspace(config)
    if not workspace.registry.records:
        raise ValueError("Empty workspace")
    output_fn("STAGE 4 — NO WINDOWS ACTIONS. No model inference until goals are frozen.")
    output_fn("Collect independently intended text goals. Raw content stays local/private.")
    goals = []
    for _ in range(max_cases):
        row = _new_goal(workspace, input_fn=input_fn, output_fn=output_fn)
        goals.append(row)
        validate_goals(goals)
        if len(goals) == max_cases:
            break
        reply = _ask("Add another independent request? [y/N]: ",
                     input_fn=input_fn, required=False).casefold()
        if reply != "y":
            break
    if _snapshot_sha(_workspace(config)) != _snapshot_sha(workspace):
        raise ValueError("Workspace changed during capture; restart with new stable snapshot")
    target.mkdir(parents=True, exist_ok=False)
    input_path = target / "original_goals.jsonl"
    # No model output exists yet; authored originals are written to private local storage.
    with input_path.open("x", encoding="utf-8") as stream:
        for row in goals:
            stream.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    manifest = freeze_goals(input_path, target / "frozen")
    output_fn(f"Frozen {len(goals)} independently authored goals. No model called.")
    return {"captured": len(goals), "frozen_goal_sha256": manifest["original_goals_sha256"],
            "status": "human_intake_claimed_unreviewed", "inference_executed": False}


def _digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for piece in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(piece)
    return h.hexdigest()


def _release_lock(backend: str, spec: dict) -> dict:
    """Pin actual on-disk release bytes, including ALL Qwen base weight shards."""
    root = Path(spec.get("path") or "")
    if not spec.get("path") or not root.is_dir():
        raise ValueError("Selected " + backend + " release missing from Model Lab settings")
    files = [(root / name, name) for name in REQUIRED_RELEASE_FILES[backend]]
    if backend == "qwen":
        base = Path(spec.get("base_path") or "")
        if not spec.get("base_path") or not base.is_dir():
            raise ValueError("Qwen base model folder missing; no unpinned inference")
        shards = sorted(base.glob("*.safetensors"))
        if not shards:
            raise ValueError("Qwen base weights not found; full base hash required")
        files.extend((p, "base/" + p.name) for p in shards)
        for optional in ("config.json", "model.safetensors.index.json"):
            if (base / optional).is_file():
                files.append((base / optional, "base/" + optional))
    pairs = []
    for path, relative in files:
        if not path.is_file():
            raise ValueError("Incomplete " + backend + " release: " + relative)
        pairs.append({"name": relative, "sha256": _digest(path),
                      "size_bytes": path.stat().st_size})
    canonical = json.dumps(pairs, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"model_release_manifest_sha256": sha256(canonical).hexdigest(),
            "files": pairs, "file_count": len(pairs), "full_qwen_base_weights_hashed": backend == "qwen"}


def _code_pin() -> dict:
    root = Path(__file__).resolve().parents[1]
    paths = ["src/nlu/unified_runtime.py", "src/nlu/model_backends.py",
             "src/resolver/er_runtime.py", "src/integration/dry_run.py",
             "scripts/v3_stage4_collect.py"]
    source = {name: _digest(root / name) for name in paths}
    return {"source_file_sha256": source, "resolver_sha256": source["src/resolver/er_runtime.py"]}


def infer(config: dict, frozen_dir: Path, target: Path, *,
          backends=("qwen", "distilbert"), model_factory=None,
          output_fn=print) -> dict:
    """Genuine local NLU inference via DesktopDryRun ONLY; never create an executor.

    In unit tests a fake model_factory may be injected, but no such mocks are
    used in the user-facing CLI; CI assertions are explicitly fixture-only.
    """
    goals, frozen_manifest = load_frozen(Path(frozen_dir))
    if not backends or len(backends) != len(set(backends)) or any(b not in BACKENDS for b in backends):
        raise ValueError("Select unique explicit qwen/distilbert backends")
    target = Path(target)
    if target.exists():
        raise FileExistsError("Inference archive is write-once")
    workspace = _workspace(config)
    current_snapshot = _snapshot_sha(workspace)
    for goal in goals.values():
        if goal["workspace_version"] != workspace.registry.workspace_version or goal["workspace_snapshot_id"] != current_snapshot:
            raise ValueError("Approved workspace drift since original goal freeze; no inference")
        if goal["provenance"] != "human_desktop_text":
            raise ValueError("Stage-4 local collector supports text-only pilot; voice recording is separate")
    code = _code_pin()
    lock = {}
    for backend in backends:
        if backend not in (config.get("models") or {}):
            raise ValueError("Missing configured backend: " + backend)
        lock[backend] = _release_lock(backend, config["models"][backend])
    # Model loading occurs only AFTER verified frozen original-goal bytes and
    # workspace + full model-release hash lock. No executor is even constructed.
    if model_factory is None:
        from src.desktop_app.models import Models
        model_factory = Models
    from src.integration.dry_run import DesktopDryRun
    from src.nlu.unified_runtime import UnifiedNLURuntime
    from src.resolver.er_runtime import Resolver
    from src.shared.contracts import ASRResult

    rows = []
    failures = []
    for backend in backends:
        models = model_factory()
        try:
            models.load(backend, config["models"][backend])
            if backend not in models.loaded:
                raise ValueError("Selected backend failed to load")
            model_sha = lock[backend]["model_release_manifest_sha256"]
            for case, goal in goals.items():
                # Any file/app approval drift invalidates the frozen task context.
                fresh = _workspace(config)
                if (_snapshot_sha(fresh) != current_snapshot or
                    fresh.registry.workspace_version != workspace.registry.workspace_version):
                    raise ValueError("Workspace changed since original goal freeze")
                request_id = uuid4().hex
                text = goal["reference_text"]
                asr = ASRResult("0.1", request_id, text, "ok",
                                "stage4-human-authored-text-not-asr", 0.0)
                selected_model = models.loaded[backend]
                pipeline = DesktopDryRun(
                    UnifiedNLURuntime(
                        Resolver(fresh.registry),
                        qwen=selected_model if backend == "qwen" else None,
                        distilbert=selected_model if backend == "distilbert" else None,
                        mode=BACKENDS[backend][1]),
                    verifier=None)
                observation = pipeline.run_asr(asr)
                nlu = observation.get("nlu_result") or {}
                attempts = nlu.get("backend_attempts") or []
                if (nlu.get("backend") != BACKENDS[backend][0]
                        or observation.get("action_proposal") is None
                        or not any(a.get("backend") == BACKENDS[backend][0]
                                   and a.get("status") == "ok" for a in attempts)):
                    failures.append({"case_id": case, "backend": backend,
                                     "pipeline_status": observation.get("pipeline_status"),
                                     "reason": "no_complete_genuine_upstream_proposal"})
                    continue
                if observation.get("execution_authorized") is not False:
                    raise ValueError("Nonexecuting pipeline violated read-only guarantee")
                rows.append({
                    "case_id": case,
                    "producer_kind": "local_real_model_inference",
                    "response": {"observation": observation},
                    "model_checksums": {
                        "nlu_model_sha256": model_sha,
                        "resolver_sha256": code["resolver_sha256"],
                        "registry_sha256": current_snapshot,
                    },
                })
        finally:
            models.unload()

    # Write only when all requested backends have actually completed their
    # pipeline iterations; missing-proposal rows are preserved as failures.
    target.mkdir(parents=True, exist_ok=False)
    responses_file = target / "real_responses.jsonl"
    with responses_file.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with (target / "ineligible_cases.jsonl").open("x", encoding="utf-8") as stream:
        for row in failures:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {
        "schema_version": "v3-stage4-local-model-inference-1",
        "source_domain": "human-authored-text_only_no_audio",
        "captured_original_goals_sha256": frozen_manifest["original_goals_sha256"],
        "frozen_workspace_snapshot_sha256": current_snapshot,
        "full_release_checksums": lock,
        "code_checksums": code,
        "requested_backends": list(backends),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "successful_proposals": len(rows),
        "ineligible_missing_proposals": len(failures),
        "model_inference_executed": True,
        "verifier_inference_executed": False,
        "real_speech_evaluated": False,
        "human_reviewed": False,
        "calibration_eligible": False,
        "os_execution_authorized": False,
        "os_mutations_performed": 0,
        "sha256": {
            "real_responses.jsonl": _digest(responses_file),
            "ineligible_cases.jsonl": _digest(target / "ineligible_cases.jsonl"),
        },
    }
    if rows:
        review_manifest = prepare_reviews(Path(frozen_dir), responses_file,
                                          target / "review_queues")
        manifest["review_queues"] = {
            "pairs": review_manifest["pairs"],
            "semantic_gold_reviewed": 0, "task_gold_reviewed": 0,
        }
    (target / "inference_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    output_fn(f"Real local model proposals stored: {len(rows)}; unavailable: {len(failures)}.")
    output_fn("No Windows action executed. Q_sem and Q_task are still UNLABELED.")
    return manifest


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, help="Saved local Model Lab config (optional)")
    commands = p.add_subparsers(dest="command", required=True)
    c = commands.add_parser("capture", help="Human-first interactive text-goal freeze")
    c.add_argument("--out", required=True, type=Path)
    c.add_argument("--max-cases", type=int, default=20)
    i = commands.add_parser("infer", help="Frozen real Qwen/T36 NLU inference; NO OS action")
    i.add_argument("--frozen", required=True, type=Path)
    i.add_argument("--out", required=True, type=Path)
    i.add_argument("--backends", choices=("qwen", "distilbert", "qwen,distilbert"),
                   default="qwen,distilbert")
    args = p.parse_args(argv)
    cfg = _config(args.config)
    if args.command == "capture":
        capture(cfg, args.out, max_cases=args.max_cases)
    else:
        infer(cfg, args.frozen, args.out,
              backends=tuple(args.backends.split(",")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
