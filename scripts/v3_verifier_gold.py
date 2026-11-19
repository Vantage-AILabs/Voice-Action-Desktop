"""Stage 4: freeze independently authored Desktop goals and prepare blinded review.

Local, stdlib-only; never uses synthetic proxy labels, runs a model, or executes
an OS action. Writes with exclusive creation; raw goals, workspace identifiers,
transcripts and reviewer notes belong under gitignored artifacts/local only.

Workflow:
  freeze --goals original_goals.jsonl --out-dir artifacts/local/v3/gold/<id>/frozen
  prepare --frozen-dir .../frozen --responses genuine_responses.jsonl --out-dir .../queues
  review-audit --queues-dir .../queues --reviews reviews.jsonl --out .../review_audit.json
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

INTENTS = frozenset(("OPEN_APP", "COPY_FILE", "MOVE_FILE", "RENAME_FILE",
                     "CREATE_FOLDER", "FIND_FILE", "NO_ACTION", "OOS"))
PROVENANCES = frozenset(("human_desktop_text", "consented_desktop_speech"))
SPLITS = frozenset(("verifier_reserve", "model_selection",
                    "temperature_calibration", "policy_selection", "held_out_test"))
BACKENDS = frozenset(("qwen_4b_qlora", "distilbert_t36"))
HEADS = frozenset(("sem", "task"))
NONACTION = frozenset(("NO_ACTION", "OOS"))


def _hash(data: bytes) -> str:
    return sha256(data).hexdigest()


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _write_exclusive(path: Path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def _name(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Required nonempty string: " + field)
    return value


def _canonical_text(value: str) -> str:
    return " ".join(value.casefold().split())


def validate_goals(goals: list[dict]) -> dict:
    """Conservative global groups: no family, text, speaker, session or template leakage."""
    if not goals:
        raise ValueError("No original human-authored goal rows")
    seen, owner = set(), {}
    splits, provenance, intents = Counter(), Counter(), Counter()
    for row in goals:
        case = _name(row.get("case_id"), "case_id")
        if case in seen:
            raise ValueError("Duplicate case_id")
        seen.add(case)
        if row.get("profile") != "desktop":
            raise ValueError("Cannot remap public-profile labels into desktop profile")
        if row.get("provenance") not in PROVENANCES:
            raise ValueError("Synthetic/proxy data cannot be admitted as human original goals")
        if row.get("split") not in SPLITS:
            raise ValueError("Explicit pre-assigned verifier split required")
        if row.get("captured_before_prediction") is not True:
            raise ValueError("Original goal must be captured before seeing model predictions")
        _name(row.get("source_license_or_consent"), "source_license_or_consent")
        _name(row.get("source_version"), "source_version")
        _name(row.get("workspace_version"), "workspace_version")
        _name(row.get("workspace_snapshot_id"), "workspace_snapshot_id")
        _name(row.get("family_id"), "family_id")
        ref = _name(row.get("reference_text"), "reference_text")
        goal = row.get("original_goal")
        if not isinstance(goal, dict) or goal.get("intent") not in INTENTS:
            raise ValueError("Independent original_goal with one of 8 Desktop intents is required")
        if not isinstance(goal.get("arguments"), dict):
            raise ValueError("Original goal arguments must be explicitly recorded")
        if goal["intent"] in NONACTION and any(v is not None for v in goal["arguments"].values()):
            raise ValueError("NO_ACTION/OOS original goal cannot request an executable target")
        if row["provenance"] == "consented_desktop_speech":
            _name(row.get("consent_record_id"), "consent_record_id")
            _name(row.get("speaker_group_id"), "speaker_group_id")
        elif row.get("audio_ref") is not None:
            raise ValueError("Text-only row must not point to an audio recording")
        keys = [("family", row["family_id"]),
                ("reference", _canonical_text(ref))]
        for optional in ("speaker_group_id", "session_group_id",
                         "generator_template_group", "workspace_family_id",
                         "source_recording_id"):
            if row.get(optional):
                keys.append((optional, str(row[optional])))
        for key in keys:
            old = owner.setdefault(key, row["split"])
            if old != row["split"]:
                raise ValueError(f"Split leakage via {key[0]} across original goals")
        splits[row["split"]] += 1
        provenance[row["provenance"]] += 1
        intents[goal["intent"]] += 1
    return {"rows": len(goals), "per_split": dict(sorted(splits.items())),
            "per_provenance": dict(sorted(provenance.items())),
            "per_intent": dict(sorted(intents.items())),
            "independent_human_labels_collected": False,
            "verified_prediction_chronology": False,
            "deployment_calibration_allowed": False}


def freeze_goals(path: Path, destination: Path) -> dict:
    """Freeze exact author-supplied bytes, hash, and split allocation *before* predictions."""
    raw = path.read_bytes()
    stats = validate_goals(_jsonl(path))
    target = Path(destination)
    if target.exists():
        raise FileExistsError("Frozen goals output directory already exists")
    target.mkdir(parents=True, exist_ok=False)
    _write_exclusive(target / "goals.jsonl", raw)
    manifest = {"schema_version": "v3-stage4-goal-intake-1",
                "original_goals_sha256": _hash(raw),
                "capture_order_verified_externally": False,
                "data_role": "pre_prediction_independent_goal_intake",
                "deployable": False, **stats}
    _write_exclusive(target / "manifest.json",
                     (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    return manifest


def load_frozen(frozen_dir: Path) -> tuple[dict[str, dict], dict]:
    data = (frozen_dir / "goals.jsonl").read_bytes()
    manifest = json.loads((frozen_dir / "manifest.json").read_text(encoding="utf-8"))
    if _hash(data) != manifest["original_goals_sha256"]:
        raise ValueError("Frozen original-goal bytes have changed")
    rows = _jsonl(frozen_dir / "goals.jsonl")
    current = validate_goals(rows)
    if len(rows) != manifest["rows"] or current["per_split"] != manifest["per_split"]:
        raise ValueError("Frozen goal manifest count/splits do not match")
    return {r["case_id"]: r for r in rows}, manifest


def _extract_response(record: dict) -> tuple[str, dict, dict, str]:
    """Accept an actual DesktopService response wrapper, never synthetic Lab fixtures."""
    if record.get("producer_kind") not in ("local_real_model_inference",):
        raise ValueError("Only actual local NLU model inference is accepted")
    body = record.get("response")
    if not isinstance(body, dict):
        raise ValueError("Missing real response wrapper")
    obs = body.get("observation")
    if not isinstance(obs, dict):
        raise ValueError("Missing actual Desktop observation")
    nlu = obs.get("nlu_result") or {}
    backend = nlu.get("backend")
    if backend not in BACKENDS:
        raise ValueError("Unexpected NLU backend or unavailable inference")
    attempts = nlu.get("backend_attempts") or []
    if not any(a.get("backend") == backend and a.get("status") == "ok"
               for a in attempts if isinstance(a, dict)):
        raise ValueError("No evidence selected backend actually ran")
    if nlu.get("fallback_used") is True:
        raise ValueError("No mixed fallback routes in frozen producer review")
    proposal = obs.get("action_proposal")
    if not isinstance(proposal, dict):
        raise ValueError("Missing actual upstream action proposal")
    request_id = _name(proposal.get("request_id"), "proposal.request_id")
    if nlu.get("request_id") != request_id:
        raise ValueError("Action proposal and NLU request IDs differ")
    asr = obs.get("asr_result") or {}
    observed = asr.get("recognized_text") or nlu.get("text")
    observed = _name(observed, "recognized_text")
    if asr and asr.get("status") != "ok":
        raise ValueError("ASR failed; no valid observed transcript")
    return backend, proposal, obs, observed


def prepare_reviews(frozen_dir: Path, responses_path: Path, destination: Path) -> dict:
    goals, locked = load_frozen(frozen_dir)
    if Path(destination).exists():
        raise FileExistsError("Existing review queue cannot be overwritten")
    raw_responses = responses_path.read_bytes()
    records = _jsonl(responses_path)
    if not records:
        raise ValueError("No real producer responses")
    sem, task, pairs = [], [], set()
    counts = Counter()
    for record in records:
        case = _name(record.get("case_id"), "case_id")
        if case not in goals:
            raise ValueError("Response has no independently frozen original goal")
        goal = goals[case]
        backend, proposal, obs, observed = _extract_response(record)
        if proposal.get("workspace_version") != goal["workspace_version"]:
            raise ValueError("Proposal is from a different workspace version")
        if goal["provenance"] == "consented_desktop_speech":
            asr = obs.get("asr_result") or {}
            producer = str(asr.get("asr_producer") or "")
            if not producer.startswith("whisper-local:"):
                raise ValueError("Speech rows require genuine Whisper ASR observation")
        model_shas = record.get("model_checksums")
        if not isinstance(model_shas, dict) or not re.fullmatch(
                r"[0-9a-fA-F]{64}", str(model_shas.get("nlu_model_sha256", ""))):
            raise ValueError("Actual pinned NLU SHA-256 required for Stage 4")
        if not re.fullmatch(r"[0-9a-fA-F]{64}",
                            str(model_shas.get("resolver_sha256", ""))):
            raise ValueError("Pinned Resolver SHA-256 required for Stage 4")
        key = (case, backend)
        if key in pairs:
            raise ValueError("Duplicate case/backend observation")
        pairs.add(key)
        pair_id = case + "::" + backend
        common = {"pair_id": pair_id, "case_id": case,
                  "request_id": proposal["request_id"],
                  "family_id": goal["family_id"], "split": goal["split"],
                  "profile": goal["profile"], "source_version": goal["source_version"],
                  "provenance": goal["provenance"], "backend": backend,
                  "observed_text": observed, "proposal": proposal,
                  "model_checksums": model_shas, "y_sem": None, "y_task": None,
                  "human_reviewed": False, "calibration_eligible": False,
                  "os_execution_authorized": False}
        # Critical: blind semantic labeler never sees original spoken/typed goal.
        sem.append({**common, "head": "sem"})
        task.append({**common, "head": "task",
                     "reference_text": goal["reference_text"],
                     "original_goal": goal["original_goal"],
                     "workspace_snapshot_id": goal["workspace_snapshot_id"],
                     "workspace_version": goal["workspace_version"]})
        counts[backend] += 1
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=False)
    for name, items in (("semantic_review_queue.jsonl", sem),
                        ("task_review_queue.jsonl", task)):
        _write_exclusive(target / name, ("".join(
            json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in items
        )).encode("utf-8"))
    manifest = {"schema_version": "v3-stage4-blind-review-1",
                "frozen_original_goals_sha256": locked["original_goals_sha256"],
                "real_responses_sha256": _hash(raw_responses),
                "pairs": len(pairs), "by_backend": dict(sorted(counts.items())),
                "semantic_gold_reviewed": 0, "task_gold_reviewed": 0,
                "deployment_calibration_allowed": False,
                "note": "Human labels must be independently reviewed, never generated by matching to model outputs.",
                "sha256": {name: _hash((target / name).read_bytes())
                           for name in ("semantic_review_queue.jsonl",
                                        "task_review_queue.jsonl")}}
    _write_exclusive(target / "manifest.json",
                     (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8"))
    return manifest


def review_audit(queue_dir: Path, reviews_file: Path, output: Path) -> dict:
    manifest = json.loads((queue_dir / "manifest.json").read_text(encoding="utf-8"))
    registered = {}
    for head, name in (("sem", "semantic_review_queue.jsonl"),
                       ("task", "task_review_queue.jsonl")):
        path = queue_dir / name
        if _hash(path.read_bytes()) != manifest["sha256"][name]:
            raise ValueError("Review queue contents changed since it was frozen")
        for row in _jsonl(path):
            if row.get("head") != head or row["human_reviewed"] is not False:
                raise ValueError("Review queue head/provenance mismatch")
            key = (row["pair_id"], head)
            if key in registered:
                raise ValueError("Repeated queue pair")
            registered[key] = row
    votes = defaultdict(list)
    for r in _jsonl(reviews_file):
        key = (r.get("pair_id"), r.get("head"))
        if key not in registered:
            raise ValueError("Reviewer labeled an unregistered pair/head")
        if type(r.get("label")) is not int or r["label"] not in (0, 1):
            raise ValueError("Unknown is unreviewed, never label 0")
        reviewer = _name(r.get("reviewer_id"), "reviewer_id")
        _name(r.get("reason"), "independent review reason")
        if reviewer in (x["reviewer_id"] for x in votes[key]):
            raise ValueError("Same reviewer voted twice for one pair/head")
        votes[key].append(r)
    decided = []
    states = Counter()
    split_counts = defaultdict(lambda: Counter())
    for key, row in registered.items():
        vals = votes[key]
        state = "not_reviewed"
        label = None
        if len(vals) == 1:
            state = "single_review_only"
        elif len(vals) >= 2:
            # Two independent reviewers agree -> reviewed. Disagreements must
            # have explicit third-party adjudication, not a majority shortcut.
            if vals[0]["label"] == vals[1]["label"]:
                if len(vals) != 2:
                    raise ValueError("Unexpected votes on an agreed pair")
                label = vals[0]["label"]
                state = "agreed_dual_review"
            elif len(vals) == 3 and vals[2].get("adjudication") is True:
                label = vals[2]["label"]
                state = "third_party_adjudicated"
            else:
                state = "disputed_unresolved"
                if len(vals) > 3:
                    raise ValueError("Too many review votes")
        states[state] += 1
        if label is not None:
            split_counts[(row["backend"], row["head"], row["split"])][label] += 1
        decided.append({"pair_id": row["pair_id"], "case_id": row["case_id"],
                        "backend": row["backend"], "head": row["head"],
                        "split": row["split"], "family_id": row["family_id"],
                        "label": label, "review_status": state,
                        "calibration_eligible": False})
    report = {"schema_version": "v3-stage4-review-audit-1",
              "queue_pairs": manifest["pairs"], "head_rows": len(registered),
              "source_reviews_sha256": _hash(reviews_file.read_bytes()),
              "states": dict(sorted(states.items())),
              "per_backend_head_split_label": {
                  "|".join(key): {"0": c[0], "1": c[1]}
                  for key, c in sorted(split_counts.items())},
              "deployment_calibration_allowed": False,
              "task_head_supported": False,
              "labelled_review_rows": decided,
              "note": "Review is not independent deployment calibration; separate support and held-out checks are required."}
    _write_exclusive(Path(output), (json.dumps(report, indent=2, sort_keys=True)
                                    + "\n").encode("utf-8"))
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--goals", type=Path, required=True)
    freeze.add_argument("--out-dir", type=Path, required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--frozen-dir", type=Path, required=True)
    prep.add_argument("--responses", type=Path, required=True)
    prep.add_argument("--out-dir", type=Path, required=True)
    audit = commands.add_parser("review-audit")
    audit.add_argument("--queues-dir", type=Path, required=True)
    audit.add_argument("--reviews", type=Path, required=True)
    audit.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        result = freeze_goals(args.goals, args.out_dir)
    elif args.command == "prepare":
        result = prepare_reviews(args.frozen_dir, args.responses, args.out_dir)
    else:
        result = review_audit(args.queues_dir, args.reviews, args.out)
        result = {k: v for k, v in result.items() if k != "labelled_review_rows"}
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
