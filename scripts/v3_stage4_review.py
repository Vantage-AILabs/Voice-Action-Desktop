"""Interactive local Stage-4 independent blinded Verifier review.

No models, synthetic labels, OS actions, automatic correctness grades or
network calls. Every 0/1 answer comes from a human reviewer; Skip stays null.
Private observed text and original goals are displayed only on the user's PC.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from scripts.v3_verifier_gold import _hash, _jsonl, _name, _write_exclusive

HEAD_FILES = {
    "sem": "semantic_review_queue.jsonl",
    "task": "task_review_queue.jsonl",
}


def read_queue(queues: Path, head: str) -> list[dict]:
    if head not in HEAD_FILES:
        raise ValueError("Unknown review head")
    queues = Path(queues)
    manifest = json.loads((queues / "manifest.json").read_text(encoding="utf-8"))
    name = HEAD_FILES[head]
    file = queues / name
    if _hash(file.read_bytes()) != manifest["sha256"][name]:
        raise ValueError("Review queue SHA-256 changed since preparation")
    rows = _jsonl(file)
    keys = set()
    for row in rows:
        pair = _name(row.get("pair_id"), "pair_id")
        if pair in keys or row.get("head") != head or row.get("human_reviewed") is not False:
            raise ValueError("Invalid or duplicate review queue item")
        keys.add(pair)
        if head == "sem" and ("original_goal" in row or "reference_text" in row):
            raise ValueError("Semantic review cannot contain hidden original-goal fields")
        if head == "task" and not isinstance(row.get("original_goal"), dict):
            raise ValueError("Task review requires independently frozen original goal")
    return rows


def disputed_keys(first_votes: Path, head: str, allowed: set[str]) -> set[str]:
    existing = defaultdict(list)
    for row in _jsonl(first_votes):
        if row.get("head") != head:
            continue
        pair = row.get("pair_id")
        if pair not in allowed:
            raise ValueError("Adjudication votes contain unregistered pair")
        if type(row.get("label")) is not int or row["label"] not in (0, 1):
            raise ValueError("Invalid first-round reviewer label")
        existing[pair].append(row)
    eligible = set()
    for pair, votes in existing.items():
        if len(votes) != 2 or len({v.get("reviewer_id") for v in votes}) != 2:
            raise ValueError("Exactly two distinct first-round reviewers required")
        if votes[0]["label"] != votes[1]["label"]:
            eligible.add(pair)
    return eligible


def collect_reviews(queues_dir: Path, head: str, reviewer_id: str, out: Path, *,
                    input_fn=input, output_fn=print, adjudicate_from=None) -> dict:
    reviewer_id = _name(reviewer_id, "pseudonymous reviewer_id")
    if Path(out).exists():
        raise FileExistsError("Use a new immutable reviewer-vote filename")
    rows = read_queue(queues_dir, head)
    eligible = ({row["pair_id"] for row in rows} if adjudicate_from is None
                else disputed_keys(Path(adjudicate_from), head,
                                   {row["pair_id"] for row in rows}))
    votes = []
    output_fn("LOCAL INDEPENDENT REVIEW. Human judgment only; no auto labels or OS execution.")
    output_fn("0 = incorrect, 1 = correct, s = skip/unknown. Head: " + head)
    for row in rows:
        if row["pair_id"] not in eligible:
            continue
        output_fn("\nCase: " + row["pair_id"])
        output_fn("Observed transcript: " + str(row.get("observed_text")))
        proposal = row["proposal"]
        output_fn("Proposed intent: " + str(proposal.get("intent")))
        output_fn("Proposed arguments: " + json.dumps(
            proposal.get("arguments"), ensure_ascii=False))
        output_fn("Proposal status: " + str(proposal.get("resolution_status")))
        if head == "task":
            output_fn("Independent original utterance: " + str(row["reference_text"]))
            output_fn("Independent original intended goal: " +
                      json.dumps(row["original_goal"], ensure_ascii=False))
            output_fn("Frozen workspace snapshot ID: " +
                      str(row.get("workspace_snapshot_id")))
        choice = input_fn("Independent judgment [0/1/s]: ").strip().lower()
        if choice == "s":
            continue
        if choice not in ("0", "1"):
            raise ValueError("Invalid vote; no partial file will be created")
        reason = _name(input_fn("Evidence-based short reason: ").strip(),
                       "independent reviewer reason")
        record = {
            "pair_id": row["pair_id"], "head": head,
            "label": int(choice), "reviewer_id": reviewer_id, "reason": reason,
        }
        if adjudicate_from is not None:
            record["adjudication"] = True
        votes.append(record)
    _write_exclusive(Path(out), ("".join(json.dumps(v, ensure_ascii=False, sort_keys=True)
                                        + "\n" for v in votes)).encode("utf-8"))
    return {"head": head, "reviewer_id": reviewer_id, "queue_rows": len(eligible),
            "votes_written": len(votes), "skipped": len(eligible) - len(votes),
            "adjudication_round": adjudicate_from is not None,
            "deployment_calibration_allowed": False}


def merge_votes(paths: list[Path], out: Path) -> dict:
    """Concatenate independent blinded votes in strict reviewer order.

    Two independent votes first, third-party adjudication last. Final label
    decisions are still made ONLY by v3_verifier_gold.review_audit.
    """
    if len(paths) < 2:
        raise ValueError("Two independently authored review files required")
    votes, reviewers = [], set()
    keys = set()
    for path in paths:
        rows = _jsonl(Path(path))
        if not rows:
            raise ValueError("Empty review file; skipped items remain unresolved")
        for row in rows:
            pair = _name(row.get("pair_id"), "pair_id")
            reviewer = _name(row.get("reviewer_id"), "reviewer_id")
            head = row.get("head")
            if head not in HEAD_FILES:
                raise ValueError("Unknown review head")
            if type(row.get("label")) is not int or row["label"] not in (0, 1):
                raise ValueError("Unknown is null, not a negative label")
            _name(row.get("reason"), "reason")
            key = (pair, head, reviewer)
            if key in keys:
                raise ValueError("Repeated reviewer vote in merged files")
            keys.add(key)
            votes.append(row)
        reviewers.add(str(path))
    _write_exclusive(Path(out), ("".join(json.dumps(v, ensure_ascii=False, sort_keys=True)
                                       + "\n" for v in votes)).encode("utf-8"))
    return {"files": len(paths), "votes": len(votes), "reviewers": len({r["reviewer_id"] for r in votes}),
            "deployment_calibration_allowed": False}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="cmd", required=True)
    one = subs.add_parser("review", help="Record one independent human review in a new local file")
    one.add_argument("--queues", type=Path, required=True)
    one.add_argument("--head", choices=("sem", "task"), required=True)
    one.add_argument("--reviewer", required=True)
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--adjudicate-from", type=Path)
    merge = subs.add_parser("merge", help="Combine independent votes for review-audit")
    merge.add_argument("--inputs", type=Path, nargs="+", required=True)
    merge.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    if args.cmd == "review":
        result = collect_reviews(args.queues, args.head, args.reviewer, args.out,
                                 adjudicate_from=args.adjudicate_from)
    else:
        result = merge_votes(args.inputs, args.out)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
