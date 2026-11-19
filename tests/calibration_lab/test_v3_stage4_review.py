"""Stage-4 reviewer wizard tests: all identities/content are dummy-only."""
from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts.v3_stage4_review import collect_reviews, merge_votes, read_queue
from scripts.v3_verifier_gold import review_audit


def _write(path: Path, rows):
    data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


@pytest.fixture
def queues(tmp_path):
    queues = tmp_path / "queues"
    queues.mkdir()
    core = {
        "pair_id": "dummy-case::qwen_4b_qlora", "case_id": "dummy-case",
        "head": "sem", "human_reviewed": False,
        "observed_text": "open calculator",
        "proposal": {"intent": "OPEN_APP",
                     "arguments": {"app_id": "app-calc"},
                     "resolution_status": "complete"},
        "split": "verifier_reserve", "family_id": "family-dummy",
        "backend": "qwen_4b_qlora",
    }
    semantic = [dict(core)]
    task = [{**core, "head": "task", "reference_text": "Open Calculator",
             "original_goal": {
                 "intent": "OPEN_APP", "arguments": {"app_id": "app-calc"},
                 "expected_postcondition": "Calculator appears"},
             "workspace_snapshot_id": "non-real-dummy-snapshot"}]
    names = {"semantic_review_queue.jsonl": semantic,
             "task_review_queue.jsonl": task}
    hashes = {name: _write(queues / name, rows) for name, rows in names.items()}
    (queues / "manifest.json").write_text(json.dumps({
        "schema_version": "v3-stage4-blind-review-1",
        "pairs": 1, "sha256": hashes, "deployment_calibration_allowed": False
    }), encoding="utf-8")
    return queues


def test_stage4_review_semantic_blind_then_task_goal_visible(queues, tmp_path):
    sem_output = []
    result = collect_reviews(
        queues, "sem", "pseudonymous-A", tmp_path / "sA.jsonl",
        input_fn=lambda _: next(inputs) if (inputs := getattr(test_stage4_review_semantic_blind_then_task_goal_visible,
                  "inputs", None)) else "", output_fn=sem_output.append)
    # This is a scripted dummy fixture, not an independently reviewed human sample.
    assert result["votes_written"] == 1
    assert not any("Independent original" in text for text in sem_output)
    assert not any("Calculator appears" in text for text in sem_output)

    task_output = []
    answers = iter(["0", "goal differs from parser output in dummy scenario"])
    result = collect_reviews(
        queues, "task", "pseudonymous-A", tmp_path / "tA.jsonl",
        input_fn=lambda _: next(answers), output_fn=task_output.append)
    assert result["votes_written"] == 1
    assert any("Independent original intended goal:" in x for x in task_output)
    assert any("Calculator appears" in x for x in task_output)


def test_stage4_two_reviewers_and_adjudication_pass_without_calibration(queues, tmp_path):
    def vote(head, who, label, suffix):
        inputs = iter([str(label), "independent dummy judgment"])
        target = tmp_path / f"vote_{suffix}.jsonl"
        collect_reviews(queues, head, who, target, input_fn=lambda _: next(inputs),
                        output_fn=lambda _: None)
        return target

    inputs = [
        vote("sem", "sem-A", 1, "sa"),
        vote("sem", "sem-B", 1, "sb"),
        vote("task", "task-A", 0, "ta"),
        vote("task", "task-B", 1, "tb"),
    ]
    merged = tmp_path / "two_votes.jsonl"
    r = merge_votes(inputs, merged)
    assert r["files"] == 4 and r["votes"] == 4
    report = review_audit(queues, merged, tmp_path / "preliminary_audit.json")
    assert report["states"]["agreed_dual_review"] == 1
    assert report["states"]["disputed_unresolved"] == 1

    reviewer = tmp_path / "third_party.jsonl"
    adjudication_answers = iter(["0", "reviewed goal independently"])
    r2 = collect_reviews(
        queues, "task", "task-C", reviewer,
        input_fn=lambda _: next(adjudication_answers),
        output_fn=lambda _: None, adjudicate_from=merged)
    assert r2["votes_written"] == 1 and r2["adjudication_round"] is True
    final = tmp_path / "final_votes.jsonl"
    merge_votes([*inputs, reviewer], final)
    completed = review_audit(queues, final, tmp_path / "final_audit.json")
    assert completed["states"]["agreed_dual_review"] == 1
    assert completed["states"]["third_party_adjudicated"] == 1
    assert completed["task_head_supported"] is False
    assert completed["deployment_calibration_allowed"] is False


def test_stage4_skip_is_null_and_never_negative(queues, tmp_path):
    votes = tmp_path / "skip.jsonl"
    report = collect_reviews(queues, "sem", "reviewer-A", votes,
                             input_fn=lambda _: "s", output_fn=lambda _: None)
    assert report["votes_written"] == 0 and report["skipped"] == 1
    assert votes.read_text(encoding="utf-8") == ""
    with pytest.raises(ValueError, match="Empty review file"):
        merge_votes([votes, votes], tmp_path / "merged.jsonl")


def test_stage4_rejects_stale_or_leaky_semantic_queue(queues):
    p = queues / "semantic_review_queue.jsonl"
    row = json.loads(p.read_text(encoding="utf-8"))
    row["original_goal"] = {"intent": "OPEN_APP"}  # forbidden semantic leakage
    digest = _write(p, [row])
    manifest_path = queues / "manifest.json"
    with pytest.raises(ValueError, match="SHA-256 changed"):
        read_queue(queues, "sem")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sha256"]["semantic_review_queue.jsonl"] = digest
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="hidden original-goal"):
        read_queue(queues, "sem")


def test_stage4_rejects_adjudication_without_two_valid_prior_votes(queues, tmp_path):
    first = tmp_path / "one_vote.jsonl"
    _write(first, [{"pair_id": "dummy-case::qwen_4b_qlora", "head": "task", "label": 1,
                    "reviewer_id": "A", "reason": "dummy"}])
    with pytest.raises(ValueError, match="Exactly two"):
        collect_reviews(queues, "task", "third", tmp_path / "output.jsonl",
                        input_fn=lambda _: "1", output_fn=lambda _: None,
                        adjudicate_from=first)
    assert not (tmp_path / "output.jsonl").exists()
