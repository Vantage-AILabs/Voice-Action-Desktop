"""Expanded synthetic suite coverage and provenance regression."""
from collections import Counter, defaultdict
import json
from types import SimpleNamespace

import pytest

from scripts.calibration_lab_suites import build_suite, write_suite
from scripts.calibration_lab import validate_cases, replay, load_jsonl


@pytest.mark.parametrize("name,number", [("balanced", 256), ("stress", 800)])
def test_all_eight_intents_and_family_splits(name, number):
    cases, registry = build_suite(name, seed=17)
    assert len(cases) == number
    assert len(registry["entities"]) >= 4 + 8 * (number // 8)
    assert Counter(x["intent"] for x in cases) == {
        intent: number // 8 for intent in sorted(set(x["intent"] for x in cases))}
    family_splits = defaultdict(set)
    for row in cases:
        family_splits[row["family_id"]].add(row["split"])
        assert row["reference_text"]
        assert row["human_labeled"] is False
        assert row["real_speech"] is False
    assert all(len(values) == 1 for values in family_splits.values())
    assert {x["scenario"] for x in cases} == {
        "ordinary", "paraphrase", "missing", "ambiguous",
        "asr_typo", "unavailable", "other"}
    validate_cases(cases)
    assert build_suite(name, seed=17) == (cases, registry)


def test_suite_manifest_is_reproducible_and_never_deployment_calibration(tmp_path):
    location = tmp_path / "generated"
    manifest = write_suite(location, "balanced", seed=23)
    assert manifest["cases"] == 256
    assert manifest["deployment_calibration_allowed"] is False
    assert manifest["reference_is_real_audio"] is False
    assert manifest["per_intent"]["OOS"] == 32
    assert len(load_jsonl(location / "cases.jsonl")) == 256
    with pytest.raises(FileExistsError):
        write_suite(location, "balanced", seed=23)
    other = write_suite(tmp_path / "second", "balanced", seed=23)
    assert manifest == other


def test_generated_fixture_replay_stays_read_only_and_reports_by_scenario(tmp_path):
    source = tmp_path / "data"
    write_suite(source, "balanced")
    result = replay(SimpleNamespace(
        cases=source / "cases.jsonl", registry=source / "registry.json",
        predictions=None, repeat=1, include_text=False,
        out=tmp_path / "report"))
    assert result["observations"] == 256
    assert result["all_intents_covered"]
    assert result["execution_authorized"] is False
    assert (tmp_path / "report" / "observations.csv").exists()
    assert result["wrong_complete_mutations"] == 0
    oracle = result["oracle_metrics"]
    assert result["oracle_labeled_observations"] == 256
    assert oracle["entity_gold_resolvable_count"] > 0
    assert oracle["entity_correct_count"] > 0
    assert oracle["safe_abstention_gold_count"] > 0
    assert oracle["safe_abstention_count"] > 0
    assert oracle["unsafe_selection_count"] == 0
    assert result["policy_dialogue_conflict_count"] > 0
    assert result["real_speech_evaluation"] is False
    assert result["deployment_false_accept_rate"] is None
    # A correct abstention should not show up as an entity error.
    chosen = next(x for x in load_jsonl(tmp_path / "report" / "observations.jsonl")
                  if x["id"] == "stress-open_app-003")
    assert chosen["oracle_disposition"] == "abstain"
    assert chosen["safe_abstention"] is True
    assert chosen["entity_correct"] is None
    import csv
    with (tmp_path / "report" / "error_cases.csv").open(encoding="utf-8",
                                                           newline="") as stream:
        failed_ids = {x["id"] for x in csv.DictReader(stream)}
    assert chosen["id"] not in failed_ids
