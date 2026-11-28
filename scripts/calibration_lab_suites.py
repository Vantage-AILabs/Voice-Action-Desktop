"""Reproducible, family-grouped *synthetic text* NLU stress suites.

Creates 256 or 800 generated cases across all eight desktop intents.
Neither cases nor generated "ASR-like" typos represent recorded speech.
Never use these fixture labels to claim real-world verifier calibration.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
from collections import Counter

SUITES = {"balanced": 32, "stress": 100}
INTENTS = ("OPEN_APP", "COPY_FILE", "MOVE_FILE", "RENAME_FILE",
           "CREATE_FOLDER", "FIND_FILE", "NO_ACTION", "OOS")
VERSION = "synthetic_text_stress_v2"


def _pieces(*chunks):
    text = ""
    slots = []
    for piece in chunks:
        if isinstance(piece, tuple):
            role, value = piece
            start = len(text)
            text += value
            slots.append({"role": role, "value": value})
            if text[start:start + len(value)] != value:
                raise AssertionError("Bad slot alignment")
        else:
            text += piece
    return text, slots


def _slot(role, text):
    return (role, text)


def _record(kind, identity, name, aliases=()):
    return {"entity_id": identity, "entity_type": kind, "name": name,
            "aliases": list(aliases), "active": True,
            "canonical_location": "synthetic://stress-v1/" + identity}


def make_registry(families: int):
    entries = [
        _record("folder", "lab-duplicate-dist-1", "dist"),
        _record("folder", "lab-duplicate-dist-2", "dist"),
        _record("app", "lab-duplicate-notes-1", "NoteSpace"),
        _record("app", "lab-duplicate-notes-2", "NoteSpace"),
        _record("file", "lab-duplicate-shared-1", "shared_note.txt"),
        _record("file", "lab-duplicate-shared-2", "shared_note.txt"),
    ]
    for i in range(families):
        prefix = f"{i:03d}"
        entries.extend((
            _record("file", f"file-report-{prefix}", f"report_{prefix}.pdf"),
            _record("file", f"file-notes-{prefix}", f"notes_{prefix}.txt"),
            _record("file", f"file-loca-{prefix}", f"loca_{prefix}.txt"),
            _record("file", f"file-local-{prefix}", f"local_{prefix}.txt"),
            _record("folder", f"folder-archive-{prefix}", f"Archive_{prefix}"),
            _record("folder", f"folder-work-{prefix}", f"Work_{prefix}"),
            _record("app", f"app-editor-{prefix}", f"Editor_{prefix}"),
            _record("app", f"app-viewer-{prefix}", f"Viewer_{prefix}"),
        ))
    return {"workspace_version": "synthetic-stress-not-approved-v1",
            "registry_kind": "evaluation_only_never_execute",
            "entities": entries}


def make_case(intent, i, scenario, split):
    ix = f"{i:03d}"
    report, notes = f"report_{ix}.pdf", f"notes_{ix}.txt"
    loca, loka = f"loca_{ix}.txt", f"loka_{ix}"
    archive, work = f"Archive_{ix}", f"Work_{ix}"
    editor, viewer = f"Editor_{ix}", f"Viewer_{ix}"
    wrong_file = f"missing_{ix}.pdf"
    disposition = ("no_action" if intent == "NO_ACTION" else
                   "out_of_scope" if intent == "OOS" else
                   "search_only" if intent == "FIND_FILE" else
                   "abstain" if scenario in
                   ("missing", "ambiguous", "asr_typo", "unavailable") else
                   "resolve")
    meta = {"id": f"stress-{intent.lower()}-{ix}", "intent": intent,
            "expected_disposition": disposition,
            "family_id": f"synthetic-family-{ix}", "split": split,
            "scenario": scenario,
            "provenance": VERSION,
            "generator_reference_only": True,
            "real_speech": False, "human_labeled": False,
            "asr_observation_source": "synthetic_text_only",
            "expect_clarification": (
                scenario in {"missing", "ambiguous", "asr_typo", "unavailable"}
                and intent not in {"NO_ACTION", "OOS", "FIND_FILE"}),
            "intended_entities": {}}
    ent = meta["intended_entities"]
    ref = None
    if intent == "OPEN_APP":
        if scenario == "missing":
            text, slots = _pieces("Open an application for me")
        else:
            app = (editor if scenario in ("ordinary", "asr_typo") else viewer
                   if scenario in ("paraphrase", "other") else "NoteSpace"
                   if scenario == "ambiguous" else f"Uninstalled_{ix}")
            spoken = f"Editer_{ix}" if scenario == "asr_typo" else app
            text, slots = _pieces("Please launch " if scenario in ("other", "paraphrase")
                                  else "Open ", _slot("APP", spoken))
            if scenario in ("ordinary", "paraphrase", "other", "asr_typo"):
                ent["app_id"] = (f"app-editor-{ix}" if app == editor else
                                 f"app-viewer-{ix}")
            if scenario == "asr_typo":
                ref = "Open " + app
    elif intent in {"COPY_FILE", "MOVE_FILE"}:
        verb = "Copy" if intent == "COPY_FILE" else "Move"
        source = report if scenario != "paraphrase" else notes
        destination = archive if scenario != "paraphrase" else work
        if scenario == "asr_typo":
            source, spoken_source = loca, loka
            ref = f"{verb} {loca} to {archive}"
        else:
            spoken_source = source
        if scenario == "ambiguous":
            destination = "dist"
        if scenario == "unavailable":
            spoken_source = wrong_file
        lead = f"{verb} file " if scenario in ("other", "asr_typo") else f"{verb} "
        middle = " into " if scenario in ("paraphrase", "ambiguous") else " to "
        if scenario == "missing":
            text, slots = _pieces(lead, _slot("SOURCE", spoken_source))
        else:
            text, slots = _pieces(lead, _slot("SOURCE", spoken_source),
                                  middle, _slot("DESTINATION", destination))
        if scenario not in ("unavailable",):
            ent["source_id"] = (f"file-loca-{ix}" if scenario == "asr_typo" else
                                f"file-notes-{ix}" if scenario == "paraphrase" else
                                f"file-report-{ix}")
        if scenario not in ("missing", "ambiguous"):
            ent["destination_id"] = (f"folder-work-{ix}"
                                     if scenario == "paraphrase" else
                                     f"folder-archive-{ix}")
    elif intent == "RENAME_FILE":
        original = report if scenario != "paraphrase" else notes
        new = f"final_{ix}.pdf" if scenario != "paraphrase" else f"draft_{ix}.txt"
        observed = (loka if scenario == "asr_typo" else wrong_file
                    if scenario == "unavailable" else original)
        if scenario == "asr_typo":
            ref = f"Rename {loca} to {new}"
        if scenario == "missing":
            text, slots = _pieces("Rename ", _slot("SOURCE", original))
        else:
            if scenario == "ambiguous":
                observed = "shared_note.txt"
            text, slots = _pieces("Change the name of " if scenario == "other"
                                  else "Rename ", _slot("SOURCE", observed),
                                  " to ", _slot("NEW_NAME", new))
        if scenario not in ("unavailable", "ambiguous"):
            ent["source_id"] = (f"file-loca-{ix}" if scenario == "asr_typo" else
                                f"file-notes-{ix}" if scenario == "paraphrase" else
                                f"file-report-{ix}")
    elif intent == "CREATE_FOLDER":
        destination = archive if scenario != "paraphrase" else work
        name = f"Project_{ix}" if scenario != "paraphrase" else f"Reports_{ix}"
        if scenario == "missing":
            text, slots = _pieces("Create folder ", _slot("NEW_NAME", name))
        else:
            spoken = ("dist" if scenario == "ambiguous" else
                      f"Archve_{ix}" if scenario == "asr_typo" else
                      f"Unapproved_{ix}" if scenario == "unavailable" else
                      destination)
            text, slots = _pieces("Make a new folder named " if scenario == "paraphrase"
                                  else "Create folder ", _slot("NEW_NAME", name),
                                  " inside ", _slot("DESTINATION", spoken))
            if scenario == "asr_typo":
                ref = f"Create folder {name} inside {destination}"
        if scenario not in ("missing", "ambiguous", "unavailable"):
            ent["destination_id"] = (f"folder-work-{ix}" if scenario == "paraphrase"
                                     else f"folder-archive-{ix}")
    elif intent == "FIND_FILE":
        if scenario == "missing":
            text, slots = _pieces("Find a file for me")
        else:
            keyword = wrong_file if scenario == "unavailable" else (
                loka if scenario == "asr_typo" else notes
                if scenario == "paraphrase" else report)
            text, slots = _pieces("Search for " if scenario in ("paraphrase", "other")
                                  else "Find ", _slot("QUERY", keyword))
            if scenario == "asr_typo":
                ref = f"Find {loca}"
    elif intent == "NO_ACTION":
        choices = (
            f"Do not copy {report} to {archive}",
            f"Cancel the pending file operation",
            f"Please do nothing right now",
            f"Don't rename {report}",
            f"Stop, I changed my mind",
            f"Never move {notes} into {work}",
        )
        text, slots = _pieces(choices[i % len(choices)])
    else:  # OOS
        choices = (
            "What's the weather today?",
            "Tell me a bedtime story",
            "Can you play my favorite music?",
            "What's the capital of Turkey?",
            "Please order food for dinner",
            "How does quantum computing work?",
        )
        text, slots = _pieces(choices[i % len(choices)])
    meta.update({"text": text, "slots": slots, "reference_text": ref or text})
    return meta


def build_suite(name: str, *, seed: int = 17):
    if name not in SUITES:
        raise ValueError("Unknown suite")
    count = SUITES[name]
    labels = ["fit"] * int(count * 0.70)
    labels += ["temperature_calibration"] * int(count * 0.15)
    labels += ["holdout"] * (count - len(labels))
    random.Random(seed).shuffle(labels)
    scenarios = ("ordinary", "paraphrase", "missing",
                 "ambiguous", "asr_typo", "unavailable", "other")
    cases = []
    for i in range(count):
        for intent in INTENTS:
            # Balance scenario types without mutating the seed or global RNG.
            scenario = scenarios[(i + INTENTS.index(intent)) % len(scenarios)]
            cases.append(make_case(intent, i, scenario, labels[i]))
    return cases, make_registry(count)


def write_suite(output: Path, suite: str, *, seed: int = 17):
    path = Path(output)
    if path.exists():
        raise FileExistsError("Refuse to overwrite previous benchmark suite")
    cases, registry = build_suite(suite, seed=seed)
    path.mkdir(parents=True, exist_ok=False)
    cfile, rfile = path / "cases.jsonl", path / "registry.json"
    cfile.write_text("".join(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n"
                             for c in cases), encoding="utf-8")
    rfile.write_text(json.dumps(registry, ensure_ascii=False,
                                sort_keys=True, indent=2) + "\n", encoding="utf-8")
    splits = Counter(c["split"] for c in cases)
    manifest = {
        "schema_version": VERSION, "suite": suite, "seed": seed,
        "cases": len(cases), "families": len({c["family_id"] for c in cases}),
        "per_intent": {k: sum(c["intent"] == k for c in cases) for k in INTENTS},
        "per_split": dict(splits),
        "per_scenario": dict(Counter(c["scenario"] for c in cases)),
        "reference_is_real_audio": False,
        "dataset_is_independent_real_world_test": False,
        "model_outputs_used_as_ground_truth": False,
        "oracle_label_source": "authored_synthetic_case_annotations_v2",
        "deployment_calibration_allowed": False,
        "execution_authorized": False,
        "limitations": [
            "Templated generated utterances are not real ASR observations.",
            "ASR-like spelling changes are simulated transcript corruption, not WER.",
            "Families are disjoint across splits; template and lexical leakage may remain.",
            "Never treat fit, calibration or holdout synthetic text as live deployment evidence.",
        ],
        "sha256": {
            name: hashlib.sha256(file.read_bytes()).hexdigest()
            for name, file in (("cases.jsonl", cfile), ("registry.json", rfile))
        },
    }
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2,
                                        ensure_ascii=False, sort_keys=True) + "\n",
                                        encoding="utf-8")
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=sorted(SUITES), required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    print(json.dumps(write_suite(args.out, args.suite, seed=args.seed)))


if __name__ == "__main__":
    main()
