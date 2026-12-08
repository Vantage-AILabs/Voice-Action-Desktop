"""Deterministic text-only Desktop pilot; no audio, model call or filesystem action.

Generated goals are offline labels, never runtime inputs. Template/naming/layout
families are proposed partitions requiring review before a production freeze.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import string
from collections import Counter
from pathlib import Path

POLICY = "desktop-text-draft-v1"
PARTITIONS = {
    "upstream_fit": 6000, "verifier_reserve": 2000,
    "model_selection": 1000, "temperature": 500,
    "policy": 500, "test": 2000,
}
INTENTS = ("OPEN_APP", "FIND_FILE", "CREATE_FOLDER", "COPY_FILE",
           "MOVE_FILE", "RENAME_FILE", "NO_ACTION", "OOS")
WORDS = (
    ("amber", "cedar", "coral", "dawn", "elm"),
    ("birch", "cobalt", "fern", "garnet", "harbor"),
    ("indigo", "jade", "lagoon", "maple", "nectar"),
    ("olive", "pearl", "quartz", "raven", "sage"),
    ("teal", "umber", "violet", "willow", "xenon"),
    ("yarrow", "zephyr", "acorn", "bronze", "cypress"),
)
LAYOUTS = ("Projects/{box}/Incoming", "Work/{box}/Drafts",
           "Home/Collections/{box}", "Desk/{box}/Documents",
           "Storage/Active/{box}", "Library/{box}/Resources")
# Each row is a partition; columns match INTENTS. No template is split by slots.
# These are authored draft families, not a claim of paraphrase independence.
TEMPLATES = (
    ("Open {app}.", "Find files matching {query}.",
     "Create a folder called {new} inside {dest}.",
     "Copy {source} to {dest}.", "Move {source} to {dest}.",
     "Rename {source} to {new}.", "Do not move {source}.",
     "Delete {source}."),
    ("Launch the application {app}.", "Search for {query} in my files.",
     "Make a directory named {new} under {dest}.",
     "Put a copy of {source} in {dest}.",
     "Relocate {source} into {dest}.",
     "Change the name of {source} to {new}.",
     "Leave {source} where it is; do not relocate it.",
     "Print {source}."),
    ("Start up {app} for me.", "Locate the files about {query}.",
     "I need a new folder, {new}, within {dest}.",
     "Duplicate {source} into the folder {dest}.",
     "Transfer {source} into the folder {dest} without leaving a copy.",
     "Give {source} the new name {new}.",
     "Keep {source} in its current folder, without moving it.",
     "Email {source} to my colleague."),
    ("Bring up {app} on the desktop.", "Look through my files for {query}.",
     "Add a subfolder, {new}, to {dest}.",
     "Keep the original and duplicate {source} in {dest}.",
     "Take {source} out of its current folder and place it in {dest}.",
     "Use {new} as the filename for {source}.",
     "Cancel the request to move {source}; leave it unchanged.",
     "Compress {source} into a zip archive."),
    ("Run {app} now.", "Show me file search results for {query}.",
     "Within {dest}, set up a folder with the name {new}.",
     "Save a duplicate of {source} under {dest}.",
     "Put {source} under {dest} and remove it from its old location.",
     "Replace the filename of {source} with {new}.",
     "Never transfer {source} away from its current location.",
     "Upload {source} to a website."),
    ("Get {app} running.", "Which files match the search {query}?",
     "Under {dest}, there should be a new directory called {new}.",
     "Leave {source} intact and place another copy in {dest}.",
     "Shift {source} from its current directory into {dest}.",
     "The file {source} should be named {new} instead.",
     "Stop the proposed move of {source}; no changes should be made.",
     "Translate the contents of {source} into French."),
)
MISSING_TEXT = {
    "OPEN_APP": ("Open an application.", "Launch an app.", "Start up an application for me.", "Bring up an app on the desktop.", "Run an application now.", "Get an application running."),
    "CREATE_FOLDER": ("Create a folder called {new}.", "Make a directory named {new}.", "I need a new folder, {new}.", "Add a subfolder called {new}.", "Set up a folder with the name {new}.", "There should be a new directory called {new}."),
    "COPY_FILE": ("Copy {source} somewhere else.", "Put a copy of {source} in another directory.", "Duplicate {source} into another folder.", "Keep the original and duplicate {source} elsewhere.", "Save a duplicate of {source} in another directory.", "Leave {source} intact and place another copy elsewhere."),
    "MOVE_FILE": ("Move {source} somewhere else.", "Relocate {source} into another directory.", "Transfer {source} into another folder without leaving a copy.", "Take {source} out of its current folder and place it elsewhere.", "Put {source} in another folder and remove it from its old location.", "Shift {source} out of its current directory."),
    "RENAME_FILE": ("Rename {source}.", "Change the name of {source}.", "Give {source} a new filename.", "Use another filename for {source}.", "Replace the filename of {source}.", "The file {source} should be named something else."),
}
MISSING_FIELD = {"OPEN_APP": "app_id", "CREATE_FOLDER": "destination_id",
                 "COPY_FILE": "destination_id", "MOVE_FILE": "destination_id",
                 "RENAME_FILE": "new_name"}



def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True) + "\n").encode()


def render(template, slots):
    """Render with exact offsets; no searching/re-normalizing the final text."""
    parts, spans, position = [], [], 0
    for literal, key, spec, conversion in string.Formatter().parse(template):
        if spec or conversion:
            raise ValueError("Unexpected format directive")
        parts.append(literal)
        position += len(literal)
        if key:
            value = slots[key]
            spans.append({"start": position, "end": position + len(value),
                          "text": value, "role": key})
            parts.append(value)
            position += len(value)
    text = "".join(parts)
    return text, spans


def make_record(partition, pindex, intent, j):
    # First create the fictional state and goal; wording is rendered afterwards.
    word = WORDS[pindex][j]
    request_id = f"desktop-draft:{partition}:{intent.lower()}:{j}"
    folder = f"{word} archive"
    source_name = f"{word} report.pdf"
    alias = f"{word} report dot pdf"
    new_name = f"{word} final.pdf" if intent == "RENAME_FILE" else f"{word} notes"
    new_spoken = new_name.replace(".pdf", " dot pdf")
    root = LAYOUTS[pindex].format(box=word)
    workspace = {
        "version": request_id + ":workspace",
        "layout_family_id": partition + ":layout",
        "apps": [{"id": "app-1", "name": f"{word} editor"}],
        "folders": [{"id": "inbox", "path": root},
                    {"id": "dest", "path": root + "/" + folder}],
        "files": [{"id": "file-1", "parent_id": "inbox",
                   "name": source_name, "spoken_alias": alias}],
    }
    arguments = dict.fromkeys(("app_id", "source_id", "destination_id", "new_name", "query"))
    relevant = {"OPEN_APP": {"app_id": "app-1"},
                "FIND_FILE": {"query": f"{word} report"},
                "CREATE_FOLDER": {"destination_id": "dest", "new_name": new_name},
                "COPY_FILE": {"source_id": "file-1", "destination_id": "dest"},
                "MOVE_FILE": {"source_id": "file-1", "destination_id": "dest"},
                "RENAME_FILE": {"source_id": "file-1", "new_name": new_name}}
    arguments.update(relevant.get(intent, {}))
    status = {"NO_ACTION": "no_action", "OOS": "out_of_scope"}.get(intent, "complete")
    missing, ambiguities = [], []
    template = TEMPLATES[pindex][INTENTS.index(intent)]
    scenario = "direct"
    if j == 1:
        template = "Please, " + template[0].lower() + template[1:]
        scenario = "polite"
    if j == 2 and intent in ("COPY_FILE", "MOVE_FILE", "RENAME_FILE"):
        workspace["files"].append({"id": "file-2", "parent_id": "dest",
                                   "name": source_name, "spoken_alias": alias})
        status, scenario = "ambiguous", "duplicate_basename"
        arguments["source_id"] = None
        ambiguities = [{"field": "source_id", "candidate_ids": ["file-1", "file-2"]}]
    if j == 3 and intent in MISSING_TEXT:
        template, field = MISSING_TEXT[intent][pindex], MISSING_FIELD[intent]
        arguments[field] = None
        missing, status, scenario = [field], "missing_fields", "missing_argument"
    if j == 4:
        workspace["files"].append({"id": "file-3", "parent_id": "inbox",
                                   "name": f"{word} reports.pdf",
                                   "spoken_alias": f"{word} reports dot pdf"})
        scenario = "similar_name_distractor"
    goal = {
        "intent": intent, "arguments": arguments.copy(),
        "resolution_status": status, "missing_fields": missing,
        "ambiguities": ambiguities,
        "expected_effect": intent.lower() if status == "complete" else "no_mutation",
        "search_relevance": ["file-1"] if intent == "FIND_FILE" else [],
        "allowed_clarification_fields": missing + [x["field"] for x in ambiguities],
    }
    slots = {"app": workspace["apps"][0]["name"], "source": alias,
             "new": new_spoken, "dest": folder, "query": f"{word} report"}
    text, spans = render(template, slots)
    # Slot spans are exact draft argument supervision. Whole non-slot portions
    # are NOT automatically marked critical. Action/negation review is pending.
    proposal = {"schema_version": "0.1", "request_id": request_id,
                "workspace_version": workspace["version"], "intent": intent,
                "arguments": arguments, "resolution_status": status,
                "missing_fields": missing, "ambiguities": ambiguities}
    return {
        "request_id": request_id, "partition": partition, "intent": intent,
        "family_id": f"{partition}:{intent}:wording-v1",
        "naming_family_id": partition + ":names", "template": template,
        "scenario": scenario, "reference_text": text,
        "slot_spans": spans, "workspace": workspace,
        "offline_original_goal": goal, "offline_expected_proposal": proposal,
        "normalization": {"source_canonical": source_name, "source_spoken": alias,
                          "new_canonical": new_name, "new_spoken": new_spoken},
        "critical_masks_ready": False, "human_reviewed": False,
    }


def validate(rows, schema=None):
    """Check state consistency, offsets, disjoint IDs and declared families."""
    assert len(rows) == 240 and len({r["request_id"] for r in rows}) == 240
    class_counts = Counter((r["partition"], r["intent"]) for r in rows)
    assert set(class_counts.values()) == {5}
    families, naming, layouts, texts = {}, {}, {}, {}
    shared_skeletons = {}
    validator = None
    if schema is not None:
        from jsonschema import Draft202012Validator
        validator = Draft202012Validator(schema)
    for row in rows:
        part = row["partition"]
        for registry, key in ((families, row["family_id"]),
                              (naming, row["naming_family_id"]),
                              (layouts, row["workspace"]["layout_family_id"]),
                              (texts, row["reference_text"].casefold())):
            previous = registry.setdefault(key, part)
            assert previous == part, ("cross_partition_collision", key)
        shared_skeletons.setdefault(row["template"].casefold(), set()).add(part)
        for span in row["slot_spans"]:
            assert row["reference_text"][span["start"]:span["end"]] == span["text"]
        proposal = row["offline_expected_proposal"]
        if validator:
            validator.validate(proposal)
        state = row["workspace"]
        args = proposal["arguments"]
        if args["source_id"]:
            assert args["source_id"] in {f["id"] for f in state["files"]}
        if args["destination_id"]:
            assert args["destination_id"] in {f["id"] for f in state["folders"]}
        if args["app_id"]:
            assert args["app_id"] in {f["id"] for f in state["apps"]}
        if row["intent"] == "RENAME_FILE" and args["new_name"]:
            assert args["new_name"].replace(".pdf", " dot pdf") == row["normalization"]["new_spoken"]
        if proposal["resolution_status"] == "ambiguous":
            candidates = proposal["ambiguities"][0]["candidate_ids"]
            matches = [f["id"] for f in state["files"]
                       if f["spoken_alias"] == row["normalization"]["source_spoken"]]
            assert sorted(candidates) == sorted(matches)
        for field in proposal["missing_fields"]:
            assert args[field] is None
        if proposal["resolution_status"] != "complete":
            assert row["offline_original_goal"]["expected_effect"] == "no_mutation"
    return {"records": len(rows), "schema_validated": validator is not None,
            "scenario_counts": dict(Counter(r["scenario"] for r in rows)),
            "cross_partition_exact_reference_overlap": 0,
            "shared_template_skeletons": [
                {"template": t, "partitions": sorted(ps)}
                for t, ps in sorted(shared_skeletons.items()) if len(ps) > 1],
            "semantic_family_independence_reviewed": False,
            "training_ready": False, "tts_ready": False}


def write_package(directory, schema):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    rows = [make_record(part, p, intent, j)
            for p, part in enumerate(PARTITIONS) for intent in INTENTS for j in range(5)]
    audit = validate(rows, schema)
    assert not audit["shared_template_skeletons"], "Shared templates must be resolved before packaging"
    # A deterministic 200-record review queue, balanced to within one per cell.
    # Always include all ambiguity/missing cases; prioritize remaining cells by hash.
    priority = lambda r: (r["scenario"] not in ("duplicate_basename", "missing_argument"),
                          hashlib.sha256(r["request_id"].encode()).hexdigest())
    selected, remainder = [], []
    for part in PARTITIONS:
        for intent in INTENTS:
            cell = sorted([r for r in rows if r["partition"] == part and r["intent"] == intent], key=priority)
            selected.extend(cell[:4])
            remainder.extend(cell[4:])
    selected.extend(sorted(remainder, key=priority)[:8])
    assert len(selected) == 200 and len({r["request_id"] for r in selected}) == 200
    for name, contents in (("draft_requests.jsonl", rows),
                           ("review_queue_200.jsonl", [
                               {"request_id": r["request_id"], "partition": r["partition"],
                                "reference_text": r["reference_text"], "scenario": r["scenario"],
                                "text_decision": None, "audio_decision": None,
                                "notes": "", "reviewed_by": None} for r in selected])):
        (directory / name).write_bytes(b"".join(encoded(r) for r in contents))
    (directory / "runtime_inputs.jsonl").write_bytes(b"".join(encoded({
        "request_id": r["request_id"], "reference_text": r["reference_text"],
        "workspace": r["workspace"]}) for r in rows))
    (directory / "generator.py").write_bytes(Path(__file__).read_bytes())
    (directory / "action_proposal.schema.json").write_bytes(encoded(schema))
    plan = {"policy": POLICY, "seed": 17, "status": "text_only_pilot_requires_review",
            "planned_base_requests": PARTITIONS, "pilot_records": 240,
            "final_partition_sizes_frozen": False,
            "tts_policy": {"non_test": "hexgrad/Kokoro-82M v1.0; revision/voices pending pin",
                           "test": "myshell-ai/MeloTTS-English; revision pending pin",
                           "audio_generated": False},
            "blocking_items": ["Review wording/naming/layout family independence",
                               "Review goal-to-text and clarification correctness",
                               "Add reviewed action and negation critical spans",
                               "Pin TTS revisions and validate synthesis pilot",
                               "Scale naming/workspace diversity before 12000 requests"],
            "runtime_rule": "offline_original_goal and offline_expected_proposal must never be model inputs"}
    (directory / "plan.json").write_bytes(encoded(plan))
    (directory / "audit.json").write_bytes(encoded(audit))
    manifest = {p.name: {"sha256": sha(p), "bytes": p.stat().st_size}
                for p in sorted(directory.iterdir())}
    (directory / "manifest.json").write_bytes(encoded(manifest))
    verify_package(directory)
    return audit


def verify_package(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if not manifest:
        raise ValueError("Empty manifest")
    for name, evidence in manifest.items():
        if Path(name).name != name or name.startswith("."):
            raise ValueError("Unsafe manifest path")
        path = directory / name
        if path.is_symlink() or path.stat().st_size != evidence["bytes"] or sha(path) != evidence["sha256"]:
            raise ValueError(f"Integrity check failed: {name}")
    return manifest


def copy_verified(source, destination):
    source, destination = Path(source), Path(destination)
    verify_package(source)
    if destination.exists():
        verify_package(destination)
        if (destination / "manifest.json").read_bytes() != (source / "manifest.json").read_bytes():
            raise FileExistsError(f"Refusing to replace different package: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(destination.name + ".incomplete")
    if staging.exists():
        raise FileExistsError(f"Previous incomplete copy preserved: {staging}")
    shutil.copytree(source, staging)
    verify_package(staging)
    staging.rename(destination)
    verify_package(destination)
