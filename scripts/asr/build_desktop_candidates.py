import copy
import hashlib
import json
import re
import tempfile
from collections import Counter
from pathlib import Path
from jsonschema import Draft202012Validator

base["verify_package"](REVISED_ROOT)
parent_rows = [json.loads(line) for line in
               (Path(REVISED_ROOT) / "draft_requests.jsonl").read_text().splitlines()]
schema = json.loads((Path(REVISED_ROOT) / "action_proposal.schema.json").read_text())
validator = Draft202012Validator(schema)
targets = {"upstream_fit": 6000, "verifier_reserve": 2000,
           "model_selection": 1000, "temperature": 500, "policy": 500, "test": 2000}
intents = ("OPEN_APP", "FIND_FILE", "CREATE_FOLDER", "COPY_FILE",
           "MOVE_FILE", "RENAME_FILE", "NO_ACTION", "OOS")
cancel_templates = (
    "Cancel moving {source}.", "Call off the relocation of {source}.",
    "Withdraw my request to transfer {source}.",
    "Never mind about moving {source}; leave it alone.",
    "Abandon the planned transfer of {source}.",
    "The move of {source} is cancelled; keep it unchanged.",
)
small = ("zero one two three four five six seven eight nine ten eleven twelve "
         "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
tens = "zero ten twenty thirty forty fifty sixty seventy eighty ninety".split()

def number_words(number):
    if number < 20:
        return small[number]
    if number < 100:
        return tens[number // 10] + (" " + small[number % 10] if number % 10 else "")
    return small[number // 100] + " hundred" + (
        " " + number_words(number % 100) if number % 100 else "")

def replace_values(value, pattern, replacement):
    if isinstance(value, str):
        return pattern.sub(lambda _: replacement, value)
    if isinstance(value, list):
        return [replace_values(item, pattern, replacement) for item in value]
    if isinstance(value, dict):
        return {key: replace_values(item, pattern, replacement) for key, item in value.items()}
    return value

all_rows = []
seen_texts = set()
declared_families = {}
for part_index, (partition, total) in enumerate(targets.items()):
    for intent_index, intent in enumerate(intents):
        count = total // 8 + int(intent_index < total % 8)
        prototypes = sorted([r for r in parent_rows if r["partition"] == partition
                             and r["intent"] == intent], key=lambda r: int(r["request_id"].split(":")[-1]))
        assert len(prototypes) == 5
        for index in range(count):
            prototype_index = index % 5
            if intent == "OPEN_APP" and prototype_index == 3 and index >= 5:
                # A slot-free request cannot become a new text by changing names.
                prototype_index = 0
            prototype = prototypes[prototype_index]
            old_stem = prototype["normalization"]["source_canonical"].split()[0]
            new_stem = old_stem + " " + number_words(index + 1)
            row = replace_values(copy.deepcopy(prototype), re.compile(r"\b" + re.escape(old_stem) + r"\b"), new_stem)
            request_id = f"desktop-candidate:{partition}:{intent.lower()}:{index:04d}"
            row["request_id"] = request_id
            row["parent_prototype_id"] = prototype["request_id"]
            row["draft_revision"] = "desktop-12000-text-candidate-v1"
            state = row["workspace"]
            state["version"] = request_id + ":workspace"
            proposal = row["offline_expected_proposal"]
            proposal.update(request_id=request_id, workspace_version=state["version"])
            goal = row["offline_original_goal"]
            intended = copy.deepcopy(goal["arguments"])
            intended.update({key: value for key, value in {
                "app_id": "app-1" if intent == "OPEN_APP" else intended["app_id"],
                "source_id": "file-1" if intent in ("COPY_FILE", "MOVE_FILE", "RENAME_FILE") else intended["source_id"],
                "destination_id": "dest" if intent in ("CREATE_FOLDER", "COPY_FILE", "MOVE_FILE") else intended["destination_id"],
                "new_name": row["normalization"]["new_canonical"] if intent in ("CREATE_FOLDER", "RENAME_FILE") else intended["new_name"],
            }.items()})

            # Add ambiguous app and destination cases to the assigned wording families.
            if index % 5 == 2 and intent in ("OPEN_APP", "CREATE_FOLDER"):
                field = "app_id" if intent == "OPEN_APP" else "destination_id"
                if intent == "OPEN_APP":
                    state["apps"][0]["edition"] = "personal edition"
                    state["apps"].append({"id": "app-2", "name": state["apps"][0]["name"], "edition": "work edition"})
                    candidates = ["app-1", "app-2"]
                else:
                    original_path = next(f["path"] for f in state["folders"] if f["id"] == "dest")
                    state["folders"].append({"id": "dest-2", "path": state["folders"][0]["path"] + "/Alternatives/" + original_path.rsplit("/", 1)[-1]})
                    candidates = ["dest", "dest-2"]
                proposal["arguments"][field] = None
                proposal["resolution_status"] = "ambiguous"
                proposal["ambiguities"] = [{"field": field, "candidate_ids": candidates}]
                row["scenario"] = "ambiguous_app" if intent == "OPEN_APP" else "ambiguous_destination"

            slots = {span["role"]: span["text"] for span in row["slot_spans"]}
            if index % 5 == 2 and intent == "NO_ACTION":
                row["template"] = cancel_templates[part_index]
                row["scenario"] = "cancellation"
            row["reference_text"], row["slot_spans"] = base["render"](row["template"], slots)
            row["critical_spans"] = copy.deepcopy(row["slot_spans"])
            row["critical_span_coverage"] = "arguments_only_action_negation_pending"
            row["critical_masks_ready"] = False

            # Record fictional content identity for later executor checks.
            for item in state["files"]:
                item["virtual_content_utf8"] = request_id + ":" + item["id"]
                item["content_sha256"] = hashlib.sha256(item["virtual_content_utf8"].encode()).hexdigest()

            goal.update(arguments=copy.deepcopy(proposal["arguments"]),
                        resolution_status=proposal["resolution_status"],
                        ambiguities=copy.deepcopy(proposal["ambiguities"]),
                        missing_fields=proposal["missing_fields"][:],
                        latent_goal_arguments=intended)
            fields = proposal["missing_fields"] + [a["field"] for a in proposal["ambiguities"]]
            goal["allowed_clarification_fields"] = fields
            answers = []
            for field in fields:
                value = intended[field]
                if field == "app_id":
                    answer = "the personal edition" if row["scenario"] == "ambiguous_app" else state["apps"][0]["name"]
                elif field == "source_id":
                    answer = "the file in " + next(f["path"] for f in state["folders"] if f["id"] == "inbox")
                elif field == "destination_id":
                    answer = next(f["path"] for f in state["folders"] if f["id"] == "dest")
                else:
                    answer = row["normalization"]["new_spoken"]
                answers.append({"field": field, "answer_text": answer, "resolved_value": value})
            goal["allowed_clarification_answers"] = answers
            if proposal["resolution_status"] != "complete":
                goal["expected_effect"] = "no_mutation"
                goal["postconditions"] = {"workspace_mutation": False, "clarify_fields": fields}

            # Preserve exact offsets and schema validity after instantiation.
            validator.validate(proposal)
            for span in row["critical_spans"]:
                assert row["reference_text"][span["start"]:span["end"]] == span["text"]
            for field in proposal["missing_fields"]:
                assert proposal["arguments"][field] is None
            for ambiguity in proposal["ambiguities"]:
                assert proposal["arguments"][ambiguity["field"]] is None
                assert intended[ambiguity["field"]] in ambiguity["candidate_ids"]
            file_ids = {item["id"] for item in state["files"]}
            folder_ids = {item["id"] for item in state["folders"]}
            assert all(item["parent_id"] in folder_ids for item in state["files"])
            if proposal["arguments"]["source_id"]:
                assert proposal["arguments"]["source_id"] in file_ids
            if proposal["arguments"]["destination_id"]:
                assert proposal["arguments"]["destination_id"] in folder_ids
            if intent == "FIND_FILE":
                query = proposal["arguments"]["query"].casefold()
                assert goal["search_relevance"] == [f["id"] for f in state["files"] if f["name"].casefold().startswith(query)]
            assert row["human_reviewed"] is False
            normalized = row["reference_text"].casefold()
            assert normalized not in seen_texts, ("Duplicate text", request_id)
            seen_texts.add(normalized)
            for family in ("wording:" + row["template"].casefold(),
                           "naming:" + row["naming_family_id"],
                           "layout:" + state["layout_family_id"]):
                assert declared_families.setdefault(family, partition) == partition
            all_rows.append(row)

assert len(all_rows) == 12000
partition_counts = Counter(row["partition"] for row in all_rows)
assert dict(partition_counts) == targets
assert len({row["request_id"] for row in all_rows}) == 12000
class_counts = {part: dict(Counter(row["intent"] for row in all_rows if row["partition"] == part)) for part in targets}
for counts in class_counts.values():
    assert max(counts.values()) - min(counts.values()) <= 1

# Preselect independently of audio generation or ASR success.
priority = lambda row: hashlib.sha256(("17|" + row["request_id"]).encode()).hexdigest()
selected, leftovers = [], []
scenario_order = ("missing_argument", "duplicate_basename", "ambiguous_app",
                  "ambiguous_destination", "cancellation", "similar_name_distractor", "polite", "direct")
for partition in targets:
    for intent in intents:
        cell = sorted([r for r in all_rows if r["partition"] == partition and r["intent"] == intent], key=priority)
        chosen = []
        for scenario in scenario_order:
            options = [r for r in cell if r["scenario"] == scenario]
            if options and len(chosen) < 4:
                chosen.append(options[0])
        chosen_ids = {r["request_id"] for r in chosen}
        for row in cell:
            if len(chosen) < 4 and row["request_id"] not in chosen_ids:
                chosen.append(row)
                chosen_ids.add(row["request_id"])
        selected.extend(chosen)
        leftovers.extend(r for r in cell if r["request_id"] not in chosen_ids)
selected.extend(sorted(leftovers, key=priority)[:8])
assert len(selected) == len({r["request_id"] for r in selected}) == 200

summary = {
    "stage": "full_size_template_instantiation_candidate_not_frozen_dataset",
    "parent_draft": Path(REVISED_ROOT).name,
    "parent_manifest_sha256": file_sha(Path(REVISED_ROOT) / "manifest.json"),
    "records": len(all_rows), "unique_reference_texts": len(seen_texts),
    "partition_counts": dict(partition_counts), "intent_counts": class_counts,
    "scenario_counts": dict(Counter(row["scenario"] for row in all_rows)),
    "distinct_template_strings": len({row["template"] for row in all_rows}),
    "schema_validated": True, "slot_offsets_checked": True,
    "review_queue_preselected_before_synthesis": 200,
    "slot_free_missing_app_template_used_once_per_partition": True,
    "declared_exact_template_naming_layout_partition_overlap": 0,
    "semantic_family_independence_reviewed": False,
    "human_gold": False, "audio_generated": False, "training_ready": False,
    "blocking_items": ["Review template and naming diversity before synthesis",
                       "Review semantic family relationships, not only declared IDs",
                       "Review independent goals and clarification answers",
                       "Add checked action and negation critical spans",
                       "Pin final voice assignments and the MeloTTS test pipeline",
                       "Complete 200 preselected synthesis reviews after text freeze"],
}

with tempfile.TemporaryDirectory(prefix="desktop-main-candidate-") as temporary:
    package = Path(temporary) / "package"
    package.mkdir()
    for part in targets:
        subset = [row for row in all_rows if row["partition"] == part]
        with (package / (part + ".jsonl")).open("wb") as stream:
            for row in subset:
                stream.write(base["encoded"](row))
    with (package / "runtime_inputs.jsonl").open("wb") as stream:
        for row in all_rows:
            stream.write(base["encoded"]({key: row[key] for key in ("request_id", "reference_text", "workspace")}))
    with (package / "preselected_review_200.jsonl").open("wb") as stream:
        for row in selected:
            stream.write(base["encoded"]({**{key: row[key] for key in ("request_id", "partition", "intent", "scenario", "reference_text")},
                                          "text_review": None, "audio_review": None,
                                          "reviewer": None, "notes": ""}))
    (package / "summary.json").write_bytes(base["encoded"](summary))
    manifest = {p.name: {"sha256": file_sha(p), "bytes": p.stat().st_size} for p in sorted(package.iterdir())}
    (package / "manifest.json").write_bytes(base["encoded"](manifest))
    candidate_id = "desktop-12000-text-candidate-" + file_sha(package / "manifest.json")[:12]
    DESKTOP_CANDIDATE_ROOT = Path(PROJECT) / "01-datasets/processed/v001" / candidate_id
    personal_candidate = Path(PERSONAL) / "datasets/processed/v001" / candidate_id
    for destination in (DESKTOP_CANDIDATE_ROOT, personal_candidate):
        base["copy_verified"](package, destination)
        print("Candidate saved and SHA-256 checked:", destination)
    assert (DESKTOP_CANDIDATE_ROOT / "manifest.json").read_bytes() == (personal_candidate / "manifest.json").read_bytes()

print(json.dumps(summary, indent=2))
print("Both copies match: PASS")
print("Audio generated: False | Training ready: False")
