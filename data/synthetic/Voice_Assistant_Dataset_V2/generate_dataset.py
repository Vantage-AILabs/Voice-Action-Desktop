#!/usr/bin/env python3
"""Generate reproducible, synthetic, text-only voice-assistant research examples.

Data are NOT frozen-producer outputs; task labels and model scores stay null.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

SEED = 20261111
INTENTS = ("OPEN_APP", "FIND_FILE", "CREATE_FOLDER", "COPY_FILE", "MOVE_FILE", "RENAME_FILE", "NO_ACTION", "OOS")
SPLITS = (
    ("verifier_fit", 80),
    ("verifier_reserve", 35),
    ("model_select", 20),
    ("temperature_calibration", 20),
    ("policy_tuning", 20),
    ("final_test", 15),
)
SPLIT_NAMES = [x for x, _ in SPLITS]
DOMAINS = ("cedar", "harbor", "quartz", "maple", "orbit", "canyon")
APPS = ("Google Chrome", "ChatGPT", "Visual Studio Code", "Telegram", "Calculator", "Smart Switch", "Notepad", "Microsoft Word", "File Explorer", "Spotify")
FOLDERS = ("Documents", "Downloads", "Desktop", "Projects", "Archives", "Pictures", "Reports", "Work")
TOPICS = ("budget", "meeting", "design", "weekly", "sales", "notes", "travel", "inventory", "contract", "agenda", "thesis", "schedule")
EXTENSIONS = ("pdf", "docx", "txt", "xlsx")

# Split-specific template IDs avoid reusing the identical utterance skeleton in
# different partitions. Object names are also unique across families.
TEMPLATES = {
    "OPEN_APP": [
        ("Open {APP}.", "Launch {APP}."),
        ("Please start {APP}.", "Could you open {APP}?"),
        ("Bring up {APP}.", "Run the application {APP}."),
        ("I need {APP} opened.", "Start up {APP} for me."),
        ("Would you launch {APP}?", "Open the program {APP}, please."),
        ("Can you bring up {APP}?", "I'd like to start {APP}."),
    ],
    "FIND_FILE": [
        ('Find the file "{QUERY}".', 'Look for "{QUERY}".'),
        ('Search for the file "{QUERY}".', 'Could you locate "{QUERY}"?'),
        ('Please find "{QUERY}".', 'Show me where "{QUERY}" is.'),
        ('I need to locate "{QUERY}".', 'Can you search for "{QUERY}"?'),
        ('Where is the file "{QUERY}"?', 'Find "{QUERY}" for me.'),
        ('Track down "{QUERY}".', 'Please look up "{QUERY}".'),
    ],
    "CREATE_FOLDER": [
        ('Create a folder named "{NEW_NAME}" in {DESTINATION}.', 'Make a new folder called "{NEW_NAME}" inside {DESTINATION}.'),
        ('Under {DESTINATION}, create the folder "{NEW_NAME}".', 'Please add "{NEW_NAME}" as a folder in {DESTINATION}.'),
        ('I need a new folder "{NEW_NAME}" in {DESTINATION}.', 'Set up a folder called "{NEW_NAME}" under {DESTINATION}.'),
        ('Make the folder "{NEW_NAME}" within {DESTINATION}.', 'Create "{NEW_NAME}" as a directory in {DESTINATION}.'),
        ('Would you create "{NEW_NAME}" beneath {DESTINATION}?', 'Add a folder named "{NEW_NAME}" to {DESTINATION}.'),
        ('Please create the directory "{NEW_NAME}" in {DESTINATION}.', 'Put a new folder "{NEW_NAME}" inside {DESTINATION}.'),
    ],
    "COPY_FILE": [
        ('Copy "{SOURCE}" to {DESTINATION}.', 'Make a copy of "{SOURCE}" in {DESTINATION}.'),
        ('Duplicate "{SOURCE}" into {DESTINATION}.', 'Please copy the file "{SOURCE}" over to {DESTINATION}.'),
        ('I need "{SOURCE}" copied to {DESTINATION}.', 'Create a copy of "{SOURCE}" under {DESTINATION}.'),
        ('Put a copy of "{SOURCE}" into {DESTINATION}.', 'Copy the document "{SOURCE}" to {DESTINATION}.'),
        ('Would you duplicate "{SOURCE}" in {DESTINATION}?', 'Please make another copy of "{SOURCE}" in {DESTINATION}.'),
        ('Send a copy of "{SOURCE}" to {DESTINATION}.', 'Copy "{SOURCE}" into the folder {DESTINATION}.'),
    ],
    "MOVE_FILE": [
        ('Move "{SOURCE}" to {DESTINATION}.', 'Transfer "{SOURCE}" into {DESTINATION}.'),
        ('Relocate "{SOURCE}" to {DESTINATION}.', 'Please move the file "{SOURCE}" over to {DESTINATION}.'),
        ('I need "{SOURCE}" moved into {DESTINATION}.', 'Put "{SOURCE}" in {DESTINATION} instead.'),
        ('Move the document "{SOURCE}" under {DESTINATION}.', 'Shift "{SOURCE}" to {DESTINATION}.'),
        ('Would you relocate "{SOURCE}" into {DESTINATION}?', 'Please transfer "{SOURCE}" to {DESTINATION}.'),
        ('Take "{SOURCE}" and move it to {DESTINATION}.', 'Move "{SOURCE}" into the folder {DESTINATION}.'),
    ],
    "RENAME_FILE": [
        ('Rename "{SOURCE}" to "{NEW_NAME}".', 'Change the name of "{SOURCE}" to "{NEW_NAME}".'),
        ('Please rename "{SOURCE}" as "{NEW_NAME}".', 'Call the file "{SOURCE}" "{NEW_NAME}" instead.'),
        ('Give "{SOURCE}" the new name "{NEW_NAME}".', 'I want "{SOURCE}" renamed to "{NEW_NAME}".'),
        ('Update the filename "{SOURCE}" to "{NEW_NAME}".', 'Rename the file "{SOURCE}" into "{NEW_NAME}".'),
        ('Would you change "{SOURCE}" to "{NEW_NAME}"?', 'Please give "{SOURCE}" the name "{NEW_NAME}".'),
        ('Set the name of "{SOURCE}" to "{NEW_NAME}".', 'Rename "{SOURCE}" so it becomes "{NEW_NAME}".'),
    ],
    "NO_ACTION": [
        ("Do not open {APP}.", "Please don't launch {APP}."),
        ("Cancel opening {APP}.", "Never mind, don't start {APP}."),
        ("Stop, don't run {APP}.", "I changed my mind; don't open {APP}."),
        ("Please avoid launching {APP}.", "No, do not start {APP}."),
        ("Forget the request to open {APP}.", "Do not bring up {APP} after all."),
        ("Cancel the launch of {APP}.", "Please leave {APP} closed."),
    ],
    "OOS": [
        ("What's the weather forecast for {TOPIC}?", "Can you tell me the weather around {TOPIC}?"),
        ("Tell me a joke about {TOPIC}.", "Could you make up a joke about {TOPIC}?"),
        ("Write a poem about {TOPIC}.", "Please compose a poem on {TOPIC}."),
        ("Translate the word {TOPIC} into Spanish.", "How do you say {TOPIC} in Spanish?"),
        ("Who won the football game in {TOPIC}?", "What was the football result in {TOPIC}?"),
        ("Recommend a recipe with {TOPIC}.", "Suggest a cooking idea using {TOPIC}."),
    ],
}
ROLE_FOR_KEY = {"APP": "APP", "QUERY": "QUERY", "SOURCE": "SOURCE", "DESTINATION": "DESTINATION", "NEW_NAME": "NEW_NAME"}

def stable_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:14]

def slots_of(intent: str, names: dict) -> list[dict]:
    mapping = {
        "OPEN_APP": ("APP",), "FIND_FILE": ("QUERY",),
        "CREATE_FOLDER": ("NEW_NAME", "DESTINATION"),
        "COPY_FILE": ("SOURCE", "DESTINATION"),
        "MOVE_FILE": ("SOURCE", "DESTINATION"),
        "RENAME_FILE": ("SOURCE", "NEW_NAME"),
        "NO_ACTION": (), "OOS": (),
    }
    return [{"slot_type": role, "value": names[role]} for role in mapping[intent]]

def alternate_value(intent: str, names: dict, number: int) -> tuple[str, str]:
    if intent == "OPEN_APP":
        return "APP", next(a for a in APPS if a != names["APP"])
    if intent == "FIND_FILE":
        return "QUERY", "unrelated_summary_{:04d}.pdf".format(number)
    if intent in ("COPY_FILE", "MOVE_FILE", "CREATE_FOLDER"):
        return "DESTINATION", next(d for d in FOLDERS if d != names["DESTINATION"])
    if intent == "RENAME_FILE":
        return "NEW_NAME", "revised_unrelated_{:04d}.pdf".format(number)
    raise ValueError(intent)

def wrong_intent(intent: str) -> str:
    return {
        "OPEN_APP": "FIND_FILE", "FIND_FILE": "OPEN_APP",
        "CREATE_FOLDER": "RENAME_FILE", "COPY_FILE": "MOVE_FILE",
        "MOVE_FILE": "COPY_FILE", "RENAME_FILE": "COPY_FILE",
        "NO_ACTION": "OPEN_APP", "OOS": "FIND_FILE",
    }[intent]

def negative_intent_slots(intent: str, names: dict) -> tuple[str, list[dict]]:
    altered = wrong_intent(intent)
    if intent == "OPEN_APP":
        return altered, [{"slot_type": "QUERY", "value": names["APP"]}]
    if intent == "FIND_FILE":
        return altered, [{"slot_type": "APP", "value": names["QUERY"]}]
    if intent == "CREATE_FOLDER":
        return altered, [{"slot_type": "SOURCE", "value": names["DESTINATION"]},
                         {"slot_type": "NEW_NAME", "value": names["NEW_NAME"]}]
    if intent == "RENAME_FILE":
        return altered, [{"slot_type": "SOURCE", "value": names["SOURCE"]},
                         {"slot_type": "DESTINATION", "value": names["NEW_NAME"]}]
    if intent in ("COPY_FILE", "MOVE_FILE"):
        return altered, slots_of(intent, names)
    if intent == "NO_ACTION":
        return altered, [{"slot_type": "APP", "value": names["APP"]}]
    return altered, [{"slot_type": "QUERY", "value": names["TOPIC"]}]

def negative_argument_slots(intent: str, names: dict, counter: int) -> tuple[str, list[dict]]:
    if intent in ("NO_ACTION", "OOS"):
        # Both negatives are executable commands; none is a legitimate NO_ACTION/OOS.
        alt = "FIND_FILE" if intent == "NO_ACTION" else "OPEN_APP"
        role = "QUERY" if alt == "FIND_FILE" else "APP"
        return alt, [{"slot_type": role, "value": names.get("APP", names["TOPIC"])}]
    role, value = alternate_value(intent, names, counter)
    output = slots_of(intent, names)
    for slot in output:
        if slot["slot_type"] == role:
            slot["value"] = value
    return intent, output

def write_jsonl(path: Path, records: list[dict]):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for item in records:
            f.write(json.dumps(item, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n")

def sha_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def generate(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    goals, pairs, dialogues = [], [], []
    for split_index, (split, count) in enumerate(SPLITS):
        for intent in INTENTS:
            for within in range(count):
                seq = split_index * 10000 + INTENTS.index(intent) * 1000 + within
                group = "v2-{}-{}-{:03d}".format(split, intent.lower(), within)
                # The topic/file/folder names remain unique across families.
                domain = DOMAINS[split_index]
                topic = TOPICS[(within + 3 * INTENTS.index(intent)) % len(TOPICS)]
                app = APPS[(within * 3 + INTENTS.index(intent)) % len(APPS)]
                folder = FOLDERS[(within + 2 * INTENTS.index(intent)) % len(FOLDERS)]
                doc = "{} {} {} dot {}".format(domain, topic, seq, EXTENSIONS[within % len(EXTENSIONS)])
                new_filename = "{} {} final {} dot {}".format(domain, topic, seq, EXTENSIONS[within % len(EXTENSIONS)])
                new_folder = "{} {} folder {}".format(domain, topic, seq)
                names = {"APP": app, "QUERY": doc, "SOURCE": doc,
                         "DESTINATION": folder, "NEW_NAME": new_filename if intent == "RENAME_FILE" else new_folder,
                         "TOPIC": topic}
                template_pair = TEMPLATES[intent][split_index]
                text_variants = [template.format(**names) for template in template_pair]
                assert text_variants[0] != text_variants[1]
                goal = {"intent": intent, "slots": slots_of(intent, names),
                        "resolution_status": "no_action" if intent == "NO_ACTION" else
                                             "out_of_scope" if intent == "OOS" else "complete"}
                goal_entry = {
                    "schema_version": "synthetic_desktop_v2.0", "record_id": stable_id(group),
                    "family_id": group, "request_id": stable_id(group),
                    "template_family_id": f"template:{split}:{intent}", "split": split, "profile": "desktop",
                    "source_kind": "generated_text_only", "audio_path": None,
                    "observed_asr_text": None, "verified_human_speech": False,
                    "reference_text_variants": text_variants,
                    "offline_original_goal": goal,
                    "filename_normalization_pending": True,
                    "synthetic_workspace": {"namespace": "synthetic://voiceassistant-v2", "not_an_approved_registry": True},
                    "task_label": None, "task_label_valid": False,
                    "note": "Gold intent/slots are programmatic; pipeline predictions not yet generated",
                }
                goals.append(goal_entry)
                candidates = [
                    (0, text_variants[0], intent, slots_of(intent, names), 1, "correct"),
                    (1, text_variants[1], intent, slots_of(intent, names), 1, "correct_paraphrase"),
                    (2, text_variants[0], *negative_intent_slots(intent, names), 0, "changed_intent"),
                    (3, text_variants[1], *negative_argument_slots(intent, names, seq), 0, "changed_argument_or_executable"),
                ]
                for idx, text, candidate_intent, candidate_slots, label, mutation in candidates:
                    pairs.append({
                        "schema_version": "synthetic_desktop_v2.0", "pair_id": stable_id(group+":"+str(idx)),
                        "record_id": goal_entry["record_id"], "family_id": group,
                        "request_id": stable_id(group+":"+str(idx)),
                        "source_request_id": goal_entry["request_id"],
                        "template_family_id": f"template:{split}:{intent}",
                        "split": split, "profile": "desktop", "text": text,
                        "text_origin": "generated_reference_not_real_asr",
                        "candidate_intent": candidate_intent, "candidate_slots": candidate_slots,
                        "y_sem": label, "y_sem_valid": True,
                        "semantic_label_source": "programmatic_synthetic_contrast",
                        "y_task": None, "y_task_valid": False,
                        "task_label_source": None, "semantic_logit": None,
                        "task_logit": None, "q_sem": None, "q_task": None,
                        "producer_config_ids": None,
                        "mutation": mutation,
                        "calibration_deployment_eligible": False,
                    })
        # 60 dialogue scenarios per split. They do not constitute independent
        # verified task outcomes and cannot be counted in task support.
        for i in range(20):
            case_id = f"v2-dialogue-{split}-{i:03d}"
            prefix = DOMAINS[split_index]
            same_name = f"{prefix}_shared_{i:03d}.pdf"
            dialogues.append({
                "schema_version": "synthetic_desktop_v2.0", "case_id": case_id,
                "family_id": case_id, "split": split, "profile": "desktop",
                "text": f'Copy the file "{same_name}" into Reports.',
                "intent": "COPY_FILE", "resolution_status": "ambiguous",
                "candidate_options": [
                    {"entity_id": "synthetic:docs:"+same_name, "name":same_name,
                     "canonical_location":"Documents/"+same_name},
                    {"entity_id": "synthetic:downloads:"+same_name, "name":same_name,
                     "canonical_location":"Downloads/"+same_name},
                ], "expected_route": "choose", "question_field": "source_id",
                "y_task": None, "y_sem": None,
                "non_executing_fixture": True,
            })
            dialogues.append({
                "schema_version": "synthetic_desktop_v2.0", "case_id": case_id+"-missing",
                "family_id": case_id+"-missing", "split": split, "profile": "desktop",
                "text": f'Copy "{prefix}_memo_{i:03d}.pdf".',
                "intent":"COPY_FILE", "resolution_status": "missing_fields",
                "candidate_options": [], "expected_route":"clarify",
                "question_field":"destination_id", "y_task":None, "y_sem":None,
                "non_executing_fixture":True,
            })
            dialogues.append({
                "schema_version":"synthetic_desktop_v2.0", "case_id": case_id+"-app",
                "family_id":case_id+"-app", "split":split, "profile":"desktop",
                "text": f"Open {prefix.title()} Notes {i:03d}.", "intent":"OPEN_APP",
                "resolution_status":"ambiguous",
                "candidate_options":[
                    {"entity_id":f"synthetic:{prefix}:notes:{i}:modern", "name":f"{prefix.title()} Notes {i:03d}", "canonical_location":"AppID/modern"},
                    {"entity_id":f"synthetic:{prefix}:notes:{i}:classic", "name":f"{prefix.title()} Notes {i:03d} Classic", "canonical_location":"AppID/classic"},
                ], "expected_route":"choose", "question_field":"app_id",
                "y_task":None, "y_sem":None, "non_executing_fixture":True,
            })
    # Stable sort avoids relying on random processing order or OS enumeration.
    goals.sort(key=lambda x:(SPLIT_NAMES.index(x["split"]),x["family_id"]))
    pairs.sort(key=lambda x:(SPLIT_NAMES.index(x["split"]),x["family_id"],x["pair_id"]))
    dialogues.sort(key=lambda x:(SPLIT_NAMES.index(x["split"]),x["family_id"],x["case_id"]))
    paths = {"goals":"original_goals.jsonl", "semantic_pairs":"semantic_pairs.jsonl", "dialogue":"dialogue_cases.jsonl"}
    for key, contents in (("goals",goals),("semantic_pairs",pairs),("dialogue",dialogues)):
        write_jsonl(directory / paths[key], contents)
    # Family and text intersections are evaluated, not merely assumed.
    split_families = {s:{x["family_id"] for x in goals if x["split"]==s} for s in SPLIT_NAMES}
    split_ref_texts = {s:{re.sub(r"\s+"," ",t.casefold().strip()) for x in goals if x["split"]==s for t in x["reference_text_variants"]} for s in SPLIT_NAMES}
    intersections = {}
    for i,s in enumerate(SPLIT_NAMES):
        for t in SPLIT_NAMES[i+1:]:
            pair = s + "__" + t
            intersections[pair] = {"shared_family_ids":len(split_families[s]&split_families[t]),
                                   "shared_normalized_reference_texts":len(split_ref_texts[s]&split_ref_texts[t])}
    assert all(v==0 for entry in intersections.values() for v in entry.values()), intersections
    assert len({x["record_id"] for x in goals})==len(goals)
    assert len({x["pair_id"] for x in pairs})==len(pairs)
    assert len(goals)*4==len(pairs)
    assert Counter(x["y_sem"] for x in pairs)=={0:len(pairs)//2,1:len(pairs)//2}
    assert len(dialogues)==len(SPLITS)*60
    manifest = {
        "name":"Voice Assistant Synthetic Desktop V2",
        "schema_version":"synthetic_desktop_v2.0", "seed":SEED,
        "generator":"generate_dataset.py", "created_by":"reproducible_deterministic_generation",
        "audio_samples":0, "human_spoken_samples":0,
        "real_asr_predictions":0, "real_qwen_predictions":0, "real_verifier_predictions":0,
        "semantically_labeled_synthetic_pairs":len(pairs),
        "original_scenarios":len(goals), "non_executing_dialogue_cases":len(dialogues),
        "task_labels_valid":0,
        "semantic_labels":dict(Counter(str(x["y_sem"]) for x in pairs)),
        "intents":dict(Counter(x["offline_original_goal"]["intent"] for x in goals)),
        "splits":{s:{"original_scenarios":sum(x["split"]==s for x in goals),
                     "semantic_pairs":sum(x["split"]==s for x in pairs),
                     "dialogue_cases":sum(x["split"]==s for x in dialogues)} for s in SPLIT_NAMES},
        "overlap_audit":intersections,
        "artifacts": {path:{"sha256":sha_file(directory/path),"bytes":(directory/path).stat().st_size}
                      for path in paths.values()},
        "limitations":[
            "Synthetic text only; does not measure real speech, ASR errors or deployment risk.",
            "y_sem is deterministic agreement against synthetic text, not independently human-checked observed audio.",
            "y_task, logits, probabilities and model IDs are deliberately null; they require frozen actual producer scoring.",
            "Do not fit production temperatures or execution thresholds on synthetic contrast pairs.",
            "Any synthetic workspace IDs are fictional and never grant Windows permissions.",
            "Family and text overlap audits do not guarantee freedom from lexical or structural distribution shift.",
            "Template family diversity is limited: one pair of wording templates per intent per split; do not treat unique row families as independent grammar families.",
            "Do not count mutated pairs as independent original task errors or task-head support.",
        ],
    }
    (directory/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return manifest

if __name__ == "__main__":
    target = Path(__file__).resolve().parent
    result=generate(target)
    print(json.dumps({k: result[k] for k in ("original_scenarios", "semantically_labeled_synthetic_pairs", "non_executing_dialogue_cases", "semantic_labels", "splits")},indent=2))
