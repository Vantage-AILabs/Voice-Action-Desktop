import copy
import difflib
import hashlib
import itertools
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

ACTION_CUES = {
    "OPEN_APP": "open|launch|start|bring up|run|get|running",
    "FIND_FILE": "find|search|locate|look|show|match|matching",
    "CREATE_FOLDER": "create|make|new folder|new directory|add|set up|subfolder",
    "COPY_FILE": "copy|duplicate|extra copy|another copy|keep|original|intact",
    "MOVE_FILE": "move|relocate|transfer|take|out|place|put|remove|shift|without|copy|old location",
    "RENAME_FILE": "rename|change|name|new name|give|filename|named|replace",
    "NO_ACTION": "move|moving|relocate|relocation|transfer|leave|keep|cancel|call off|withdraw|never mind|abandon|stop|cancelled",
    "OOS": "delete|print|email|compress|upload|translate",
}
NEGATION = r"\b(?:not|never|without|no)\b|n['’]t\b"
TOKENIZER_SHA = "ade31527a978dfad3d929ed13091b97f672c7349bdbd0b42c44fb8b31502ae16"
PARTITIONS = ("upstream_fit", "verifier_reserve", "model_selection", "temperature", "policy", "test")


def layout_families():
    assignments = {part: [] for part in PARTITIONS}
    for count in (7, 8):
        shapes = {}
        for tail in itertools.product(*(range(i) for i in range(1, count))):
            parents = (None,) + tail
            children = [[] for _ in parents]
            for index in range(1, count):
                children[parents[index]].append(index)
            leaves = [i for i, items in enumerate(children) if not items]
            if len(leaves) < 4 or len({parents[i] for i in leaves}) < 2:
                continue
            def shape(index):
                return "(" + "".join(sorted(shape(child) for child in children[index])) + ")"
            shapes.setdefault(shape(0), parents)
        ordered = sorted(shapes, key=lambda value: hashlib.sha256(("17|" + value).encode()).hexdigest())
        assert len(ordered) >= 12
        for index, value in enumerate(ordered[:12]):
            part = PARTITIONS[index % 6]
            assignments[part].append({"shape": value, "parents": shapes[value],
                                      "family_id": "layout-v2:" + hashlib.sha256(value.encode()).hexdigest()[:16]})
    assert all(len(families) == 4 for families in assignments.values())
    assert len({f["shape"] for families in assignments.values() for f in families}) == 24
    return assignments


def replace_layout(row, families):
    state = row["workspace"]
    choice = int(hashlib.sha256(("17|" + row["partition"] + "|" + row["normalization"]["source_canonical"]).encode()).hexdigest(), 16) % 4
    family = families[row["partition"]][choice]
    parents = family["parents"]
    leaves = [i for i in range(len(parents)) if i not in parents[1:]]
    destination, alternate = next((a, b) for a in leaves for b in leaves if a < b and parents[a] != parents[b])
    inbox, other = [i for i in leaves if i not in (destination, alternate)][:2]
    old_destination = next(f["path"] for f in state["folders"] if f["id"] == "dest").rsplit("/", 1)[-1]
    roles = {0: "root", destination: "dest", inbox: "inbox", other: "other"}
    if row["scenario"] == "ambiguous_destination":
        roles[alternate] = "dest-2"
    ids = {i: roles.get(i, f"tree-node-{i}") for i in range(len(parents))}
    paths, folders = {}, []
    for i, parent in enumerate(parents):
        name = old_destination if ids[i] in ("dest", "dest-2") else {"inbox": "incoming", "other": "alternatives"}.get(ids[i], f"section {i}")
        paths[i] = ("sandbox/" + row["normalization"]["source_canonical"].removesuffix(".pdf")) if parent is None else paths[parent] + "/" + name
        folders.append({"id": ids[i], "parent_id": None if parent is None else ids[parent], "path": paths[i]})
    assert len({f["path"] for f in folders}) == len(folders)
    state["folders"] = folders
    state["layout_family_id"] = family["family_id"]
    state["version"] += ":layout-v2"
    row["offline_expected_proposal"]["workspace_version"] = state["version"]
    for answer in row["offline_original_goal"]["allowed_clarification_answers"]:
        if answer["field"] == "source_id":
            answer["answer_text"] = "the file in " + paths[inbox]
        elif answer["field"] == "destination_id":
            answer["answer_text"] = paths[destination]
    folder_ids = {f["id"] for f in folders}
    assert all(f["parent_id"] in folder_ids for f in state["files"])
    return family["shape"]


def overlaps(left, right):
    return left["start"] < right["end"] and right["start"] < left["end"]


def annotate_rows(original, render):
    rows = copy.deepcopy(original)
    edits = []
    families = layout_families()
    for row in rows:
        old_text = row["reference_text"]
        if row["partition"] == "policy" and row["intent"] == "COPY_FILE" and row["scenario"] == "missing_argument":
            row["template"] = "I need an extra copy of {source}; the destination is not specified."
            slots = {s["role"]: s["text"] for s in row["slot_spans"]}
            row["reference_text"], row["slot_spans"] = render(row["template"], slots)
            row["family_id"] = "policy:COPY_FILE:destination_to_follow-v2"
        text = row["reference_text"]
        arguments = copy.deepcopy(row["slot_spans"])
        spans = [{**s, "annotation_role": "argument"} for s in arguments]
        for role, expressions in (("action", ACTION_CUES[row["intent"]]), ("negation", None)):
            patterns = [NEGATION] if expressions is None else [r"\b" + re.escape(s).replace(r"\ ", r"\s+") + r"\b" for s in expressions.split("|")]
            for pattern in patterns:
                for match in re.finditer(pattern, text, re.IGNORECASE):
                    span = {"start": match.start(), "end": match.end(), "text": match.group(), "annotation_role": role}
                    if not any(overlaps(span, argument) for argument in arguments):
                        spans.append(span)
        spans = sorted({(s["start"], s["end"], s["annotation_role"]): s for s in spans}.values(), key=lambda s: (s["start"], s["end"], s["annotation_role"]))
        assert any(s["annotation_role"] == "action" for s in spans), row["request_id"]
        for span in spans:
            assert 0 <= span["start"] < span["end"] <= len(text)
            assert text[span["start"]:span["end"]] == span["text"]
        row["critical_spans"] = spans
        row["critical_span_coverage"] = "argument_plus_authored_literal_action_and_lexical_negation_rules"
        row["annotation_policy"] = "desktop-critical-rules-v1"
        row["human_reviewed"] = False
        row["critical_masks_ready"] = False
        replace_layout(row, families)
        if text != old_text:
            edits.append({"request_id": row["request_id"], "previous_reference_text": old_text, "reference_text": text,
                          "reason": "replace cross-partition near-template wording before synthesis"})
    assert len({r["reference_text"].casefold() for r in rows}) == len(rows)
    return rows, edits


def make_masks(rows, tokenizer):
    encoded = tokenizer([r["reference_text"] for r in rows], add_special_tokens=True,
                        truncation=False, padding=False, return_offsets_mapping=True,
                        return_special_tokens_mask=True, return_attention_mask=False)
    masks = []
    start_id = tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    expected_prefix = [tokenizer.convert_tokens_to_ids(t) for t in ("<|en|>", "<|transcribe|>", "<|notimestamps|>")]
    for index, row in enumerate(rows):
        ids = encoded["input_ids"][index]
        offsets = encoded["offset_mapping"][index]
        special = encoded["special_tokens_mask"][index]
        assert len(ids) == len(offsets) == len(special)
        assert ids[0] == start_id and special[0] == 1
        assert ids[1:4] == expected_prefix
        covered = [False] * len(row["critical_spans"])
        mask = []
        for (start, end), is_special in zip(offsets, special, strict=True):
            assert 0 <= start <= end <= len(row["reference_text"])
            hits = [not is_special and start < end and start < s["end"] and s["start"] < end for s in row["critical_spans"]]
            mask.append(int(any(hits)))
            covered = [before or hit for before, hit in zip(covered, hits, strict=True)]
        assert all(covered), row["request_id"]
        labels, critical = ids[1:], mask[1:]
        assert len(labels) <= 448
        assert labels[-1] == tokenizer.eos_token_id and critical[-1] == 0
        assert all(value == 0 for value, flag in zip(critical, special[1:], strict=True) if flag)
        masks.append({"request_id": row["request_id"], "partition": row["partition"],
                      "reference_text": row["reference_text"], "label_ids": labels,
                      "critical_mask": critical, "offsets": offsets[1:],
                      "annotation_policy": row["annotation_policy"], "human_gold": False})
        row["critical_masks_ready"] = True
    # Exercise padding and EOS independently of equal PAD/EOS token IDs.
    width = max(len(r["label_ids"]) for r in masks[:32])
    for row in masks[:32]:
        labels = row["label_ids"] + [-100] * (width - len(row["label_ids"]))
        marks = row["critical_mask"] + [0] * (width - len(row["critical_mask"]))
        for lam in (0, 3):
            weights = [0 if label == -100 else 1 + lam * mark for label, mark in zip(labels, marks, strict=True)]
            assert weights[len(row["label_ids"]) - 1] == 1
            assert all(w == 0 for label, w in zip(labels, weights, strict=True) if label == -100)
    return masks


def run_pipeline(base, candidate_root, project, personal, file_sha):
    from transformers import WhisperProcessor
    candidate_root = Path(candidate_root)
    base["verify_package"](candidate_root)
    parent_hash = file_sha(candidate_root / "manifest.json")
    assert parent_hash == "a2c2f1e4f6c05c152d3603a3a044f4ae51b9638095199795a456b161178e5476"
    parts = PARTITIONS
    original = [json.loads(line) for part in parts for line in (candidate_root / (part + ".jsonl")).read_text().splitlines()]
    assert len(original) == 12000
    rows, edits = annotate_rows(original, base["render"])
    assert len(edits) == 12
    processor_root = Path(project) / "01-datasets/processed/v001/slurp-lambda0-prep-20261028T180632Z-8e75c662/processor"
    assert file_sha(processor_root / "tokenizer.json") == TOKENIZER_SHA
    print("Loading the checked local Whisper processor...", flush=True)
    processor = WhisperProcessor.from_pretrained(str(processor_root), language="en", task="transcribe", local_files_only=True)
    tokenizer = processor.tokenizer
    assert tokenizer.is_fast
    print("Mapping critical spans for 12,000 texts...", flush=True)
    masks = make_masks(rows, tokenizer)
    templates = {(r["partition"], r["intent"], r["template"].casefold().replace("please help me with this. ", "")) for r in rows}
    near_pairs = []
    for left, right in itertools.combinations(sorted(templates), 2):
        if left[0] != right[0] and left[1] == right[1]:
            ratio = difflib.SequenceMatcher(None, left[2].split(), right[2].split()).ratio()
            if ratio >= 0.72:
                near_pairs.append({"left": left, "right": right, "token_sequence_similarity": ratio})
    summary = {"stage": "rule_annotated_text_candidate_not_training_freeze", "parent_candidate": candidate_root.name,
               "parent_manifest_sha256": parent_hash, "records": len(rows), "token_mask_rows": len(masks),
               "reference_text_edits": len(edits), "critical_target_tokens": sum(sum(r["critical_mask"]) for r in masks),
               "maximum_label_length": max(len(r["label_ids"]) for r in masks),
               "every_span_mapped": True, "control_and_eos_masks_zero": True,
               "eos_loss_weight_one_padding_weight_zero": True, "labels_truncated": False,
               "tokenizer_sha256": TOKENIZER_SHA, "near_template_pairs_requiring_review": len(near_pairs),
               "semantic_family_independence_certified": False,
               "structural_layout_families": 24, "layout_families_per_partition": 4,
               "cross_partition_unlabelled_folder_tree_overlap": 0,
               "layout_folder_counts_shared_across_partitions": [7, 8],
               "annotation_provenance": "versioned lexical rules over authored templates; not human gold",
               "human_gold": False, "training_ready": False, "audio_generated": False}
    with tempfile.TemporaryDirectory(prefix="desktop-critical-") as temporary:
        package = Path(temporary) / "package"
        package.mkdir()
        def write_rows(name, items):
            with (package / name).open("wb") as stream:
                for item in items:
                    stream.write(base["encoded"](item))
        for part in parts:
            write_rows(part + ".jsonl", (r for r in rows if r["partition"] == part))
        write_rows("labels_and_masks.jsonl", masks)
        write_rows("reference_edits.jsonl", edits)
        write_rows("near_template_review.jsonl", near_pairs)
        write_rows("runtime_inputs.jsonl", ({key: row[key] for key in ("request_id", "reference_text", "workspace")} for row in rows))
        queue = [json.loads(line) for line in (candidate_root / "preselected_review_200.jsonl").read_text().splitlines()]
        by_id = {row["request_id"]: row for row in rows}
        for item in queue:
            updated = by_id[item["request_id"]]["reference_text"]
            item["reference_revision_changed"] = item["reference_text"] != updated
            item["reference_text"] = updated
        assert len(queue) == len({r["request_id"] for r in queue}) == 200
        write_rows("preselected_review_200.jsonl", queue)
        (package / "annotation_policy.json").write_bytes(base["encoded"]({"version": "desktop-critical-rules-v1", "action_cues": ACTION_CUES, "negation_regex": NEGATION, "human_gold": False}))
        (package / "layout_family_assignment.json").write_bytes(base["encoded"](layout_families()))
        (package / "summary.json").write_bytes(base["encoded"](summary))
        manifest = {p.name: {"sha256": file_sha(p), "bytes": p.stat().st_size} for p in sorted(package.iterdir())}
        (package / "manifest.json").write_bytes(base["encoded"](manifest))
        identity = "desktop-critical-candidate-" + file_sha(package / "manifest.json")[:12]
        destination = Path(project) / "01-datasets/processed/v001" / identity
        backup = Path(personal) / "datasets/processed/v001" / identity
        for folder in (destination, backup):
            base["copy_verified"](package, folder)
            print("Annotated candidate saved and SHA-256 checked:", folder)
        assert (destination / "manifest.json").read_bytes() == (backup / "manifest.json").read_bytes()
    print(json.dumps(summary, indent=2))
    print("Both copies match: PASS")
    return destination


if __name__ == "__main__":
    DESKTOP_ANNOTATED_ROOT = run_pipeline(base, DESKTOP_CANDIDATE_ROOT, PROJECT, PERSONAL, file_sha)
