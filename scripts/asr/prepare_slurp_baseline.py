"""Freeze a bounded, family-aware selection view from the pinned SLURP snapshot."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import re
import unicodedata

SOURCE = "8eb16545762be97ace75334109d73824217311f1"
HASHES = {
    "devel.jsonl": "00d346b183ecc2d160853cd3dc20e8ccd207d9e1809cf6e2c05182076bd0ecc9",
    "metadata.json": "be7943d576c0b79b34ae32796e5c9474bd3d4d123bb35e38f73497f4a429fb83",
    "test.jsonl": "fe3449af69b42fda7163345482556066c35a80f7e552a6d67e212a0e2f0783cc",
    "train.jsonl": "4a05a3de6c7f028aff298c4a90196e6a3fecd1938d96fb1c125d6fd10d5e301e",
}
ROLES = ("model_selection", "temperature", "policy")


def freeze(source):
    data = {name: (source / name).read_bytes() for name in HASHES}
    for name, payload in data.items():
        if sha256(payload).hexdigest() != HASHES[name]:
            raise ValueError(f"Source hash mismatch: {name}")
    metadata = json.loads(data["metadata.json"])
    parents, owners, rows = {}, {}, {}

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for split in ("train", "devel", "test"):
        for line in data[f"{split}.jsonl"].splitlines():
            row = json.loads(line)
            key = (split, row["slurp_id"])
            if key in parents:
                raise ValueError(f"Duplicate row: {key}")
            parents[key] = key
            rows[key] = row
            normalized = unicodedata.normalize("NFKC", row["sentence"]).casefold()
            normalized = " ".join(re.findall(r"\w+", normalized))
            signatures = [("text", normalized)] if normalized else []
            for recording in row["recordings"]:
                name = recording["file"]
                item = metadata[str(key[1])]["recordings"][name]
                signatures.extend([("filename", name),
                                   ("recording", item["usrid"], item["ansid"], item["recid"])])
            for signature in signatures:
                other = owners.setdefault(signature, key)
                parents[root(key)] = root(other)

    families = defaultdict(list)
    for key in rows:
        families[root(key)].append(key)
    rng = random.Random(17)
    strata = defaultdict(list)
    excluded = Counter()
    excluded_ids = []
    dev_classes = set()
    for members in sorted(families.values()):
        dev = [key for key in members if key[0] == "devel"]
        if not dev:
            continue
        classes = sorted({(rows[key]["scenario"], rows[key]["action"]) for key in dev})
        dev_classes.update(classes)
        outside = sorted({key[0] for key in members} - {"devel"})
        if outside:
            excluded["+".join(outside)] += len(dev)
            excluded_ids.extend(key[1] for key in dev)
            continue
        strata[tuple(classes)].append(dev)

    partitions = {role: [] for role in ROLES}
    for _, groups in sorted(strata.items()):
        rng.shuffle(groups)
        count = len(groups)
        selection = max(1, round(count * .60))
        calibration = (count - selection + 1) // 2
        for index, group in enumerate(groups):
            role = ROLES[0 if index < selection else 1 if index < selection + calibration else 2]
            partitions[role].append(sorted(key[1] for key in group))

    candidates = defaultdict(list)
    for family in partitions["model_selection"]:
        for row_id in family:
            row = rows["devel", row_id]
            for recording in row["recordings"]:
                candidates[row["scenario"], row["action"]].append({
                    "slurp_id": row_id, "filename": recording["file"],
                    "reference": row["sentence"], "class": [row["scenario"], row["action"]],
                    "family": family[0],
                })
    for values in candidates.values():
        rng.shuffle(values)
    subset, used_families = [], set()
    for _ in range(2):
        for cls in sorted(candidates, key=lambda key: (len(candidates[key]), key)):
            choice = next((row for row in candidates[cls] if row["family"] not in used_families), None)
            if choice:
                subset.append(choice)
                used_families.add(choice["family"])
    if {tuple(row["class"]) for row in subset} != set(candidates):
        raise ValueError("Subset failed selection class coverage")

    assigned_ids = [row_id for groups in partitions.values() for family in groups for row_id in family]
    all_dev_ids = {key[1] for key in rows if key[0] == "devel"}
    combined_ids = assigned_ids + excluded_ids
    if len(combined_ids) != len(all_dev_ids) or set(combined_ids) != all_dev_ids:
        raise ValueError("Development allocation is incomplete or overlapping")

    return {
        "source_revision": SOURCE, "source_sha256": HASHES, "seed": 17,
        "family_keys": ["annotation_row", "filename", "usrid/ansid/recid", "normalized_text"],
        "excluded_dev_rows": dict(excluded), "excluded_dev_ids": sorted(excluded_ids),
        "partitions": partitions,
        "partition_counts": {
            role: {
                "families": len(groups), "rows": sum(map(len, groups)),
                "classes": len({(rows["devel", row_id]["scenario"], rows["devel", row_id]["action"])
                                for family in groups for row_id in family}),
            } for role, groups in partitions.items()
        },
        "missing_selection_classes": sorted(dev_classes - set(candidates)),
        "selection_subset": subset, "smoke_count": min(4, len(subset)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = freeze(args.source)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in
                      ("excluded_dev_rows", "partition_counts", "missing_selection_classes")}, indent=2))
    print("Selection clips:", len(result["selection_subset"]))
