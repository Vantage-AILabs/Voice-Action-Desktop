"""Build the seed-17 training schedule and resolve its audio sources on CPU."""
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import random
import tempfile
from zipfile import ZipFile

UPDATES = 1500
BATCH = 16
SEED = 17
QUOTAS = {"slurp": 112, "desktop": 32, "librispeech": 16}
REPLAY_SHA = "7896981041fe0ac6ab11cae41a2b7aad9e4f46aa0acb0f9b8a558367343b8d1a"
AUG_SHA = "986615f3211e460ac54334d70859c958926214000126f50ccb13acc5e0c36afc"
ARCHIVE_SHA = "7f8fdd5e58960d22d2d0557612a407dd57bfa6188776f2d4fd47926a68b18dd5"
REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return path


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def indexed(rows, key):
    result = {}
    for row in rows:
        identifier = key(row)
        if identifier in result:
            raise ValueError(f"Duplicate identifier: {identifier}")
        result[identifier] = row
    return result


def build_schedule(pools, assets):
    rng = random.Random(SEED)
    orders = {source: sorted(pools[source]) for source in QUOTAS}
    for source, ids in orders.items():
        if len(ids) < QUOTAS[source] or (
            source != "librispeech" and len(ids) < 150 * QUOTAS[source]
        ):
            raise ValueError(f"Insufficient unique {source} examples")
        rng.shuffle(ids)
    noises = sorted(assets["noise"])
    rirs = sorted(assets["rir"])
    if len(noises) != 64 or len(rirs) != 64:
        raise ValueError("Unexpected augmentation asset counts")

    schedule = []
    noisy_index = 0
    for block in range(UPDATES // 10):
        examples = []
        for source, quota in QUOTAS.items():
            ids = orders[source]
            start = block * quota
            noisy_positions = set(rng.sample(range(quota), quota // 2))
            for position in range(quota):
                sample = {"source": source, "id": ids[(start + position) % len(ids)]}
                if position in noisy_positions:
                    sample["augmentation"] = {
                        "noise": rng.choice(noises), "rir": rng.choice(rirs),
                        "snr_db": [5, 10, 20][noisy_index % 3],
                        "offset_seed": rng.getrandbits(64),
                    }
                    noisy_index += 1
                examples.append(sample)
        rng.shuffle(examples)
        schedule.extend(examples)
    return schedule


def batch_at(schedule, next_update):
    if type(next_update) is not int or not 0 <= next_update <= len(schedule) // BATCH:
        raise ValueError("Invalid next update")
    start = next_update * BATCH
    return schedule[start:start + BATCH]


def targets(label):
    ids, mask = label["label_ids"], label["critical_mask"]
    if (not 4 <= len(ids) <= 448 or len(ids) != len(mask)
            or ids[:3] != [50259, 50360, 50364] or ids[-1] != 50257
            or set(mask) - {0, 1} or any(mask[:3] + mask[-1:])):
        raise ValueError("Invalid Whisper labels or critical mask")
    return {"label_ids": ids, "critical_mask": mask}


def build_plan(project):
    processed = project / "01-datasets/processed/v001"
    experiments = project / "02-experiments/asr"
    slurp = processed / "slurp-fit-reserve-v1-20261029T151926Z-b5c87b66"
    desktop = processed / "desktop-critical-candidate-c442a262d54f"
    kokoro = experiments / "desktop-kokoro-candidate-audio-19d1b5b2cbfb-69b583fe6bfa"
    receipt = kokoro / "receipts/completion-40688c613200"
    repair = kokoro / "gain-repair-v1-3ed07a5134ac"
    hashes = {
        slurp / "upstream_fit.jsonl": "f657f881cbdbd2c0ea54d0cc3f1f25d127e768346eea6725ede719450867fc8f",
        slurp / "upstream_fit_labels_masks.jsonl": "276a48d64cc567c8d0bfe6f19042748b5fc27a1a6dc78b871879e9fd98d5e348",
        desktop / "upstream_fit.jsonl": "ed3b58fa0277aeae05ec4b810894fb1dc720cf1b403e0d258842730c346ee071",
        desktop / "labels_and_masks.jsonl": "0a13d65223ac6869d7feed4b144ebb519808de4e8f1a97c5994160f50e4e5434",
        repair / "overlay.jsonl": "ed1f6a662f0315b389f187bb80b24906f7c6c1a5c60f236ee9169297ac083148",
        processed / "librispeech-replay-v1.zip": REPLAY_SHA,
        processed / "slr28-train-augmentation-v1.zip": AUG_SHA,
    }
    for path, expected in hashes.items():
        verify(path, expected)
    manifest_path = verify(receipt / "manifest.json",
                           "a315908b39aae5b63e0628a3aea714bd402c64f6e4e765803f0514cc30e6f9b2")
    manifest = json.loads(manifest_path.read_text())
    audio_records = receipt / "audio_records.jsonl"
    hashes[audio_records] = manifest["audio_records.jsonl"]["sha256"]
    verify(audio_records, hashes[audio_records])

    s_rows = indexed(read_rows(slurp / "upstream_fit.jsonl"), lambda r: r["sample_id"])
    s_labels = indexed(read_rows(slurp / "upstream_fit_labels_masks.jsonl"), lambda r: r["slurp_id"])
    d_rows = indexed(read_rows(desktop / "upstream_fit.jsonl"), lambda r: r["request_id"])
    d_labels = indexed((r for r in read_rows(desktop / "labels_and_masks.jsonl")
                        if r["partition"] == "upstream_fit"), lambda r: r["request_id"])
    d_audio = indexed((r for r in read_rows(audio_records)
                       if r["assignment"]["partition"] == "upstream_fit"),
                      lambda r: r["assignment"]["request_id"])
    with ZipFile(processed / "librispeech-replay-v1.zip") as bundle:
        replay = indexed(json.loads(bundle.read("manifest.json"))["clips"], lambda r: r["sample_id"])
    with ZipFile(processed / "slr28-train-augmentation-v1.zip") as bundle:
        augmentation = indexed(json.loads(bundle.read("manifest.json"))["files"], lambda r: r["audio_path"])

    if (len(s_rows), len(s_labels), len(d_rows), len(replay)) != (40181, 9101, 6000, 2000):
        raise ValueError("Unexpected training input counts")
    if d_rows.keys() != d_labels.keys() or d_rows.keys() != d_audio.keys():
        raise ValueError("Desktop fit keys disagree")
    [overlay] = read_rows(repair / "overlay.jsonl")
    repair_id = overlay["assignment"]["request_id"]
    if ([key for key, row in d_audio.items() if not row["numeric_qc_pass"]] != [repair_id]
            or d_audio[repair_id] != overlay["postprocessing"]["source_record"]
            or overlay["assignment"] != d_audio[repair_id]["assignment"]
            or not overlay["numeric_qc_pass"]):
        raise ValueError("Unexpected Desktop gain overlay")
    [(filename, checksum)] = overlay["audio_sha256"].items()
    verify(repair / filename, checksum)
    d_audio[repair_id] = overlay

    pools = {"slurp": s_rows, "desktop": d_rows, "librispeech": replay}
    schedule = build_schedule(pools, {
        "noise": [name for name, row in augmentation.items() if row["group"] == "noise"],
        "rir": [name for name, row in augmentation.items() if row["group"].startswith("rir_")],
    })
    needed = {source: set() for source in pools}
    for sample in schedule:
        needed[sample["source"]].add(sample["id"])

    print("Resolving selected Desktop batch shards...", flush=True)
    locations = {}
    wanted = needed["desktop"] - {repair_id}
    for path in sorted((kokoro / "batches").glob("batch-*/records.jsonl")):
        for row in read_rows(path):
            key = row["assignment"]["request_id"]
            if key in wanted:
                if key in locations or row != d_audio[key]:
                    raise ValueError(f"Desktop shard record mismatch: {key}")
                shard = path.with_name("audio.zip")
                if not shard.is_file():
                    raise FileNotFoundError(shard)
                locations[key] = shard.relative_to(project).as_posix()
    if locations.keys() != wanted:
        raise ValueError(f"Missing Desktop shard locations: {len(wanted - locations.keys())}")

    sources = {source: {} for source in pools}
    for key in sorted(needed["slurp"]):
        row = s_rows[key]
        label = s_labels[row["slurp_id"]]
        if row["source_split"] != "train" or label["reference_text"] != row["reference_text"]:
            raise ValueError(f"Invalid SLURP sample: {key}")
        sources["slurp"][key] = {
            "audio_path": row["audio_archive_relative_path"], "frames": row["frames"],
            "pcm_sha256": row["pcm_sha256"], **targets(label),
        }
    for key in sorted(needed["desktop"]):
        label = d_labels[key]
        if (d_rows[key]["partition"] != "upstream_fit"
                or label["reference_text"] != d_rows[key]["reference_text"]
                or label["reference_text"] != d_audio[key]["assignment"]["reference_text"]):
            raise ValueError(f"Invalid Desktop sample: {key}")
        [(filename, checksum)] = d_audio[key]["audio_sha256"].items()
        sources["desktop"][key] = {
            "audio_path": ((repair / filename).relative_to(project).as_posix()
                           if key == repair_id else filename),
            "shard": locations.get(key), "audio_sha256": checksum,
            "frames": d_audio[key]["sample_count"], **targets(label),
        }
    sources["librispeech"] = {key: replay[key] for key in sorted(needed["librispeech"])}
    return {
        "stage": "mixed_control_input_plan",
        "model_revision": REVISION, "slurp_audio_archive_sha256": ARCHIVE_SHA,
        "source_file_sha256": {path.relative_to(project).as_posix(): checksum
                               for path, checksum in hashes.items()},
        "settings": {
            "seed": SEED, "updates": UPDATES, "effective_batch": BATCH,
            "microbatch": 2, "accumulation": 8, "critical_lambda": 0,
            "learning_rate": 0.0001, "scheduler": "constant",
            "weight_decay": 0, "max_grad_norm": 1, "checkpoint_every": 250,
        },
        "sources": sources, "augmentation_assets": augmentation, "schedule": schedule,
    }


def publish(plan, project, personal):
    payload = (json.dumps(plan, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
    checksum = sha256(payload).hexdigest()
    name = f"mixed-control-seed17-plan-{checksum[:12]}.json"
    for folder in (project / "02-experiments/asr", personal / "experiments/asr"):
        path = folder / name
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as handle:
                pending = Path(handle.name)
            try:
                pending.write_bytes(payload)
                verify(pending, checksum)
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
        verify(path, checksum)
        print("Plan verified:", path, flush=True)
    print("Source draws:", dict(Counter(row["source"] for row in plan["schedule"])))
    print("Unique IDs:", {source: len(rows) for source, rows in plan["sources"].items()})
    print("Noisy SNR draws:", dict(Counter(row["augmentation"]["snr_db"]
          for row in plan["schedule"] if "augmentation" in row)))
    print("Plan SHA-256:", checksum)


if __name__ == "__main__":
    drive = Path("/content/drive/MyDrive")
    project = drive / "Whisper-Powered-Voice-to-Action-Desktop-Assistant"
    personal = drive / "Voice-Assistant-Personal-Backups"
    publish(build_plan(project), project, personal)
