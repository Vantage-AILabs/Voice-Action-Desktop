"""Generate the 10,000 non-test Desktop candidate clips; preserve provenance and dual copies."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

PLAN_SHA = "19d1b5b2cbfb7b4c8be1839caba165d1b9a221ff3819486aa2e61d73214d171a"
MODEL_SHA = "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4"

REVIEW_BATCH_MANIFESTS = {'batch-0000': '6efc8ba5b9fab79babb95a6579dd8c84ccd000b62dffcf3cf827819a617b25af', 'batch-0001': '9583b4db84201db423e175e1351257f41e1e27bc685988b364fe4afe0a9988e0', 'batch-0002': '4f1f2158e7fb73aac7b006dcce0d4fad8e684e9ad6e6e5bfc9ef6a5bb20238ea', 'batch-0003': '2c1f83cdcb53b32c98e1e1a0551f99a2117930fca6a352aec334123087f1610b', 'batch-0004': '10ccfecdccede7864ad69c34ef0b83814657d020c999f6721bd76d5ae781e7a9', 'batch-0005': 'cd2711c6c2db0c1d0fd55a5e809046d507911370347e8a405382f91c5714cc9b', 'batch-0006': '04a692ebcf8c28ed3ae4036d80d73cda9d8672104f3e5b8dca4b93a7e2659a87', 'batch-0007': '445ae96e068187603bd1fefd87f19c8cd7e2e070baf594f40ba3b6c03ba4af49', 'batch-0008': 'f7cd7e9f689a19cd0e9459d178954a44c5934e2e0a21f3d48b8719fcdf124bb3', 'batch-0009': '48e0ee5432eed65de6d4a36356c4a2f3604b1092d31e190aa4f4f33df80213d5', 'batch-0010': '9b83f59d98198e97296c1e8f84a2e0426de3b8bcd094d9e64f1037ac1da784b9', 'batch-0011': 'ff969576a5a683b56b4a30b5e069da9c52d24d620a30f39b31f0638dae02613b', 'batch-0012': '9c6063c4976c88729074965991050e2121f8ec4a96dabe3588aef49aa067a447', 'batch-0013': '64f0bed3e4f399b8a78a4db9b820bbacc3971f002465e85616310ec4d529ae3d', 'batch-0014': 'dd731d1553a43159d40be2429e243e62e097e088c08c22a30ae48f0db4e175fd', 'batch-0015': 'b3ef30fd5c98a1ba2b7532dc71218cd9122ff83d029310fe6e029516351a9c87', 'batch-0016': 'c587f2298a2e1e3a1580c8b01ac7e59c52dcd4d372b5cbbccfccf315ce4626ae', 'batch-0017': 'bb7fe7a1c92b46976e46bec427c7d6152a5843f40f6643afa88986f8076b1fa4', 'batch-0018': '21019215d999a160fdf673cbca8fcf0c251d6711cb2855f940577b4573e78a15', 'batch-0019': 'c9f4ce7fb309a40f4b882ca411408114c0064c2cfccb711466edfd44cdfa2369', 'batch-0020': '74da669fb26a0db8cce5b7421d4dcaae2b100adf5c2802d0c13d4e42713f2084'}

def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode()


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4194304), b""):
            result.update(block)
    return result.hexdigest()


def seal(folder):
    manifest = {p.name: {"sha256": sha(p), "bytes": p.stat().st_size}
                for p in sorted(folder.iterdir()) if p.name != "manifest.json"}
    (folder / "manifest.json").write_bytes(encoded(manifest))


def verify(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest
    for name, evidence in manifest.items():
        assert Path(name).name == name and not name.startswith(".")
        path = folder / name
        assert path.is_file() and not path.is_symlink()
        assert path.stat().st_size == evidence["bytes"] and sha(path) == evidence["sha256"], name
    return sha(folder / "manifest.json")


def sync(source, destination):
    """Reuse valid copies, preserve interrupted staging folders and never overwrite final data."""
    source, destination = Path(source), Path(destination)
    source_manifest = verify(source)
    if destination.exists():
        assert verify(destination) == source_manifest, f"Conflicting saved package: {destination}"
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(destination.name + ".incomplete")
    if staging.exists():
        try:
            complete = verify(staging) == source_manifest
        except (AssertionError, OSError, ValueError, KeyError, TypeError):
            complete = False
        if complete:
            staging.rename(destination)
            assert verify(destination) == source_manifest
            return
        staging.rename(staging.with_name(staging.name + ".preserved-" + uuid.uuid4().hex[:8]))
    shutil.copytree(source, staging)
    assert verify(staging) == source_manifest
    staging.rename(destination)
    assert verify(destination) == source_manifest


def existing_pair(left, right):
    if left.exists():
        verify(left)
        sync(left, right)
        return left
    if right.exists():
        verify(right)
        sync(right, left)
        return left
    return None


def validate_review_queue(rows, pins):
    assert len(rows) == len({r["request_id"] for r in rows}) == 166
    for row in rows:
        assert row["engine"] == "kokoro" and row["partition"] != "test"
        assert row["preselected_review"] is True
        assert row["model_id"] == "hexgrad/Kokoro-82M"
        assert row["model_revision"] == "f3ff3571791e39611d31c381e3a41a3af07b4987"
        assert row["voice_id"] in pins["kokoro"]["voice_sets"][row["partition"]]
        assert row["voice_sha256"] == pins["kokoro"]["voice_files"][row["voice_id"]]["sha256"]
        assert row["speed"] == 1.0 and row["language_code"] == "a"
        assert row["audio_basename"] == hashlib.sha256(row["request_id"].encode()).hexdigest()[:20]
    assert len({r["audio_basename"] for r in rows}) == 166


def check_review_records(folder, expected_rows, producer_sha):
    verify(folder)
    records = [json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()]
    assert len(records) == len(expected_rows)
    for record, expected in zip(records, expected_rows, strict=True):
        assert record["assignment"] == expected and record["producer_sha256"] == producer_sha
        assert set(record["audio_sha256"]) == {expected["audio_basename"] + suffix for suffix in ("-24k.wav", "-16k.wav")}
    with zipfile.ZipFile(folder / "audio.zip") as archive:
        assert len(archive.namelist()) == len(records) * 2
        for record in records:
            for name, expected_hash in record["audio_sha256"].items():
                assert Path(name).name == name
                assert hashlib.sha256(archive.read(name)).hexdigest() == expected_hash
    return records


def validate_bulk_queue(rows, pins):
    from collections import Counter
    assert len(rows) == len({r["request_id"] for r in rows}) == 10000
    assert len({r["reference_text"] for r in rows}) == 10000
    assert Counter(r["partition"] for r in rows) == {
        "upstream_fit":6000, "verifier_reserve":2000, "model_selection":1000,
        "temperature":500, "policy":500}
    assert sum(r["preselected_review"] for r in rows) == 166
    for row in rows:
        assert row["engine"] == "kokoro" and row["partition"] != "test"
        assert row["model_id"] == pins["kokoro"]["model_id"]
        assert row["model_revision"] == pins["kokoro"]["revision"]
        assert row["voice_id"] in pins["kokoro"]["voice_sets"][row["partition"]]
        assert row["voice_sha256"] == pins["kokoro"]["voice_files"][row["voice_id"]]["sha256"]
        assert row["speed"] == 1.0 and row["language_code"] == "a"
        assert row["asr_sample_rate"] == 16000 and row["native_sample_rate"] == 24000
        priority = hashlib.sha256(("17|" + row["request_id"]).encode()).hexdigest()
        assert row["seed"] == int(priority[:8],16) % (2**31)
        assert row["audio_basename"] == hashlib.sha256(row["request_id"].encode()).hexdigest()[:20]
    assert len({r["audio_basename"] for r in rows}) == 10000
    for partition, voices in pins["kokoro"]["voice_sets"].items():
        counts = Counter(r["voice_id"] for r in rows if r["partition"] == partition)
        assert set(counts) == set(voices) and max(counts.values()) - min(counts.values()) <= 1


def load_review_cache(root, rows, current_producer):
    root = Path(root)
    verify(root / "producer")
    old = json.loads((root / "producer/producer.json").read_text())
    old_sha = hashlib.sha256(encoded(old)).hexdigest()
    assert old_sha == "4c027f3f1666798856ab641b89712e59ded68cf8c8ac83b3f79103f898f22750"
    for key, value in old.items():
        if key != "worker_sha256":
            assert current_producer[key] == value, f"Review cache environment mismatch: {key}"
    selected = sorted([r for r in rows if r["preselected_review"]], key=lambda r:r["request_id"])
    cache, manifests = {}, {}
    for start in range(0, 166, 8):
        folder = root / "batches" / f"batch-{start // 8:04d}"
        assert verify(folder) == REVIEW_BATCH_MANIFESTS[folder.name]
        records = check_review_records(folder, selected[start:start+8], old_sha)
        manifests[folder.name] = verify(folder)
        for record in records:
            identity = record["assignment"]["request_id"]
            assert identity not in cache
            cache[identity] = (record, folder / "audio.zip")
    assert len(cache) == 166
    print("Verified reusable review clips:", len(cache), flush=True)
    return cache, manifests, old_sha


def write_audio(work, basename, data, numeric_ok):
    import numpy as np
    import soundfile as sf
    assert data.ndim == 1 and data.size and np.isfinite(data).all()
    if numeric_ok:
        assert np.abs(data).max() < 1
    path = Path(work) / (basename + (".flac" if numeric_ok else ".wav"))
    sf.write(path, data, 16000, subtype="PCM_24" if numeric_ok else "FLOAT")
    decoded, rate = sf.read(path, dtype="float32")
    assert rate == 16000 and decoded.ndim == 1 and len(decoded) == len(data)
    error = float(np.max(np.abs(decoded - data)))
    assert error <= (2**-23 + 1e-12) if numeric_ok else np.array_equal(decoded, data)
    return path, error


def check_records(folder, expected_rows, producer_sha):
    verify(folder)
    records = [json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()]
    assert len(records) == len(expected_rows)
    with zipfile.ZipFile(folder / "audio.zip") as archive:
        assert len(archive.namelist()) == len(set(archive.namelist())) == len(records)
        for record, expected in zip(records, expected_rows, strict=True):
            assert record["assignment"] == expected and record["producer_sha256"] == producer_sha
            assert record["sample_rate"] == 16000 and len(record["audio_sha256"]) == 1
            suffix = ".flac" if record["numeric_qc_pass"] else ".wav"
            assert set(record["audio_sha256"]) == {expected["audio_basename"] + suffix}
            for name, expected_sha in record["audio_sha256"].items():
                assert hashlib.sha256(archive.read(name)).hexdigest() == expected_sha
    return records


def worker(config_path):
    os.environ["USE_TF"] = "0"
    os.environ["USE_FLAX"] = "0"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import random
    from importlib.metadata import version, distribution
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from huggingface_hub import hf_hub_download
    from kokoro import KModel, KPipeline
    config = json.loads(Path(config_path).read_text())
    plan = Path(config["plan"])
    assert verify(plan) == PLAN_SHA
    pins = json.loads((plan / "source_pins.json").read_text())
    rows = [json.loads(line) for line in (plan / "assignments.jsonl").read_text().splitlines()]
    rows = sorted([row for row in rows if row["engine"] == "kokoro"], key=lambda row: row["request_id"])
    validate_bulk_queue(rows, pins)
    for name, expected in (("kokoro", pins["kokoro"]["code_commit"]), ("misaki", pins["kokoro"]["misaki_commit"])):
        provenance = json.loads(distribution(name).read_text("direct_url.json"))
        assert provenance["vcs_info"]["commit_id"] == expected
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    assert device == "cuda:0", "The bulk Kokoro run requires the validated GPU runtime."
    producer = {"engine": "kokoro", "plan_manifest_sha256": PLAN_SHA,
                "worker_sha256": sha(__file__), "model_sha256": MODEL_SHA,
                "model_revision": pins["kokoro"]["revision"], "source_commits": {n: pins["kokoro"][k] for n, k in (("kokoro", "code_commit"), ("misaki", "misaki_commit"))},
                "versions": {name: version(name) for name in ("torch", "kokoro", "misaki", "transformers", "spacy", "en-core-web-sm", "numpy", "scipy", "soundfile")},
                "python": sys.version.split()[0], "device": device,
                "accelerator": torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU",
                "torch_cuda": torch.version.cuda, "dtype": "float32", "tf32": False,
                "speed": 1.0, "seed_policy": "reset Python/NumPy/Torch for each planned request"}
    cache, cache_manifests, old_producer_sha = load_review_cache(config["review_root"], rows, producer)
    producer.update(storage="mono_16000_FLAC_PCM_24_numeric_failures_WAV_FLOAT",
                    review_cache_producer_sha256=old_producer_sha,
                    review_cache_batch_manifests=cache_manifests,
                    stage="candidate_audio_not_frozen_training_dataset")
    producer_sha = hashlib.sha256(encoded(producer)).hexdigest()
    run_id = "desktop-kokoro-candidate-audio-" + PLAN_SHA[:12] + "-" + producer_sha[:12]
    left = Path(config["project"]) / "02-experiments/asr" / run_id
    right = Path(config["personal"]) / "experiments/asr" / run_id
    work = Path(config["work"])
    meta = work / "producer-package"
    meta.mkdir()
    (meta / "producer.json").write_bytes(encoded(producer))
    (meta / "source_pins.json").write_bytes(encoded(pins))
    seal(meta)
    sync(meta, left / "producer")
    sync(meta, right / "producer")
    print(f"Producer: {producer['accelerator']} | {device} | float32", flush=True)
    print("Candidate audio output:", left, flush=True)
    pipeline = None
    voices = {}
    def load_runtime():
        print("Loading pinned Kokoro files...", flush=True)
        paths = {name: Path(hf_hub_download(pins["kokoro"]["model_id"], name, revision=pins["kokoro"]["revision"])) for name in ("config.json", "kokoro-v1_0.pth")}
        assert sha(paths["kokoro-v1_0.pth"]) == MODEL_SHA
        voices = {}
        for name in sorted({row["voice_id"] for row in rows}):
            path = Path(hf_hub_download(pins["kokoro"]["model_id"], "voices/" + name + ".pt", revision=pins["kokoro"]["revision"]))
            assert sha(path) == pins["kokoro"]["voice_files"][name]["sha256"]
            voices[name] = torch.load(path, map_location="cpu", weights_only=True)
        model = KModel(repo_id=pins["kokoro"]["model_id"], config=str(paths["config.json"]), model=str(paths["kokoro-v1_0.pth"])).to(device).eval()
        pipeline = KPipeline(lang_code="a", repo_id=pins["kokoro"]["model_id"], model=model, device=device)
        return pipeline, voices

    all_records, shard_hashes = [], {}
    started = time.perf_counter()
    resumed = 0
    for start in range(0, len(rows), 32):
        for storage_path in (work, Path(config["project"])):
            assert shutil.disk_usage(storage_path).free >= 500 * 1024**2, (
                f"Less than 500 MiB free at {storage_path}; stopped before the next batch.")
        batch = rows[start:start + 32]
        name = f"batch-{start // 32:04d}"
        a, b = left / "batches" / name, right / "batches" / name
        saved = existing_pair(a, b)
        if saved is not None:
            records = check_records(saved, batch, producer_sha)
            resumed += len(records)
            print(f"Restored verified batch: {name} | {len(records)} clips", flush=True)
        else:
            folder = work / name
            folder.mkdir()
            records = []
            with zipfile.ZipFile(folder / "audio.zip", "w", compression=zipfile.ZIP_STORED) as archive:
                for row in batch:
                    clip_started = time.perf_counter()
                    cached = cache.get(row["request_id"])
                    if cached:
                        original, archive_path = cached
                        filename = row["audio_basename"] + "-16k.wav"
                        with zipfile.ZipFile(archive_path) as source_archive:
                            raw = source_archive.read(filename)
                        assert hashlib.sha256(raw).hexdigest() == original["audio_sha256"][filename]
                        import io
                        resampled, rate = sf.read(io.BytesIO(raw), dtype="float32")
                        assert rate == 16000 and resampled.ndim == 1
                        duration, peak, peak16, rms, silent = (original[k] for k in
                            ("duration_seconds", "native_peak", "resampled_peak", "rms", "near_zero_fraction"))
                        numeric_ok = original["numeric_qc_pass"]
                        origin = {"kind":"reused_preselected_review", "producer_sha256":old_producer_sha,
                                  "source_16k_wav_sha256":original["audio_sha256"][filename]}
                    else:
                        if pipeline is None:
                            pipeline, voices = load_runtime()
                        seed = row["seed"]
                        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                        torch.cuda.manual_seed_all(seed)
                        print("Synthesizing:", row["request_id"], flush=True)
                        with torch.inference_mode():
                            chunks = list(pipeline(row["reference_text"], voice=voices[row["voice_id"]],
                                                   speed=row["speed"], split_pattern=None))
                        assert chunks and all(c.audio is not None and c.phonemes and len(c.phonemes) <= 500 for c in chunks)
                        native = np.concatenate([c.audio.detach().cpu().numpy().reshape(-1) for c in chunks]).astype(np.float32)
                        assert native.size and np.isfinite(native).all(), row["request_id"]
                        resampled = resample_poly(native, 2, 3).astype(np.float32)
                        duration = len(native) / 24000
                        peak, peak16 = float(np.max(np.abs(native))), float(np.max(np.abs(resampled)))
                        rms = float(np.sqrt(np.mean(native.astype(np.float64) ** 2)))
                        silent = float(np.mean(np.abs(native) < 1e-4))
                        numeric_ok = bool(0.25 <= duration <= 30 and peak < 1 and peak16 < 1 and rms > 1e-4 and silent < 0.98)
                        origin = {"kind":"new_synthesis", "producer_sha256":producer_sha}
                        del native, chunks
                    assert resampled.size and np.isfinite(resampled).all()
                    path, quantization_error = write_audio(work, row["audio_basename"], resampled, numeric_ok)
                    archive.write(path, path.name)
                    records.append({"assignment":row, "producer_sha256":producer_sha, "audio_origin":origin,
                        "audio_sha256":{path.name:sha(path)}, "sample_rate":16000,
                        "sample_count":len(resampled), "storage_subtype":"PCM_24" if numeric_ok else "FLOAT",
                        "max_storage_quantization_error":quantization_error,
                        "resampled_float32_sha256":hashlib.sha256(resampled.tobytes()).hexdigest(),
                        "duration_seconds":duration, "native_peak":peak, "resampled_peak":peak16,
                        "rms":rms, "near_zero_fraction":silent, "numeric_qc_pass":numeric_ok,
                        "generation_seconds":time.perf_counter()-clip_started,
                        "human_listening_pass":None, "reference_fidelity_verified":False})
                    path.unlink()
                    del resampled
                    print(f"Prepared {start+len(records)}/10000 | {row['partition']} | {origin['kind']} | QC: {numeric_ok}", flush=True)
            (folder / "records.jsonl").write_bytes(b"".join(encoded(r) for r in records))
            seal(folder)
            check_records(folder, batch, producer_sha)
            sync(folder, a)
            sync(folder, b)
            print(f"Batch {name}: both copies SHA-256 PASS", flush=True)
            shutil.rmtree(folder)
        all_records.extend(records)
        shard_hashes[name] = verify(a)
        print(f"Progress: {len(all_records)}/10000 | elapsed minutes: "
              f"{(time.perf_counter()-started)/60:.1f}", flush=True)
    assert len(all_records) == 10000
    summary = {"stage": "kokoro_non_test_candidate_audio_completed_not_training_ready",
               "run_id": run_id, "plan_manifest_sha256": PLAN_SHA, "producer_sha256": producer_sha,
               "clips": len(all_records), "resumed_clips": resumed, "elapsed_seconds": time.perf_counter() - started,
               "numerical_qc_pass": sum(r["numeric_qc_pass"] for r in all_records),
               "numerical_qc_failed_ids": [r["assignment"]["request_id"] for r in all_records if not r["numeric_qc_pass"]],
               "batch_manifests": shard_hashes, "final_test_clips_generated": 0, "test_requests_processed": 0,
               "review_clips_reused": sum(r["audio_origin"]["kind"] == "reused_preselected_review" for r in all_records),
               "semantic_family_independence_certified":False,
               "human_listening_complete": False, "training_ready": False}
    completed = work / "completed-package"
    completed.mkdir()
    (completed / "summary.json").write_bytes(encoded(summary))
    (completed / "audio_records.jsonl").write_bytes(b"".join(encoded(r) for r in all_records))
    # Runtime timing/resume counters differ on a replay; preserve separate completion receipts.
    seal(completed)
    receipt = "completion-" + uuid.uuid4().hex[:12]
    sync(completed, left / "receipts" / receipt)
    sync(completed, right / "receipts" / receipt)
    result = {"project_root": str(left), "personal_root": str(right), "receipt": receipt, "summary": summary}
    Path(config["result_path"]).write_bytes(encoded(result))
    print(json.dumps(result, indent=2), flush=True)


def launch(plan, project, personal, python, child_env, source_bytes, review_root):
    plan = Path(plan)
    assert verify(plan) == PLAN_SHA
    assert Path(python).is_file(), "Restore the Kokoro environment first."
    work = Path(tempfile.mkdtemp(prefix="kokoro-candidate-10000-"))
    script = work / "worker.py"
    script.write_bytes(source_bytes)
    config_path = work / "config.json"
    result_path = work / "result.json"
    config = {"plan": str(plan), "project": str(project), "personal": str(personal), "work": str(work), "result_path": str(result_path), "review_root":str(review_root)}
    config_path.write_bytes(encoded(config))
    log_path = work / "generation.log"
    with log_path.open("w") as log:
        process = subprocess.Popen([str(python), str(script), "--worker", str(config_path)], env=dict(child_env, PYTHONUNBUFFERED="1"),
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        code = process.wait()
    if code:
        diagnostics = work / "failure"
        diagnostics.mkdir()
        for name, path in (("generation.log", log_path), ("config.json", config_path)):
            (diagnostics / name).write_bytes(path.read_bytes())
        (diagnostics / "failure.json").write_bytes(encoded({"return_code": code, "plan_manifest_sha256": PLAN_SHA, "completed_batches_preserved": True}))
        seal(diagnostics)
        name = "desktop-kokoro-candidate-failure-" + uuid.uuid4().hex[:12]
        for destination in (Path(project) / "02-experiments/asr" / name, Path(personal) / "experiments/asr" / name):
            sync(diagnostics, destination)
            print("Failure diagnostics saved:", destination)
        raise RuntimeError(f"Kokoro review stopped; completed batches are preserved. Local log: {log_path}")
    result = json.loads(result_path.read_text())
    print("Kokoro non-test candidate audio saved in both locations.")
    print("Candidate audio is not a frozen training dataset.")
    return result


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        KOKORO_BULK_RESULT = launch(SYNTHESIS_PLAN_ROOT, PROJECT, PERSONAL, TTS_PYTHON, TTS_CHILD_ENV, RUNNER_BYTES, KOKORO_REVIEW_ROOT)
