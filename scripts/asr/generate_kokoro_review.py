"""Generate only the 166 preselected non-test clips; checkpoint ZIP shards to both copies."""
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


def validate_queue(rows, pins):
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


def check_records(folder, expected_rows, producer_sha):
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
    rows = [json.loads(line) for line in (plan / "review_queue_200.jsonl").read_text().splitlines()]
    rows = sorted([row for row in rows if row["engine"] == "kokoro"], key=lambda row: row["request_id"])
    validate_queue(rows, pins)
    for name, expected in (("kokoro", pins["kokoro"]["code_commit"]), ("misaki", pins["kokoro"]["misaki_commit"])):
        provenance = json.loads(distribution(name).read_text("direct_url.json"))
        assert provenance["vcs_info"]["commit_id"] == expected
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    producer = {"engine": "kokoro", "plan_manifest_sha256": PLAN_SHA,
                "worker_sha256": sha(__file__), "model_sha256": MODEL_SHA,
                "model_revision": pins["kokoro"]["revision"], "source_commits": {n: pins["kokoro"][k] for n, k in (("kokoro", "code_commit"), ("misaki", "misaki_commit"))},
                "versions": {name: version(name) for name in ("torch", "kokoro", "misaki", "transformers", "spacy", "en-core-web-sm", "numpy", "scipy", "soundfile")},
                "python": sys.version.split()[0], "device": device,
                "accelerator": torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU",
                "torch_cuda": torch.version.cuda, "dtype": "float32", "tf32": False,
                "speed": 1.0, "seed_policy": "reset Python/NumPy/Torch for each planned request"}
    producer_sha = hashlib.sha256(encoded(producer)).hexdigest()
    run_id = "desktop-kokoro-review-" + PLAN_SHA[:12] + "-" + producer_sha[:12]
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
    print("Review output:", left, flush=True)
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
    for start in range(0, len(rows), 8):
        batch = rows[start:start + 8]
        name = f"batch-{start // 8:04d}"
        a, b = left / "batches" / name, right / "batches" / name
        saved = existing_pair(a, b)
        if saved is not None:
            records = check_records(saved, batch, producer_sha)
            resumed += len(records)
            print(f"Restored verified batch: {name} | {len(records)} clips", flush=True)
        else:
            if pipeline is None:
                pipeline, voices = load_runtime()
            folder = work / name
            folder.mkdir()
            records = []
            with zipfile.ZipFile(folder / "audio.zip", "w", compression=zipfile.ZIP_STORED) as archive:
                for row in batch:
                    seed = row["seed"]
                    random.seed(seed)
                    np.random.seed(seed)
                    torch.manual_seed(seed)
                    if device.startswith("cuda"):
                        torch.cuda.manual_seed_all(seed)
                    clip_started = time.perf_counter()
                    with torch.inference_mode():
                        chunks = list(pipeline(row["reference_text"], voice=voices[row["voice_id"]], speed=row["speed"], split_pattern=None))
                    assert chunks and all(c.audio is not None and c.phonemes and len(c.phonemes) <= 500 for c in chunks)
                    native = np.concatenate([c.audio.detach().cpu().numpy().reshape(-1) for c in chunks]).astype(np.float32)
                    assert native.size and np.isfinite(native).all(), row["request_id"]
                    resampled = resample_poly(native, 2, 3).astype(np.float32)
                    assert resampled.size and np.isfinite(resampled).all()
                    duration = len(native) / 24000
                    peak, peak16 = float(np.max(np.abs(native))), float(np.max(np.abs(resampled)))
                    rms = float(np.sqrt(np.mean(native.astype(np.float64) ** 2)))
                    silent = float(np.mean(np.abs(native) < 1e-4))
                    hashes = {}
                    for rate, data in ((24000, native), (16000, resampled)):
                        filename = row["audio_basename"] + ("-24k.wav" if rate == 24000 else "-16k.wav")
                        path = work / filename
                        sf.write(path, data, rate, subtype="FLOAT")
                        decoded, decoded_rate = sf.read(path, dtype="float32")
                        assert decoded_rate == rate and decoded.ndim == 1 and np.array_equal(decoded, data)
                        hashes[filename] = sha(path)
                        archive.write(path, filename)
                        path.unlink()
                    numeric_ok = bool(0.25 <= duration <= 30 and peak < 1 and peak16 < 1 and rms > 1e-4 and silent < 0.98)
                    records.append({"assignment": row, "producer_sha256": producer_sha, "audio_sha256": hashes,
                                    "duration_seconds": duration, "native_peak": peak, "resampled_peak": peak16,
                                    "rms": rms, "near_zero_fraction": silent, "numeric_qc_pass": numeric_ok,
                                    "generation_seconds": time.perf_counter() - clip_started,
                                    "graphemes": [c.graphemes for c in chunks], "phonemes": [c.phonemes for c in chunks],
                                    "human_listening_pass": None, "reference_fidelity_verified": False})
                    print(f"Generated {start + len(records)}/166 | {row['partition']} | {row['voice_id']} | QC: {numeric_ok}", flush=True)
            (folder / "records.jsonl").write_bytes(b"".join(encoded(r) for r in records))
            seal(folder)
            check_records(folder, batch, producer_sha)
            sync(folder, a)
            sync(folder, b)
            print(f"Batch {name}: both copies SHA-256 PASS", flush=True)
        all_records.extend(records)
        shard_hashes[name] = verify(a)
    assert len(all_records) == 166
    summary = {"stage": "kokoro_preselected_review_audio_generated_not_human_approved",
               "run_id": run_id, "plan_manifest_sha256": PLAN_SHA, "producer_sha256": producer_sha,
               "clips": len(all_records), "resumed_clips": resumed, "elapsed_seconds": time.perf_counter() - started,
               "numerical_qc_pass": sum(r["numeric_qc_pass"] for r in all_records),
               "numerical_qc_failed_ids": [r["assignment"]["request_id"] for r in all_records if not r["numeric_qc_pass"]],
               "batch_manifests": shard_hashes, "final_test_clips_generated": 0, "melo_review_remaining": 34,
               "human_listening_complete": False, "training_ready": False}
    completed = work / "completed-package"
    completed.mkdir()
    (completed / "summary.json").write_bytes(encoded(summary))
    (completed / "review_records.jsonl").write_bytes(b"".join(encoded(r) for r in all_records))
    # Runtime timing/resume counters differ on a replay; preserve separate completion receipts.
    seal(completed)
    receipt = "completion-" + uuid.uuid4().hex[:12]
    sync(completed, left / "receipts" / receipt)
    sync(completed, right / "receipts" / receipt)
    result = {"project_root": str(left), "personal_root": str(right), "receipt": receipt, "summary": summary}
    Path(config["result_path"]).write_bytes(encoded(result))
    print(json.dumps(result, indent=2), flush=True)


def launch(base, plan, project, personal, python, child_env, source_bytes):
    plan = Path(plan)
    assert verify(plan) == PLAN_SHA
    assert Path(python).is_file(), "Restore the Kokoro environment first."
    work = Path(tempfile.mkdtemp(prefix="kokoro-review-166-"))
    script = work / "worker.py"
    script.write_bytes(source_bytes)
    config_path = work / "config.json"
    result_path = work / "result.json"
    config = {"plan": str(plan), "project": str(project), "personal": str(personal), "work": str(work), "result_path": str(result_path)}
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
        name = "desktop-kokoro-review-failure-" + uuid.uuid4().hex[:12]
        for destination in (Path(project) / "02-experiments/asr" / name, Path(personal) / "experiments/asr" / name):
            sync(diagnostics, destination)
            print("Failure diagnostics saved:", destination)
        raise RuntimeError(f"Kokoro review stopped; completed batches are preserved. Local log: {log_path}")
    result = json.loads(result_path.read_text())
    print("Kokoro review audio saved in both locations.")
    print("Next: listening review and the separate 34-clip Melo pipeline.")
    return result


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        KOKORO_REVIEW_RESULT = launch(base, SYNTHESIS_PLAN_ROOT, PROJECT, PERSONAL, TTS_PYTHON, TTS_CHILD_ENV, RUNNER_BYTES)
