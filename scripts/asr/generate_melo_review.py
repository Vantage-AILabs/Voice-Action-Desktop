"""Generate only the 34 preselected Melo held-out review clips with dual-copy checkpoints."""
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
MODEL_SHA = "acd278040eaf9536908e2b965273df5a731c44d8f0da66cc5fed7972772ed23c"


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


def validate_queue(rows):
    speakers = {"EN-US": 0, "EN-BR": 1, "EN_INDIA": 2, "EN-AU": 3}
    assert len(rows) == len({r["request_id"] for r in rows}) == 34
    assert len({r["audio_basename"] for r in rows}) == 34
    for row in rows:
        assert row["engine"] == "melo" and row["partition"] == "test"
        assert row["preselected_review"] is True
        assert row["model_id"] == "myshell-ai/MeloTTS-English"
        assert row["model_revision"] == "bb4fb7346d566d277ba8c8c7dbfdf6786139b8ef"
        assert row["speaker_id"] == speakers[row["voice_id"]]
        assert row["language"] == "EN" and row["speed"] == 1.0
        assert row["native_sample_rate"] == 44100 and row["asr_sample_rate"] == 16000
        assert (row["sdp_ratio"], row["noise_scale"], row["noise_scale_w"]) == (0.2, 0.6, 0.8)
        priority = hashlib.sha256(("17|" + row["request_id"]).encode()).hexdigest()
        assert row["seed"] == int(priority[:8], 16) % (2 ** 31)
        assert row["audio_basename"] == hashlib.sha256(row["request_id"].encode()).hexdigest()[:20]
    assert set(r["voice_id"] for r in rows) == set(speakers)


def check_records(folder, expected_rows, producer_sha):
    verify(folder)
    records = [json.loads(line) for line in (folder / "records.jsonl").read_text().splitlines()]
    assert len(records) == len(expected_rows)
    with zipfile.ZipFile(folder / "audio.zip") as archive:
        assert len(archive.namelist()) == len(records) * 2
        assert len(set(archive.namelist())) == len(archive.namelist())
        for record, expected in zip(records, expected_rows, strict=True):
            assert record["assignment"] == expected and record["producer_sha256"] == producer_sha
            assert set(record["audio_sha256"]) == {
                expected["audio_basename"] + suffix for suffix in ("-44100.wav", "-16000.wav")}
            for name, expected_hash in record["audio_sha256"].items():
                assert hashlib.sha256(archive.read(name)).hexdigest() == expected_hash
    return records


def worker(config_path):
    import random
    from importlib.metadata import version
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    config = json.loads(Path(config_path).read_text())
    runtime = config["runtime"]
    plan = Path(config["plan"])
    assert verify(plan) == PLAN_SHA
    rows = [json.loads(line) for line in (plan / "review_queue_200.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["engine"] == "melo"]
    validate_queue(rows)
    work = Path(config["work"])
    probe = json.loads(Path(runtime["probe_report"]).read_text())
    assert probe["synthesis_inference_verified"] is True
    source = Path(runtime["source"])
    head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    assert head == "209145371cff8fc3bd60d7be902ea69cbdb7965a"
    assert sha(Path(probe["model_paths"]["checkpoint.pth"])) == MODEL_SHA
    assert sha(Path(probe["model_paths"]["config.json"])) == (
        "039116c927c70eaa4458d315ea83aaaa99e1fca1c621b50c8ca56b4a5700eb77")
    bert = Path(probe["bert_directory"])
    for name, expected in probe["assets_sha256"].items():
        if name.startswith("bert/"):
            assert sha(bert / name.split("/", 1)[1]) == expected, name
        elif name.startswith("nltk/"):
            assert sha(Path(runtime["work"]) / name) == expected, name
    assert str(bert) == os.environ["MELO_BERT_DIR"]
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    versions = {p: version(p) for p in (
        "torch", "torchaudio", "transformers", "numpy", "scipy", "soundfile", "nltk", "g2p-en")}
    for p in ("torch", "torchaudio", "transformers", "numpy", "nltk"):
        assert versions[p] == probe["versions"][p], p
    import platform
    cpu_identity = {}
    if Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            key, separator, value = line.partition(":")
            if separator and key.strip() in ("vendor_id", "model name", "flags"):
                cpu_identity.setdefault(key.strip(), value.strip())
    producer = {"engine": "melo", "plan_manifest_sha256": PLAN_SHA,
        "source_commit": head,
        "source_python_sha256": {str(p.relative_to(source)):sha(p)
                                for p in sorted((source / "melo").rglob("*.py"))},
        "model_revision": "bb4fb7346d566d277ba8c8c7dbfdf6786139b8ef",
        "assets_sha256": probe["assets_sha256"],
        "versions": versions, "python": platform.python_version(),
        "machine": platform.machine(), "processor": platform.processor(),
        "cpu_identity": cpu_identity, "torch_build": torch.__config__.show(),
        "device": "cpu", "threads": 2, "dtype": "float32",
        "deterministic_algorithms": True, "seed_policy": "reset_python_numpy_torch_per_request",
        "helper_sha256": sha(Path(__file__))}
    producer_sha = hashlib.sha256(encoded(producer)).hexdigest()
    run_id = "desktop-melo-review-" + PLAN_SHA[:12] + "-" + producer_sha[:12]
    left = Path(config["project"]) / "02-experiments/asr" / run_id
    right = Path(config["personal"]) / "experiments/asr" / run_id
    package = work / "producer"
    package.mkdir()
    (package / "producer.json").write_bytes(encoded(producer))
    seal(package)
    sync(package, left / "producer")
    sync(package, right / "producer")
    print("Melo review output:", left, flush=True)
    model, all_records, shard_hashes, resumed = None, [], {}, 0
    started = time.perf_counter()
    for start in range(0, 34, 8):
        batch = rows[start:start + 8]
        name = f"batch-{start // 8:04d}"
        a, b = left / "batches" / name, right / "batches" / name
        saved = existing_pair(a, b)
        if saved is not None:
            records = check_records(saved, batch, producer_sha)
            resumed += len(records)
            print("Restored verified batch:", name, flush=True)
        else:
            if model is None:
                from melo.api import TTS
                model = TTS(language="EN", device="cpu",
                    config_path=probe["model_paths"]["config.json"],
                    ckpt_path=probe["model_paths"]["checkpoint.pth"])
                assert model.hps.data.sampling_rate == 44100
            folder = work / name
            folder.mkdir()
            records = []
            with zipfile.ZipFile(folder / "audio.zip", "w", compression=zipfile.ZIP_STORED) as archive:
                for row in batch:
                    assert model.hps.data.spk2id[row["voice_id"]] == row["speaker_id"]
                    random.seed(row["seed"]); np.random.seed(row["seed"]); torch.manual_seed(row["seed"])
                    clip_started = time.perf_counter()
                    with torch.inference_mode():
                        native = model.tts_to_file(row["reference_text"], row["speaker_id"],
                            speed=row["speed"], sdp_ratio=row["sdp_ratio"],
                            noise_scale=row["noise_scale"], noise_scale_w=row["noise_scale_w"],
                            quiet=True)
                    native = np.asarray(native, dtype=np.float32)
                    assert native.ndim == 1 and native.size and np.isfinite(native).all()
                    resampled = resample_poly(native, 160, 441).astype(np.float32)
                    assert resampled.size and np.isfinite(resampled).all()
                    duration = len(native) / 44100
                    peak, peak16 = float(np.max(np.abs(native))), float(np.max(np.abs(resampled)))
                    rms = float(np.sqrt(np.mean(native.astype(np.float64) ** 2)))
                    silent = float(np.mean(np.abs(native) < 1e-4))
                    hashes = {}
                    for rate, wave in ((44100, native), (16000, resampled)):
                        filename = row["audio_basename"] + f"-{rate}.wav"
                        path = work / filename
                        sf.write(path, wave, rate, subtype="FLOAT")
                        decoded, sample_rate = sf.read(path, dtype="float32")
                        assert sample_rate == rate and decoded.ndim == 1 and np.array_equal(decoded, wave)
                        hashes[filename] = sha(path)
                        archive.write(path, filename)
                        path.unlink()
                    numeric_ok = bool(0.25 <= duration <= 30 and peak < 1 and peak16 < 1
                                      and rms > 1e-4 and silent < 0.98)
                    records.append({"assignment":row, "producer_sha256":producer_sha,
                        "audio_sha256":hashes, "duration_seconds":duration,
                        "native_peak":peak, "resampled_peak":peak16, "rms":rms,
                        "near_zero_fraction":silent, "numeric_qc_pass":numeric_ok,
                        "generation_seconds":time.perf_counter()-clip_started,
                        "human_listening_pass":None, "reference_fidelity_verified":False})
                    print(f"Generated {start+len(records)}/34 | {row['voice_id']} | QC: {numeric_ok}", flush=True)
            (folder / "records.jsonl").write_bytes(b"".join(encoded(r) for r in records))
            seal(folder)
            check_records(folder, batch, producer_sha)
            sync(folder, a); sync(folder, b)
            print("Batch", name, ": both copies SHA-256 PASS", flush=True)
        all_records.extend(records)
        shard_hashes[name] = verify(a)
    assert len(all_records) == 34
    summary = {"stage":"melo_preselected_review_synthesis_not_asr_evaluation",
        "run_id":run_id, "plan_manifest_sha256":PLAN_SHA, "producer_sha256":producer_sha,
        "clips":34, "resumed_clips":resumed, "elapsed_seconds":time.perf_counter()-started,
        "numerical_qc_pass":sum(r["numeric_qc_pass"] for r in all_records),
        "numerical_qc_failed_ids":[r["assignment"]["request_id"] for r in all_records if not r["numeric_qc_pass"]],
        "batch_manifests":shard_hashes, "human_listening_complete":False,
        "full_200_sample_human_review_complete":False, "asr_evaluation_performed":False,
        "training_ready":False}
    completed = work / "completed"
    completed.mkdir()
    (completed / "summary.json").write_bytes(encoded(summary))
    (completed / "review_records.jsonl").write_bytes(b"".join(encoded(r) for r in all_records))
    seal(completed)
    receipt = "completion-" + uuid.uuid4().hex[:12]
    sync(completed, left / "receipts" / receipt)
    sync(completed, right / "receipts" / receipt)
    result = {"project_root":str(left), "personal_root":str(right), "receipt":receipt, "summary":summary}
    Path(config["result_path"]).write_bytes(encoded(result))
    print(json.dumps(result, indent=2), flush=True)


def launch(runtime, plan, project, personal, source_bytes):
    plan = Path(plan)
    assert verify(plan) == PLAN_SHA
    assert Path(runtime["python"]).is_file(), "Restore the Melo environment first."
    work = Path(tempfile.mkdtemp(prefix="melo-review-34-"))
    script = work / "worker.py"
    script.write_bytes(source_bytes)
    config_path = work / "config.json"
    result_path = work / "result.json"
    config = {"runtime":runtime, "plan":str(plan), "project":str(project),
        "personal":str(personal), "work":str(work), "result_path":str(result_path)}
    config_path.write_bytes(encoded(config))
    child_env = {**os.environ, **runtime["env"], "PYTHONUNBUFFERED":"1"}
    log_path = work / "generation.log"
    with log_path.open("w") as log:
        process = subprocess.Popen([runtime["python"], str(script), "--worker", str(config_path)],
            env=child_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace", bufsize=1)
        for line in process.stdout:
            log.write(line); log.flush(); print(line, end="", flush=True)
        code = process.wait()
    if code:
        failure = work / "failure"
        failure.mkdir()
        (failure / "generation.log").write_bytes(log_path.read_bytes())
        (failure / "failure.json").write_bytes(encoded({
            "return_code":code, "completed_batches_preserved":True,
            "plan_manifest_sha256":PLAN_SHA}))
        seal(failure)
        name = "desktop-melo-review-failure-" + uuid.uuid4().hex[:12]
        for destination in (Path(project) / "02-experiments/asr" / name,
                            Path(personal) / "experiments/asr" / name):
            sync(failure, destination)
            print("Failure diagnostics saved:", destination)
        raise RuntimeError(f"Melo synthesis stopped; completed batches preserved. Log: {log_path}")
    return json.loads(result_path.read_text())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2])
    else:
        MELO_REVIEW_RESULT = launch(MELO_RUNTIME, SYNTHESIS_PLAN_ROOT, PROJECT, PERSONAL, RUNNER_BYTES)


