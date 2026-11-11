"""Create an additive, auditable gain overlay for a FLOAT resample overshoot."""
import argparse
import copy
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

REQUEST_ID = "desktop-candidate:upstream_fit:open_app:0051"
SOURCE_PRODUCER = "69b583fe6bfac2ebaa79ca567e09bf4b9bcc632fcc53a8630042d633dd0c1758"


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(4194304), b""):
            result.update(block)
    return result.hexdigest()


def encoded(data):
    return (json.dumps(data, sort_keys=True, ensure_ascii=False) + "\n").encode()


def verify(folder):
    folder = Path(folder)
    for name, evidence in json.loads((folder / "manifest.json").read_text()).items():
        assert Path(name).name == name
        path = folder / name
        assert path.stat().st_size == evidence["bytes"] and sha(path) == evidence["sha256"], name


def repair(receipt, batch, output):
    import numpy as np
    import soundfile as sf
    receipt, batch, output = map(Path, (receipt, batch, output))
    verify(receipt)
    summary = json.loads((receipt / "summary.json").read_text())
    assert summary["producer_sha256"] == SOURCE_PRODUCER
    assert summary["clips"] == 10000 and summary["numerical_qc_pass"] == 9999
    assert summary["numerical_qc_failed_ids"] == [REQUEST_ID]
    assert sha(batch / "manifest.json") == summary["batch_manifests"]["batch-0204"]
    verify(batch)
    records = [json.loads(line) for line in (batch / "records.jsonl").read_text().splitlines()]
    matches = [r for r in records if r["assignment"]["request_id"] == REQUEST_ID]
    assert len(matches) == 1
    source = matches[0]
    assert source["producer_sha256"] == SOURCE_PRODUCER and not source["numeric_qc_pass"]
    assert source["storage_subtype"] == "FLOAT" and source["native_peak"] < 1
    assert 0.25 <= source["duration_seconds"] <= 30
    assert source["rms"] > 1e-4 and source["near_zero_fraction"] < 0.98
    filename, expected = next(iter(source["audio_sha256"].items()))
    with zipfile.ZipFile(batch / "audio.zip") as archive:
        raw = archive.read(filename)
    assert hashlib.sha256(raw).hexdigest() == expected
    wave, rate = sf.read(io.BytesIO(raw), dtype="float32")
    assert rate == 16000 and wave.ndim == 1 and len(wave) == source["sample_count"]
    assert np.isfinite(wave).all()
    assert hashlib.sha256(wave.tobytes()).hexdigest() == source["resampled_float32_sha256"]
    original_peak = float(np.max(np.abs(wave)))
    assert original_peak == source["resampled_peak"] and original_peak >= 1
    gain = 0.98 / original_peak
    adjusted = (wave * gain).astype(np.float32)
    assert 0 < gain < 1 and np.isfinite(adjusted).all() and np.abs(adjusted).max() < 1
    output.mkdir(parents=True, exist_ok=False)
    new_name = source["assignment"]["audio_basename"] + ".flac"
    sf.write(output / new_name, adjusted, 16000, subtype="PCM_24")
    decoded, new_rate = sf.read(output / new_name, dtype="float32")
    assert new_rate == rate and decoded.shape == wave.shape
    error = float(np.max(np.abs(decoded - adjusted)))
    assert error <= 2**-23 + 1e-12
    rms = float(np.sqrt(np.mean(decoded.astype(np.float64)**2)))
    near_zero = float(np.mean(np.abs(decoded) < 1e-4))
    peak = float(np.max(np.abs(decoded)))
    assert 0.25 <= len(decoded)/rate <= 30 and peak < 1 and rms > 1e-4 and near_zero < 0.98
    corrected = copy.deepcopy(source)
    corrected.update(audio_sha256={new_name:sha(output / new_name)}, storage_subtype="PCM_24",
        max_storage_quantization_error=error, resampled_float32_sha256=hashlib.sha256(adjusted.tobytes()).hexdigest(),
        resampled_peak=peak, rms=rms, near_zero_fraction=near_zero, numeric_qc_pass=True,
        qc_metric_basis="canonical_16k_after_gain_and_storage",
        postprocessing={"policy":"resample_overshoot_gain_v1", "gain":gain,
            "gain_db":20*math.log10(gain), "target_peak":0.98,
            "source_audio_sha256":expected, "source_record":source,
            "helper_sha256":sha(__file__)})
    assert corrected["assignment"] == source["assignment"]
    (output / "overlay.jsonl").write_bytes(encoded(corrected))
    report = {"stage":"single_resample_overshoot_additive_audio_overlay",
        "source_run_id":summary["run_id"], "source_producer_sha256":SOURCE_PRODUCER,
        "source_batch":"batch-0204", "source_batch_manifest_sha256":sha(batch / "manifest.json"),
        "source_completion_manifest_sha256":sha(receipt / "manifest.json"),
        "request_id":REQUEST_ID, "original_peak":original_peak, "corrected_peak":peak,
        "gain":gain, "gain_db":20*math.log10(gain), "sample_count_unchanged":True,
        "reference_and_assignment_unchanged":True, "resynthesis_performed":False,
        "original_files_modified":False, "raw_numeric_pass":9999,
        "numeric_pass_with_this_overlay":10000, "failed_ids_after_overlay":[],
        "human_listening_complete":False, "semantic_family_independence_certified":False,
        "training_ready":False, "loader_must_apply_overlay":True,
        "helper_sha256":sha(__file__), "numpy_version":np.__version__,
        "soundfile_version":sf.__version__, "libsndfile_version":sf.__libsndfile_version__}
    (output / "repair.json").write_bytes(encoded(report))
    manifest = {p.name:{"bytes":p.stat().st_size,"sha256":sha(p)} for p in sorted(output.iterdir())}
    (output / "manifest.json").write_bytes(encoded(manifest))
    verify(output)
    print(json.dumps(report, indent=2))
    print("Overlay package manifest SHA-256:", sha(output / "manifest.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--batch", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    repair(args.receipt, args.batch, args.output)
