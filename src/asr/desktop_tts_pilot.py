"""Eight upstream-fit-only diagnostic clips. Run in a dedicated TTS subprocess."""
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = "hexgrad/Kokoro-82M"
REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"
MODEL_SHA = "496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4"
VOICE_SHA = "0ab5709b8ffab19bfd849cd11d98f75b60af7733253ad0d67b12382a102cb4ff"


def main(config_path):
    os.environ["USE_TF"] = "0"
    os.environ["USE_FLAX"] = "0"
    import importlib.metadata
    import random
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from huggingface_hub import hf_hub_download
    from kokoro import KModel, KPipeline
    config = json.loads(Path(config_path).read_text())
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=False)
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    # CPU avoids dependency on Colab's current accelerator allocation.
    torch.set_num_threads(2)
    paths = {name: Path(hf_hub_download(REPO, name, revision=REVISION))
             for name in ("config.json", "kokoro-v1_0.pth", "voices/af_heart.pt")}
    file_sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert file_sha(paths["kokoro-v1_0.pth"]) == MODEL_SHA
    assert file_sha(paths["voices/af_heart.pt"]) == VOICE_SHA
    model = KModel(repo_id=REPO, config=str(paths["config.json"]),
                   model=str(paths["kokoro-v1_0.pth"])).to("cpu").eval()
    pipeline = KPipeline(lang_code="a", repo_id=REPO, model=model, device="cpu")
    # Explicit local tensor prevents an unpinned lazy voice download.
    voice = torch.load(paths["voices/af_heart.pt"], map_location="cpu", weights_only=True)
    rows = config["rows"]
    assert len(rows) == 8 and len({r["intent"] for r in rows}) == 8
    assert all(r["partition"] == "upstream_fit" for r in rows)
    records = []
    for index, row in enumerate(rows):
        chunks = list(pipeline(row["reference_text"], voice=voice, speed=1.0, split_pattern=None))
        if not chunks or any(c.audio is None or not c.phonemes or len(c.phonemes) > 500 for c in chunks):
            raise ValueError("Missing audio/phonemes or excessive phoneme length")
        samples = np.concatenate([c.audio.detach().cpu().numpy().reshape(-1) for c in chunks]).astype(np.float32)
        if not len(samples) or not np.isfinite(samples).all():
            raise ValueError("Empty or nonfinite waveform")
        peak = float(np.max(np.abs(samples)))
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
        silent_fraction = float(np.mean(np.abs(samples) < 1e-4))
        duration = len(samples) / 24000
        numeric_ok = 0.25 <= duration <= 30 and 1e-4 < rms and peak < 1 and silent_fraction < 0.98
        name = f"{index:02d}-{row['intent'].lower()}"
        # FLOAT preserves raw values for diagnosis, without clipping/normalizing.
        sf.write(output / (name + "-24k.wav"), samples, 24000, subtype="FLOAT")
        resampled = resample_poly(samples, 2, 3).astype(np.float32)
        sf.write(output / (name + "-16k.wav"), resampled, 16000, subtype="FLOAT")
        saved, rate = sf.read(output / (name + "-16k.wav"), dtype="float32")
        assert rate == 16000 and saved.ndim == 1 and np.isfinite(saved).all()
        resampled_peak = float(np.max(np.abs(saved)))
        numeric_ok = numeric_ok and resampled_peak < 1
        entry = {"request_id": row["request_id"], "partition": row["partition"],
                 "intent": row["intent"], "reference_text": row["reference_text"],
                 "native_audio": name + "-24k.wav", "audio_16k": name + "-16k.wav",
                 "duration_seconds": duration, "peak": peak, "rms": rms,
                 "near_zero_fraction": silent_fraction, "numeric_qc_pass": numeric_ok,
                 "resampled_peak": resampled_peak,
                 "g2p_graphemes": [c.graphemes for c in chunks],
                 "phonemes": [c.phonemes for c in chunks],
                 "human_listening_pass": None, "reference_fidelity_verified": False}
        records.append(entry)
        print(f"Clip {index + 1}/8 | {row['intent']} | {duration:.2f}s | numeric QC: {numeric_ok}", flush=True)
    report = {"stage": "kokoro_eight_clip_technical_pilot_not_training_data",
              "model": REPO, "revision": REVISION, "voice": "af_heart",
              "speed": 1.0, "native_sample_rate": 24000, "asr_sample_rate": 16000,
              "device": "cpu", "seed": 17,
              "source_hashes": {k: file_sha(v) for k, v in paths.items()},
              "versions": {k: importlib.metadata.version(k) for k in
                           ("torch", "kokoro", "misaki", "transformers", "soundfile", "numpy", "scipy", "spacy")},
              "all_numeric_qc_pass": all(r["numeric_qc_pass"] for r in records),
              "human_listening_complete": False, "final_test_clips": 0,
              "training_ready": False, "records": records}
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    # Retain a complete resolved package inventory alongside synthesis evidence.
    import subprocess
    (output / "pip-freeze.txt").write_bytes(subprocess.check_output([sys.executable, "-m", "pip", "freeze"]))


if __name__ == "__main__":
    main(sys.argv[1])
