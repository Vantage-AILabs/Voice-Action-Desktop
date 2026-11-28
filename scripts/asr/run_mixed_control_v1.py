"""Run a bounded segment of the frozen mixed-source lambda-zero control."""
import argparse
from collections import Counter
from hashlib import file_digest, sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import random
import shutil
import tempfile
from time import perf_counter
from zipfile import ZipFile

PLAN = "5ad4ce0ca6fcfd681711e0549147705ef684a1341e8e209bf0775cafb272c37b"
CACHE = "880c2af7a3baa28cc0a4192338b12baa310b2dcb03bdc460a30bbcffa9c3d723"
REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
MODEL = "openai/whisper-large-v3-turbo"
BATCH = 16


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def publish(source, target, checksum):
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            pending = Path(handle.name)
        try:
            shutil.copyfile(source, pending)
            verify(pending, checksum)
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
    verify(target, checksum)


def last_checkpoint(roots):
    names = {p.name for root in roots for p in root.glob("step-????.pt")}
    if not names:
        if any(list(root.glob("step-????.sha256")) for root in roots):
            raise ValueError("Checkpoint publication was interrupted before saving state")
        return None
    name = max(names)
    files = [root / name for root in roots]
    receipts = [path.with_suffix(".sha256") for path in files]
    checksums = {p.read_text().strip() for p in receipts if p.is_file()}
    if len(checksums) != 1:
        raise ValueError("Checkpoint receipts missing or disagree")
    checksum = checksums.pop()
    source = next(path for path in files if path.is_file())
    verify(source, checksum)
    source_receipt = next(path for path in receipts if path.is_file())
    for path, receipt in zip(files, receipts):
        publish(source_receipt, receipt, digest(source_receipt))
        publish(source, path, checksum)
    return files[0]


def run(stop_at, mode):
    import numpy as np
    import soundfile as sf
    from scipy.signal import fftconvolve
    import torch
    import torch.nn.functional as F
    from peft import (LoraConfig, get_peft_model, get_peft_model_state_dict,
                      set_peft_model_state_dict)
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA runtime is required")
    drive = Path("/content/drive/MyDrive")
    folders = (
        drive / "Whisper-Powered-Voice-to-Action-Desktop-Assistant" / "02-experiments/asr",
        drive / "Voice-Assistant-Personal-Backups" / "experiments/asr",
    )
    roots = [folder / "mixed-control-seed17-5ad4ce0ca6fc" for folder in folders]
    for root in roots:
        root.mkdir(exist_ok=True)
    saved = last_checkpoint(roots)
    if (mode == "resume") != (saved is not None):
        raise ValueError("Use fresh only without checkpoints and resume only with checkpoints")

    plan_file = folders[0] / f"mixed-control-seed17-plan-{PLAN[:12]}.json"
    verify(plan_file, PLAN)
    plan = json.loads(plan_file.read_text())
    schedule = plan["schedule"]
    if len(schedule) != 24000 or plan["model_revision"] != REVISION:
        raise ValueError("Unexpected frozen plan")
    cache_name = f"mixed-control-seed17-audio-{CACHE[:12]}.zip"
    cache_path = Path("/content") / cache_name
    started = perf_counter()
    publish(folders[0] / cache_name, cache_path, CACHE)
    print(f"Local audio cache ready in {perf_counter()-started:.2f}s", flush=True)

    env = {name: version(name) for name in
           ("torch", "transformers", "peft", "accelerate", "numpy", "scipy", "soundfile")}
    identity = {"plan": PLAN, "cache": CACHE, "revision": REVISION,
                "runner": digest(Path(__file__)), "environment": env,
                "gpu": torch.cuda.get_device_name(0)}
    state = torch.load(saved, map_location="cpu", weights_only=True) if saved else None
    updates = state["updates"] if state else 0
    if state and (state["identity"] != identity or state["next_example"] != updates * BATCH
                  or saved.name != f"step-{updates:04d}.pt"):
        raise ValueError("Checkpoint identity or sampler position mismatch")
    if not updates < stop_at <= 250:
        raise ValueError(f"Stop target must be in {updates + 1}..250 (validation gate)")

    random.seed(17)
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)
    started = perf_counter()
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    processor.tokenizer.set_prefix_tokens(language="en", task="transcribe", predict_timestamps=False)
    base = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float16
    ).to("cuda")
    model = get_peft_model(base, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"], bias="none",
    )).train()
    history = state["history"] if state else []
    if len(history) != updates:
        raise ValueError("Checkpoint history length mismatch")
    trainable = [p for p in model.parameters() if p.requires_grad]
    if sum(p.numel() for p in trainable) != 1638400 or any(
        p.dtype != torch.float32 for p in trainable
    ):
        raise ValueError("Unexpected adapter parameters")
    optimizer = torch.optim.AdamW(trainable, lr=0.0001, weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    if state:
        set_peft_model_state_dict(model, state["adapter"])
        actual = get_peft_model_state_dict(model)
        if actual.keys() != state["adapter"].keys() or any(
            not torch.equal(value.detach().cpu(), state["adapter"][key])
            for key, value in actual.items()
        ):
            raise ValueError("Adapter readback mismatch")
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        random.setstate(state["python_rng"])
        print("Restored checkpoint; next update:", updates + 1, flush=True)

    torch.cuda.synchronize()
    print(f"Model initialization and restore: {perf_counter()-started:.2f}s", flush=True)
    torch.cuda.reset_peak_memory_stats()

    def save(step):
        state = {
            "identity": identity, "updates": step, "next_example": step * BATCH,
            "adapter": {k: v.detach().cpu() for k, v in get_peft_model_state_dict(model).items()},
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
            "python_rng": random.getstate(), "history": history,
        }
        with tempfile.TemporaryDirectory(dir="/content") as temp:
            path = Path(temp) / f"step-{step:04d}.pt"
            torch.save(state, path)
            checksum = digest(path)
            receipt = path.with_suffix(".sha256")
            receipt.write_text(checksum + "\n")
            for root in roots:
                publish(receipt, root / receipt.name, digest(receipt))
                publish(path, root / path.name, checksum)
        print("Checkpoint verified in both Drive copies:", step, checksum, flush=True)

    with ZipFile(cache_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest["plan_sha256"] != PLAN:
            raise ValueError("Cache does not match plan")
        index = manifest["index"]

        def audio(kind, key):
            item = index[kind][key]
            payload = archive.read(item["member"])
            if sha256(payload).hexdigest() != item["sha256"]:
                raise ValueError(f"Invalid cached audio: {key}")
            wave, rate = sf.read(BytesIO(payload), dtype="float32")
            if rate != 16000 or wave.ndim != 1 or not wave.size or not np.isfinite(wave).all():
                raise ValueError(f"Invalid waveform: {key}")
            return wave

        def prepare(sample):
            kind, key = sample["source"], sample["id"]
            source = plan["sources"][kind][key]
            wave = audio(kind, key)
            if len(wave) > 480000 or len(wave) != source.get("frames", len(wave)):
                raise ValueError(f"Invalid sample length: {key}")
            recipe = sample.get("augmentation")
            if recipe:
                rir = audio("augmentation", recipe["rir"])
                delay = int(np.argmax(np.abs(rir)))
                wet = fftconvolve(wave, rir)[delay:delay+len(wave)]
                noise = audio("augmentation", recipe["noise"])
                if len(noise) < len(wet):
                    noise = np.tile(noise, (len(wet) + len(noise) - 1) // len(noise))
                offset = random.Random(recipe["offset_seed"]).randrange(len(noise)-len(wet)+1)
                noise = noise[offset:offset+len(wet)]
                signal_rms, noise_rms = (float(np.sqrt(np.mean(x.astype(np.float64)**2)))
                                         for x in (wet, noise))
                if min(signal_rms, noise_rms) <= 0:
                    raise ValueError(f"Silent augmentation component: {key}")
                wave = wet + noise * (signal_rms / noise_rms * 10 ** (-recipe["snr_db"] / 20))
                peak = float(np.max(np.abs(wave)))
                if not np.isfinite(peak) or peak <= 0:
                    raise ValueError(f"Invalid augmented waveform: {key}")
                wave *= min(1.0, 0.98 / peak)

            ids = source.get("label_ids")
            if kind == "librispeech":
                encoded = processor.tokenizer(source["reference"].lower()).input_ids
                if encoded[0] != 50258:
                    raise ValueError(f"Invalid LibriSpeech decoder start: {key}")
                ids = encoded[1:]
            if not 4 <= len(ids) <= 448 or ids[:3] != [50259, 50360, 50364] or ids[-1] != 50257:
                raise ValueError(f"Invalid target tokens: {key}")
            return wave, ids

        for step in range(updates, stop_at):
            entries = schedule[step*BATCH:(step+1)*BATCH]
            started = perf_counter()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for offset in range(0, BATCH, 2):
                waves, targets = zip(*(prepare(item) for item in entries[offset:offset+2]))
                features = processor(list(waves), sampling_rate=16000, return_tensors="pt",
                                     return_attention_mask=True)
                labels = torch.full((2, max(map(len, targets))), -100, device="cuda", dtype=torch.long)
                for row, ids in enumerate(targets):
                    labels[row, :len(ids)] = torch.tensor(ids, device="cuda")
                decoder = torch.full_like(labels, 50257)
                decoder[:, 0] = 50258
                decoder[:, 1:] = labels[:, :-1].masked_fill(labels[:, :-1] == -100, 50257)

                with torch.autocast("cuda", dtype=torch.float16):
                    logits = model(
                        input_features=features.input_features.to("cuda", dtype=torch.float16),
                        attention_mask=features.attention_mask.to("cuda"),
                        decoder_input_ids=decoder, use_cache=False,
                    ).logits
                    tokens = F.cross_entropy(logits.transpose(1, 2), labels,
                                             ignore_index=-100, reduction="none")
                    loss = (tokens.sum(dim=1) / labels.ne(-100).sum(dim=1)).mean()
                if not torch.isfinite(loss).item():
                    raise ValueError("Nonfinite loss")
                scaler.scale(loss / 8).backward()
                losses.append(float(loss.detach()))

            scaler.unscale_(optimizer)
            if any(p.grad is None for p in trainable):
                raise ValueError("Missing adapter gradient")
            norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True))
            if norm <= 0:
                raise ValueError("Zero adapter gradient norm")
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            if len(optimizer.state) != len(trainable) or any(
                int(value["step"].item()) != step+1 for value in optimizer.state.values()
            ):
                raise ValueError("Optimizer update counter mismatch")
            metrics = {
                "update": step+1, "next_example": (step+1)*BATCH,
                "first_sample": entries[0]["id"], "sources": dict(Counter(e["source"] for e in entries)),
                "loss": sum(losses)/len(losses), "grad_norm": norm,
                "seconds": round(perf_counter()-started, 3),
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated()/1024**3, 3),
            }
            history.append(metrics)
            print(json.dumps(metrics), flush=True)
            if (step+1) % 250 == 0 or step+1 == stop_at:
                save(step+1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fresh", "resume"])
    parser.add_argument("--stop-at", type=int, required=True)
    args = parser.parse_args()
    run(args.stop_at, args.mode)
