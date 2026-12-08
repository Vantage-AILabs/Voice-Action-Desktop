"""Bounded SLURP-only lambda-zero control; separate from the mixed-source study.

Heavy dependencies are imported only when a GPU operation is requested.
The notebook embeds this file so private-GitHub credentials are unnecessary.
"""
from pathlib import Path
import hashlib
import json
import random
import shutil
import tarfile
import tempfile
import uuid
from datetime import datetime, timezone

MODEL_ID = "openai/whisper-large-v3-turbo"
BASE_REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
SOURCE_REVISION = "8eb16545762be97ace75334109d73824217311f1"
ARCHIVE_SHA256 = "7f8fdd5e58960d22d2d0557612a407dd57bfa6188776f2d4fd47926a68b18dd5"
PREP_ID = "slurp-lambda0-prep-20261028T180632Z-8e75c662"
PREP_MANIFEST_SHA256 = "a656144aa71a1b667539a1edb5802169baf492501256603a91cef7e1b316a2bf"
SETTINGS = dict(seed=17, optimizer_updates=20, microbatch=2,
                accumulation=8, learning_rate=1e-4, weight_decay=0.0,
                max_grad_norm=1.0, checkpoint_every=5, critical_lambda=0,
                scheduler="constant", augmentation="none_clean_only",
                scope="short_SLURP_only_control_not_full_study_or_benchmark")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)


def verify_manifest(root):
    root = Path(root).resolve()
    records = json.loads((root / "manifest.json").read_text())
    if not records:
        raise ValueError("Empty manifest")
    for relative, expected in records.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or Path(relative).is_absolute():
            raise ValueError(f"Invalid manifest path: {relative}")
        if not path.is_file() or path.stat().st_size != expected["bytes"]:
            raise ValueError(f"Missing/size mismatch: {relative}")
        if sha256(path) != expected["sha256"]:
            raise ValueError(f"SHA256 mismatch: {relative}")
    return records


def make_manifest(root):
    return {p.relative_to(root).as_posix(): {"bytes": p.stat().st_size,
                                           "sha256": sha256(p)}
            for p in sorted(root.rglob("*")) if p.is_file() and p.name != "manifest.json"}


def load_preparation(project_root, personal_root):
    project_root, personal_root = Path(project_root), Path(personal_root)
    if not project_root.is_dir() or not personal_root.is_dir():
        raise FileNotFoundError("Mount the correct Drive account and project shortcut")
    source = project_root / "01-datasets/processed/v001" / PREP_ID
    local = Path(tempfile.mkdtemp(prefix="slurp-control-", dir="/content"))
    prep = local / "preparation"
    shutil.copytree(source, prep)
    if sha256(prep / "manifest.json") != PREP_MANIFEST_SHA256:
        raise ValueError("Unexpected preparation manifest")
    verify_manifest(prep)
    summary = json.loads((prep / "preparation.json").read_text())
    if (summary["model_id"] != MODEL_ID or summary["base_revision"] != BASE_REVISION or
            summary["source_revision"] != SOURCE_REVISION or
            summary["audio_archive_sha256"] != ARCHIVE_SHA256 or
            summary["critical_lambda"] != 0):
        raise ValueError("Preparation identity mismatch")
    def read_rows(name):
        with (prep / name).open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    labels = read_rows("labels.jsonl")
    rows = read_rows("train_candidates.jsonl")
    if len(rows) != 50310 or len(labels) != 11435:
        raise ValueError("Unexpected candidate/label counts")
    label_map = {row["slurp_id"]: row for row in labels}
    if len(label_map) != len(labels) or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate labels or sample IDs")
    for row in rows:
        if label_map[row["slurp_id"]]["reference_text"] != row["reference_text"]:
            raise ValueError("Candidate/label text mismatch")
        if row["sample_rate"] != 16000 or row["channels"] != 1:
            raise ValueError("Unexpected audio format")
    return dict(project=project_root, personal=personal_root, local=local,
                prep=prep, summary=summary, labels=label_map, rows=rows,
                prep_manifest_sha256=sha256(prep / "manifest.json"))


def load_model(context):
    import numpy as np
    import torch
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    from peft import LoraConfig, get_peft_model
    if not torch.cuda.is_available():
        raise RuntimeError("Select a Colab GPU runtime")
    random.seed(SETTINGS["seed"])
    np.random.seed(SETTINGS["seed"])
    torch.manual_seed(SETTINGS["seed"])
    torch.cuda.manual_seed_all(SETTINGS["seed"])
    processor = WhisperProcessor.from_pretrained(str(context["prep"] / "processor"))
    base = WhisperForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=BASE_REVISION, dtype=torch.float16,
        attn_implementation="sdpa", device_map=None)
    model = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"], bias="none", inference_mode=False),
        revision=BASE_REVISION)
    model.to("cuda")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    if sum(p.numel() for p in trainable) != 1638400:
        raise ValueError("Unexpected trainable parameter count")
    if any(p.dtype != torch.float32 for p in trainable):
        raise ValueError("Expected float32 adapters")
    context.update(model=model, processor=processor, trainable=trainable)
    print("Fresh pinned base + new rank-8 LoRA loaded; no pilot adapter reused", flush=True)


def per_example_loss(logits, labels):
    import torch.nn.functional as F
    valid = labels.ne(-100)
    if not valid.any(dim=1).all():
        raise ValueError("Empty target example")
    losses = F.cross_entropy(logits.float().transpose(1, 2), labels,
                             ignore_index=-100, reduction="none")
    return ((losses * valid).sum(dim=1) / valid.sum(dim=1)).mean()


def rng_state():
    import numpy as np
    import torch
    np_state = np.random.get_state()
    return dict(python=random.getstate(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all(),
                numpy=[np_state[0], np_state[1].tolist(), np_state[2], np_state[3], np_state[4]])


def restore_rng(state):
    import numpy as np
    import torch
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])
    n = state["numpy"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))


def checked_gradients(parameters):
    import torch
    if any(p.grad is None for p in parameters):
        raise ValueError("Missing adapter gradients")
    if any(not torch.isfinite(p.grad).all().item() for p in parameters):
        raise ValueError("Nonfinite adapter gradients")
    return sum(torch.count_nonzero(p.grad).item() > 0 for p in parameters)


def preflight(context):
    import numpy as np
    import torch
    from peft import get_peft_model_state_dict
    model, parameters = context["model"], context["trainable"]
    before = {k: v.detach().cpu().clone() for k, v in
              get_peft_model_state_dict(model, save_embedding_layers=False).items()}
    state = rng_state()
    optimizer = torch.optim.AdamW(parameters, lr=SETTINGS["learning_rate"], weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    torch.cuda.reset_peak_memory_stats()
    try:
        with np.load(context["prep"] / "checked_batch.npz", allow_pickle=False) as data:
            features = torch.from_numpy(data["input_features"]).to("cuda", dtype=torch.float16)
            mask = torch.from_numpy(data["attention_mask"]).to("cuda")
            labels = torch.from_numpy(data["labels"]).to("cuda")
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            output = model(input_features=features, attention_mask=mask,
                           labels=labels, use_cache=False)
            loss = per_example_loss(output.logits, labels)
        if not torch.isfinite(loss).item():
            raise ValueError("Nonfinite preflight loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nonzero = checked_gradients(parameters)
        if nonzero == 0:
            raise ValueError("All adapter gradients are zero")
        after = get_peft_model_state_dict(model, save_embedding_layers=False)
        if any(not torch.equal(value, after[key].detach().cpu()) for key, value in before.items()):
            raise ValueError("Preflight changed adapter weights")
        report = dict(stage="real_SLURP_batch_forward_backward_no_optimizer_step",
            prep_id=PREP_ID, prep_manifest_sha256=context["prep_manifest_sha256"],
            base_revision=BASE_REVISION, loss=float(loss.detach().cpu()),
            nonzero_gradient_tensors=nonzero, missing_gradients=0, nonfinite_gradients=0,
            adapter_weights_unchanged=True, optimizer_updates=0,
            gpu=torch.cuda.get_device_name(0),
            peak_allocated_GiB=torch.cuda.max_memory_allocated() / 1024**3,
            torch_version=str(torch.__version__), critical_lambda=0)
    finally:
        optimizer.zero_grad(set_to_none=True)
        restore_rng(state)
    context["preflight"] = report
    name = "preflight-" + uuid.uuid4().hex[:8] + ".json"
    for base in [context["project"] / "02-experiments/asr/slurp-control-preflight",
                 context["personal"] / "experiments/asr/slurp-control-preflight"]:
        base.mkdir(parents=True, exist_ok=True)
        write_json(base / name, report)
        if json.loads((base / name).read_text()) != report:
            raise ValueError("Preflight report readback mismatch")
        print("Saved and checked:", base / name, flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


def stage_audio(context):
    source = context["project"] / "01-datasets/raw/v001/slurp-audio-4274930/slurp_real.tar.gz"
    existing = Path("/content/slurp-downloads/slurp_real.tar.gz")
    archive = existing if existing.is_file() else context["local"] / "slurp_real.tar.gz"
    if not archive.exists():
        print("Restoring source archive from Drive", flush=True)
        shutil.copyfile(source, archive)
    if sha256(archive) != ARCHIVE_SHA256:
        raise ValueError("Archive checksum mismatch")
    extract_root = context["local"] / "audio"
    extract_root.mkdir(exist_ok=False)
    wanted = {r["audio_archive_relative_path"] for r in context["rows"]}
    found = set()
    with tarfile.open(archive, "r:gz") as stream:
        members = stream.getmembers()
        total = sum(m.size for m in members if m.name.removeprefix("./") in wanted)
        if shutil.disk_usage(extract_root).free < total + 1024**3:
            raise ValueError("Insufficient disk space")
        for member in members:
            name = member.name.removeprefix("./")
            if name not in wanted:
                continue
            target = (extract_root / name).resolve()
            if not member.isfile() or not target.is_relative_to(extract_root.resolve()):
                raise ValueError("Invalid audio archive entry")
            if name in found:
                raise ValueError("Duplicate archive path")
            stream.extract(member, path=extract_root, filter="data")
            found.add(name)
            if len(found) % 10000 == 0:
                print("Restored candidate audio:", len(found), flush=True)
    if found != wanted:
        raise ValueError(f"Missing candidate audio: {len(wanted - found)}")
    context["audio_root"] = extract_root
    print("Archive verified; candidate audio restored:", len(found), flush=True)


def collate(context, rows):
    import numpy as np
    import soundfile as sf
    import torch
    waves = []
    for row in rows:
        path = (context["audio_root"] / row["audio_archive_relative_path"]).resolve()
        if not path.is_relative_to(context["audio_root"].resolve()):
            raise ValueError("Invalid candidate audio path")
        wave, rate = sf.read(path, dtype="float32")
        if rate != 16000 or wave.ndim != 1 or len(wave) != row["frames"] or not np.isfinite(wave).all():
            raise ValueError("Audio format/frame mismatch")
        waves.append(wave)
    processor = context["processor"]
    features = processor.feature_extractor(waves, sampling_rate=16000, return_tensors="pt",
        return_attention_mask=True, padding="max_length", truncation=False)
    targets = processor.tokenizer.pad([
        {"input_ids": context["labels"][row["slurp_id"]]["label_ids"]} for row in rows],
        padding=True, return_attention_mask=True, return_tensors="pt")
    labels = targets["input_ids"].masked_fill(targets["attention_mask"].ne(1), -100)
    return dict(input_features=features.input_features.to("cuda", dtype=torch.float16),
                attention_mask=features.attention_mask.to("cuda"), labels=labels.to("cuda"))


def save_checkpoint(context, run_paths, updates, optimizer, scaler, schedule):
    import torch
    local = Path(tempfile.mkdtemp(prefix="checkpoint-", dir=str(context["local"])))
    context["model"].save_pretrained(local / "adapter", safe_serialization=True)
    state = dict(optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), rng=rng_state(),
                 optimizer_updates=updates, next_example=updates * 16, schedule=schedule)
    torch.save(state, local / "state.pt")
    write_json(local / "checkpoint.json", dict(optimizer_updates=updates,
        prep_manifest_sha256=context["prep_manifest_sha256"], base_revision=BASE_REVISION,
        settings=SETTINGS, runner_sha256=sha256(__file__)))
    write_json(local / "manifest.json", make_manifest(local))
    name = f"step-{updates:04d}-" + uuid.uuid4().hex[:8]
    for run in run_paths:
        pending = run / "checkpoints" / (name + ".incomplete")
        target = run / "checkpoints" / name
        pending.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(local, pending)
        verify_manifest(pending)
        pending.rename(target)
        print("Checkpoint copied and verified:", target, flush=True)


def run_control(context, resume_run=None):
    """Twenty fixed updates. Requires preflight; saves boundary-only recovery state."""
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    if "preflight" not in context or "audio_root" not in context:
        raise RuntimeError("Complete GPU preflight and audio staging first")
    if context.get("training_started"):
        raise RuntimeError("This model context already started training; reload a fresh context and resume explicitly")
    context["training_started"] = True
    rows = sorted(context["rows"], key=lambda row: row["sample_id"])
    schedule = random.Random(SETTINGS["seed"]).sample(range(len(rows)), 320)
    optimizer = torch.optim.AdamW(context["trainable"], lr=SETTINGS["learning_rate"], weight_decay=0)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    updates = 0
    if resume_run:
        shared = Path(resume_run).resolve()
        allowed = (context["project"] / "02-experiments/asr").resolve()
        if shared.parent != allowed:
            raise ValueError("Resume run must be inside the project ASR experiments folder")
        candidates = []
        for checkpoint in (shared / "checkpoints").glob("step-*"):
            if checkpoint.name.endswith(".incomplete"):
                continue
            verify_manifest(checkpoint)
            info = json.loads((checkpoint / "checkpoint.json").read_text())
            if (info["settings"] != SETTINGS or info["base_revision"] != BASE_REVISION or
                    info["prep_manifest_sha256"] != context["prep_manifest_sha256"] or
                    info["runner_sha256"] != sha256(__file__)):
                raise ValueError("Resume checkpoint identity/settings mismatch")
            candidates.append((info["optimizer_updates"], checkpoint))
        if not candidates:
            raise ValueError("No verified complete checkpoint")
        _, checkpoint = max(candidates, key=lambda item: (item[0], item[1].name))
        state = torch.load(checkpoint / "state.pt", map_location="cpu", weights_only=True)
        saved = load_file(str(checkpoint / "adapter/adapter_model.safetensors"), device="cpu")
        set_peft_model_state_dict(context["model"], saved)
        actual = get_peft_model_state_dict(context["model"], save_embedding_layers=False)
        if saved.keys() != actual.keys() or any(not torch.equal(v, actual[k].detach().cpu()) for k, v in saved.items()):
            raise ValueError("Restored adapter mismatch")
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        updates = state["optimizer_updates"]
        if not isinstance(updates, int) or not 0 <= updates <= SETTINGS["optimizer_updates"]:
            raise ValueError("Invalid optimizer update counter")
        if state["schedule"] != schedule or state["next_example"] != updates * 16:
            raise ValueError("Resume schedule/cursor mismatch")
        restore_rng(state["rng"])
        run_id = shared.name
        print("Resumed optimizer update:", updates, flush=True)
    else:
        run_id = "slurp-control-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
        shared = context["project"] / "02-experiments/asr" / run_id
    personal = context["personal"] / "experiments/asr" / run_id
    run_paths = [shared, personal]
    if not resume_run:
        import importlib.metadata as metadata
        run_config = dict(settings=SETTINGS, base_revision=BASE_REVISION, prep_id=PREP_ID,
            prep_manifest_sha256=context["prep_manifest_sha256"], runner_sha256=sha256(__file__),
            schedule_sample_ids=[rows[index]["sample_id"] for index in schedule],
            environment={name: metadata.version(name) for name in
                         ["torch", "transformers", "peft", "accelerate", "numpy", "soundfile"]})
        for path in run_paths:
            path.mkdir(parents=True, exist_ok=False)
            write_json(path / "run_config.json", run_config)
            shutil.copyfile(__file__, path / "slurp_control.py")
        save_checkpoint(context, run_paths, 0, optimizer, scaler, schedule)
    elif not personal.is_dir():
        raise ValueError("Personal run backup missing; inspect before resuming")
    print("Run folder:", shared, flush=True)
    attempt_id = uuid.uuid4().hex[:8]
    model = context["model"]
    model.train()
    for step in range(updates, SETTINGS["optimizer_updates"]):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for micro in range(SETTINGS["accumulation"]):
            start = step * 16 + micro * SETTINGS["microbatch"]
            batch = collate(context, [rows[i] for i in schedule[start:start + 2]])
            with torch.autocast("cuda", dtype=torch.float16):
                output = model(**batch, use_cache=False)
                loss = per_example_loss(output.logits, batch["labels"])
            if not torch.isfinite(loss).item():
                raise ValueError("Nonfinite training loss; resume only from a verified checkpoint")
            loss_sum += float(loss.detach().cpu())
            scaler.scale(loss / SETTINGS["accumulation"]).backward()
            del output, loss, batch
        scaler.unscale_(optimizer)
        checked_gradients(context["trainable"])
        norm = torch.nn.utils.clip_grad_norm_(context["trainable"], SETTINGS["max_grad_norm"])
        if not torch.isfinite(norm).item():
            raise ValueError("Nonfinite gradient norm")
        scaler.step(optimizer)
        scaler.update()
        updates = step + 1
        counters = [int(s["step"].item()) for s in optimizer.state.values() if "step" in s]
        if not counters or set(counters) != {updates}:
            raise ValueError("Optimizer step counter mismatch")
        if any(not torch.isfinite(p).all().item() for p in context["trainable"]):
            raise ValueError("Nonfinite adapter weights")
        event = dict(attempt_id=attempt_id, optimizer_updates=updates, loss=loss_sum / SETTINGS["accumulation"],
                     grad_norm_before_clipping=float(norm.detach().cpu()))
        for path in run_paths:
            with (path / "progress.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event) + "\n")
        print(json.dumps(event), flush=True)
        if updates % SETTINGS["checkpoint_every"] == 0:
            optimizer.zero_grad(set_to_none=True)
            save_checkpoint(context, run_paths, updates, optimizer, scaler, schedule)
    result = dict(stage="short_SLURP_control_completed_not_benchmark", optimizer_updates=updates,
                  run_id=run_id, critical_lambda=0, project_training_complete=False)
    for path in run_paths:
        write_json(path / ("completed-" + uuid.uuid4().hex[:8] + ".json"), result)
    print(json.dumps(result, indent=2), flush=True)
    return shared
