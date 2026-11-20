"""Train BOTH Verifier heads on SHA-locked synthetic oracle examples.

No synthetic row represents a real user's original intention or OS postcondition.
No model's real output is manufactured here. This command fits a research-only
DistilBERT dual-head checkpoint from a pre-existing local verifier base, with
Q_sem and Q_task conditional on synthetic virtual inventory/proposal labels.

Run only when the GPU is free (or explicitly --device cpu):
  python -m scripts.v3_verifier_synthetic_train \
    --data artifacts/local/v3/verifier/data-v1 \
    --out artifacts/local/v3/verifier/dualhead-v1 \
    --epochs 4 --batch-size 16 --device cuda

It does NOT edit base releases, production settings, calibration, or executor.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import exp, isfinite
from pathlib import Path
from statistics import mean

from scripts.v3_stage4_full import _private_target
from src.verifier.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION

SPLITS = ("verifier_fit", "verifier_reserve", "model_select",
          "temperature_calibration", "policy_tuning", "final_test")


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_data(directory: Path):
    """Validate full write-once source manifest and labels before GPU load."""
    directory = Path(directory)
    manifest = json.loads((directory / "MANIFEST.json").read_text(encoding="utf-8"))
    if (manifest.get("schema_version") != "v3-synthetic-dualhead-training-1"
            or manifest.get("training_scope") != "synthetic_proxy_only"
            or manifest.get("deployment_calibration_allowed") is not False
            or manifest.get("human_original_goals") != 0
            or manifest.get("feature_schema_version") != FEATURE_SCHEMA_VERSION
            or manifest.get("feature_order") != list(FEATURE_NAMES)):
        raise ValueError("Unsupported data provenance or feature schema")
    result = {}
    families = {}
    seen = set()
    for split in SPLITS:
        name = split + ".jsonl"
        info = manifest["files"][name]
        raw = (directory / name).read_bytes()
        if sha256(raw).hexdigest() != info["sha256"]:
            raise ValueError("Training data digest mismatch: " + name)
        rows = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
        if len(rows) != info["rows"]:
            raise ValueError("Training data count mismatch: " + name)
        for row in rows:
            key, family = row["case_id"], row["family_id"]
            if key in seen or families.setdefault(family, split) != split:
                raise ValueError("Duplicate case or family crossing train/holdout")
            seen.add(key)
            if (row.get("split") != split or row.get("human_reviewed") is not False
                    or row.get("calibration_eligible") is not False
                    or row.get("execution_authorized") is not False
                    or row.get("model_observation") is not False):
                raise ValueError("Mixed or mislabeled synthetic training source")
            if row.get("y_sem") not in (0, 1) or row.get("y_task") not in (0, 1, None):
                raise ValueError("Invalid sem/task masked labels")
            if len(row["features"]) != 2 * len(FEATURE_NAMES) or any(
                    type(f) not in (float, int) or not isfinite(f) for f in row["features"]):
                raise ValueError("Invalid numeric feature vector")
            if not row.get("observed_text") or not row.get("candidate_text"):
                raise ValueError("Model inputs missing")
        result[split] = rows
    if sum(map(len, result.values())) != manifest["training_candidate_rows"]:
        raise ValueError("Manifest total does not agree with split data")
    if not result["verifier_fit"] or not result["model_select"]:
        raise ValueError("Train / selection partitions must be nonempty")
    return manifest, result


def batchify(rows, tokenizer, *, batch_size: int, max_length: int, shuffle_seed=None):
    import random
    import torch
    order = list(range(len(rows)))
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(order)
    for start in range(0, len(order), batch_size):
        block = [rows[i] for i in order[start:start + batch_size]]
        encoded = tokenizer([x["observed_text"] for x in block],
                            [x["candidate_text"] for x in block],
                            padding=True, truncation=True, max_length=max_length,
                            return_tensors="pt")
        features = torch.tensor([x["features"] for x in block], dtype=torch.float32)
        y_sem = torch.tensor([x["y_sem"] for x in block], dtype=torch.float32)
        y_task = torch.tensor([float("nan") if x["y_task"] is None else x["y_task"]
                               for x in block], dtype=torch.float32)
        yield block, encoded, features, y_sem, y_task


def _head_metrics(labels, logits):
    if not labels:
        return {"count": 0, "positive": 0, "negative": 0, "bce": None,
                "brier": None, "accuracy_threshold_0_5": None}
    assert len(labels) == len(logits)
    probs = [1 / (1 + exp(-max(-40., min(40., x)))) for x in logits]
    bce = [max(0., x) - x * y + __import__("math").log1p(exp(-abs(x)))
           for y, x in zip(labels, logits)]
    return {"count": len(labels), "positive": sum(labels),
            "negative": len(labels) - sum(labels),
            "bce": mean(bce), "brier": mean((p - y) ** 2 for y, p in zip(labels, probs)),
            "accuracy_threshold_0_5": mean(int((p >= 0.5) == bool(y))
                                             for y, p in zip(labels, probs))}


def evaluate(model, tokenizer, rows, *, batch_size, max_length, device,
             include_scores=False):
    import torch
    model.eval()
    sem_labels, sem_logits, task_labels, task_logits = [], [], [], []
    outputs = []
    with torch.inference_mode():
        for source, encoded, features, y_sem, y_task in batchify(
                rows, tokenizer, batch_size=batch_size, max_length=max_length):
            sem, task = model(encoded["input_ids"].to(device),
                              encoded["attention_mask"].to(device),
                              features.to(device))
            sem_vals, task_vals = sem.cpu().tolist(), task.cpu().tolist()
            for row, sl, tl in zip(source, sem_vals, task_vals):
                sem_labels.append(row["y_sem"])
                sem_logits.append(sl)
                if row["y_task"] is not None:
                    task_labels.append(row["y_task"])
                    task_logits.append(tl)
                if include_scores:
                    outputs.append({
                        "case_id": row["case_id"], "family_id": row["family_id"],
                        "split": row["split"], "semantic_logit": sl,
                        "task_logit": tl, "synthetic_proxy_y_sem": row["y_sem"],
                        "synthetic_proxy_y_task": row["y_task"],
                        "q_sem": None, "q_task": None,
                        "calibration_eligible": False,
                        "live_execution_authorized": False,
                    })
    metrics = {"sem": _head_metrics(sem_labels, sem_logits),
               "task": _head_metrics(task_labels, task_logits)}
    return metrics, outputs


def train(*, data: Path, out: Path, base: Path, epochs=4,
          batch_size=16, max_length=192, lr=1e-4, device="cpu",
          seed=17, expected_base_sha=None, unfreeze_encoder=False):
    import torch
    from safetensors.torch import load_file, save_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from src.verifier.model import Verifier, masked_verifier_loss

    if epochs < 1 or batch_size < 1 or not (32 <= max_length <= 512) or not (0 < lr < 1):
        raise ValueError("Invalid optimizer, batch or length parameters")
    manifest, partitions = read_data(data)
    output = _private_target(out)
    if output.exists():
        raise FileExistsError("Research run is write-once; choose another folder")
    base = Path(base).expanduser().resolve(strict=True)
    weights = base / "model.safetensors"
    checksum = _digest(weights)
    if expected_base_sha is not None and checksum != expected_base_sha:
        raise ValueError("Requested base verifier checkpoint SHA does not match")
    if not (base / "encoder_config" / "config.json").is_file():
        raise ValueError("Base checkpoint missing encoder_config/config.json")
    if not (base / "tokenizer").is_dir():
        raise ValueError("Base checkpoint missing tokenizer directory")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Selected training device unavailable")
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(base / "tokenizer", local_files_only=True)
    config = AutoConfig.from_pretrained(base / "encoder_config", local_files_only=True)
    model = Verifier(AutoModel.from_config(config))
    model.load_state_dict(load_file(str(weights), device="cpu"), strict=True)
    model.to(device)
    model.encoder.requires_grad_(unfreeze_encoder)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr)
    output.mkdir(parents=True, exist_ok=False)
    run = {
        "schema_version": "v3-synthetic-dualhead-training-1",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "training_data_manifest_sha256": _digest(Path(data) / "MANIFEST.json"),
        "training_data_source_sha256": manifest["source_manifest_sha256"],
        "base_model_sha256": checksum,
        "base_model_has_been_modified": False,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "epochs": epochs, "batch_size": batch_size, "max_length": max_length,
        "seed": seed, "lr": lr, "device": device,
        "encoder_unfrozen": unfreeze_encoder,
        "selection_metric": "model_select_sem_bce_plus_task_bce",
        "train_split": "verifier_fit", "model_selection_split": "model_select",
        "deployment_calibration_allowed": False, "human_reviewed_y_task": 0,
        "task_head_scope": "synthetic_virtual_inventory_only",
        "live_q_task_eligible": False,
        "history": [],
    }
    (output / "RUN_INFO.json").write_text(
        json.dumps(run, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    best_loss = float("inf")
    best_epoch = None
    for epoch in range(1, epochs + 1):
        model.train()
        if not unfreeze_encoder:
            # Do not re-enable dropout inside the frozen text encoder.
            model.encoder.eval()
        counts = Counter()
        for _, encoded, features, y_sem, y_task in batchify(
                partitions["verifier_fit"], tokenizer, batch_size=batch_size,
                max_length=max_length, shuffle_seed=seed + epoch):
            optimizer.zero_grad(set_to_none=True)
            sem, task = model(encoded["input_ids"].to(device),
                              encoded["attention_mask"].to(device),
                              features.to(device))
            loss = masked_verifier_loss(sem, task, y_sem.to(device), y_task.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            counts["steps"] += 1
            counts["rows"] += len(y_sem)
        metrics, _ = evaluate(model, tokenizer, partitions["model_select"],
                              batch_size=batch_size, max_length=max_length, device=device)
        sem_bce, task_bce = metrics["sem"]["bce"], metrics["task"]["bce"]
        if sem_bce is None or task_bce is None:
            raise ValueError("Missing target class in model-selection split")
        score = sem_bce + task_bce
        run["history"].append({"epoch": epoch, "training_steps": counts["steps"],
                               "train_rows": counts["rows"], "selection": metrics,
                               "selection_objective": score})
        if score < best_loss:
            best_loss, best_epoch = score, epoch
            tensors = {key: value.detach().cpu().contiguous()
                       for key, value in model.state_dict().items()}
            save_file(tensors, str(output / "model.safetensors"))
        print(f"Epoch {epoch}/{epochs}: model_select_sem_bce={sem_bce:.5f}, "
              f"task_bce={task_bce:.5f}, best_epoch={best_epoch}", flush=True)
    model.load_state_dict(load_file(str(output / "model.safetensors"), device="cpu"), strict=True)
    model.to(device).eval()
    # Kept separate from model selection. A single frozen best checkpoint is
    # scored on the remaining partitions. They NEVER influence selection.
    results = {}
    for split in ("verifier_reserve", "temperature_calibration",
                  "policy_tuning", "final_test"):
        scores, rows = evaluate(model, tokenizer, partitions[split],
                                batch_size=batch_size, max_length=max_length,
                                device=device, include_scores=True)
        filename = split + "_raw_logits.jsonl"
        with (output / filename).open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        results[split] = {"metrics": scores, "raw_logits_file": filename,
                          "sha256": _digest(output / filename),
                          "family_count": len({x["family_id"] for x in partitions[split]})}
    # Keep trained release self-describing without copying a user base path into
    # shared manifests. Model weights and frozen tokenization are local-only.
    import shutil
    shutil.copytree(base / "tokenizer", output / "tokenizer")
    shutil.copytree(base / "encoder_config", output / "encoder_config")
    result = {**run, "completed_utc": datetime.now(timezone.utc).isoformat(),
              "best_epoch": best_epoch, "best_selection_objective": best_loss,
              "trained_model_sha256": _digest(output / "model.safetensors"),
              "holdout_and_auxiliary": results,
              "torch_version": torch.__version__,
              "experiment_complete": True,
              "real_user_calibrated": False, "deployed": False}
    with (output / "FINAL_REPORT.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", type=Path, help="Existing local Verifier base directory")
    parser.add_argument("--expected-base-sha", help="Optional pinned base model.safetensors SHA-256")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--unfreeze-encoder", action="store_true")
    args = parser.parse_args(argv)
    if args.base is None:
        from scripts.v3_stage4_collect import _config
        spec = (_config().get("models") or {}).get("verifier") or {}
        if not spec.get("path"):
            parser.error("Specify --base or save Verifier release in Model Lab")
        args.base = Path(spec["path"])
    result = train(data=args.data, out=args.out, base=args.base, epochs=args.epochs,
                   batch_size=args.batch_size, max_length=args.max_length,
                   lr=args.lr, device=args.device, seed=args.seed,
                   expected_base_sha=args.expected_base_sha,
                   unfreeze_encoder=args.unfreeze_encoder)
    print(json.dumps({"experiment_complete": result["experiment_complete"],
                      "best_epoch": result["best_epoch"],
                      "trained_model_sha256": result["trained_model_sha256"],
                      "evaluation": {k: v["metrics"] for k, v in result["holdout_and_auxiliary"].items()},
                      "production_task_head_validated": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
