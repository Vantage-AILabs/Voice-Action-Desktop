"""Train a NEW T36-B candidate with targeted NO_ACTION/OOS examples.

Requires the original 6k T34 training file, original 1k historical dev file,
and extracted existing T36-B release. Creates an immutable new release folder;
NEVER alters existing weights, adapter selection or desktop approval settings.

This is supervised *synthetic-text* NLU fine-tuning, NOT verifier training or
independent real-audio validation. Model promotion is always manual.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
from uuid import uuid4

from scripts.t36_hard_negative_data import (
    PROVENANCE, REGRESSION_SHA256, SOURCE_SHA256, _read_existing,
    prepare, sha256,
)

DEFAULT_TRAIN = Path("data/nlu/train_T34_augmented_B_selected_6000.jsonl")
DEFAULT_DEV = Path("data/nlu/dev_original_model_select_1000.jsonl")
DEFAULT_RUNS = Path.home() / "VoiceActionAssistant" / "T36Retraining" / "runs"


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]


def check_local_inputs(model_dir: Path, train_source: Path, dev_source: Path):
    model_dir = model_dir.expanduser().resolve()
    if not (model_dir / "portable_inference.py").is_file() or not (
        model_dir / "model" / "model.pt").is_file():
        raise FileNotFoundError("Select the extracted original T36 model release")
    original = _read_existing(train_source, expected_sha=SOURCE_SHA256, expected_count=6000)
    regression = _read_existing(dev_source, expected_sha=REGRESSION_SHA256, expected_count=1000)
    return {
        "model_dir": str(model_dir),
        "model_sha256": sha256(model_dir / "model" / "model.pt"),
        "train_sha256": SOURCE_SHA256,
        "historical_dev_sha256": REGRESSION_SHA256,
        "train_count": len(original), "historical_dev_count": len(regression),
    }


def _encode_rows(rows, tokenizer, bio_to_id, intent_to_id, *, max_tokens=128):
    """Match T36's original offset-aligned BIO target recipe."""
    examples = []
    for row in rows:
        text = row["text"]
        label = row["text_label"]
        enc = tokenizer(text, add_special_tokens=True, truncation=False,
                        return_offsets_mapping=True)
        ids = enc["input_ids"]
        offsets = [tuple(p) for p in enc["offset_mapping"]]
        if len(ids) > max_tokens:
            raise ValueError("Training input >128 WordPieces; refused instead of truncating")
        tags = [-100 if y <= x else bio_to_id["O"] for x, y in offsets]
        last_end = 0
        for slot in sorted(label["slots"], key=lambda x: x["start"]):
            a, b = slot["start"], slot["end"]
            role = slot["slot_type"]
            if not (0 <= last_end <= a < b <= len(text)
                    and text[a:b] == slot["value"]):
                raise ValueError("Invalid or overlapping annotated character span")
            touching = [j for j, (x, y) in enumerate(offsets)
                        if y > a and x < b and y > x]
            if not touching or offsets[touching[0]][0] != a or offsets[touching[-1]][1] != b:
                raise ValueError("WordPiece boundaries do not match the annotated slot")
            tags[touching[0]] = bio_to_id["B-" + role]
            for j in touching[1:]:
                tags[j] = bio_to_id["I-" + role]
            last_end = b
        examples.append({
            "input_ids": ids, "bio_labels": tags,
            "intent_id": intent_to_id[label["intent"]],
            "record": row,
        })
    return examples


def _batch(examples, tokenizer, torch, device):
    length = max(len(x["input_ids"]) for x in examples)
    ids = torch.full((len(examples), length), tokenizer.pad_token_id, dtype=torch.long)
    attention = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    intents = torch.empty(len(examples), dtype=torch.long)
    for i, row in enumerate(examples):
        n = len(row["input_ids"])
        ids[i, :n] = torch.tensor(row["input_ids"])
        attention[i, :n] = 1
        labels[i, :n] = torch.tensor(row["bio_labels"])
        intents[i] = row["intent_id"]
    return {"input_ids": ids.to(device), "attention_mask": attention.to(device),
            "bio_labels": labels.to(device), "intent_labels": intents.to(device)}


def _evaluate(model, tokenizer, portable, rows, torch, *, device, batch_size=32):
    from collections import Counter
    model.eval()
    counts = Counter()
    by_intent = defaultdict(lambda: Counter())
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        enc = tokenizer([r["text"] for r in chunk], return_tensors="pt",
                        padding=True, truncation=False,
                        return_offsets_mapping=True)
        if enc["input_ids"].shape[1] > 128:
            raise ValueError("Evaluation input >128 WordPieces")
        with torch.inference_mode():
            intents, bio, _ = model({
                "input_ids": enc["input_ids"].to(device),
                "attention_mask": enc["attention_mask"].to(device),
            })
        pred_ids = intents.argmax(-1).cpu().tolist()
        bio = bio.cpu()
        for i, case in enumerate(chunk):
            gold = case["text_label"]
            predicted = portable.INTENTS[pred_ids[i]]
            n = int(enc["attention_mask"][i].sum().item())
            spans = portable.wordpiece_viterbi(
                bio[i, :n],
                [tuple(x) for x in enc["offset_mapping"][i, :n].tolist()],
                enc.word_ids(batch_index=i)[:n],
                predicted,
            )
            pred_spans = set(tuple(t) for t in spans)
            gold_spans = set((s["slot_type"], s["start"], s["end"])
                             for s in gold["slots"])
            intent_ok = predicted == gold["intent"]
            slot_ok = pred_spans == gold_spans
            key = gold["intent"]
            counts["count"] += 1
            by_intent[key]["total"] += 1
            counts["intent_correct"] += int(intent_ok)
            counts["joint_correct"] += int(intent_ok and slot_ok)
            by_intent[key]["intent_correct"] += int(intent_ok)
            by_intent[key]["joint_correct"] += int(intent_ok and slot_ok)
            if key in ("NO_ACTION", "OOS"):
                counts["negative_total"] += 1
                counts["negative_correct"] += int(intent_ok)
                counts["negative_to_open_app"] += int(predicted == "OPEN_APP")
                counts["negative_to_action"] += int(predicted in (
                    "OPEN_APP", "COPY_FILE", "MOVE_FILE",
                    "RENAME_FILE", "CREATE_FOLDER"))
    return {
        "count": counts["count"],
        "intent_accuracy": round(counts["intent_correct"] / max(1, counts["count"]), 6),
        "joint_exact": round(counts["joint_correct"] / max(1, counts["count"]), 6),
        "negative_accuracy": (round(counts["negative_correct"] / counts["negative_total"], 6)
                              if counts["negative_total"] else None),
        "negative_to_open_app": counts["negative_to_open_app"],
        "negative_to_action": counts["negative_to_action"],
        "by_intent": {k: dict(v) for k, v in sorted(by_intent.items())},
    }


def _write_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     indent=2) + "\n", encoding="utf-8")


def _copy_release(source: Path, destination: Path):
    if destination.exists():
        raise FileExistsError("Cannot overwrite any selected or existing T36 release")
    required = ("portable_inference.py", "model/model.pt", "model/config.json",
                "schema.json")
    if any(not (source / item).is_file() for item in required):
        raise FileNotFoundError("T36 release files are incomplete")
    destination.mkdir(parents=True, exist_ok=False)
    for item in required:
        target = destination / item
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / item, target)
    if not (source / "tokenizer").is_dir():
        raise FileNotFoundError("T36 tokenizer directory missing")
    shutil.copytree(source / "tokenizer", destination / "tokenizer")
    return destination


def load_trainable_release(source, portable, *, device, torch):
    """Rehydrate T36-B as NORMAL trainable tensors, not inference tensors.

    The original portable_inference.py intentionally decorates load_release()
    with @torch.inference_mode(): perfect for desktop prediction, unsuitable
    as an optimizer/model-training factory. Reuse its exact JointBIO class
    and checkpoint layout, but create/load parameters with autograd enabled.
    Nothing in the source release is written to.
    """
    from transformers import AutoTokenizer, DistilBertConfig, DistilBertModel

    source = Path(source)
    with torch.inference_mode(False), torch.enable_grad():
        encoder_config = DistilBertConfig.from_pretrained(
            str(source / "model"), local_files_only=True)
        encoder = DistilBertModel(encoder_config)
        model = portable.JointBIO(encoder)
        weights = torch.load(
            source / "model" / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(weights, strict=True)
        model = model.to(device)
        tokenizer = AutoTokenizer.from_pretrained(
            str(source / "tokenizer"), use_fast=True, local_files_only=True)
    if any(p.is_inference() for p in model.parameters()):
        raise RuntimeError("Inference tensors found in trainable T36; check release loader")
    if not tokenizer.is_fast:
        raise RuntimeError("T36 BIO requires fast WordPiece tokenizer")
    if not all(p.requires_grad for p in model.parameters()):
        raise RuntimeError("T36 model weights were frozen unexpectedly")
    return model, tokenizer


def verify_trainable_gradients(model, tokenizer, encoded, torch, F, *, device):
    """One real forward+backward (no optimizer.step) before long fine-tuning."""
    if len(encoded) < 2:
        raise ValueError("Gradient preflight needs at least two training examples")
    batch = _batch(encoded[:2], tokenizer, torch, device)
    model.train()
    model.zero_grad(set_to_none=True)
    try:
        with torch.inference_mode(False), torch.enable_grad():
            logits, bio, _ = model(batch)
            loss = (
                F.cross_entropy(logits, batch["intent_labels"])
                + F.cross_entropy(bio.flatten(0, 1),
                                  batch["bio_labels"].flatten()))
            if not torch.isfinite(loss).item():
                raise RuntimeError("T36 autograd preflight produced nonfinite loss")
            loss.backward()
        required = {
            "word_embeddings": model.encoder.embeddings.word_embeddings.weight,
            "position_embeddings": model.encoder.embeddings.position_embeddings.weight,
            "intent_head": model.intent_head.weight,
            "bio_head": model.bio_head.weight,
        }
        for name, parameter in required.items():
            if parameter.grad is None or not torch.isfinite(parameter.grad).all().item():
                raise RuntimeError(f"T36 autograd preflight: missing/bad gradient for {name}")
        return round(float(loss.detach().item()), 6)
    finally:
        # This is NOT a gradient update or a checkpoint change.
        model.zero_grad(set_to_none=True)


def train(args):
    if args.updates < 1 or args.updates > 3000 or args.batch_size < 2:
        raise ValueError("updates must be 1..3000 and batch_size >= 2")
    original_dir = args.model_dir.expanduser().resolve(strict=True)
    paths = check_local_inputs(original_dir, args.train_source, args.regression_source)
    run_root = Path(args.out_root).expanduser().resolve()
    # Prevent accidentally copying training output INTO the existing model release.
    if run_root == original_dir or original_dir in run_root.parents:
        raise ValueError("Training output must be outside original model release")
    run_id = "T36-HN-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    run_dir = run_root / run_id
    if run_dir.exists():
        raise FileExistsError("Unique T36 run already exists")
    run_root.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(exist_ok=False)
    prepared = prepare(run_dir / "dataset", args.train_source, args.regression_source,
                       seed=args.seed)
    meta = {
        "status": "dataset_prepared", "run_id": run_id,
        "original_model_sha256": paths["model_sha256"],
        "origin_data": paths, "dataset_manifest": prepared,
        "device_requested": args.device, "updates_requested": args.updates,
        "base_model_modified": False, "desktop_activation_performed": False,
        "verifier_trained": False,
    }
    _write_json(run_dir / "RUN_STATUS.json", meta)
    print("[T36] Prepared immutable run:", run_dir, flush=True)
    if args.prepare_only:
        return meta
    try:
        import torch
        import torch.nn.functional as F
        from torch.nn.utils import clip_grad_norm_
        from torch.utils.data import WeightedRandomSampler
        from transformers import get_linear_schedule_with_warmup
        import importlib.util
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not available; no training started. Use --prepare-only")
        device = torch.device(args.device)
        spec = importlib.util.spec_from_file_location(
            "_t36_retrain_portable", str(original_dir / "portable_inference.py"))
        if spec is None or spec.loader is None:
            raise RuntimeError("T36 portable helper import failed")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model, tokenizer = load_trainable_release(
            original_dir, module, device=device, torch=torch)
        print("[T36] Trainable checkpoint loaded: non-inference parameters; "
              "original release unchanged", flush=True)
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        if not tokenizer.is_fast:
            raise RuntimeError("Fast tokenizer required for character-aligned BIO labels")
        if set(module.INTENTS) != {
            "OPEN_APP", "FIND_FILE", "CREATE_FOLDER", "COPY_FILE",
            "MOVE_FILE", "RENAME_FILE", "NO_ACTION", "OOS"}:
            raise ValueError("Unexpected T36 intent schema")
        intents = {name: i for i, name in enumerate(module.INTENTS)}
        tags = {name: i for i, name in enumerate(module.BIO_TAGS)}
        train_rows = load_jsonl(run_dir / "dataset/mixed_train.jsonl")
        dev_rows = load_jsonl(run_dir / "dataset/dev_hard.jsonl")
        heldout_rows = load_jsonl(run_dir / "dataset/holdout_hard.jsonl")
        historical = _read_existing(args.regression_source,
                                    expected_sha=REGRESSION_SHA256, expected_count=1000)
        encoded = _encode_rows(train_rows, tokenizer, tags, intents)
        preflight_loss = verify_trainable_gradients(
            model, tokenizer, encoded, torch, F, device=device)
        meta["gradient_preflight_passed"] = True
        meta["gradient_preflight_loss"] = preflight_loss
        _write_json(run_dir / "RUN_STATUS.json", meta)
        print(f"[T36] AUTOGRAD PREFLIGHT PASSED: "
              f"embedding/intent/BIO gradients finite; loss={preflight_loss}", flush=True)
        # Original 6k stays the dominant reference population, while hard
        # negative/positive-contrast examples contribute 35% of sampled updates.
        old = sum(r["record"]["provenance"].get("generator") !=
                  PROVENANCE for r in encoded)
        hard = len(encoded) - old
        if not old or not hard:
            raise RuntimeError("Original+hard-negative mixture was not prepared")
        weights = [
            (0.65 / old if item["record"]["provenance"].get("generator") != PROVENANCE
             else 0.35 / hard)
            for item in encoded
        ]
        sampler = WeightedRandomSampler(
            weights, num_samples=args.updates * args.batch_size,
            replacement=True, generator=torch.Generator().manual_seed(args.seed))
        iterator = iter(sampler)
        old_model_metrics = {
            "historical_regression": _evaluate(model, tokenizer, module,
                                                historical, torch, device=device),
            "hard_dev": _evaluate(model, tokenizer, module,
                                   dev_rows, torch, device=device),
        }
        _write_json(run_dir / "BASELINE_EVAL.json", old_model_metrics)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=max(1, int(args.updates * 0.1)),
            num_training_steps=args.updates)
        history = []
        best_score = -1e9
        best_path = run_dir / "best_state.pt"
        # The original T36 release remains immutable. Best state saved in
        # this new run only. Holdout is NEVER inspected during checkpoint choice.
        for step in range(1, args.updates + 1):
            indices = [int(next(iterator)) for _ in range(args.batch_size)]
            batch = _batch([encoded[i] for i in indices],
                           tokenizer, torch, device)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            out = model(batch)
            li = F.cross_entropy(out[0], batch["intent_labels"])
            ls = F.cross_entropy(out[1].flatten(0, 1),
                                 batch["bio_labels"].flatten())
            loss = li + ls
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite T36 training loss")
            loss.backward()
            if not torch.isfinite(clip_grad_norm_(model.parameters(), 1.0)):
                raise RuntimeError("Non-finite gradients")
            optimizer.step()
            scheduler.step()
            if step % args.eval_every == 0 or step == args.updates:
                dev = _evaluate(model, tokenizer, module,
                                dev_rows, torch, device=device)
                regression = _evaluate(model, tokenizer, module,
                                       historical, torch, device=device)
                score = (0.65 * dev["negative_accuracy"]
                         + 0.15 * dev["joint_exact"]
                         + 0.20 * regression["joint_exact"])
                regression_delta = (regression["joint_exact"] -
                                    old_model_metrics["historical_regression"]["joint_exact"])
                row = {
                    "step": step, "loss": round(float(loss.item()), 6),
                    "selection_score": round(score, 6),
                    "historical_dev_joint_change": round(regression_delta, 6),
                    "dev": dev, "historical_regression": regression,
                }
                history.append(row)
                print("[T36] eval", step,
                      "neg_acc", dev["negative_accuracy"],
                      "hist_joint", regression["joint_exact"],
                      "hist_delta", round(regression_delta, 4), flush=True)
                # A regression >2 pp disqualifies a checkpoint. This is a
                # *selection guard*, NOT sufficient for deployment promotion.
                if regression_delta >= -0.02 and score > best_score:
                    best_score = score
                    torch.save({k:v.detach().cpu().clone()
                                for k,v in model.state_dict().items()}, best_path)
                    _write_json(run_dir / "BEST_SELECTION.json", row)
        _write_json(run_dir / "TRAIN_HISTORY.json", history)
        if not best_path.is_file():
            raise RuntimeError("All candidates failed the historical regression guard")
        model.load_state_dict(
            torch.load(best_path, map_location="cpu", weights_only=True), strict=True)
        model.to(device).eval()
        final_eval = {
            "historical_regression": _evaluate(model, tokenizer, module,
                                                historical, torch, device=device),
            "hard_dev": _evaluate(model, tokenizer, module,
                                   dev_rows, torch, device=device),
            # Consumed ONCE after checkpoint selection; do not tune against it.
            "family_disjoint_synthetic_holdout": {
                "baseline": _evaluate_from_checkpoint(
                    original_dir, module, tokenizer,
                    heldout_rows, torch, device=device),
                "candidate": _evaluate(model, tokenizer, module,
                                       heldout_rows, torch, device=device),
            },
        }
        _write_json(run_dir / "FINAL_EVAL.json", final_eval)
        candidate = _copy_release(original_dir, run_dir / "T36_HN_CANDIDATE_RELEASE")
        # Modify ONLY the copied release.
        shutil.copy2(best_path, candidate / "model/model.pt")
        selected_checkpoint_sha = sha256(candidate / "model/model.pt")
        verified = load_trainable_release(candidate, module,
                                          device=device, torch=torch)
        verified_metrics = _evaluate(verified[0], verified[1], module,
                                     heldout_rows, torch, device=device)
        if verified_metrics != final_eval["family_disjoint_synthetic_holdout"]["candidate"]:
            raise RuntimeError("Saved release predictions mismatch in-memory selected checkpoint")
        promotion = {
            "historical_dev_joint_drop": round(
                old_model_metrics["historical_regression"]["joint_exact"] -
                final_eval["historical_regression"]["joint_exact"], 6),
            "new_synthetic_negative_holdout_baseline_accuracy":
                final_eval["family_disjoint_synthetic_holdout"]["baseline"]["negative_accuracy"],
            "new_synthetic_negative_holdout_candidate_accuracy":
                final_eval["family_disjoint_synthetic_holdout"]["candidate"]["negative_accuracy"],
            "manual_promotion_only": True,
            "real_audio_independent_validation_missing": True,
        }
        _write_json(candidate / "T36_HN_MODEL_MANIFEST.json", {
            **meta, "status": "trained_unpromoted_candidate",
            "selected_checkpoint_sha256": selected_checkpoint_sha,
            "original_release_immutable_sha256": paths["model_sha256"],
            "portable_helper_sha256": sha256(candidate / "portable_inference.py"),
            "training_updates": args.updates, "lr": args.lr,
            "batch_size": args.batch_size,
            "selection_source": "new_synthetic_dev_plus_historical_dev",
            "family_holdout_evaluated_only_after_selection": True,
            "promotion_status": promotion,
        })
        meta.update({
            "status": "trained_unpromoted_candidate",
            "new_release": str(candidate),
            "new_checkpoint_sha256": selected_checkpoint_sha,
            "holdout": final_eval["family_disjoint_synthetic_holdout"],
            "promotion": promotion,
        })
        _write_json(run_dir / "RUN_STATUS.json", meta)
        print("[T36] Candidate trained and verified (NOT activated):", candidate, flush=True)
        return meta
    except Exception as exc:
        meta["status"] = "failed_no_promotion"
        meta["error_type"] = type(exc).__name__
        _write_json(run_dir / "RUN_STATUS.json", meta)
        raise


def _evaluate_from_checkpoint(source, portable, tokenizer, rows, torch, *, device):
    model, source_tokenizer = load_trainable_release(
        source, portable, device=device, torch=torch)
    return _evaluate(model, source_tokenizer, portable, rows, torch, device=device)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", required=True, type=Path)
    p.add_argument("--train-source", required=True, type=Path)
    p.add_argument("--regression-source", required=True, type=Path)
    p.add_argument("--out-root", type=Path, default=DEFAULT_RUNS)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--updates", type=int, default=400)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=6e-6)
    p.add_argument("--seed", type=int, default=36019)
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args(argv)
    if args.updates % args.eval_every:
        p.error("updates must be divisible by eval-every")
    output = train(args)
    print(json.dumps({"run_id": output["run_id"], "status": output["status"],
                      "new_release": output.get("new_release"),
                      "base_model_modified": False, "desktop_activation_performed": False},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
