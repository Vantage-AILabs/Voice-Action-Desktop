
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.nlu.dataset import DesktopNLUDataset
from src.nlu.joint_model import JointNLUModel
from src.nlu.train_eval import run_epoch


ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "distilbert/distilbert-base-uncased"
DATA_PATH = ROOT / "tests/data/desktop_nlu_seed.jsonl"
LABELS_PATH = ROOT / "configs/nlu/desktop_labels.json"


def main():
    torch.manual_seed(17)

    labels = json.loads(
        LABELS_PATH.read_text(encoding="utf-8")
    )

    # CPU is sufficient for this single-batch smoke test.
    device = torch.device("cpu")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True,
    )

    dataset = DesktopNLUDataset(
        data_path=DATA_PATH,
        labels_path=LABELS_PATH,
        tokenizer=tokenizer,
        max_length=128,
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
    )

    # Load pretrained DistilBERT with both NLU heads.
    model = JointNLUModel(
        model_name=MODEL_NAME,
        num_intents=len(labels["intents"]),
        num_slot_tags=len(labels["slot_tags"]),
        dropout=0.1,
        beta=1.0,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-5,
    )

    # Only one optimizer update, not full training.
    train_result = run_epoch(
        model=model,
        loader=loader,
        device=device,
        intent_names=labels["intents"],
        slot_tags=labels["slot_tags"],
        optimizer=optimizer,
        max_batches=1,
    )

    # Evaluate the same tiny batch only to test the code path.
    eval_result = run_epoch(
        model=model,
        loader=loader,
        device=device,
        intent_names=labels["intents"],
        slot_tags=labels["slot_tags"],
        optimizer=None,
        max_batches=1,
    )

    assert math.isfinite(train_result["loss"])
    assert math.isfinite(eval_result["loss"])
    assert train_result["batches"] == 1
    assert eval_result["batches"] == 1

    print("\nTRAINING SMOKE RESULT")
    print(json.dumps(train_result, indent=2))

    print("\nEVALUATION SMOKE RESULT")
    print(json.dumps(eval_result, indent=2))

    print("\nTRAINING & EVALUATION SMOKE: PASSED")
    print("NOT A BENCHMARK: fixtures are not held-out data.")


if __name__ == "__main__":
    main()
