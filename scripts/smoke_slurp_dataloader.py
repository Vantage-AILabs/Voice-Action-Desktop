
import torch
from transformers import AutoTokenizer

from src.nlu.slurp_dataset import (
    SLURPJointDataset,
    make_slurp_dataloader,
)


MODELS = {
    "distilbert": "distilbert/distilbert-base-uncased",
    "deberta": "microsoft/deberta-v3-base",
}

EXPECTED_TRAIN = 11471
EXPECTED_DEVEL = 2030


def inspect_model(model_name, model_id):
    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        use_fast=True,
    )

    train_dataset = SLURPJointDataset(
        split="train",
        tokenizer=tokenizer,
        max_length=128,
    )

    devel_dataset = SLURPJointDataset(
        split="devel",
        tokenizer=tokenizer,
        max_length=128,
    )

    assert len(train_dataset) == EXPECTED_TRAIN
    assert len(devel_dataset) == EXPECTED_DEVEL

    # Smoke test only: no training and no test-set access.
    train_loader = make_slurp_dataloader(
        train_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    devel_loader = make_slurp_dataloader(
        devel_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0,
    )

    for split, loader in (
        ("train", train_loader),
        ("devel", devel_loader),
    ):
        batch = next(iter(loader))

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        intent_labels = batch["intent_labels"]
        slot_labels = batch["slot_labels"]

        assert input_ids.ndim == 2
        assert intent_labels.ndim == 1

        assert input_ids.shape == attention_mask.shape
        assert input_ids.shape == slot_labels.shape

        assert input_ids.shape[0] == 4
        assert intent_labels.shape[0] == 4

        assert input_ids.shape[1] <= 128

        assert torch.all(
            (slot_labels == -100)
            | (
                (slot_labels >= 0)
                & (slot_labels < 111)
            )
        ).item()

        assert torch.any(
            slot_labels != -100
        ).item()

        print(f"\nSPLIT: {split}")
        print("Batch input_ids:", tuple(input_ids.shape))
        print("Intent labels:", tuple(intent_labels.shape))
        print("Slot labels:", tuple(slot_labels.shape))
        print("First record:", batch["record_ids"][0])

    print(f"\n{model_name.upper()} DATALOADER: PASSED")


def main():
    for model_name, model_id in MODELS.items():
        inspect_model(model_name, model_id)

    print("\nSLURP DATALOADER SMOKE: PASSED")
    print("No model training was performed.")


if __name__ == "__main__":
    main()
