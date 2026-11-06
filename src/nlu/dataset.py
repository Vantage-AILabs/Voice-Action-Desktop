
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.nlu.bio_alignment import align_bio_labels


# Converts labeled JSONL records into model-ready tensors.
class DesktopNLUDataset(Dataset):

    def __init__(
        self,
        data_path,
        labels_path,
        tokenizer,
        max_length=128,
    ):
        labels = json.loads(
            Path(labels_path).read_text(encoding="utf-8")
        )

        self.intents = labels["intents"]
        self.slot_tags = labels["slot_tags"]

        self.intent2id = {
            name: i for i, name in enumerate(self.intents)
        }
        self.slot2id = {
            name: i for i, name in enumerate(self.slot_tags)
        }

        self.samples = []

        with Path(data_path).open(encoding="utf-8") as file:
            records = [
                json.loads(line)
                for line in file
                if line.strip()
            ]

        for record in records:
            intent = record["text_label"]["intent"]

            if intent not in self.intent2id:
                raise ValueError(f"Unknown intent: {intent}")

            aligned = align_bio_labels(
                text=record["text"],
                spans=record["text_label"]["slots"],
                tokenizer=tokenizer,
                label2id=self.slot2id,
                max_length=max_length,
            )

            self.samples.append({
                "input_ids": torch.tensor(
                    aligned["input_ids"], dtype=torch.long
                ),
                "attention_mask": torch.tensor(
                    aligned["attention_mask"], dtype=torch.long
                ),
                "slot_labels": torch.tensor(
                    aligned["slot_label_ids"], dtype=torch.long
                ),
                "intent_labels": torch.tensor(
                    self.intent2id[intent], dtype=torch.long
                ),
                "offset_mapping": torch.tensor(
                    aligned["offset_mapping"], dtype=torch.long
                ),
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]
