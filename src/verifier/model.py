"""Independent text encoder and two verifier heads."""
import torch
from torch import nn
from torch.nn import functional as F

from src.verifier.features import FEATURE_NAMES


class Verifier(nn.Module):
    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.text_projection = nn.Linear(encoder.config.hidden_size, 128)
        self.numeric_projection = nn.Linear(2 * len(FEATURE_NAMES), 128)
        self.semantic_head = nn.Linear(128, 1)
        self.task_head = nn.Sequential(
            nn.Linear(384, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1)
        )

    def forward(self, input_ids, attention_mask, features):
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError("Expected aligned batch-by-token inputs.")
        if input_ids.shape[1] > 512 or not attention_mask.bool().any(dim=1).all():
            raise ValueError("Expected 1–512 tokens and a nonempty attention mask.")
        if features.shape != (input_ids.shape[0], 2 * len(FEATURE_NAMES)):
            raise ValueError("Expected 12 values and 12 missing flags per request.")
        hidden = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state
        mask = attention_mask.bool().unsqueeze(-1)
        pooled = hidden.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1)
        h = F.gelu(self.text_projection(pooled))
        u = F.gelu(self.numeric_projection(features.to(dtype=h.dtype)))
        fused = torch.cat((h, u, h * u), dim=-1)
        return self.semantic_head(h).squeeze(-1), self.task_head(fused).squeeze(-1)


def masked_verifier_loss(semantic_logits, task_logits, semantic_targets, task_targets):
    """Sum per-head mean BCE. NaN targets denote unknown labels."""
    terms = []
    for logits, targets in (
        (semantic_logits, semantic_targets), (task_logits, task_targets)
    ):
        if targets.shape != logits.shape:
            raise ValueError("Targets must have the same shape as logits.")
        known = ~targets.isnan()
        valid_targets = targets[known]
        if not ((valid_targets == 0) | (valid_targets == 1)).all():
            raise ValueError("Verifier targets must be 0, 1 or NaN.")
        if valid_targets.numel():
            terms.append(F.binary_cross_entropy_with_logits(
                logits[known], valid_targets.to(dtype=logits.dtype)
            ))
    if not terms:
        raise ValueError("Training batch has no known verifier labels.")
    return sum(terms)
