"""Exact inference architecture compatible with the repository's Verifier.

Fallback ONLY for standalone Colab checkpoint smoke testing when a source
checkout isn't present. It is not a replacement for live repo integration.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .dual_head import FEATURE_NAMES

class Verifier(nn.Module):
    def __init__(self, encoder):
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
            raise ValueError('Expected aligned batch-by-token inputs.')
        if input_ids.shape[1] > 512 or not attention_mask.bool().any(dim=1).all():
            raise ValueError('Expected 1–512 tokens and a nonempty attention mask.')
        if features.shape != (input_ids.shape[0], 2 * len(FEATURE_NAMES)):
            raise ValueError('Expected 12 values and 12 missing flags per request.')
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.bool().unsqueeze(-1)
        pooled = hidden.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1)
        h = F.gelu(self.text_projection(pooled))
        u = F.gelu(self.numeric_projection(features.to(dtype=h.dtype)))
        fused = torch.cat((h, u, h*u), dim=-1)
        return self.semantic_head(h).squeeze(-1), self.task_head(fused).squeeze(-1)
