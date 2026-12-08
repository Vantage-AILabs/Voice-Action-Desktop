"""Fit the task branch offline from scored reserve batches."""

import torch
from torch.nn import functional as F


def fit_task_epoch(model, batches, *, lr=1e-4):
    """Train on (input_ids, attention_mask, packed_features, y_task) batches.

    NaN denotes an unknown target. The caller supplies real reserve proposals
    for one frozen producer configuration. The semantic model stays frozen.
    """
    trainable = [
        *model.numeric_projection.parameters(), *model.task_head.parameters()
    ]
    previous_flags = [parameter.requires_grad for parameter in model.parameters()]
    previous_modes = [(module, module.training) for module in model.modules()]
    steps, total, loss_sum = 0, 0, 0.0

    try:
        model.requires_grad_(False)
        model.eval()
        for parameter in trainable:
            parameter.requires_grad_(True)
        model.task_head.train()
        optimizer = torch.optim.AdamW(trainable, lr=lr)
        device = next(model.parameters()).device

        for input_ids, attention_mask, features, targets in batches:
            if targets.ndim != 1 or targets.shape[0] != input_ids.shape[0]:
                raise ValueError("Expected one task label per proposal.")
            targets = targets.to(device)
            known = ~targets.isnan()
            if not known.any():
                continue
            labels = targets[known]
            if not ((labels == 0) | (labels == 1)).all():
                raise ValueError("Task labels must be 0, 1 or NaN.")

            optimizer.zero_grad(set_to_none=True)
            _, logits = model(
                input_ids.to(device)[known],
                attention_mask.to(device)[known],
                features.to(device)[known],
            )
            loss = F.binary_cross_entropy_with_logits(logits, labels.to(logits.dtype))
            if not torch.isfinite(loss):
                raise ValueError("Non-finite task loss.")
            loss.backward()
            optimizer.step()

            count = labels.numel()
            steps += 1
            total += count
            loss_sum += float(loss.detach()) * count
    finally:
        for parameter, previous in zip(model.parameters(), previous_flags):
            parameter.requires_grad_(previous)
        for module, previous in previous_modes:
            module.training = previous

    if not total:
        raise ValueError("No known task labels in the supplied batches.")
    return {"steps": steps, "known_labels": total, "task_bce": loss_sum / total}
