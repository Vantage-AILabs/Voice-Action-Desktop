
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import AutoModel


# Joint model for intent classification and BIO slot filling.
class JointNLUModel(nn.Module):

    def __init__(
        self,
        model_name: str,
        num_intents: int,
        num_slot_tags: int,
        dropout: float = 0.1,
        beta: float = 1.0,
    ):
        super().__init__()

        # Load the pretrained shared encoder.
        self.encoder = AutoModel.from_pretrained(model_name)

        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(dropout)

        # Predict one intent for the whole command.
        self.intent_head = nn.Linear(
            hidden_size,
            num_intents,
        )

        # Predict one BIO label for each token.
        self.slot_head = nn.Linear(
            hidden_size,
            num_slot_tags,
        )

        # Weight of the slot loss.
        self.beta = beta

    def forward(
        self,
        input_ids,
        attention_mask,
        intent_labels=None,
        slot_labels=None,
    ):

        # Shared encoder output: [B, L, H].
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        hidden_states = outputs.last_hidden_state

        # First special-token representation for intent.
        cls_representation = hidden_states[:, 0, :]

        intent_logits = self.intent_head(
            self.dropout(cls_representation)
        )

        # Every token representation for BIO prediction.
        slot_logits = self.slot_head(
            self.dropout(hidden_states)
        )

        loss = None
        intent_loss = None
        slot_loss = None

        # Intent classification loss.
        if intent_labels is not None:
            intent_loss = F.cross_entropy(
                intent_logits,
                intent_labels,
            )
            loss = intent_loss

        # BIO slot classification loss.
        if slot_labels is not None:

            # Ignore special tokens and padded positions.
            valid_mask = slot_labels != -100
            valid_mask = (
                valid_mask & attention_mask.bool()
            )

            if valid_mask.any().item():
                slot_loss = F.cross_entropy(
                    slot_logits[valid_mask],
                    slot_labels[valid_mask],
                )
            else:
                # Avoid NaN when no valid slot labels exist.
                slot_loss = slot_logits.sum() * 0.0

            if loss is None:
                loss = self.beta * slot_loss
            else:
                loss = loss + self.beta * slot_loss

        return {
            "loss": loss,
            "intent_loss": intent_loss,
            "slot_loss": slot_loss,
            "intent_logits": intent_logits,
            "slot_logits": slot_logits,
        }
