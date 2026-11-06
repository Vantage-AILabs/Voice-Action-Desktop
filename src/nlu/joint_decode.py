
from src.nlu.train_eval import bio_to_spans
from src.nlu.asr_label_review import REQUIRED_SLOTS


SLOT_ORDER = (
    "APP",
    "SOURCE",
    "DESTINATION",
    "NEW_NAME",
    "QUERY",
)


def decode_joint_prediction(
    text,
    request_id,
    intent_logits,
    slot_logits,
    offset_mapping,
    attention_mask,
    intents,
    slot_tags,
    producer="joint-nlu",
):
    """
    Convert one Joint NLU model prediction into a
    normalized, character-level ParseResult.

    No entity resolution or execution happens here.
    """

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Input text must not be empty.")

    if not isinstance(request_id, str) or not request_id:
        raise ValueError("Invalid request ID.")

    if intent_logits.ndim != 1:
        raise ValueError("Expected one intent-logit vector.")

    if slot_logits.ndim != 2:
        raise ValueError("Expected one token-logit matrix.")

    if intent_logits.shape[0] != len(intents):
        raise ValueError("Intent label dimension mismatch.")

    if slot_logits.shape[1] != len(slot_tags):
        raise ValueError("Slot label dimension mismatch.")

    offsets = [
        (int(start), int(end))
        for start, end in offset_mapping
    ]

    mask = [int(value) for value in attention_mask]

    if not (
        len(offsets)
        == len(mask)
        == slot_logits.shape[0]
    ):
        raise ValueError("Token sequence length mismatch.")

    intent_id = int(
        intent_logits.argmax(dim=-1).item()
    )
    intent = intents[intent_id]

    if intent not in REQUIRED_SLOTS:
        raise ValueError("Unknown predicted intent.")

    predicted_tags = (
        slot_logits.argmax(dim=-1).tolist()
    )

    # Ignore padding and special tokens during BIO decoding.
    valid_tags = []

    for tag_id, (start, end), is_real in zip(
        predicted_tags, offsets, mask
    ):
        if not is_real or end <= start:
            valid_tags.append(-100)
        else:
            if not 0 <= start < end <= len(text):
                raise ValueError("Invalid tokenizer offsets.")

            valid_tags.append(tag_id)

    raw_spans = bio_to_spans(
        valid_tags,
        offsets,
        slot_tags,
    )

    ordered_spans = sorted(
        raw_spans,
        key=lambda item: (item[1], item[2]),
    )

    slots = []
    seen_types = set()

    for slot_type, start, end in ordered_spans:
        if slot_type in seen_types:
            raise ValueError(
                "Repeated slot type requires review."
            )

        if (
            intent == "OOS"
            or (
                intent != "NO_ACTION"
                and slot_type not in REQUIRED_SLOTS[intent]
            )
        ):
            raise ValueError(
                "Predicted slot is incompatible with intent."
            )

        seen_types.add(slot_type)

        slots.append({
            "slot_type": slot_type,
            "start": start,
            "end": end,
            "value": text[start:end],
        })

    missing = [
        slot_type
        for slot_type in SLOT_ORDER
        if (
            slot_type in REQUIRED_SLOTS[intent]
            and slot_type not in seen_types
        )
    ]

    return {
        "schema_version": "0.1",
        "request_id": request_id,
        "recognized_text": text,
        "intent": intent,
        "slot_spans": slots,
        "missing_fields": missing,
        "status": (
            "missing_fields" if missing else "ok"
        ),
        "parser_producer": producer,
    }
