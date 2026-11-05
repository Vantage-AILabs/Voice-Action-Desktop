
# Align character-level slot annotations with model subword tokens.

def align_bio_labels(text, spans, tokenizer, label2id, max_length=128):

    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required for offsets.")

    # Validate original character spans before tokenization.
    spans = sorted(spans, key=lambda s: s["start"])

    for i, span in enumerate(spans):
        start, end = span["start"], span["end"]

        if not (0 <= start < end <= len(text)):
            raise ValueError("Invalid character span.")

        if text[start:end] != span["value"]:
            raise ValueError("Span value does not match input text.")

        if i > 0 and start < spans[i - 1]["end"]:
            raise ValueError("Overlapping slot spans.")

    # Never silently truncate commands.
    encoding = tokenizer(
        text,
        add_special_tokens=True,
        return_offsets_mapping=True,
        return_special_tokens_mask=True,
        truncation=False,
        padding=False,
    )

    input_ids = encoding["input_ids"]
    offsets = encoding["offset_mapping"]
    special_mask = encoding["special_tokens_mask"]

    if len(input_ids) > max_length:
        raise ValueError(
            f"Input exceeds {max_length} tokens: {len(input_ids)}"
        )

    slot_labels = []
    seen_spans = set()
    coverage = [set() for _ in spans]

    for (token_start, token_end), is_special in zip(
        offsets, special_mask
    ):

        # -100 is ignored by the slot classification loss.
        if is_special or token_start == token_end:
            slot_labels.append(-100)
            continue

        matches = [
            (i, span)
            for i, span in enumerate(spans)
            if token_start < span["end"]
            and token_end > span["start"]
        ]

        if len(matches) > 1:
            raise ValueError("Token overlaps multiple slot spans.")

        if not matches:
            tag = "O"

        else:
            index, span = matches[0]

            # Permit surrounding whitespace but not unrelated text.
            prefix = text[token_start:span["start"]]
            suffix = text[span["end"]:token_end]

            if prefix.strip() or suffix.strip():
                raise ValueError("Token crosses a slot boundary.")

            if index not in seen_spans:
                tag = "B-" + span["slot_type"]
                seen_spans.add(index)
            else:
                tag = "I-" + span["slot_type"]

            overlap_start = max(token_start, span["start"])
            overlap_end = min(token_end, span["end"])

            coverage[index].update(
                range(overlap_start, overlap_end)
            )

        if tag not in label2id:
            raise ValueError(f"Unknown BIO label: {tag}")

        slot_labels.append(label2id[tag])

    # Verify that no annotated slot was lost.
    for index, span in enumerate(spans):
        for position in range(span["start"], span["end"]):
            if (
                not text[position].isspace()
                and position not in coverage[index]
            ):
                raise ValueError("A slot was not fully tokenized.")

    # Pad all sequences to the same fixed length.
    pad_count = max_length - len(input_ids)

    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer has no padding token.")

    attention_mask = [1] * len(input_ids) + [0] * pad_count

    input_ids += [tokenizer.pad_token_id] * pad_count
    slot_labels += [-100] * pad_count
    offsets += [(0, 0)] * pad_count

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "slot_label_ids": slot_labels,
        "offset_mapping": offsets,
    }
