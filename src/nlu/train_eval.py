
import torch


# Required slot types for each executable intent.
REQUIRED_SLOTS = {
    "OPEN_APP": {"APP"},
    "FIND_FILE": {"QUERY"},
    "CREATE_FOLDER": {"DESTINATION", "NEW_NAME"},
    "COPY_FILE": {"SOURCE", "DESTINATION"},
    "MOVE_FILE": {"SOURCE", "DESTINATION"},
    "RENAME_FILE": {"SOURCE", "NEW_NAME"},
    "NO_ACTION": set(),
    "OOS": set(),
}


# Convert token-level BIO labels back to typed character spans.
def bio_to_spans(label_ids, offsets, slot_tags):
    spans = []
    current = None

    def finish():
        nonlocal current
        if current is not None:
            spans.append(tuple(current))
            current = None

    for label_id, (start, end) in zip(label_ids, offsets):
        label_id = int(label_id)
        start, end = int(start), int(end)

        if label_id == -100 or end <= start:
            finish()
            continue

        tag = slot_tags[label_id]

        if tag == "O":
            finish()
            continue

        prefix, slot_type = tag.split("-", 1)

        if (
            prefix == "B"
            or current is None
            or current[0] != slot_type
        ):
            # Invalid I-X is treated as the start of B-X.
            finish()
            current = [slot_type, start, end]
        else:
            current[2] = end

    finish()
    return set(spans)


# Calculate macro-F1 over all intent classes.
def intent_macro_f1(gold, predicted, num_classes):
    scores = []

    for class_id in range(num_classes):
        tp = sum(
            g == class_id and p == class_id
            for g, p in zip(gold, predicted)
        )
        fp = sum(
            g != class_id and p == class_id
            for g, p in zip(gold, predicted)
        )
        fn = sum(
            g == class_id and p != class_id
            for g, p in zip(gold, predicted)
        )

        denominator = 2 * tp + fp + fn
        f1 = 2 * tp / denominator if denominator else 0.0
        scores.append(f1)

    return sum(scores) / len(scores)


# Run training or evaluation over a DataLoader.
def run_epoch(
    model,
    loader,
    device,
    intent_names,
    slot_tags,
    optimizer=None,
    max_batches=None,
):
    training = optimizer is not None
    model.train(training)

    losses = []
    gold_intents = []
    predicted_intents = []

    span_tp = 0
    span_fp = 0
    span_fn = 0

    complete_correct = 0
    required_correct = 0
    sample_count = 0

    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        intent_labels = batch["intent_labels"].to(device)
        slot_labels = batch["slot_labels"].to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                intent_labels=intent_labels,
                slot_labels=slot_labels,
            )

            loss = output["loss"]

            if loss is None or not torch.isfinite(loss).item():
                raise RuntimeError("Missing or non-finite NLU loss.")

            if training:
                loss.backward()

                gradients = [
                    p.grad for p in model.parameters()
                    if p.grad is not None
                ]

                if not gradients or not all(
                    torch.isfinite(g).all().item()
                    for g in gradients
                ):
                    raise RuntimeError("Invalid model gradients.")

                optimizer.step()

        losses.append(loss.detach().item())

        pred_intent = output["intent_logits"].argmax(-1)
        pred_slots = output["slot_logits"].argmax(-1)

        pred_intent = pred_intent.detach().cpu().tolist()
        pred_slots = pred_slots.detach().cpu().tolist()

        gold_intent = intent_labels.detach().cpu().tolist()
        gold_slots = slot_labels.detach().cpu().tolist()
        offsets = batch["offset_mapping"].tolist()

        for i in range(len(gold_intent)):
            g_intent = gold_intent[i]
            p_intent = pred_intent[i]

            gold_intents.append(g_intent)
            predicted_intents.append(p_intent)

            # Ignore padding and special-token predictions.
            masked_pred = [
                p if g != -100 else -100
                for p, g in zip(pred_slots[i], gold_slots[i])
            ]

            gold_spans = bio_to_spans(
                gold_slots[i], offsets[i], slot_tags
            )
            pred_spans = bio_to_spans(
                masked_pred, offsets[i], slot_tags
            )

            span_tp += len(gold_spans & pred_spans)
            span_fp += len(pred_spans - gold_spans)
            span_fn += len(gold_spans - pred_spans)

            # Intent and every typed span must match.
            if p_intent == g_intent and pred_spans == gold_spans:
                complete_correct += 1

            required_types = REQUIRED_SLOTS[
                intent_names[g_intent]
            ]

            gold_required = {
                s for s in gold_spans if s[0] in required_types
            }
            pred_required = {
                s for s in pred_spans if s[0] in required_types
            }

            if gold_required == pred_required:
                required_correct += 1

            sample_count += 1

    if sample_count == 0:
        raise ValueError("No evaluation samples were processed.")

    span_denom = 2 * span_tp + span_fp + span_fn

    return {
        "loss": sum(losses) / len(losses),
        "intent_macro_f1": intent_macro_f1(
            gold_intents,
            predicted_intents,
            len(intent_names),
        ),
        "typed_span_f1": (
            2 * span_tp / span_denom
            if span_denom else 1.0
        ),
        "required_argument_exact_match": (
            required_correct / sample_count
        ),
        "complete_command_exact_match": (
            complete_correct / sample_count
        ),
        "samples": sample_count,
        "batches": len(losses),
    }
