
from copy import deepcopy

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

ALLOWED_SLOTS = {
    "APP", "SOURCE", "DESTINATION", "NEW_NAME", "QUERY"
}


# Create a separate record for an observed ASR transcript.
def prepare_asr_review(reference_record, observed_text, producer_id):
    if not observed_text.strip() or not producer_id.strip():
        raise ValueError("Observed text and producer ID are required.")

    record = deepcopy(reference_record)

    record["record_id"] = reference_record["record_id"] + "-asr"
    record["text_source"] = "asr"
    record["observed_asr_text"] = observed_text
    record["text"] = observed_text
    record["asr_producer"] = producer_id

    # Never automatically reuse reference labels or offsets.
    record["text_label"] = None
    record["critical_spans"] = []
    record["label_status"] = "needs_review"

    # Original goal remains unchanged for offline task scoring.
    return record


# Attach a manually reviewed label to the observed transcript.
def approve_asr_review(
    record, intent, slots, missing_fields, reviewer, labels
):
    if record["label_status"] != "needs_review":
        raise ValueError("Record is not pending review.")

    if not reviewer.strip():
        raise ValueError("Reviewer identification is required.")

    if intent not in labels["intents"]:
        raise ValueError("Unknown intent.")

    text = record["text"]
    previous_end = 0

    for slot in sorted(slots, key=lambda s: s["start"]):
        start, end = slot["start"], slot["end"]

        if slot["slot_type"] not in ALLOWED_SLOTS:
            raise ValueError("Unknown slot type.")

        if not (0 <= start < end <= len(text)):
            raise ValueError("Invalid span.")

        if text[start:end] != slot["value"]:
            raise ValueError("Incorrect character offsets.")

        if start < previous_end:
            raise ValueError("Overlapping spans.")

        previous_end = end

    observed_types = {s["slot_type"] for s in slots}
    expected_missing = REQUIRED_SLOTS[intent] - observed_types

    if (
        len(missing_fields) != len(set(missing_fields))
        or set(missing_fields) != expected_missing
    ):
        raise ValueError("Missing fields do not match the text labels.")

    checked = deepcopy(record)
    checked["text_label"] = {
        "intent": intent,
        "slots": slots,
        "missing_fields": missing_fields,
    }
    checked["label_status"] = "checked"
    checked["text_source"] = "checked_asr"
    checked["reviewer"] = reviewer

    return checked
