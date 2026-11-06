
import json
from pathlib import Path

import pytest
import torch

from src.nlu.qwen_extractor import QwenExtractor
from src.nlu.joint_decode import decode_joint_prediction
from src.resolver.registry import EntityRegistry
from src.resolver.lexical_resolver import LexicalResolver
from src.resolver.proposal_builder import ActionProposalBuilder


ROOT = Path(__file__).resolve().parents[2]
LABELS_PATH = ROOT / "configs/nlu/desktop_labels.json"

WORKSPACE = "fixture-01"
VERSION = "workspace-v001"


class MockQwenBackend:
    def __init__(self, response):
        self.response = response

    def generate(self, messages):
        return json.dumps(self.response)


@pytest.fixture
def builder(tmp_path):
    registry = EntityRegistry(
        tmp_path / "integration_registry.db"
    )

    entities = [
        ("app_chrome", "APP", "Chrome", ["Google Chrome"]),
        ("file_21", "FILE", "notes.txt", ["notes"]),
        ("file_12", "FILE", "report.pdf", ["report"]),
        ("file_31", "FILE", "report.pdf", ["report"]),
        ("folder_04", "FOLDER", "Archive", ["old files"]),
        ("folder_06", "FOLDER", "Projects", []),
    ]

    for entity_id, kind, name, aliases in entities:
        registry.register_entity(
            entity_id=entity_id,
            entity_type=kind,
            display_name=name,
            workspace_id=WORKSPACE,
            workspace_version=VERSION,
            aliases=aliases,
        )

    resolver = LexicalResolver(registry)
    proposal_builder = ActionProposalBuilder(
        registry, resolver
    )

    yield proposal_builder
    registry.close()


def run_qwen_pipeline(
    builder,
    text,
    intent,
    slot_values,
    workspace_id=WORKSPACE,
    workspace_version=VERSION,
):
    response = {
        "intent": intent,
        "slots": [
            {
                "slot_type": slot_type,
                "value": value,
            }
            for slot_type, value in slot_values.items()
        ],
    }

    extractor = QwenExtractor(
        MockQwenBackend(response),
        LABELS_PATH,
    )

    parsed = extractor.extract(text)

    result = builder.build(
        parsed=parsed,
        recognized_text=text,
        request_id="integration-001",
        workspace_id=workspace_id,
        workspace_version=workspace_version,
    )

    return parsed, result


@pytest.mark.parametrize(
    "text,intent,slots,expected_status",
    [
        (
            "Open Chrome",
            "OPEN_APP",
            {"APP": "Chrome"},
            "complete",
        ),
        (
            "Find report.pdf",
            "FIND_FILE",
            {"QUERY": "report.pdf"},
            "complete",
        ),
        (
            "Create folder Exams in Projects",
            "CREATE_FOLDER",
            {
                "NEW_NAME": "Exams",
                "DESTINATION": "Projects",
            },
            "complete",
        ),
        (
            "Copy notes.txt to Archive",
            "COPY_FILE",
            {
                "SOURCE": "notes.txt",
                "DESTINATION": "Archive",
            },
            "complete",
        ),
        (
            "Move notes.txt to Archive",
            "MOVE_FILE",
            {
                "SOURCE": "notes.txt",
                "DESTINATION": "Archive",
            },
            "complete",
        ),
        (
            "Rename notes.txt to final.txt",
            "RENAME_FILE",
            {
                "SOURCE": "notes.txt",
                "NEW_NAME": "final.txt",
            },
            "complete",
        ),
        (
            "Do not move notes.txt",
            "NO_ACTION",
            {"SOURCE": "notes.txt"},
            "no_action",
        ),
        (
            "What's the weather today?",
            "OOS",
            {},
            "out_of_scope",
        ),
    ],
)
def test_all_desktop_intents(
    builder, text, intent, slots, expected_status
):
    parsed, result = run_qwen_pipeline(
        builder, text, intent, slots
    )

    proposal = result["proposal"]

    assert parsed["intent"] == intent
    assert proposal["intent"] == intent
    assert proposal["resolution_status"] == expected_status

    # All IDs come from the registry, never from Qwen.
    assert "entity_id" not in parsed


def test_duplicate_files_remain_ambiguous(builder):
    _, result = run_qwen_pipeline(
        builder,
        "Copy report.pdf to Archive",
        "COPY_FILE",
        {
            "SOURCE": "report.pdf",
            "DESTINATION": "Archive",
        },
    )

    proposal = result["proposal"]

    assert proposal["resolution_status"] == "ambiguous"
    assert proposal["arguments"]["source_id"] is None

    assert set(
        proposal["ambiguities"][0]["candidate_ids"]
    ) == {"file_12", "file_31"}


def test_missing_destination(builder):
    _, result = run_qwen_pipeline(
        builder,
        "Copy notes.txt",
        "COPY_FILE",
        {"SOURCE": "notes.txt"},
    )

    proposal = result["proposal"]

    assert proposal["resolution_status"] == "missing_fields"
    assert proposal["missing_fields"] == ["destination_id"]


def test_fuzzy_match_not_auto_approved(builder):
    _, result = run_qwen_pipeline(
        builder,
        "Open Chrom",
        "OPEN_APP",
        {"APP": "Chrom"},
    )

    proposal = result["proposal"]

    assert proposal["resolution_status"] == "invalid"
    assert proposal["arguments"]["app_id"] is None


def test_wrong_workspace_cannot_resolve(builder):
    _, result = run_qwen_pipeline(
        builder,
        "Open Chrome",
        "OPEN_APP",
        {"APP": "Chrome"},
        workspace_id="unapproved-workspace",
    )

    proposal = result["proposal"]

    assert proposal["resolution_status"] == "invalid"
    assert proposal["arguments"]["app_id"] is None


def test_qwen_cannot_inject_entity_id(builder):
    extractor = QwenExtractor(
        MockQwenBackend({
            "intent": "OPEN_APP",
            "slots": [
                {
                    "slot_type": "APP",
                    "value": "Chrome",
                }
            ],
            "app_id": "app_chrome",
        }),
        LABELS_PATH,
    )

    with pytest.raises(ValueError):
        extractor.extract("Open Chrome")


def test_invalid_offsets_rejected(builder):
    parsed = {
        "intent": "OPEN_APP",
        "slots": [
            {
                "slot_type": "APP",
                "start": 0,
                "end": 6,
                "value": "Chrome",
            }
        ],
    }

    with pytest.raises(ValueError):
        builder.build(
            parsed=parsed,
            recognized_text="Open Chrome",
            request_id="integration-001",
            workspace_id=WORKSPACE,
            workspace_version=VERSION,
        )


def test_actionproposal_contract(builder):
    _, result = run_qwen_pipeline(
        builder,
        "Copy notes.txt to Archive",
        "COPY_FILE",
        {
            "SOURCE": "notes.txt",
            "DESTINATION": "Archive",
        },
    )

    proposal = result["proposal"]

    assert set(proposal) == {
        "schema_version",
        "request_id",
        "workspace_version",
        "intent",
        "arguments",
        "resolution_status",
        "missing_fields",
        "ambiguities",
    }

    assert set(proposal["arguments"]) == {
        "app_id",
        "source_id",
        "destination_id",
        "new_name",
        "query",
    }

    assert proposal["arguments"]["source_id"] == "file_21"
    assert proposal["arguments"]["destination_id"] == "folder_04"

    assert proposal["resolution_status"] == "complete"
    assert proposal["missing_fields"] == []
    assert proposal["ambiguities"] == []

    # The handoff object must be JSON serializable.
    json.dumps(proposal)


def test_joint_nlu_logits_to_actionproposal(builder):
    labels = json.loads(
        LABELS_PATH.read_text(encoding="utf-8")
    )

    intents = labels["intents"]
    slot_tags = labels["slot_tags"]

    # Simulated classifier outputs for "Open Chrome".
    # These are controlled logits, not trained predictions.
    intent_logits = torch.full(
        (len(intents),), -10.0
    )

    intent_logits[
        intents.index("OPEN_APP")
    ] = 10.0

    slot_logits = torch.full(
        (4, len(slot_tags)), -10.0
    )

    slot_logits[
        :, slot_tags.index("O")
    ] = 1.0

    slot_logits[
        2, slot_tags.index("B-APP")
    ] = 10.0

    parsed = decode_joint_prediction(
        text="Open Chrome",
        request_id="integration-001",
        intent_logits=intent_logits,
        slot_logits=slot_logits,
        offset_mapping=[
            (0, 0),
            (0, 4),
            (5, 11),
            (0, 0),
        ],
        attention_mask=[1, 1, 1, 1],
        intents=intents,
        slot_tags=slot_tags,
        producer="joint-nlu-integration-test",
    )

    assert parsed["intent"] == "OPEN_APP"
    assert parsed["slot_spans"][0]["value"] == "Chrome"

    result = builder.build(
        parsed=parsed,
        recognized_text="Open Chrome",
        request_id="integration-001",
        workspace_id=WORKSPACE,
        workspace_version=VERSION,
    )

    assert result["proposal"]["resolution_status"] == "complete"
    assert result["proposal"]["arguments"]["app_id"] == "app_chrome"
