
import pytest

from src.resolver.registry import EntityRegistry
from src.resolver.lexical_resolver import LexicalResolver
from src.resolver.proposal_builder import ActionProposalBuilder


WORKSPACE = "fixture-01"
VERSION = "workspace-v001"


@pytest.fixture
def builder(tmp_path):
    registry = EntityRegistry(tmp_path / "entities.db")

    entities = [
        ("app_chrome", "APP", "Chrome", ["Google Chrome"]),
        ("file_21", "FILE", "notes.txt", ["notes"]),
        ("file_12", "FILE", "report.pdf", ["report"]),
        ("file_31", "FILE", "report.pdf", ["report"]),
        ("folder_04", "FOLDER", "Archive", []),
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
    yield ActionProposalBuilder(registry, resolver)
    registry.close()


def make_parse(text, intent, slot_values):
    slots = []

    for slot_type, value in slot_values.items():
        start = text.index(value)
        slots.append({
            "slot_type": slot_type,
            "start": start,
            "end": start + len(value),
            "value": value,
        })

    return {"intent": intent, "slots": slots}


def make_proposal(builder, text, intent, slots):
    result = builder.build(
        parsed=make_parse(text, intent, slots),
        recognized_text=text,
        request_id="request-001",
        workspace_id=WORKSPACE,
        workspace_version=VERSION,
    )
    return result["proposal"]


def test_open_app_complete(builder):
    p = make_proposal(
        builder, "Open Chrome", "OPEN_APP",
        {"APP": "Chrome"},
    )

    assert p["resolution_status"] == "complete"
    assert p["arguments"]["app_id"] == "app_chrome"


def test_copy_complete(builder):
    p = make_proposal(
        builder, "Copy notes.txt to Archive", "COPY_FILE",
        {
            "SOURCE": "notes.txt",
            "DESTINATION": "Archive",
        },
    )

    assert p["resolution_status"] == "complete"
    assert p["arguments"]["source_id"] == "file_21"
    assert p["arguments"]["destination_id"] == "folder_04"
    assert p["missing_fields"] == []
    assert p["ambiguities"] == []


def test_duplicate_source_ambiguous(builder):
    p = make_proposal(
        builder, "Copy report.pdf to Archive", "COPY_FILE",
        {
            "SOURCE": "report.pdf",
            "DESTINATION": "Archive",
        },
    )

    assert p["resolution_status"] == "ambiguous"
    assert p["arguments"]["source_id"] is None
    assert p["ambiguities"] == [{
        "field": "source_id",
        "candidate_ids": ["file_12", "file_31"],
    }]


def test_missing_destination(builder):
    p = make_proposal(
        builder, "Copy notes.txt", "COPY_FILE",
        {"SOURCE": "notes.txt"},
    )

    assert p["resolution_status"] == "missing_fields"
    assert p["missing_fields"] == ["destination_id"]


def test_no_action_has_no_arguments(builder):
    p = make_proposal(
        builder, "Do not move notes.txt", "NO_ACTION",
        {"SOURCE": "notes.txt"},
    )

    assert p["resolution_status"] == "no_action"
    assert all(v is None for v in p["arguments"].values())


def test_out_of_scope(builder):
    p = make_proposal(
        builder, "What's the weather?", "OOS", {}
    )

    assert p["resolution_status"] == "out_of_scope"
    assert all(v is None for v in p["arguments"].values())


def test_create_folder(builder):
    p = make_proposal(
        builder,
        "Create folder Exams in Projects",
        "CREATE_FOLDER",
        {"NEW_NAME": "Exams", "DESTINATION": "Projects"},
    )

    assert p["resolution_status"] == "complete"
    assert p["arguments"]["new_name"] == "Exams"
    assert p["arguments"]["destination_id"] == "folder_06"


def test_find_file_is_not_mutation_ambiguity(builder):
    p = make_proposal(
        builder, "Find report.pdf", "FIND_FILE",
        {"QUERY": "report.pdf"},
    )

    assert p["resolution_status"] == "complete"
    assert p["arguments"]["query"] == "report.pdf"
    assert p["ambiguities"] == []


def test_fuzzy_candidate_not_auto_approved(builder):
    p = make_proposal(
        builder, "Open Chrom", "OPEN_APP",
        {"APP": "Chrom"},
    )

    assert p["resolution_status"] == "invalid"
    assert p["arguments"]["app_id"] is None


def test_unknown_name_not_invented(builder):
    p = make_proposal(
        builder, "Open NonexistentXYZ", "OPEN_APP",
        {"APP": "NonexistentXYZ"},
    )

    assert p["resolution_status"] == "invalid"
    assert p["arguments"]["app_id"] is None


def test_forged_parser_field_rejected(builder):
    parsed = make_parse(
        "Open Chrome", "OPEN_APP", {"APP": "Chrome"}
    )
    parsed["app_id"] = "app_chrome"

    with pytest.raises(ValueError):
        builder.build(
            parsed,
            "Open Chrome",
            "request-001",
            WORKSPACE,
            VERSION,
        )


def test_wrong_character_offsets_rejected(builder):
    parsed = make_parse(
        "Open Chrome", "OPEN_APP", {"APP": "Chrome"}
    )
    parsed["slots"][0]["start"] = 0

    with pytest.raises(ValueError):
        builder.build(
            parsed,
            "Open Chrome",
            "request-001",
            WORKSPACE,
            VERSION,
        )
