
import sqlite3
import pytest

from src.resolver.registry import EntityRegistry


WORKSPACE = "fixture-01"
VERSION = "workspace-v001"


def register_report(registry, entity_id):
    registry.register_entity(
        entity_id=entity_id,
        entity_type="FILE",
        display_name="report.pdf",
        workspace_id=WORKSPACE,
        workspace_version=VERSION,
        aliases=["report", "the report"],
    )


def test_register_and_lookup(tmp_path):
    registry = EntityRegistry(tmp_path / "registry.db")

    try:
        register_report(registry, "file_12")

        entity = registry.get_entity(
            "file_12", WORKSPACE, VERSION
        )

        assert entity["display_name"] == "report.pdf"
        assert entity["entity_type"] == "FILE"

        matches = registry.find_exact(
            "REPORT.PDF", WORKSPACE, VERSION
        )

        assert [e["entity_id"] for e in matches] == [
            "file_12"
        ]
    finally:
        registry.close()


def test_ambiguous_names(tmp_path):
    registry = EntityRegistry(tmp_path / "registry.db")

    try:
        register_report(registry, "file_12")
        register_report(registry, "file_31")

        matches = registry.find_exact(
            "report", WORKSPACE, VERSION,
            entity_type="FILE",
        )

        assert {e["entity_id"] for e in matches} == {
            "file_12", "file_31"
        }

        # Registry must not silently choose one.
        assert len(matches) == 2
    finally:
        registry.close()


def test_workspace_isolation(tmp_path):
    registry = EntityRegistry(tmp_path / "registry.db")

    try:
        register_report(registry, "file_12")

        assert registry.find_exact(
            "report", "other-workspace", VERSION
        ) == []

        assert registry.find_exact(
            "report", WORKSPACE, "other-version"
        ) == []

        assert registry.find_exact(
            "report", WORKSPACE, VERSION,
            entity_type="APP",
        ) == []
    finally:
        registry.close()


def test_persistence_and_unique_ids(tmp_path):
    db_path = tmp_path / "registry.db"

    first = EntityRegistry(db_path)
    register_report(first, "file_12")
    first.close()

    second = EntityRegistry(db_path)

    try:
        assert second.get_entity(
            "file_12", WORKSPACE, VERSION
        ) is not None

        with pytest.raises(sqlite3.IntegrityError):
            register_report(second, "file_12")
    finally:
        second.close()
