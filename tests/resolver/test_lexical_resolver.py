
from src.resolver.registry import EntityRegistry
from src.resolver.lexical_resolver import LexicalResolver


WORKSPACE = "fixture-01"
VERSION = "workspace-v001"


def make_resolver(tmp_path):
    registry = EntityRegistry(tmp_path / "entities.db")

    items = [
        ("file_12", "FILE", "report.pdf", ["report"]),
        ("file_31", "FILE", "report.pdf", ["report"]),
        ("folder_04", "FOLDER", "Archive", ["old files"]),
        ("app_chrome", "APP", "Chrome", ["Google Chrome"]),
    ]

    for entity_id, kind, name, aliases in items:
        registry.register_entity(
            entity_id=entity_id,
            entity_type=kind,
            display_name=name,
            workspace_id=WORKSPACE,
            workspace_version=VERSION,
            aliases=aliases,
        )

    return registry, LexicalResolver(registry)


def test_exact_alias(tmp_path):
    registry, resolver = make_resolver(tmp_path)

    try:
        result = resolver.resolve(
            "GOOGLE CHROME", WORKSPACE, VERSION,
            entity_type="APP",
        )

        assert result["status"] == "unique_exact"
        assert result["candidates"][0]["entity_id"] == "app_chrome"
        assert result["candidates"][0]["score"] == 1.0
    finally:
        registry.close()


def test_fuzzy_typo(tmp_path):
    registry, resolver = make_resolver(tmp_path)

    try:
        result = resolver.resolve(
            "Archve", WORKSPACE, VERSION,
            entity_type="FOLDER",
        )

        assert result["status"] == "fuzzy_candidate"
        assert result["candidates"][0]["entity_id"] == "folder_04"
        assert result["match_method"] == "fuzzy"
    finally:
        registry.close()


def test_ambiguous_exact_name(tmp_path):
    registry, resolver = make_resolver(tmp_path)

    try:
        result = resolver.resolve(
            "report.pdf", WORKSPACE, VERSION,
            entity_type="FILE",
        )

        assert result["status"] == "ambiguous"

        assert {
            item["entity_id"]
            for item in result["candidates"]
        } == {"file_12", "file_31"}
    finally:
        registry.close()


def test_ambiguous_fuzzy_name(tmp_path):
    registry, resolver = make_resolver(tmp_path)

    try:
        result = resolver.resolve(
            "repot.pdf", WORKSPACE, VERSION,
            entity_type="FILE",
        )

        assert result["status"] == "ambiguous"
        assert len(result["candidates"]) == 2
    finally:
        registry.close()


def test_workspace_and_type_isolation(tmp_path):
    registry, resolver = make_resolver(tmp_path)

    try:
        assert resolver.resolve(
            "Archive", "other-workspace", VERSION
        )["status"] == "not_found"

        assert resolver.resolve(
            "Archive", WORKSPACE, VERSION,
            entity_type="APP",
        )["status"] == "not_found"
    finally:
        registry.close()


def test_unknown_entity(tmp_path):
    registry, resolver = make_resolver(tmp_path)

    try:
        result = resolver.resolve(
            "zzzzzzzzzz",
            WORKSPACE,
            VERSION,
            entity_type="FILE",
        )

        assert result["status"] == "not_found"
        assert result["candidates"] == []
    finally:
        registry.close()
