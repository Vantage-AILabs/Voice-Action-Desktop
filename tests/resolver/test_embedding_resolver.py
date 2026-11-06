
import numpy as np

from src.resolver.registry import EntityRegistry
from src.resolver.embedding_resolver import EmbeddingResolver


WORKSPACE = "fixture-01"
VERSION = "workspace-v001"


class FakeEncoder:
    VECTORS = {
        "archive": [1, 0, 0],
        "old files": [1, 0, 0],
        "past documents": [1, 0, 0],
        "old paperwork": [1, 0, 0],

        "chrome": [0, 1, 0],
        "browser": [0, 1, 0],

        "report.pdf": [0, 0, 1],
        "report": [0, 0, 1],
        "receipts": [0, 0, 1],
        "payment receipts": [0, 0, 1],

        "unrelated": [-1, 0, 0],
    }

    def __init__(self):
        self.calls = 0

    def encode(self, texts, **kwargs):
        self.calls += 1
        return np.array(
            [self.VECTORS[text.casefold()] for text in texts],
            dtype=np.float32,
        )


def make_resolver(tmp_path):
    registry = EntityRegistry(tmp_path / "registry.db")

    items = [
        ("folder_04", "FOLDER", "Archive", ["old files"]),
        ("app_chrome", "APP", "Chrome", ["browser"]),
        ("file_12", "FILE", "report.pdf", ["report"]),
        ("file_31", "FILE", "report.pdf", ["report"]),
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

    encoder = FakeEncoder()
    resolver = EmbeddingResolver(registry, encoder)

    return registry, resolver, encoder


def test_semantic_candidate(tmp_path):
    registry, resolver, _ = make_resolver(tmp_path)
    try:
        result = resolver.resolve(
            "past documents",
            WORKSPACE,
            VERSION,
            entity_type="FOLDER",
        )

        assert result["status"] == "semantic_candidate"
        assert result["match_method"] == "embedding"
        assert result["candidates"][0]["entity_id"] == "folder_04"
    finally:
        registry.close()


def test_duplicate_names_remain_ambiguous(tmp_path):
    registry, resolver, _ = make_resolver(tmp_path)
    try:
        result = resolver.resolve(
            "report.pdf",
            WORKSPACE,
            VERSION,
            entity_type="FILE",
            top_k=1,
        )

        assert result["status"] == "ambiguous"
        assert result["total_candidates"] == 2
        assert len(result["candidates"]) == 1
    finally:
        registry.close()


def test_workspace_and_type_isolation(tmp_path):
    registry, resolver, _ = make_resolver(tmp_path)
    try:
        assert resolver.resolve(
            "past documents",
            "other-workspace",
            VERSION,
        )["status"] == "not_found"

        assert resolver.resolve(
            "past documents",
            WORKSPACE,
            VERSION,
            entity_type="APP",
        )["status"] == "not_found"
    finally:
        registry.close()


def test_low_similarity_returns_not_found(tmp_path):
    registry, resolver, _ = make_resolver(tmp_path)
    try:
        result = resolver.resolve(
            "unrelated",
            WORKSPACE,
            VERSION,
            entity_type="FOLDER",
        )

        assert result["status"] == "not_found"
        assert result["candidates"] == []
    finally:
        registry.close()


def test_embedding_cache_reused(tmp_path):
    registry, resolver, encoder = make_resolver(tmp_path)
    try:
        resolver.resolve(
            "past documents", WORKSPACE, VERSION,
            entity_type="FOLDER",
        )

        resolver.resolve(
            "old paperwork", WORKSPACE, VERSION,
            entity_type="FOLDER",
        )

        # Once for aliases, once for each query.
        assert encoder.calls == 3
    finally:
        registry.close()


def test_cache_updates_after_registration(tmp_path):
    registry, resolver, _ = make_resolver(tmp_path)
    try:
        resolver.resolve(
            "past documents", WORKSPACE, VERSION,
            entity_type="FOLDER",
        )

        registry.register_entity(
            entity_id="folder_05",
            entity_type="FOLDER",
            display_name="Receipts",
            workspace_id=WORKSPACE,
            workspace_version=VERSION,
            aliases=[],
        )

        result = resolver.resolve(
            "payment receipts",
            WORKSPACE,
            VERSION,
            entity_type="FOLDER",
        )

        assert result["candidates"][0]["entity_id"] == "folder_05"
    finally:
        registry.close()
