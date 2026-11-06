
from pathlib import Path
from tempfile import TemporaryDirectory

from sentence_transformers import SentenceTransformer

from src.resolver.registry import EntityRegistry
from src.resolver.embedding_resolver import EmbeddingResolver


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    print("Loading MiniLM...")

    encoder = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
    )

    print(
        "Embedding dimension:",
        encoder.get_sentence_embedding_dimension(),
    )

    assert encoder.get_sentence_embedding_dimension() == 384

    with TemporaryDirectory() as directory:
        registry = EntityRegistry(
            Path(directory) / "entities.db"
        )

        try:
            entities = [
                ("file_12", "FILE", "report.pdf", ["report"]),
                ("file_31", "FILE", "report.pdf", ["report"]),
                ("folder_04", "FOLDER", "Archive",
                 ["old files", "previous documents"]),
                ("app_chrome", "APP", "Chrome",
                 ["web browser"]),
            ]

            for entity_id, kind, name, aliases in entities:
                registry.register_entity(
                    entity_id=entity_id,
                    entity_type=kind,
                    display_name=name,
                    workspace_id="fixture-01",
                    workspace_version="workspace-v001",
                    aliases=aliases,
                )

            resolver = EmbeddingResolver(
                registry=registry,
                encoder=encoder,
            )

            queries = [
                ("Archive", "FOLDER"),
                ("old documents", "FOLDER"),
                ("web browsing app", "APP"),
                ("report.pdf", "FILE"),
            ]

            for query, entity_type in queries:
                result = resolver.resolve(
                    query=query,
                    workspace_id="fixture-01",
                    workspace_version="workspace-v001",
                    entity_type=entity_type,
                    top_k=5,
                )

                print(f"\nQuery: {query}")
                print("Status:", result["status"])
                print("Method:", result["match_method"])

                for candidate in result["candidates"]:
                    print(
                        candidate["entity_id"],
                        candidate["display_name"],
                        candidate["score"],
                    )

                # Exact duplicate names must stay ambiguous.
                if query == "report.pdf":
                    assert result["status"] == "ambiguous"
                    assert result["total_candidates"] == 2

                if query == "Archive":
                    assert result["status"] == "unique_exact"

        finally:
            registry.close()

    print("\nMINILM EMBEDDING SMOKE: PASSED")


if __name__ == "__main__":
    main()
