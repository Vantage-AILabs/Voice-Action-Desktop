
import numpy as np

from src.resolver.registry import ENTITY_TYPES


class EmbeddingResolver:
    """
    Rank registry entities with normalized semantic embeddings.

    The returned scores are similarity scores, not probabilities
    or authorization decisions.
    """

    def __init__(
        self,
        registry,
        encoder,
        min_similarity=0.45,
        ambiguity_margin=0.05,
    ):
        if not 0 <= min_similarity <= 1:
            raise ValueError("Invalid similarity threshold.")

        if not 0 <= ambiguity_margin <= 1:
            raise ValueError("Invalid ambiguity margin.")

        self.registry = registry
        self.encoder = encoder
        self.min_similarity = min_similarity
        self.ambiguity_margin = ambiguity_margin

        # Cache alias embeddings by workspace and entity type.
        self._cache = {}

    def _encode(self, texts):
        vectors = np.asarray(
            self.encoder.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )

        if (
            vectors.ndim != 2
            or vectors.shape[0] != len(texts)
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("Invalid embedding output.")

        norms = np.linalg.norm(
            vectors, axis=1, keepdims=True
        )

        if np.any(norms < 1e-12):
            raise ValueError("Zero-length embedding.")

        return vectors / norms

    def _get_index(
        self,
        workspace_id,
        workspace_version,
        entity_type,
    ):
        entries = self.registry.list_search_entries(
            workspace_id=workspace_id,
            workspace_version=workspace_version,
            entity_type=entity_type,
        )

        cache_key = (
            workspace_id,
            workspace_version,
            entity_type,
        )

        # Detect changes in registry contents.
        signature = tuple(
            (
                item["entity_id"],
                item["entity_type"],
                item["display_name"],
                item["alias"],
            )
            for item in entries
        )

        cached = self._cache.get(cache_key)

        if cached is None or cached["signature"] != signature:
            vectors = (
                self._encode([item["alias"] for item in entries])
                if entries else None
            )

            cached = {
                "signature": signature,
                "entries": entries,
                "vectors": vectors,
            }
            self._cache[cache_key] = cached

        return cached

    def resolve(
        self,
        query,
        workspace_id,
        workspace_version,
        entity_type=None,
        top_k=5,
    ):
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be positive.")

        if entity_type is not None and entity_type not in ENTITY_TYPES:
            raise ValueError("Unsupported entity type.")

        if not isinstance(query, str) or not query.strip():
            return {
                "status": "not_found",
                "match_method": None,
                "candidates": [],
                "total_candidates": 0,
            }

        # First preserve exact matching behavior.
        exact = self.registry.find_exact(
            query,
            workspace_id,
            workspace_version,
            entity_type=entity_type,
        )

        if exact:
            candidates = [
                {
                    "entity_id": item["entity_id"],
                    "entity_type": item["entity_type"],
                    "display_name": item["display_name"],
                    "score": 1.0,
                }
                for item in exact
            ]

            return {
                "status": (
                    "unique_exact"
                    if len(candidates) == 1
                    else "ambiguous"
                ),
                "match_method": "exact",
                "candidates": candidates[:top_k],
                "total_candidates": len(candidates),
            }

        # Obtain embeddings for aliases in this workspace.
        index = self._get_index(
            workspace_id,
            workspace_version,
            entity_type,
        )

        entries = index["entries"]
        vectors = index["vectors"]

        if not entries:
            return {
                "status": "not_found",
                "match_method": "embedding",
                "candidates": [],
                "total_candidates": 0,
            }

        query_vector = self._encode([query])[0]

        # Cosine similarity of normalized vectors.
        similarities = vectors @ query_vector

        best_by_entity = {}

        for item, similarity in zip(entries, similarities):
            score = float(similarity)

            if score < self.min_similarity:
                continue

            entity_id = item["entity_id"]
            previous = best_by_entity.get(entity_id)

            if previous is None or score > previous["score"]:
                best_by_entity[entity_id] = {
                    "entity_id": entity_id,
                    "entity_type": item["entity_type"],
                    "display_name": item["display_name"],
                    "matched_alias": item["alias"],
                    "score": score,
                }

        ranked = sorted(
            best_by_entity.values(),
            key=lambda item: (
                -item["score"],
                item["entity_id"],
            ),
        )

        if not ranked:
            status = "not_found"
        elif (
            len(ranked) >= 2
            and ranked[0]["score"] - ranked[1]["score"]
            < self.ambiguity_margin
        ):
            status = "ambiguous"
        else:
            status = "semantic_candidate"

        candidates = ranked[:top_k]

        for item in candidates:
            item["score"] = round(item["score"], 4)

        return {
            "status": status,
            "match_method": "embedding",
            "candidates": candidates,
            "total_candidates": len(ranked),
        }
