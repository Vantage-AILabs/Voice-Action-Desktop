
import re
from difflib import SequenceMatcher

from src.resolver.registry import normalize_alias


def lexical_tokens(text):
    """Split normalized names into word-like tokens."""
    normalized = normalize_alias(text)
    return set(re.findall(r"[^\W_]+", normalized))


def similarity(query, candidate):
    """Compare strings using character and token similarity."""

    query = normalize_alias(query)
    candidate = normalize_alias(candidate)

    if not query or not candidate:
        return 0.0

    if query == candidate:
        return 1.0

    char_score = SequenceMatcher(
        None, query, candidate
    ).ratio()

    query_tokens = lexical_tokens(query)
    candidate_tokens = lexical_tokens(candidate)

    union = query_tokens | candidate_tokens
    token_score = (
        len(query_tokens & candidate_tokens) / len(union)
        if union else 0.0
    )

    return max(char_score, token_score)


class LexicalResolver:

    def __init__(
        self,
        registry,
        min_similarity=0.80,
        ambiguity_margin=0.08,
    ):
        self.registry = registry
        self.min_similarity = min_similarity
        self.ambiguity_margin = ambiguity_margin

    def resolve(
        self,
        query,
        workspace_id,
        workspace_version,
        entity_type=None,
        top_k=5,
    ):
        if top_k < 1:
            raise ValueError("top_k must be positive.")

        if not isinstance(query, str) or not query.strip():
            return {
                "status": "not_found",
                "match_method": None,
                "candidates": [],
            }

        # Phase 1: exact name or alias.
        exact = self.registry.find_exact(
            name=query,
            workspace_id=workspace_id,
            workspace_version=workspace_version,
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
            }

        # Phase 2: fuzzy matching over the alias registry.
        entries = self.registry.list_search_entries(
            workspace_id=workspace_id,
            workspace_version=workspace_version,
            entity_type=entity_type,
        )

        best_by_entity = {}

        for item in entries:
            score = similarity(query, item["alias"])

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
                    "score": round(score, 4),
                }

        ranked = sorted(
            best_by_entity.values(),
            key=lambda item: (-item["score"], item["entity_id"]),
        )

        if not ranked:
            return {
                "status": "not_found",
                "match_method": "fuzzy",
                "candidates": [],
            }

        if (
            len(ranked) > 1
            and ranked[0]["score"] - ranked[1]["score"]
            < self.ambiguity_margin
        ):
            status = "ambiguous"
        else:
            status = "fuzzy_candidate"

        return {
            "status": status,
            "match_method": "fuzzy",
            "candidates": ranked[:top_k],
        }
