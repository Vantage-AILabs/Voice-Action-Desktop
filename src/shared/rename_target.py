"""Canonical spelling of explicitly spoken rename targets."""
import re


def canonical_rename_target(value: str) -> str:
    return re.sub(r"\s+dot\s+(pdf)\Z", r".\1", value, flags=re.IGNORECASE)
