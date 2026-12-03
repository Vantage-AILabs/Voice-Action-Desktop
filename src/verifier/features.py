"""Pack producer evidence for the verifier pilot."""
import json
from math import isfinite
from pathlib import Path
from typing import Mapping


_SCHEMA = json.loads(
    (Path(__file__).resolve().parents[2] / "schemas" / "feature_schema.json")
    .read_text(encoding="utf-8")
)
FEATURE_NAMES = tuple(_SCHEMA["features"])
FEATURE_SCHEMA_VERSION = _SCHEMA["version"]


def pack_features(evidence: Mapping[str, float | bool | None]) -> list[float]:
    """Return ordered raw values followed by 1 for missing and 0 for present."""
    unknown = evidence.keys() - set(FEATURE_NAMES)
    if unknown:
        raise ValueError(f"Unknown verifier features: {sorted(unknown)}")
    values = []
    missing = []
    for name in FEATURE_NAMES:
        value = evidence.get(name)
        if value is not None and (
            not isinstance(value, (int, float)) or not isfinite(value)
        ):
            raise ValueError(f"Invalid verifier feature: {name}")
        values.append(float(value) if value is not None else 0.0)
        missing.append(float(value is None))
    return values + missing
