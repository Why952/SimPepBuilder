"""Negative-library registry helpers for multi-peptide dataset construction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional


DEFAULT_REGISTRY_FILENAME = "negative_candidate_libraries.json"


def default_registry_path() -> str:
    """Return the default negative-library registry filename."""
    return DEFAULT_REGISTRY_FILENAME


def load_negative_library_registry(config_path: Optional[str]) -> Dict[str, str]:
    """Load the peptide-type to negative-library mapping from JSON."""
    if not config_path:
        return {}

    path = Path(config_path)
    if not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Negative-library registry must be a JSON object: {path}")
    return {str(key): str(value) for key, value in data.items()}


def resolve_negative_source(
    negative_source: Optional[str],
    peptide_type: Optional[str],
    registry_path: Optional[str],
) -> str:
    """Resolve the negative-source file from either an explicit path or a registry entry."""
    if negative_source:
        direct_path = Path(negative_source)
        if not direct_path.exists():
            raise FileNotFoundError(f"Negative candidate file not found: {negative_source}")
        return str(direct_path)

    if not peptide_type:
        raise ValueError("Either --negative-source or --peptide-type must be provided.")

    registry = load_negative_library_registry(registry_path)
    if peptide_type not in registry:
        available = ", ".join(sorted(registry)) if registry else "none"
        raise ValueError(
            f"Peptide type {peptide_type!r} was not found in the negative-library registry. "
            f"Available types: {available}."
        )

    configured_path = Path(registry[peptide_type])
    if configured_path.is_absolute() or not registry_path:
        resolved_path = configured_path
    else:
        resolved_path = Path(registry_path).parent / configured_path

    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Negative candidate file for peptide type {peptide_type!r} was not found: "
            f"{resolved_path}"
        )
    return str(resolved_path)
