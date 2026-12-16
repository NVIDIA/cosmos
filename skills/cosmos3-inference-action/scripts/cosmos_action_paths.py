"""Locate Action inputs shared by the Cosmos notebooks and their Framework runtime."""

import os
from pathlib import Path

ACTION_SKILL = Path(__file__).resolve().parents[1]
COOKBOOK = Path("cookbooks/cosmos3/generator/action")


def action_asset(name):
    """Prefer the packaged fixture, then use the larger dataset in the Framework checkout."""
    path = Path(name)
    if path.is_absolute():
        if path.exists():
            return path.resolve()
        raise FileNotFoundError(path)

    relative = path.relative_to(COOKBOOK) if path.is_relative_to(COOKBOOK) else path
    packaged = ACTION_SKILL / relative
    if packaged.exists():
        return packaged.resolve()

    runtime = os.environ.get("COSMOS_ROOT")
    if runtime:
        candidate = Path(runtime) / COOKBOOK / relative
        if candidate.exists():
            return candidate.resolve()
        raise FileNotFoundError(f"Action input missing from {packaged} and {candidate}")
    raise FileNotFoundError(f"Input {packaged} is not packaged; set COSMOS_ROOT for Framework data")
