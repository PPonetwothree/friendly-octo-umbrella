"""Load YAML configs and resolve paths against the repository root."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML file. Relative paths are taken from the repository root."""
    p = Path(path)
    if not p.is_absolute():
        p = REPO_ROOT / p
    with p.open() as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config {p} did not parse to a mapping")
    return cfg


def resolve(path: str | Path, root: Path | None = None) -> Path:
    """Turn a config path into an absolute path."""
    p = Path(path)
    return p if p.is_absolute() else (root or REPO_ROOT) / p
