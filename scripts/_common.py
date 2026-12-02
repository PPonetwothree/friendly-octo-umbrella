"""Shared argument parsing for the CLI scripts."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python scripts/x.py` without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def parser(description: str, default_config: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=default_config, help="YAML config (default: %(default)s)")
    return p
