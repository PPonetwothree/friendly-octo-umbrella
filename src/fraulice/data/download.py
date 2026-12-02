"""Dataset acquisition and integrity checking.

Two jobs:

1. Fetch a dataset from Kaggle with the user's own credentials, or detect a file the
   user downloaded by hand into ``data/raw/``.
2. Record a SHA-256 hash of every raw file in ``data/manifest.json`` and refuse to run
   on a file whose hash later changes. A silently changed raw file is the most basic
   way an experiment stops being reproducible.
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from fraulice.utils.io import read_json, write_json
from fraulice.utils.logging import get_logger

log = get_logger(__name__)

CHUNK = 1 << 20  # 1 MiB


class IntegrityError(RuntimeError):
    """A raw file does not match the hash recorded in the manifest."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(manifest_path: Path) -> dict:
    return read_json(manifest_path) if manifest_path.exists() else {"files": {}}


def register_or_verify(path: Path, manifest_path: Path, key: str | None = None) -> str:
    """Record the file's hash on first sight; verify it on every later call.

    Returns the hash. Raises IntegrityError if the file changed.
    """
    if not path.exists():
        raise FileNotFoundError(path)
    key = key or path.name
    manifest = load_manifest(manifest_path)
    digest = sha256_file(path)
    entry = manifest["files"].get(key)
    if entry is None:
        manifest["files"][key] = {
            "sha256": digest,
            "bytes": path.stat().st_size,
            "registered_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        write_json(manifest, manifest_path)
        log.info("Registered %s in manifest (sha256 %s…)", key, digest[:12])
    elif entry["sha256"] != digest:
        raise IntegrityError(
            f"{key} has changed since it was registered.\n"
            f"  recorded: {entry['sha256']}\n  current:  {digest}\n"
            "If the change is intended, delete its entry from the manifest and re-run."
        )
    else:
        log.info("Verified %s against manifest", key)
    return digest


def kaggle_download(slug: str, dest: Path) -> None:
    """Download and unzip a Kaggle dataset using the Kaggle CLI.

    Credentials come from ~/.kaggle/kaggle.json (or KAGGLE_USERNAME / KAGGLE_KEY).
    They are never read or stored by this project.
    """
    if shutil.which("kaggle") is None:
        raise RuntimeError(
            "The Kaggle CLI is not installed. Either `pip install kaggle` and set up "
            "~/.kaggle/kaggle.json, or download the dataset manually from "
            f"https://www.kaggle.com/datasets/{slug} and unzip it into {dest}."
        )
    dest.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s into %s", slug, dest)
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", slug, "-p", str(dest), "--unzip"],
        check=True,
    )
