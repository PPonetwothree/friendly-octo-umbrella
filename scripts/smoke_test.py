"""Run the whole Phase 1 pipeline on small SYNTHETIC data in a throwaway folder.

This proves the scripts work together. It does not touch data/ or reports/, and
nothing it produces is a result: the input is generated noise (tests/fixtures).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from tests.fixtures.synthetic import write_elliptic, write_paysim_csv  # noqa: E402


def run(script: str, cfg: Path, *extra: str) -> None:
    subprocess.run([sys.executable, str(REPO / "scripts" / script), "--config", str(cfg), *extra],
                   check=True, cwd=REPO)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=None, help="folder to write into (default: temp)")
    root = (ap.parse_args().out or Path(tempfile.mkdtemp(prefix="fraulice_smoke_"))).resolve()
    root.mkdir(parents=True, exist_ok=True)
    print(f"Smoke run in {root} (SYNTHETIC DATA – not results)")

    p = yaml.safe_load((REPO / "configs/data/paysim.yaml").read_text())
    p["raw_file"] = str(root / "raw/paysim_sample.csv")
    p["interim_file"] = str(root / "interim/paysim.parquet")
    p["manifest"] = str(root / "manifest.json")
    p["quality_report_dir"] = str(root / "reports/data_quality")
    p["eda_dir"] = str(root / "reports/eda/paysim")
    p["split"]["output"] = str(root / "processed/splits.json")
    p["split"]["report_dir"] = str(root / "reports/splits")
    p["split"]["propose"]["min_fraud_per_split"] = 10
    # Redirect EVERY feature output (not just the ones known today) into the temp folder,
    # so a new output key can never make the smoke run overwrite real data/processed files.
    for key, path in p["features"].items():
        p["features"][key] = str(root / "processed" / Path(path).name)
    # The repo config holds the boundaries frozen for the REAL file; the synthetic sample
    # has far fewer steps, so start from "not frozen" and exercise the propose step.
    p["split"]["train_end_step"] = None
    p["split"]["val_end_step"] = None
    pcfg = root / "paysim.yaml"
    pcfg.write_text(yaml.safe_dump(p))

    write_paysim_csv(Path(p["raw_file"]))
    run("ingest_paysim.py", pcfg)
    run("eda_paysim.py", pcfg)
    run("split_paysim.py", pcfg)  # proposal only

    # Freeze the proposal, as a human would after reviewing it.
    import json

    spec = json.loads((root / "reports/splits/paysim_proposal.json").read_text())["spec"]
    p["split"]["train_end_step"], p["split"]["val_end_step"] = spec["train_end_step"], spec["val_end_step"]
    pcfg.write_text(yaml.safe_dump(p))
    run("split_paysim.py", pcfg)
    run("build_features.py", pcfg)

    e = yaml.safe_load((REPO / "configs/data/elliptic.yaml").read_text())
    e["raw_dir"] = str(root / "raw/elliptic")
    e["interim_nodes"] = str(root / "interim/elliptic_nodes.parquet")
    e["interim_edges"] = str(root / "interim/elliptic_edges.parquet")
    e["manifest"] = str(root / "manifest.json")
    e["quality_report_dir"] = str(root / "reports/data_quality")
    e["eda_dir"] = str(root / "reports/eda/elliptic")
    e["graph_features"] = str(root / "processed/elliptic_graph_features.parquet")
    e["split"].update({"train_end_step": 7, "val_end_step": 9})
    ecfg = root / "elliptic.yaml"
    ecfg.write_text(yaml.safe_dump(e))
    write_elliptic(Path(e["raw_dir"]))
    run("ingest_elliptic.py", ecfg)
    run("build_graph_features.py", pcfg, "--elliptic-config", str(ecfg))
    print(f"Smoke run complete: {root}")


if __name__ == "__main__":
    main()
