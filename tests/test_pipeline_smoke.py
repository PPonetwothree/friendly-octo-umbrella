"""End-to-end run of every Phase 1 script on synthetic data."""
import json
import subprocess
import sys
from pathlib import Path

import polars as pl
import yaml

REPO = Path(__file__).resolve().parents[1]


def _real_outputs() -> dict[str, tuple[int, int]]:
    """(mtime, size) of every real data file the pipeline could write."""
    out = {}
    for d in ("data", "reports"):
        for p in (REPO / d).rglob("*"):
            if p.is_file():
                st = p.stat()
                out[str(p)] = (st.st_mtime_ns, st.st_size)
    return out


def test_phase1_pipeline_runs_end_to_end(tmp_path):
    before = _real_outputs()
    subprocess.run([sys.executable, str(REPO / "scripts/smoke_test.py"), "--out", str(tmp_path)],
                   check=True, cwd=REPO, capture_output=True)
    assert _real_outputs() == before, "smoke run modified real data/ or reports/ files"

    feats = pl.read_parquet(tmp_path / "processed/features_txn.parquet")
    assert set(feats["split"].unique()) <= {"train", "val", "test", "gap"}
    assert (tmp_path / "processed/features_account.parquet").exists()
    splits = json.loads((tmp_path / "processed/splits.json").read_text())
    s = splits["stats"]
    assert s["train"]["last_step"] < s["val"]["first_step"] <= s["val"]["last_step"] < s["test"]["first_step"]
    for f in ("eda.md", "summary.json", "01_volume_fraud_per_day.png"):
        assert (tmp_path / "reports/eda/paysim" / f).exists()
    assert (tmp_path / "interim/elliptic_nodes.parquet").exists()
    catalog = json.loads((tmp_path / "processed/feature_catalog.json").read_text())
    assert "balance_error_orig" not in catalog["default_feature_set"]


def test_smoke_config_redirects_every_feature_output():
    cfg = yaml.safe_load((REPO / "configs/data/paysim.yaml").read_text())
    src = (REPO / "scripts/smoke_test.py").read_text()
    assert 'for key, path in p["features"].items()' in src
    assert set(cfg["features"]) >= {"output", "account_output"}
