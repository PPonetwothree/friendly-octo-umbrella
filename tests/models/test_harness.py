"""End-to-end checks of the Phase 2 harness on synthetic data (not results)."""
import json

import numpy as np
import polars as pl
import pytest

from fraulice.data.clean import clean_paysim
from fraulice.data.elliptic import load_elliptic, tidy_elliptic
from fraulice.data.split import SplitSpec, assign_split
from fraulice.eval.metrics import best_f1_threshold
from fraulice.experiments.report import build_report
from fraulice.experiments.tabular import feature_columns, load_elliptic_labelled, run_all
from fraulice.features import registry
from fraulice.features.account import ACCOUNT_FEATURE_NAMES, build_account_features
from fraulice.features.transaction import build_transaction_features
from fraulice.utils.config import load_config
from tests.fixtures.synthetic import make_paysim, write_elliptic

REAL_CFG = load_config("configs/models/baselines.yaml")
FS = REAL_CFG["feature_sets"]
SENDER = set(FS["B1"]["exclude"])
FAST = {"logreg": {}, "xgboost": {"n_estimators": 30, "early_stopping_rounds": 5, "n_jobs": 1}}


@pytest.fixture(scope="module")
def paysim_run(tmp_path_factory):
    clean, _ = clean_paysim(make_paysim(n_steps=96, rows_per_step=60, seed=11))
    clean = assign_split(clean, SplitSpec(60, 78, 0))
    df = build_transaction_features(clean).join(build_account_features(clean), on="row_id")
    cfg = {**REAL_CFG, "seeds": [0, 1], "bootstrap": 20, "models": FAST,
           "ablation_runs": ["A1", "B2"],
           "dataset": {**REAL_CFG["dataset"], "regimes": {"boundary": 85,
                                                          "names": ["high_volume", "low_volume"]}}}
    out = tmp_path_factory.mktemp("paysim")
    return out, run_all(df, cfg, out), df, cfg


def test_real_feature_sets_respect_availability_and_exclusions():
    a1, a2, b1, b2, l1 = (set(feature_columns(FS[k])) for k in ("A1", "A2", "B1", "B2", "L1"))
    after = set(registry.select(("after_txn",), include_non_default=True))
    assert not a1 & set(ACCOUNT_FEATURE_NAMES) and set(ACCOUNT_FEATURE_NAMES) <= a2
    assert not (a1 | a2 | b1 | b2) & after
    assert SENDER <= a1 and not SENDER & (b1 | b2 | l1)
    assert b1 == a1 - SENDER and b2 == a2 - SENDER
    assert after - SENDER <= l1
    assert "day_index" not in a1 | a2 | b1 | b2 | l1


def test_exclude_must_name_real_features():
    with pytest.raises(ValueError):
        feature_columns({**FS["A1"], "exclude": ["not_a_feature"]})


def test_expected_runs_and_selection(paysim_run):
    out, summary, _, _ = paysim_run
    assert "A1/flagged_rule/seed0" in summary["runs"]
    assert "A1/logreg/seed0" in summary["runs"] and "A1/logreg/seed1" not in summary["runs"]
    assert "B2/xgboost/seed1" in summary["runs"]
    sel = summary["selected_for_leakage_run"]
    assert "B2" in sel["rule"]
    vals = sel["val_pr_auc_by_model"]
    assert sel["model"] == max(vals, key=vals.get)
    assert any(r.startswith("L1/" + sel["model"]) for r in summary["runs"])
    assert not SENDER & set(summary["feature_sets"]["L1"])


def test_threshold_comes_from_validation_scores(paysim_run):
    out, _, df, _ = paysim_run
    d = out / "B2" / "logreg" / "seed0"
    m = json.loads((d / "metrics.json").read_text())
    scores = pl.read_parquet(d / "scores.parquet")
    assert set(scores["split"].unique()) == {"val", "test"}  # no train scores saved
    assert m["test"]["regimes"]["high_volume"]["time"][1] == 85
    assert "pr_auc_ci95" in m["test"]["all"] and "pr_auc_ci95" not in m["val"]["all"]
    assert "transfer_cashout" in m["test"] and "per_period" in m["test"]
    val = scores.filter(pl.col("split") == "val").join(
        df.select(pl.col("row_id").alias("id"), "isFraud"), on="id")
    assert m["val"]["all"]["rows"] == val.height
    t = best_f1_threshold(val["isFraud"].to_numpy(), val["score"].to_numpy().astype(float))
    assert m["threshold_from_val"] == pytest.approx(t, rel=1e-5)


def test_paysim_report_builds(paysim_run, tmp_path):
    out, _, _, cfg = paysim_run
    text = build_report(out, tmp_path, {**cfg, "main_sets": ["B2"]}).read_text(encoding="utf-8")
    assert "Main results: B2" in text and "XGBoost" in text and "isFlaggedFraud rule" in text
    assert "TRANSFER/CASH_OUT" in text
    assert list(tmp_path.glob("*_B2_per_period.png"))


def test_elliptic_run_uses_labelled_nodes_only(tmp_path):
    raw = tmp_path / "raw"
    write_elliptic(raw, n_steps=12, per_step=60, seed=2)
    files = {"features": "elliptic_txs_features.csv", "classes": "elliptic_txs_classes.csv",
             "edges": "elliptic_txs_edgelist.csv"}
    tidy_elliptic(load_elliptic(raw, files)).nodes.write_parquet(tmp_path / "nodes.parquet")
    df = load_elliptic_labelled(tmp_path / "nodes.parquet", train_end=7, val_end=9)
    assert df["label"].null_count() == 0

    cfg = load_config("configs/models/elliptic_baselines.yaml")
    cfg = {**cfg, "seeds": [0], "bootstrap": 10, "models": FAST,
           "dataset": {**cfg["dataset"], "regimes": {"boundary": 10,
                                                     "names": ["before_shutdown",
                                                               "after_shutdown"]}}}
    summary = run_all(df, cfg, tmp_path / "exp")
    assert summary["feature_sets"]["LF"] and all(
        c.startswith("local_") for c in summary["feature_sets"]["LF"])
    assert len(summary["feature_sets"]["AF"]) > len(summary["feature_sets"]["LF"])
    m = json.loads((tmp_path / "exp" / "AF" / "logreg" / "seed0" / "metrics.json").read_text())
    assert m["test"]["all"]["rows"] == int((df["split"] == "test").sum())
    assert [p["first_time"] for p in m["test"]["per_period"]] == [10, 11, 12]
    assert "transfer_cashout" not in m["test"]
    text = build_report(tmp_path / "exp", tmp_path / "rep", cfg).read_text(encoding="utf-8")
    assert "Before shutdown" in text
    assert np.isfinite(m["threshold_from_val"])
