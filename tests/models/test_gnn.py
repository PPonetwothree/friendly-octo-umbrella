"""Phase 4 GNNs: neighbour lookup, causality (no information from the future), runners."""
import json

import numpy as np
import polars as pl
import pytest
import torch

from fraulice.data.clean import clean_paysim
from fraulice.data.elliptic import load_elliptic, tidy_elliptic
from fraulice.data.split import SplitSpec, assign_split, split_expr
from fraulice.experiments.gnn import run_elliptic, run_paysim
from fraulice.features.account import build_account_features
from fraulice.features.transaction import build_transaction_features
from fraulice.models.gnn import score_nodes, train_node_classifier
from fraulice.models.temporal_edge import (build_edge_data, recent_neighbours, score_edges,
                                           train_edge_model)
from fraulice.utils.config import load_config
from tests.fixtures.synthetic import make_paysim, write_elliptic

FAST_NODE = {"hidden": 8, "dropout": 0.0, "lr": 0.01, "epochs": 20, "patience": 5, "threads": 1}
FAST_EDGE = {"hidden": 8, "batch_size": 256, "epochs": 2, "patience": 1, "threads": 1}


def test_recent_neighbours_strictly_earlier_most_recent_first():
    acct = np.array([7, 7, 7, 7, 3])
    step = np.array([1, 2, 2, 5, 2])
    row = np.arange(5)
    nb = recent_neighbours(acct, step, row, acct, step, k=3)
    assert nb[0].tolist() == [-1, -1, -1]        # nothing before step 1
    assert nb[1].tolist() == [0, -1, -1]         # same-step row 2 excluded
    assert nb[2].tolist() == [0, -1, -1]
    assert nb[3].tolist() == [2, 1, 0]           # most recent first
    assert nb[4].tolist() == [-1, -1, -1]        # other account


def _paysim_table(n_steps=72, seed=21):
    clean, _ = clean_paysim(make_paysim(n_steps=n_steps, rows_per_step=40, seed=seed))
    clean = assign_split(clean, SplitSpec(40, 56, 0))
    return (build_transaction_features(clean).join(build_account_features(clean), on="row_id")
            .sort("row_id"))


def _edge_inputs(df):
    names = pl.concat([df["nameOrig"], df["nameDest"]]).unique().sort()
    code = dict(zip(names.to_list(), range(len(names))))
    o = df["nameOrig"].replace_strict(code, return_dtype=pl.Int64).to_numpy()
    d = df["nameDest"].replace_strict(code, return_dtype=pl.Int64).to_numpy()
    X = df.select("log_amount", "type_TRANSFER", "type_CASH_OUT", "hour_of_day").to_numpy().astype(np.float32)
    return X, df["step"].to_numpy().astype(np.int64), o, d


def test_edge_neighbours_never_look_forward():
    df = _paysim_table()
    X, step, o, d = _edge_inputs(df)
    data = build_edge_data(X, X, step, o, d, (df["split"] == "train").to_numpy())
    for nb in (data.nb_dest, data.nb_orig):
        has = nb >= 0
        rows = np.broadcast_to(np.arange(len(step))[:, None], nb.shape)
        assert np.all(step[nb[has]] < step[rows[has]])


def test_edge_model_scores_ignore_the_future():
    df = _paysim_table()
    X, step, o, d = _edge_inputs(df)
    train = (df["split"] == "train").to_numpy()
    y = df["isFraud"].to_numpy()
    data = build_edge_data(X, X, step, o, d, train)
    rows = np.flatnonzero(train)
    model, _ = train_edge_model("attention", data, y, rows, np.flatnonzero(~train)[:200], seed=0,
                                params=FAST_EDGE)
    early = np.flatnonzero(step <= 30)
    before = score_edges(model, data, early)
    # Scramble every later transaction's (already scaled) inputs: earlier scores must not move.
    late = step > 30
    rng = np.random.default_rng(0)
    data.x_edge = data.x_edge.copy()
    data.x_msg = data.x_msg.copy()
    data.x_edge[late] = rng.normal(size=data.x_edge[late].shape).astype(np.float32)
    data.x_msg[late] = rng.normal(size=data.x_msg[late].shape).astype(np.float32)
    after = score_edges(model, data, early)
    assert np.allclose(before, after)
    assert not np.allclose(score_edges(model, data, np.flatnonzero(late))[:50],
                           score_edges(model, build_edge_data(X, X, step, o, d, train),
                                       np.flatnonzero(late))[:50])


def _elliptic_nodes(tmp_path):
    raw = tmp_path / "raw"
    write_elliptic(raw, n_steps=12, per_step=60, seed=4)
    files = {"features": "elliptic_txs_features.csv", "classes": "elliptic_txs_classes.csv",
             "edges": "elliptic_txs_edgelist.csv"}
    t = tidy_elliptic(load_elliptic(raw, files))
    nodes = t.nodes.with_columns(split_expr(SplitSpec(7, 9, 0), "time_step")).sort("txId")
    return nodes, t.edges


@pytest.mark.parametrize("name", ["gcn", "graphsage", "gat"])
def test_node_models_do_not_pass_information_across_time_steps(tmp_path, name):
    nodes, edges = _elliptic_nodes(tmp_path)
    idx = dict(zip(nodes["txId"].to_list(), range(nodes.height)))
    ei = np.array([[idx[a] for a in edges["txId1"]], [idx[b] for b in edges["txId2"]]])
    x = nodes.select(pl.selectors.starts_with("local_")).to_numpy().astype(np.float32)
    y = nodes["label"].fill_null(0).to_numpy()
    lab = nodes["label"].is_not_null().to_numpy()
    t = nodes["time_step"].to_numpy()
    tr, va = np.flatnonzero(lab & (t <= 7)), np.flatnonzero(lab & (t > 7) & (t <= 9))
    model, info = train_node_classifier(name, x, ei, y, tr, va, seed=0, params=FAST_NODE)
    p, _ = score_nodes(model)
    assert p.shape == (nodes.height,) and np.isfinite(p).all() and info["epochs_run"] >= 1
    # Change every test-period node's features: training-period scores must not move.
    x2 = x.copy()
    x2[t > 9] = 100.0
    model._fraulice_inputs = (torch.from_numpy(x2), model._fraulice_inputs[1])
    p2, _ = score_nodes(model)
    assert np.allclose(p[t <= 9], p2[t <= 9]) and not np.allclose(p[t > 9], p2[t > 9])


def test_elliptic_runner_writes_harness_metrics(tmp_path):
    nodes, edges = _elliptic_nodes(tmp_path)
    cfg = load_config("configs/models/gnn_elliptic.yaml")
    cfg = {**cfg, "seeds": [0], "bootstrap": 10, "ablation_runs": ["LF"],
           "models": {"graphsage": FAST_NODE},
           "dataset": {**cfg["dataset"], "regimes": {"boundary": 10,
                                                     "names": ["before_shutdown", "after_shutdown"]}}}
    run_elliptic(nodes, edges, cfg, tmp_path / "exp")
    m = json.loads((tmp_path / "exp/LF/graphsage/seed0/metrics.json").read_text())
    n_test = int((nodes["label"].is_not_null() & (nodes["time_step"] > 9)).sum())
    assert m["test"]["all"]["rows"] == n_test and "pr_auc_ci95" in m["test"]["all"]
    assert m["train"]["rows"] == int((nodes["label"].is_not_null() & (nodes["time_step"] <= 7)).sum())


def test_paysim_runner_writes_harness_metrics(tmp_path):
    df = _paysim_table()
    cfg = load_config("configs/models/gnn_paysim.yaml")
    cfg = {**cfg, "seeds": [0], "bootstrap": 10, "ablation_runs": ["B1"],
           "models": {"edge_gat": FAST_EDGE},
           "dataset": {**cfg["dataset"], "regimes": {"boundary": 64,
                                                     "names": ["high_volume", "low_volume"]}}}
    run_paysim(df, cfg, tmp_path / "exp")
    m = json.loads((tmp_path / "exp/B1/edge_gat/seed0/metrics.json").read_text())
    assert m["test"]["all"]["rows"] == int((df["split"] == "test").sum())
    assert "transfer_cashout" in m["test"] and any(f.startswith("msg:") for f in m["features"])
    assert not any("orig_old_balance" in f or "amount_equals" in f for f in m["features"])
