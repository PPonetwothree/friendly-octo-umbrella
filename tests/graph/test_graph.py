"""Graph construction, metrics, communities and point-in-time graph features."""
import math

import numpy as np
import polars as pl
import pytest
from scipy import sparse

from fraulice.data.clean import clean_paysim
from fraulice.features import registry
from fraulice.features.graph import (
    ELLIPTIC_GRAPH_COLUMNS,
    GRAPH_FEATURE_NAMES,
    build_elliptic_graph_features,
    build_paysim_graph_features,
)
from fraulice.graph.build import adjacency, paysim_graph
from fraulice.graph.communities import community_sizes, louvain
from fraulice.graph.metrics import component_sizes, degrees, pagerank, two_hop
from tests.conftest import frame
from tests.fixtures.synthetic import make_paysim


def A_from(edges, n):
    src, dst = zip(*edges)
    return sparse.csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))


def test_degrees_two_hop_and_components():
    # 0 -> 2, 1 -> 2, 2 -> 3, 4 isolated
    A = A_from([(0, 2), (1, 2), (2, 3)], 5)
    indeg, outdeg = degrees(A)
    assert list(indeg) == [0, 0, 2, 1, 0] and list(outdeg) == [1, 1, 1, 0, 0]
    hin, hout = two_hop(A)
    assert hin[3] == 2      # 3's payer (2) received from two accounts
    assert hout[0] == 2     # 0 paid account 2, which has in-degree 2
    assert list(component_sizes(A)) == [4, 4, 4, 4, 1]


def test_pagerank_ignores_inactive_nodes():
    A = A_from([(0, 2), (1, 2), (2, 3)], 4)
    pr = pagerank(A)
    assert pr.sum() == pytest.approx(4.0)       # mean 1 over the 4 active nodes
    assert pr[3] > pr[2] > pr[0] == pytest.approx(pr[1])
    # Adding accounts that only appear later (isolated now) must not change any score.
    big = sparse.csr_matrix((A.data, A.indices, A.indptr), shape=(4, 10))
    big = sparse.vstack([big, sparse.csr_matrix((6, 10))]).tocsr()
    pr_big = pagerank(big)
    assert np.allclose(pr_big[:4], pr) and np.all(pr_big[4:] == 0)


def test_louvain_finds_two_cliques_and_is_seeded():
    edges = [(i, j) for i in range(4) for j in range(4) if i < j]
    edges += [(i + 4, j + 4) for i, j in edges] + [(3, 4)]
    A = A_from(edges, 8)
    labels, q = louvain(A, seed=0)
    assert len(set(labels[:4])) == 1 and len(set(labels[4:])) == 1 and labels[0] != labels[7]
    assert q > 0.3
    assert np.array_equal(labels, louvain(A, seed=0)[0])
    assert list(community_sizes(labels)) == [4] * 8


def test_paysim_graph_maps_every_row():
    clean, _ = clean_paysim(make_paysim(n_steps=48, rows_per_step=20, seed=1))
    g = paysim_graph(clean)
    assert g.edges.height == clean.height
    assert g.n_nodes == pl.concat([clean["nameOrig"], clean["nameDest"]]).n_unique()
    assert adjacency(g.edges, g.n_nodes).sum() == clean.height


def test_graph_features_registered_before_txn():
    for f in GRAPH_FEATURE_NAMES:
        assert registry.get(f).available_at == "before_txn"
        assert registry.get(f).group == "graph"


def _hand_feats():
    # day 0 (steps 1-24) and day 1 (steps 25-48)
    rows = [
        (1, "TRANSFER", 10.0, "CA", 10.0, 0.0, "CM", 0.0, 10.0, 0, 0),
        (2, "TRANSFER", 10.0, "CB", 10.0, 0.0, "CM", 10.0, 20.0, 0, 0),
        (3, "TRANSFER", 10.0, "CM", 20.0, 10.0, "CX", 0.0, 10.0, 0, 0),
        (30, "TRANSFER", 5.0, "CC", 5.0, 0.0, "CM", 10.0, 15.0, 1, 0),
        (31, "TRANSFER", 5.0, "CD", 5.0, 0.0, "CM", 15.0, 20.0, 0, 0),
    ]
    clean, _ = clean_paysim(frame(rows))
    return clean, build_paysim_graph_features(clean).sort("row_id")


def test_day_zero_has_no_graph_history_and_day_one_sees_day_zero():
    _, f = _hand_feats()
    first = f.row(0, named=True)
    assert first["g_dest_pagerank"] == 0 and first["g_dest_log_two_hop_in"] == 0
    assert first["g_dest_log_component_size"] == pytest.approx(math.log1p(1))
    r = f.row(3, named=True)  # day 1, dest CM: day-0 graph is CA->CM, CB->CM, CM->CX
    assert r["g_dest_log_component_size"] == pytest.approx(math.log1p(4))
    assert r["g_dest_log_two_hop_out"] == pytest.approx(math.log1p(1))  # CM paid CX (in-degree 1)
    assert r["g_orig_pagerank"] == 0  # CC never seen before
    # Both day-1 rows see exactly the same day-0 graph for CM, regardless of order in the day.
    assert f.row(4, named=True)["g_dest_pagerank"] == r["g_dest_pagerank"]


def test_graph_features_do_not_depend_on_future_or_same_day_rows():
    full = make_paysim(n_steps=96, rows_per_step=30, seed=7)
    f_full = build_paysim_graph_features(clean_paysim(full)[0])
    # Cut mid-day (step 60 is inside day 2): later rows of day 2 and all later days removed.
    cut = clean_paysim(full.filter(pl.col("step") <= 60))[0]
    f_cut = build_paysim_graph_features(cut)
    a = f_full.join(cut.select("row_id"), on="row_id", how="semi").sort("row_id")
    assert a.equals(f_cut.sort("row_id"))


def test_graph_features_do_not_depend_on_label():
    df = make_paysim(n_steps=72, rows_per_step=30, seed=8)
    flipped = df.with_columns((1 - pl.col("isFraud")).cast(pl.Int8).alias("isFraud"))
    assert build_paysim_graph_features(clean_paysim(df)[0]).equals(
        build_paysim_graph_features(clean_paysim(flipped)[0]))


def test_elliptic_features_stay_within_time_step():
    nodes = pl.DataFrame({"txId": [1, 2, 3, 4, 5], "time_step": [1, 1, 1, 2, 2]},
                         schema={"txId": pl.Int64, "time_step": pl.Int16})
    edges = pl.DataFrame({"txId1": [1, 2, 4], "txId2": [3, 3, 5]})
    feats, stats = build_elliptic_graph_features(nodes, edges)
    f = feats.sort("txId")
    assert set(ELLIPTIC_GRAPH_COLUMNS) <= set(f.columns)
    assert list(f["g_in_degree"]) == [0, 0, 2, 0, 1]
    assert f["g_log_component_size"][0] == pytest.approx(math.log1p(3))
    assert f["g_log_component_size"][3] == pytest.approx(math.log1p(2))
    assert [s["nodes"] for s in stats] == [3, 2] and [s["edges"] for s in stats] == [2, 1]
    # PageRank mean 1 over each step's active nodes
    assert f["g_pagerank"][:3].sum() == pytest.approx(3.0)
