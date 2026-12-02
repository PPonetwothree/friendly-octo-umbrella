"""Handcrafted graph features (Phase 3, ablation A3: "graph structure without GNNs").

PaySim (registered, group ``graph``, availability ``before_txn``): for a transaction on
day ``d``, metrics come from the graph of every transaction in days ``< d`` (see
``graph/snapshots.py``). Same-day and later edges are never used.

Elliptic (unregistered, prefix ``g_``): metrics of each node within its own time step's
graph. This is the same neighbourhood the published "aggregated" features already use;
Elliptic edges never cross time steps, so no other step is involved.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from fraulice.features.registry import Feature, all_features, register
from fraulice.graph.build import EdgeGraph, adjacency, elliptic_graph, paysim_graph
from fraulice.graph.communities import community_sizes, louvain
from fraulice.graph.metrics import node_metrics
from fraulice.utils.logging import get_logger

log = get_logger("features.graph")

GRAPH_GROUP = "graph"
GRAPH_FEATURE_NAMES: list[str] = []
_LAG = "computed on the graph of all transactions in earlier simulated days"

_PAYSIM_METRICS = {
    "pagerank": ("pagerank", "relative PageRank (1 = average active account)", False),
    "log_component_size": ("component_size", "log size of the weakly connected component", True),
    "log_two_hop_in": ("two_hop_in", "log(1 + total in-degree of the accounts that paid it)", True),
    "log_two_hop_out": ("two_hop_out", "log(1 + total in-degree of the accounts it paid)", True),
}

for _role, _who in (("orig", "origin"), ("dest", "destination")):
    for _name, (_, _desc, _) in _PAYSIM_METRICS.items():
        _f = f"g_{_role}_{_name}"
        GRAPH_FEATURE_NAMES.append(_f)
        if _f not in all_features():
            register(Feature(_f, GRAPH_GROUP, "before_txn", f"{_who}: {_desc}; {_LAG}"))


def _transform(values: np.ndarray, log: bool) -> np.ndarray:
    return np.log1p(values) if log else values


def build_paysim_graph_features(clean: pl.DataFrame, g: EdgeGraph | None = None) -> pl.DataFrame:
    """``row_id`` + every PaySim graph feature, ordered by ``row_id``."""
    g = g or paysim_graph(clean)
    e = g.edges  # sorted by row_id
    day = e["day"].to_numpy()
    src = e["src"].to_numpy()
    dst = e["dst"].to_numpy()
    out = {f: np.zeros(e.height) for f in GRAPH_FEATURE_NAMES}
    for d in np.unique(day):
        A = adjacency(e.filter(pl.col("day") < d), g.n_nodes)
        m = node_metrics(A)
        rows = day == d
        log.info("graph features: day %d (%s edges in lagged graph, %s rows)", d,
                 f"{int(A.sum()):,}", f"{int(rows.sum()):,}")
        for role, ids in (("orig", src[rows]), ("dest", dst[rows])):
            for name, (key, _, use_log) in _PAYSIM_METRICS.items():
                out[f"g_{role}_{name}"][rows] = _transform(m[key][ids], use_log)
    return pl.DataFrame({"row_id": e["row_id"], **out}).sort("row_id")


# ---- Elliptic ----------------------------------------------------------------------------

ELLIPTIC_GRAPH_COLUMNS = ["g_in_degree", "g_out_degree", "g_pagerank", "g_log_component_size",
                          "g_log_two_hop_in", "g_log_two_hop_out", "g_log_community_size",
                          "g_community_edge_share"]


def build_elliptic_graph_features(nodes: pl.DataFrame, edges: pl.DataFrame,
                                  seed: int = 0) -> tuple[pl.DataFrame, list[dict]]:
    """``txId`` + per-time-step graph features, and per-step Louvain statistics."""
    g = elliptic_graph(nodes, edges)
    node_time = g.nodes["time_step"].to_numpy()
    cols = {c: np.zeros(g.n_nodes) for c in ELLIPTIC_GRAPH_COLUMNS}
    stats = []
    for t in np.unique(node_time):
        in_step = np.flatnonzero(node_time == t)
        A = adjacency(g.edges.filter(pl.col("time") == int(t)), g.n_nodes)
        m = node_metrics(A)
        labels, q = louvain(A, seed=seed, nodes=in_step)
        sizes = community_sizes(labels)
        # share of a node's (undirected) edges that stay inside its community
        U = (A + A.T).tocoo()
        same = labels[U.row] == labels[U.col]
        deg_all = np.bincount(U.row, weights=U.data, minlength=g.n_nodes)
        deg_in = np.bincount(U.row[same], weights=U.data[same], minlength=g.n_nodes)
        share = np.divide(deg_in, deg_all, out=np.zeros(g.n_nodes), where=deg_all > 0)
        for c, v in (("g_in_degree", m["in_degree"]), ("g_out_degree", m["out_degree"]),
                     ("g_pagerank", m["pagerank"]),
                     ("g_log_component_size", np.log1p(m["component_size"])),
                     ("g_log_two_hop_in", np.log1p(m["two_hop_in"])),
                     ("g_log_two_hop_out", np.log1p(m["two_hop_out"])),
                     ("g_log_community_size", np.log1p(sizes)),
                     ("g_community_edge_share", share)):
            cols[c][in_step] = v[in_step]
        stats.append({"time_step": int(t), "nodes": int(len(in_step)), "edges": int(A.sum()),
                      "communities": int(len(np.unique(labels[in_step]))), "modularity": q})
    feats = pl.DataFrame({"txId": g.nodes["name"], **cols})
    return feats, stats
