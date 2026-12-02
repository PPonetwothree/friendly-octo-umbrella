"""Community detection (README 7.3, 8).

Louvain via NetworkX, on the undirected, edge-count-weighted version of a graph. NetworkX
is slow on millions of nodes, so it is applied to bounded graphs only: one Elliptic time
step (at most ~8k nodes), or a bounded PaySim subgraph in the statistics report. Results
are seeded and therefore reproducible.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
from scipy import sparse


def louvain(A: sparse.csr_matrix, seed: int = 0, resolution: float = 1.0,
            nodes: np.ndarray | None = None) -> tuple[np.ndarray, float]:
    """Community label per node (−1 for nodes outside ``nodes``) and the modularity.

    ``nodes`` restricts the computation to a node subset (e.g. the active nodes of a slice).
    """
    U = (A + A.T).tocoo()
    keep = np.ones(A.shape[0], bool) if nodes is None else np.isin(np.arange(A.shape[0]), nodes)
    G = nx.Graph()
    G.add_nodes_from(np.flatnonzero(keep).tolist())
    mask = keep[U.row] & keep[U.col] & (U.row < U.col)
    G.add_weighted_edges_from(zip(U.row[mask].tolist(), U.col[mask].tolist(),
                                  U.data[mask].tolist()))
    labels = np.full(A.shape[0], -1, dtype=np.int64)
    if G.number_of_edges() == 0:
        for i, v in enumerate(G.nodes):
            labels[v] = i
        return labels, 0.0
    comms = nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    for i, c in enumerate(comms):
        labels[list(c)] = i
    q = nx.community.modularity(G, comms, weight="weight", resolution=resolution)
    return labels, float(q)


def community_sizes(labels: np.ndarray) -> np.ndarray:
    """Size of each node's community (0 for unlabelled nodes)."""
    out = np.zeros(len(labels))
    ok = labels >= 0
    out[ok] = np.bincount(labels[ok])[labels[ok]]
    return out
