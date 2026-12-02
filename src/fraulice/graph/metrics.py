"""Node-level graph metrics on a CSR adjacency (``A[u, v]`` = edges u -> v).

All metrics are computed from the adjacency passed in, so their point-in-time
guarantee is whatever the caller's slice guarantees (see ``snapshots.py``).

PageRank is restricted to *active* nodes (nodes with at least one edge in the slice):
teleport and dangling mass are spread over active nodes only. Otherwise accounts that
first appear in the future, present in the node index but with no edges yet, would
absorb probability mass and change everyone's score, a subtle leak. The returned value
is ``pagerank * n_active`` (1.0 = average), so it stays comparable as the graph grows.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components


def degrees(A: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """(in-degree, out-degree) counting multi-edges."""
    return np.asarray(A.sum(axis=0)).ravel(), np.asarray(A.sum(axis=1)).ravel()


def pagerank(A: sparse.csr_matrix, alpha: float = 0.85, tol: float = 1e-6,
             max_iter: int = 100) -> np.ndarray:
    """Relative PageRank (mean 1 over active nodes; 0 for inactive nodes).

    Power iteration stops when the L1 change of the probability vector is below ``tol``
    (the usual convergence test; NetworkX uses the same order of magnitude).
    """
    n = A.shape[0]
    indeg, outdeg = degrees(A)
    active = (indeg + outdeg) > 0
    n_active = int(active.sum())
    if n_active == 0:
        return np.zeros(n)
    inv_out = np.divide(1.0, outdeg, out=np.zeros(n), where=outdeg > 0)
    P_T = (sparse.diags(inv_out) @ A).T.tocsr()  # transition matrix, transposed
    teleport = active / n_active
    dangling = np.flatnonzero(active & (outdeg == 0))
    x = teleport.copy()
    for _ in range(max_iter):
        x_new = alpha * (P_T @ x + x[dangling].sum() * teleport) + (1 - alpha) * teleport
        done = np.abs(x_new - x).sum() < tol
        x = x_new
        if done:
            break
    return x * n_active


def component_sizes(A: sparse.csr_matrix) -> np.ndarray:
    """Size of each node's weakly connected component (1 for isolated nodes)."""
    _, labels = connected_components(A, directed=True, connection="weak")
    return np.bincount(labels)[labels]


def two_hop(A: sparse.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """(two_hop_in, two_hop_out).

    two_hop_in[v]  = sum over senders u of v of in-degree(u): do v's payers themselves
                     receive money (layering chains)?
    two_hop_out[v] = sum over recipients w of v of in-degree(w): does v pay accounts that
                     collect from many others (fan-in hubs)?
    """
    indeg, _ = degrees(A)
    return np.asarray(A.T @ indeg).ravel(), np.asarray(A @ indeg).ravel()


def node_metrics(A: sparse.csr_matrix) -> dict[str, np.ndarray]:
    indeg, outdeg = degrees(A)
    hin, hout = two_hop(A)
    return {"in_degree": indeg, "out_degree": outdeg, "pagerank": pagerank(A),
            "component_size": component_sizes(A).astype(np.float64),
            "two_hop_in": hin, "two_hop_out": hout}
