"""Graph construction: accounts -> nodes, transactions -> directed edges (README 3, 7.3).

PaySim: every account (customer ``C…`` or merchant ``M…``) is a node; every transaction
is a directed edge origin -> destination, carrying its step, amount, type and row id.
Multi-edges are kept (an account pair can transact more than once).

Elliptic: nodes are transactions and edges are the published payment flows, which only
connect transactions within the same time step.

Adjacency matrices are SciPy CSR with ``A[u, v]`` = number of edges u -> v.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy import sparse

STEPS_PER_DAY = 24


@dataclass
class EdgeGraph:
    """Edges with integer endpoints plus the node table that maps ids back to names."""
    edges: pl.DataFrame   # src, dst (Int32), time, plus any edge attributes
    nodes: pl.DataFrame   # node (Int32), name
    n_nodes: int


def paysim_graph(clean: pl.DataFrame) -> EdgeGraph:
    """Account graph from cleaned PaySim. ``time`` is the step; ``day`` = (step - 1) // 24."""
    names = (pl.concat([clean.select(name="nameOrig"), clean.select(name="nameDest")])
             .unique().sort("name").with_row_index("node").with_columns(pl.col("node").cast(pl.Int32)))
    src = names.rename({"name": "nameOrig", "node": "src"})
    dst = names.rename({"name": "nameDest", "node": "dst"})
    edges = (
        clean.select("row_id", "step", "type", "amount", "nameOrig", "nameDest", "isFraud")
        .join(src, on="nameOrig").join(dst, on="nameDest")
        .with_columns(
            pl.col("step").cast(pl.Int32).alias("time"),
            ((pl.col("step").cast(pl.Int32) - 1) // STEPS_PER_DAY).alias("day"),
        )
        .drop("nameOrig", "nameDest")
        .sort("row_id")
    )
    return EdgeGraph(edges=edges, nodes=names, n_nodes=names.height)


def elliptic_graph(nodes: pl.DataFrame, edges: pl.DataFrame) -> EdgeGraph:
    """Transaction graph from tidied Elliptic tables. ``time`` is the time step."""
    idx = nodes.select("txId", "time_step").sort("txId").with_row_index("node").with_columns(
        pl.col("node").cast(pl.Int32))
    e = (edges.join(idx.select(txId1="txId", src="node", time="time_step"), on="txId1")
         .join(idx.select(txId2="txId", dst="node"), on="txId2")
         .select("src", "dst", pl.col("time").cast(pl.Int32)))
    return EdgeGraph(edges=e, nodes=idx.rename({"txId": "name"}), n_nodes=idx.height)


def adjacency(edges: pl.DataFrame, n_nodes: int) -> sparse.csr_matrix:
    """CSR adjacency with edge multiplicities as weights."""
    src = edges["src"].to_numpy()
    dst = edges["dst"].to_numpy()
    data = np.ones(len(src), dtype=np.float64)
    A = sparse.csr_matrix((data, (src, dst)), shape=(n_nodes, n_nodes))
    A.sum_duplicates()
    return A
