"""Time-sliced graphs.

Two kinds of slice are used:

* **Lagged cumulative** (PaySim features): for day ``d``, the graph of every edge in
  days ``< d``. A transaction on day ``d`` happens at step ``>= 24 d + 1``, and every
  edge in this graph has step ``<= 24 d``, so the graph is strictly in its past. The
  one-day lag is coarser than the account features (which use every earlier step), but
  it lets global metrics like PageRank be computed once per day instead of once per step.
* **Per period** (Elliptic, and PaySim daily statistics): the edges of one time step or
  one day on their own.
"""
from __future__ import annotations

from collections.abc import Iterator

import polars as pl
from scipy import sparse

from fraulice.graph.build import EdgeGraph, adjacency


def lagged_cumulative(g: EdgeGraph, period_col: str = "day") -> Iterator[tuple[int, sparse.csr_matrix]]:
    """Yield (period d, adjacency of every edge with period < d) for each period present."""
    periods = sorted(g.edges[period_col].unique().to_list())
    for d in periods:
        yield d, adjacency(g.edges.filter(pl.col(period_col) < d), g.n_nodes)


def per_period(g: EdgeGraph, period_col: str = "time") -> Iterator[tuple[int, pl.DataFrame]]:
    """Yield (period, edges in that period) in time order."""
    for d in sorted(g.edges[period_col].unique().to_list()):
        yield d, g.edges.filter(pl.col(period_col) == d)
