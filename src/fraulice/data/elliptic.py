"""Elliptic Bitcoin dataset: load, validate, tidy.

Files (as distributed on Kaggle):

* ``elliptic_txs_features.csv`` – no header. Column 0 is the transaction ID, column 1
  the time step (1-49), then 165 anonymised features. The dataset authors describe
  the first 94 features (time step included) as *local* and the remaining 72 as
  *aggregated* over one-hop neighbours.
* ``elliptic_txs_classes.csv`` – ``txId,class`` with class ``"1"`` (illicit),
  ``"2"`` (licit) or ``"unknown"``.
* ``elliptic_txs_edgelist.csv`` – ``txId1,txId2``: directed flow of Bitcoin.

Output label column ``label``: 1 illicit, 0 licit, null unknown. Unknown nodes stay
in the graph (they carry structure) but must never contribute to a loss or a metric.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from fraulice.data.validate import CheckResult

N_LOCAL = 93  # local features after the time step column
N_AGG = 72
N_COLS = 2 + N_LOCAL + N_AGG  # txId, time_step, 93 local, 72 aggregated = 167

FEATURE_NAMES = (
    ["txId", "time_step"]
    + [f"local_{i}" for i in range(1, N_LOCAL + 1)]
    + [f"agg_{i}" for i in range(1, N_AGG + 1)]
)
CLASS_MAP = {"1": 1, "2": 0}


@dataclass
class EllipticTables:
    nodes: pl.DataFrame
    edges: pl.DataFrame


def load_elliptic(raw_dir: Path, files: dict[str, str]) -> EllipticTables:
    path = raw_dir / files["features"]
    with path.open() as fh:
        width = len(fh.readline().split(","))
    if width != N_COLS:
        raise ValueError(f"Expected {N_COLS} feature columns, found {width}")
    schema = {"txId": pl.Int64, "time_step": pl.Int16, **{c: pl.Float32 for c in FEATURE_NAMES[2:]}}
    feats = pl.read_csv(path, has_header=False, schema=schema)

    classes = pl.read_csv(raw_dir / files["classes"], schema={"txId": pl.Int64, "class": pl.String})
    edges = pl.read_csv(raw_dir / files["edges"], schema={"txId1": pl.Int64, "txId2": pl.Int64})

    classes = classes.with_columns(
        pl.col("class").replace_strict(CLASS_MAP, default=None, return_dtype=pl.Int8).alias("label")
    )
    nodes = feats.join(classes.select("txId", "class", "label"), on="txId", how="left")
    return EllipticTables(nodes=nodes, edges=edges)


def validate_elliptic(t: EllipticTables) -> list[CheckResult]:
    n, e = t.nodes, t.edges
    out: list[CheckResult] = []

    def add(name, sev, ok, val, detail=""):
        out.append(CheckResult(name, sev, bool(ok), val, detail))

    add("node_count", "info", True, n.height)
    add("edge_count", "info", True, e.height)
    dup_ids = n.height - n["txId"].n_unique()
    add("duplicate_txIds", "error", dup_ids == 0, dup_ids)
    no_class = int(n["class"].null_count())
    add("nodes_without_class_row", "error", no_class == 0, no_class)
    bad_class = n.filter(~pl.col("class").is_in(["1", "2", "unknown"])).height
    add("unexpected_class_values", "error", bad_class == 0, bad_class)
    smin, smax = int(n["time_step"].min()), int(n["time_step"].max())
    add("time_step_range", "error", smin >= 1, f"{smin}-{smax}")
    feat_nulls = int(sum(n.select(pl.exclude("txId", "time_step", "class", "label")).null_count().row(0)))
    add("feature_nulls", "error", feat_nulls == 0, feat_nulls)

    ids = n.select("txId")
    dangling = e.join(ids, left_on="txId1", right_on="txId", how="anti").height + e.join(
        ids, left_on="txId2", right_on="txId", how="anti"
    ).height
    add("edges_with_unknown_endpoint", "error", dangling == 0, dangling)
    self_loops = e.filter(pl.col("txId1") == pl.col("txId2")).height
    add("self_loops", "warn", self_loops == 0, self_loops)
    dup_edges = e.height - e.unique().height
    add("duplicate_edges", "warn", dup_edges == 0, dup_edges)

    # The dataset is described as one connected component per time step, which
    # implies no edge crosses time steps. Measured, not assumed.
    ts = n.select("txId", "time_step")
    cross = (
        e.join(ts, left_on="txId1", right_on="txId")
        .join(ts, left_on="txId2", right_on="txId", suffix="_dst")
        .filter(pl.col("time_step") != pl.col("time_step_dst"))
        .height
    )
    add("edges_crossing_time_steps", "warn", cross == 0, cross)

    for cls, cnt in n.group_by("class").agg(pl.len()).sort("class").iter_rows():
        add(f"class_count.{cls}", "info", True, cnt)
    return out


def tidy_elliptic(t: EllipticTables) -> EllipticTables:
    """Drop duplicate edges and self-loops; sort nodes by time. Nodes are never dropped."""
    edges = t.edges.unique(maintain_order=True).filter(pl.col("txId1") != pl.col("txId2"))
    nodes = t.nodes.sort(["time_step", "txId"])
    return EllipticTables(nodes=nodes, edges=edges)
