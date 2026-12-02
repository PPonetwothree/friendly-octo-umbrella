"""Chronological train / validation / test splits.

Rules (README section 6.1):

* Splits are defined by time step boundaries, never by shuffling rows.
* ``train``: step <= train_end
* ``val``:   train_end + gap < step <= val_end
* ``test``:  val_end + gap < step
* Steps inside a gap are labelled ``gap`` and excluded from every split. A gap stops a
  rolling-window feature computed for an early validation row from reaching back into
  the training period's final hours.

Boundaries are *proposed* from the data (by cumulative transaction share, with a
minimum fraud count per split) and then *frozen* by a human in the config. Proposal
uses only counts per step, never model results, so it cannot tune the split to make
a model look good.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import polars as pl

SPLITS = ("train", "val", "test")


class SplitError(ValueError):
    pass


@dataclass(frozen=True)
class SplitSpec:
    train_end_step: int
    val_end_step: int
    gap_steps: int = 0

    def __post_init__(self) -> None:
        if self.gap_steps < 0:
            raise SplitError("gap_steps must be >= 0")
        if self.val_end_step <= self.train_end_step + self.gap_steps:
            raise SplitError(
                "Validation would be empty: val_end_step must exceed train_end_step + gap_steps"
            )

    def as_dict(self) -> dict:
        return asdict(self)


def split_expr(spec: SplitSpec, step_col: str = "step") -> pl.Expr:
    s = pl.col(step_col)
    g = spec.gap_steps
    return (
        pl.when(s <= spec.train_end_step).then(pl.lit("train"))
        .when(s <= spec.train_end_step + g).then(pl.lit("gap"))
        .when(s <= spec.val_end_step).then(pl.lit("val"))
        .when(s <= spec.val_end_step + g).then(pl.lit("gap"))
        .otherwise(pl.lit("test"))
        .alias("split")
    )


def assign_split(df: pl.DataFrame, spec: SplitSpec, step_col: str = "step") -> pl.DataFrame:
    return df.with_columns(split_expr(spec, step_col))


def split_stats(df: pl.DataFrame, label_col: str = "isFraud", step_col: str = "step") -> dict:
    """Rows, positives, rate and step range per split. Requires a ``split`` column."""
    rows = (
        df.group_by("split")
        .agg(
            pl.len().alias("rows"),
            pl.col(label_col).sum().alias("positives"),
            pl.col(step_col).min().alias("first_step"),
            pl.col(step_col).max().alias("last_step"),
        )
        .sort("first_step")
    )
    out = {}
    for r in rows.iter_rows(named=True):
        r["positive_rate"] = (r["positives"] / r["rows"]) if r["rows"] else 0.0
        out[r.pop("split")] = r
    return out


def propose_split(
    df: pl.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    gap_steps: int = 0,
    min_positive_per_split: int = 200,
    label_col: str = "isFraud",
    step_col: str = "step",
) -> tuple[SplitSpec, dict]:
    """Propose step boundaries from the cumulative share of rows.

    ``train_end`` is the last step at which the cumulative row share is <= train_frac,
    and similarly for validation. Boundaries always fall between whole steps.
    Returns the spec and a diagnostics dict (including whether each split meets the
    minimum positive count). It does not raise on a low count: the human freezing
    the split should see the numbers and decide.
    """
    if not 0 < train_frac < 1 or not 0 < val_frac < 1 or train_frac + val_frac >= 1:
        raise SplitError("Need 0 < train_frac, val_frac and train_frac + val_frac < 1")

    per_step = (
        df.group_by(step_col)
        .agg(pl.len().alias("n"))
        .sort(step_col)
        .with_columns((pl.col("n").cum_sum() / pl.col("n").sum()).alias("cum_share"))
    )
    steps = per_step[step_col].to_list()
    shares = per_step["cum_share"].to_list()
    if len(steps) < 3:
        raise SplitError("Need at least three distinct steps to split")

    def last_step_at_or_below(frac: float, start_idx: int) -> int:
        idx = start_idx
        for i in range(start_idx, len(steps)):
            if shares[i] <= frac + 1e-9:  # tolerate float rounding at exact boundaries
                idx = i
            else:
                break
        return idx

    t_idx = last_step_at_or_below(train_frac, 0)
    v_idx = last_step_at_or_below(train_frac + val_frac, t_idx + 1)
    v_idx = min(max(v_idx, t_idx + 1), len(steps) - 2)
    spec = SplitSpec(int(steps[t_idx]), int(steps[v_idx]), gap_steps)

    stats = split_stats(assign_split(df, spec, step_col), label_col, step_col)
    diag = {
        "spec": spec.as_dict(),
        "requested": {"train_frac": train_frac, "val_frac": val_frac},
        "min_positive_per_split": min_positive_per_split,
        "meets_minimum": {
            s: stats.get(s, {}).get("positives", 0) >= min_positive_per_split for s in SPLITS
        },
        "stats": stats,
    }
    return spec, diag


def check_disjoint(df: pl.DataFrame, step_col: str = "step") -> None:
    """Raise if any step belongs to more than one split or splits are out of order."""
    per = df.group_by(step_col).agg(pl.col("split").n_unique().alias("k"))
    if per.filter(pl.col("k") > 1).height:
        raise SplitError("A step appears in more than one split")
    ranges = {
        s: (df.filter(pl.col("split") == s)[step_col].min(),
            df.filter(pl.col("split") == s)[step_col].max())
        for s in SPLITS
    }
    if any(v[0] is None for v in ranges.values()):
        raise SplitError(f"An empty split: {ranges}")
    if not (ranges["train"][1] < ranges["val"][0] and ranges["val"][1] < ranges["test"][0]):
        raise SplitError(f"Splits are not in chronological order: {ranges}")
