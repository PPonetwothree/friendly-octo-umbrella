import polars as pl
import pytest

from fraulice.data.split import (
    SplitError,
    SplitSpec,
    assign_split,
    check_disjoint,
    propose_split,
)


@pytest.fixture
def steps():
    # 30 steps x 10 rows; one positive every 7th row.
    n = 300
    return pl.DataFrame({
        "step": [i // 10 + 1 for i in range(n)],
        "isFraud": [1 if i % 7 == 0 else 0 for i in range(n)],
    })


def test_boundaries_assign_expected_splits(steps):
    df = assign_split(steps, SplitSpec(20, 25))
    assert df.filter(pl.col("split") == "train")["step"].max() == 20
    assert df.filter(pl.col("split") == "val")["step"].min() == 21
    assert df.filter(pl.col("split") == "val")["step"].max() == 25
    assert df.filter(pl.col("split") == "test")["step"].min() == 26
    check_disjoint(df)


def test_no_step_in_two_splits(steps):
    df = assign_split(steps, SplitSpec(20, 25, gap_steps=1))
    per = df.group_by("step").agg(pl.col("split").n_unique().alias("k"))
    assert per["k"].max() == 1


def test_gap_steps_excluded(steps):
    df = assign_split(steps, SplitSpec(20, 25, gap_steps=2))
    gap = sorted(df.filter(pl.col("split") == "gap")["step"].unique().to_list())
    assert gap == [21, 22, 26, 27]
    assert df.filter(pl.col("split") == "val")["step"].min() == 23
    assert df.filter(pl.col("split") == "test")["step"].min() == 28
    check_disjoint(df)


def test_empty_validation_rejected():
    with pytest.raises(SplitError):
        SplitSpec(20, 21, gap_steps=1)


def test_proposal_follows_cumulative_share(steps):
    spec, diag = propose_split(steps, train_frac=0.7, val_frac=0.15, min_positive_per_split=1)
    assert spec.train_end_step == 21  # 21 of 30 equal-sized steps = 70%
    assert spec.val_end_step == 25    # 25/30 = 83.3% <= 85%
    assert all(diag["meets_minimum"].values())


def test_proposal_reports_low_positive_counts(steps):
    _, diag = propose_split(steps, min_positive_per_split=1000)
    assert not any(diag["meets_minimum"].values())


def test_out_of_order_splits_detected(steps):
    df = assign_split(steps, SplitSpec(20, 25)).with_columns(
        pl.when(pl.col("step") == 1).then(pl.lit("test")).otherwise(pl.col("split")).alias("split")
    )
    with pytest.raises(SplitError):
        check_disjoint(df)
