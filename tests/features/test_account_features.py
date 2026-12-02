"""Account-history features: hand-checked values and point-in-time guarantees."""
import math

import polars as pl
import pytest

from fraulice.data.clean import clean_paysim
from fraulice.features import registry
from fraulice.features.account import ACCOUNT_FEATURE_NAMES, build_account_features
from tests.conftest import frame
from tests.fixtures.synthetic import make_paysim


@pytest.fixture
def hand():
    # step, type, amount, nameOrig, oldO, newO, nameDest, oldD, newD, isFraud, isFlagged
    rows = [
        (1, "TRANSFER", 100.0, "CA", 100.0, 0.0, "CD", 0.0, 100.0, 0, 0),    # r0
        (1, "TRANSFER", 50.0, "CB", 50.0, 0.0, "CD", 100.0, 150.0, 0, 0),    # r1 same step as r0
        (2, "CASH_OUT", 200.0, "CC", 200.0, 0.0, "CD", 150.0, 350.0, 1, 0),  # r2
        (10, "TRANSFER", 10.0, "CE", 10.0, 0.0, "CD", 350.0, 360.0, 0, 0),   # r3
        (10, "TRANSFER", 5.0, "CD", 360.0, 355.0, "CF", 0.0, 5.0, 0, 0),     # r4 CD sends
        (200, "TRANSFER", 1.0, "CG", 1.0, 0.0, "CD", 355.0, 356.0, 0, 0),    # r5
    ]
    clean, _ = clean_paysim(frame(rows))
    feats = build_account_features(clean)
    return clean.select("row_id", "step", "nameOrig").join(feats, on="row_id").sort("row_id")


def r(df, i):
    return df.row(i, named=True)


def test_all_account_features_registered_as_before_txn(hand):
    for name in ACCOUNT_FEATURE_NAMES:
        f = registry.get(name)
        assert f.available_at == "before_txn" and f.group.startswith("account_"), name
        assert name in hand.columns


def test_first_rows_and_same_step_rows_see_nothing(hand):
    for i in (0, 1):  # r1 shares step 1 with r0, so it must not count r0
        row = r(hand, i)
        assert row["dest_in_count_prior"] == 0
        assert row["dest_in_count_1h"] == 0
        assert row["dest_steps_since_last_in"] is None
        assert row["dest_amount_vs_history"] is None


def test_counts_sums_and_recency(hand):
    r2 = r(hand, 2)  # step 2 sees r0 + r1 (step 1)
    assert r2["dest_in_count_prior"] == 2 and r2["dest_in_count_1h"] == 2
    assert r2["log_dest_in_amount_prior"] == pytest.approx(math.log1p(150))
    assert r2["dest_steps_since_last_in"] == 1
    expected_mean = (math.log1p(100) + math.log1p(50)) / 2
    assert r2["dest_amount_vs_history"] == pytest.approx(math.log1p(200) - expected_mean)

    r3 = r(hand, 3)  # step 10: last incoming at step 2
    assert r3["dest_in_count_1h"] == 0 and r3["dest_in_count_6h"] == 0
    assert r3["dest_in_count_24h"] == 3 and r3["dest_in_count_prior"] == 3
    assert r3["dest_steps_since_last_in"] == 8
    assert r3["dest_out_count_prior"] == 0  # CD's own send (r4) is in the same step


def test_window_edge_and_origin_history(hand):
    r4 = r(hand, 4)  # CD as origin at step 10: received r0, r1, r2 earlier; r3 is same-step
    assert r4["orig_in_count_prior"] == 3
    assert r4["orig_out_count_prior"] == 0
    assert r4["orig_steps_since_last_seen"] == 8

    r5 = r(hand, 5)  # step 200: 7d window is steps 32..199, history is all at <= 10
    assert r5["dest_in_count_7d"] == 0 and r5["dest_in_count_24h"] == 0
    assert r5["dest_in_count_prior"] == 4
    assert r5["dest_out_count_prior"] == 1
    assert r5["dest_steps_since_last_in"] == 190


def test_window_includes_exactly_w_previous_steps():
    # Destination receives once per step for 30 steps; a row at step 30 has 29 earlier.
    rows = [(s, "TRANSFER", 1.0, f"CO{s}", 1.0, 0.0, "CX", 0.0, 1.0, 0, 0) for s in range(1, 31)]
    clean, _ = clean_paysim(frame(rows))
    last = build_account_features(clean).sort("row_id").row(-1, named=True)
    assert last["dest_in_count_1h"] == 1
    assert last["dest_in_count_6h"] == 6
    assert last["dest_in_count_24h"] == 24
    assert last["dest_in_count_7d"] == 29
    assert last["dest_in_count_prior"] == 29


def test_account_features_do_not_depend_on_future_rows():
    full = make_paysim(n_steps=72, rows_per_step=40, seed=5)
    cut = 36
    a = build_account_features(clean_paysim(full)[0])
    keep = clean_paysim(full)[0].filter(pl.col("step") <= cut).select("row_id")
    a = a.join(keep, on="row_id", how="semi").sort("row_id")
    b = build_account_features(clean_paysim(full.filter(pl.col("step") <= cut))[0]).sort("row_id")
    assert a.equals(b)


def test_account_features_do_not_depend_on_label():
    df = make_paysim(n_steps=24, rows_per_step=40, seed=6)
    flipped = df.with_columns((1 - pl.col("isFraud")).cast(pl.Int8).alias("isFraud"))
    a = build_account_features(clean_paysim(df)[0])
    b = build_account_features(clean_paysim(flipped)[0])
    assert a.equals(b)
