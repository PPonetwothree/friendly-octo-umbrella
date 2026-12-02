import math

import polars as pl
import pytest

from fraulice.data.clean import clean_paysim
from fraulice.features import registry
from fraulice.features.transaction import (
    KEY_COLUMNS,
    TRANSACTION_FEATURE_NAMES,
    build_transaction_features,
)
from tests.fixtures.synthetic import make_paysim


@pytest.fixture
def feats(tiny):
    clean, _ = clean_paysim(tiny)
    return build_transaction_features(clean)


def row(feats, orig, step=1):
    return feats.filter((pl.col("nameOrig") == orig) & (pl.col("step") == step)).row(0, named=True)


def test_every_output_column_is_a_key_or_registered(feats):
    for c in feats.columns:
        assert c in KEY_COLUMNS or c in registry.all_features(), c


def test_every_registered_transaction_feature_is_built(feats):
    assert TRANSACTION_FEATURE_NAMES
    for name in TRANSACTION_FEATURE_NAMES:
        assert name in registry.all_features(), name
        assert name in feats.columns, name


def test_values_on_hand_fixture(feats):
    drain = row(feats, "C2")
    assert drain["log_amount"] == pytest.approx(math.log1p(300))
    assert drain["type_TRANSFER"] == 1 and drain["type_PAYMENT"] == 0
    assert drain["amount_equals_orig_balance"] == 1
    assert drain["amount_to_orig_balance"] == pytest.approx(1.0)
    assert drain["orig_emptied"] == 1
    assert drain["hour_of_day"] == 0 and drain["day_index"] == 0

    pay = row(feats, "C1")
    assert pay["dest_is_merchant"] == 1
    assert pay["log_dest_old_balance"] is None      # unknown, not zero
    assert pay["dest_old_balance_zero"] is None

    zero = row(feats, "C4", step=2)
    assert zero["orig_old_balance_zero"] == 1
    assert zero["amount_to_orig_balance"] is None   # no division by zero
    assert zero["amount_exceeds_orig_balance"] == 1
    assert zero["hour_of_day"] == 1


def test_features_do_not_depend_on_future_rows():
    """Point-in-time guarantee: removing later steps must not change any earlier value."""
    full = make_paysim(n_steps=48, rows_per_step=20, seed=3)
    cut_step = 24
    f_full, _ = clean_paysim(full)
    f_cut, _ = clean_paysim(full.filter(pl.col("step") <= cut_step))
    a = build_transaction_features(f_full).filter(pl.col("step") <= cut_step).sort("row_id")
    b = build_transaction_features(f_cut).sort("row_id")
    assert a.equals(b)


def test_features_do_not_depend_on_label():
    """Flipping every label must leave every feature unchanged."""
    df = make_paysim(n_steps=10, rows_per_step=20, seed=4)
    flipped = df.with_columns((1 - pl.col("isFraud")).cast(pl.Int8).alias("isFraud"))
    a = build_transaction_features(clean_paysim(df)[0]).drop("isFraud")
    b = build_transaction_features(clean_paysim(flipped)[0]).drop("isFraud")
    assert a.equals(b)
