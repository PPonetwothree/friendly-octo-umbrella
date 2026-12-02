import polars as pl
import pytest

from fraulice.data.validate import ValidationError, raise_on_errors, validate_paysim


def by_name(results):
    return {r.name: r for r in results}


def test_tiny_frame_passes_blocking_checks(tiny):
    raise_on_errors(validate_paysim(tiny))


def test_duplicates_and_step_order_reported(tiny):
    r = by_name(validate_paysim(tiny))
    assert r["exact_duplicate_rows"].value == 2  # both members of the duplicate pair
    assert r["step_decreases_in_file_order"].value == 1
    assert r["exact_duplicate_rows"].severity == "warn"


def test_unknown_type_is_blocking(tiny):
    bad = tiny.with_columns(pl.when(pl.col("nameOrig") == "C1").then(pl.lit("BRIBE"))
                            .otherwise(pl.col("type")).alias("type"))
    with pytest.raises(ValidationError, match="unknown_transaction_types"):
        raise_on_errors(validate_paysim(bad))


def test_bad_account_id_is_blocking(tiny):
    bad = tiny.with_columns(pl.col("nameDest").str.replace("C9", "X9"))
    with pytest.raises(ValidationError, match="id_format.nameDest"):
        raise_on_errors(validate_paysim(bad))


def test_negative_amount_is_blocking(tiny):
    bad = tiny.with_columns((pl.col("amount") * -1).alias("amount"))
    with pytest.raises(ValidationError, match="negative_amounts"):
        raise_on_errors(validate_paysim(bad))


def test_balance_mismatch_not_split_by_label(tiny):
    # Label-conditional analysis belongs to training-period EDA, not validation.
    assert not any("isFraud=" in r.name for r in validate_paysim(tiny))
