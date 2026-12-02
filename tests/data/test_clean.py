import polars as pl
import pytest

from fraulice.data.clean import clean_paysim


def test_exact_duplicates_only_are_dropped(tiny):
    clean, rep = clean_paysim(tiny)
    # Row 6 duplicates row 2 exactly. Row 5 has the same values but a different step,
    # so it is a different transaction and must be kept.
    assert rep.exact_duplicates_dropped == 1
    assert clean.height == 5
    assert clean.filter(pl.col("nameOrig") == "C2").height == 2


def test_first_occurrence_kept(tiny):
    clean, _ = clean_paysim(tiny)
    assert 5 not in clean["row_id"].to_list()  # row_id 5 is the dropped duplicate
    assert 1 in clean["row_id"].to_list()


def test_merchant_zero_balances_become_null(tiny):
    clean, _ = clean_paysim(tiny)
    m = clean.filter(pl.col("nameDest") == "M1")
    assert m["oldbalanceDest"].null_count() == 1
    assert m["newbalanceDest"].null_count() == 1
    assert m["dest_is_merchant"].to_list() == [True]


def test_customer_zero_balances_stay_zero(tiny):
    clean, _ = clean_paysim(tiny)
    c = clean.filter((pl.col("nameDest") == "C9") & (pl.col("step") == 1))
    assert c["oldbalanceDest"].to_list() == [0.0]
    assert c["oldbalanceOrg"].null_count() == 0


@pytest.mark.parametrize(
    "orig, exp_orig, exp_dest",
    [
        ("C1", 500 - 100 - 400, None),       # merchant: dest error is null
        ("C3", 10 + 50 - 60, 200 + 50 - 150),  # CASH_IN credits the origin
        ("C4", 0 - 80 - 0, 300 + 80 - 380),    # origin cannot go below zero: -80 mismatch
    ],
)
def test_balance_errors_match_hand_calculation(tiny, orig, exp_orig, exp_dest):
    clean, _ = clean_paysim(tiny)
    r = clean.filter(pl.col("nameOrig") == orig).row(0, named=True)
    assert r["balance_error_orig"] == pytest.approx(exp_orig)
    if exp_dest is None:
        assert r["balance_error_dest"] is None
    else:
        assert r["balance_error_dest"] == pytest.approx(exp_dest)


def test_mismatch_counts(tiny):
    _, rep = clean_paysim(tiny)
    assert rep.orig_balance_mismatch_rows == 1   # only C4
    assert rep.dest_balance_mismatch_rows == 1   # C3's destination (200 + 50 != 150)


def test_sorted_by_step_then_original_order(tiny):
    clean, _ = clean_paysim(tiny.reverse())
    steps = clean["step"].to_list()
    assert steps == sorted(steps)
    for _, g in clean.group_by("step"):
        assert g["row_id"].to_list() == sorted(g["row_id"].to_list())


def test_no_rows_removed_for_inconsistency(tiny):
    clean, _ = clean_paysim(tiny)
    assert clean.filter(pl.col("nameOrig") == "C4").height == 1
