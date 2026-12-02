"""Account-day mule dataset: label, aggregation, history read before today, no future."""
import polars as pl
import pytest

from fraulice.data.clean import clean_paysim
from fraulice.features.account import build_account_features
from fraulice.features.graph import build_paysim_graph_features
from fraulice.tasks.mule import build_mule_dataset
from tests.conftest import frame
from tests.fixtures.synthetic import make_paysim


def _build(df, train_last=1, val_last=2):
    clean, _ = clean_paysim(df)
    return build_mule_dataset(clean, build_account_features(clean),
                              build_paysim_graph_features(clean), train_last, val_last)


@pytest.fixture
def hand():
    # step, type, amount, nameOrig, oldO, newO, nameDest, oldD, newD, isFraud, isFlagged
    rows = [
        (2, "TRANSFER", 100.0, "CA", 100.0, 0.0, "CM", 0.0, 100.0, 1, 0),     # day 0, drained
        (5, "CASH_IN", 50.0, "CB", 10.0, 60.0, "CM", 100.0, 150.0, 0, 0),     # day 0
        (6, "TRANSFER", 120.0, "CM", 150.0, 30.0, "CX", 0.0, 120.0, 0, 0),    # CM sends day 0
        (7, "PAYMENT", 5.0, "CC", 50.0, 45.0, "MSHOP", 0.0, 0.0, 0, 0),       # merchant: excluded
        (30, "TRANSFER", 20.0, "CD", 90.0, 70.0, "CM", 30.0, 50.0, 0, 0),     # day 1
    ]
    return _build(frame(rows)).sort("day", "account")


def test_unit_label_and_aggregates(hand):
    assert "MSHOP" not in hand["account"].to_list()        # merchants are not accounts here
    cm0 = hand.filter((pl.col("account") == "CM") & (pl.col("day") == 0)).row(0, named=True)
    assert cm0["is_mule"] == 1 and cm0["fraud_inflows"] == 1
    assert cm0["m_in_count"] == 2 and cm0["m_distinct_senders"] == 2
    assert cm0["m_in_transfer_count"] == 1 and cm0["m_in_cashin_count"] == 1
    assert cm0["m_first_hour"] == 1 and cm0["m_span_steps"] == 3
    assert cm0["m_opening_balance_zero"] == 1
    assert cm0["m_out_count"] == 1                          # sent onward the same day
    assert cm0["mx_drained_sender_count"] == 1 and cm0["mx_drained_sender_share"] == 0.5
    cm1 = hand.filter((pl.col("account") == "CM") & (pl.col("day") == 1)).row(0, named=True)
    assert cm1["is_mule"] == 0
    assert cm1["m_hist_in_count_prior"] == 2               # both day-0 inflows, nothing from today
    assert cm1["m_hist_out_count_prior"] == 1
    assert cm1["m_g_log_component_size"] > 0


def test_history_is_read_before_todays_first_inflow(hand):
    cm0 = hand.filter((pl.col("account") == "CM") & (pl.col("day") == 0)).row(0, named=True)
    assert cm0["m_hist_in_count_prior"] == 0  # the day's own inflows are not "history"


def test_day_split():
    ds = _build(make_paysim(n_steps=96, rows_per_step=30, seed=3), train_last=1, val_last=2)
    by = dict(ds.group_by("split").agg(pl.col("day").max()).iter_rows())
    assert by["train"] == 1 and by["val"] == 2 and by["test"] == 3
    assert ds["acct_day_id"].n_unique() == ds.height
    assert ds.select("account", "day").n_unique() == ds.height


def test_no_dependence_on_later_days():
    full = make_paysim(n_steps=96, rows_per_step=30, seed=4)
    a = _build(full).filter(pl.col("day") <= 1).drop("acct_day_id", "split").sort("day", "account")
    b = _build(full.filter(pl.col("step") <= 48)).drop("acct_day_id", "split").sort("day", "account")
    assert a.equals(b)


def test_features_do_not_depend_on_label():
    df = make_paysim(n_steps=48, rows_per_step=30, seed=5)
    flipped = df.with_columns((1 - pl.col("isFraud")).cast(pl.Int8).alias("isFraud"))
    cols = lambda d: d.select(pl.selectors.starts_with("m_", "mx_")).sort(pl.all())  # noqa: E731
    assert cols(_build(df)).equals(cols(_build(flipped)))
