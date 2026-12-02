"""Account-level mule detection on PaySim (README 7.1, decisions D29-D30).

Unit: one **account-day**, a customer account (``C…``) that received at least one
transaction on simulated day ``d``. The account is scored at the end of day ``d``, the
way an analyst reviews receiving accounts in a daily batch.

Label ``is_mule``: the account received at least one fraudulent transaction on day ``d``.
(The README's cumulative definition, "received fraud in steps < t", is a running OR of
this daily label; scoring per day is what an operational freeze decision needs, and it
avoids rewarding a model for re-flagging an account it already flagged.)

Features, all known at the end of day ``d``:

* ``m_…``  what the account received and sent **today** (counts, amounts, distinct
  senders, timing, transaction types, its own opening balance);
* ``m_hist_…``  its history *before* today's first inflow (from ``features/account.py``,
  read at that first inflow, so nothing from today leaks into "history");
* ``m_g_…``  its graph position in the graph of earlier days (from ``features/graph.py``);
* ``mx_…``  how many of today's senders were drained to zero. This carries PaySim's
  "drain the account" give-away (D25) into the account task, so it is kept in a separate
  prefix and only one feature set uses it.
"""
from __future__ import annotations

import polars as pl

HIST = {"dest_in_count_prior": "m_hist_in_count_prior",
        "log_dest_in_amount_prior": "m_hist_log_in_amount_prior",
        "dest_in_count_7d": "m_hist_in_count_7d",
        "dest_steps_since_last_in": "m_hist_steps_since_last_in",
        "dest_out_count_prior": "m_hist_out_count_prior"}
GRAPH = {"g_dest_pagerank": "m_g_pagerank", "g_dest_log_component_size": "m_g_log_component_size",
         "g_dest_log_two_hop_in": "m_g_log_two_hop_in",
         "g_dest_log_two_hop_out": "m_g_log_two_hop_out"}


def assign_day_split(days: pl.Expr, train_last_day: int, val_last_day: int) -> pl.Expr:
    return (pl.when(days <= train_last_day).then(pl.lit("train"))
            .when(days <= val_last_day).then(pl.lit("val"))
            .otherwise(pl.lit("test")).alias("split"))


def build_mule_dataset(clean: pl.DataFrame, account: pl.DataFrame, graph: pl.DataFrame | None,
                       train_last_day: int, val_last_day: int) -> pl.DataFrame:
    day = ((pl.col("step").cast(pl.Int32) - 1) // 24).alias("day")
    tx = clean.select("row_id", "step", "type", "amount", "nameOrig", "nameDest", "oldbalanceOrg",
                      "oldbalanceDest", "isFraud", day)

    inflow = (tx.filter(pl.col("nameDest").str.starts_with("C"))
              .join(account.select("row_id", *HIST), on="row_id", how="left"))
    if graph is not None:
        inflow = inflow.join(graph.select("row_id", *GRAPH), on="row_id", how="left")
    inflow = inflow.sort("row_id")
    drained = ((pl.col("amount") - pl.col("oldbalanceOrg")).abs() < 0.005) & (pl.col("oldbalanceOrg") > 0)

    first = pl.col("row_id").arg_min()  # first inflow of the day (row order = time order)
    agg = [
        pl.len().alias("m_in_count"),
        pl.col("amount").sum().log1p().alias("m_log_in_amount_sum"),
        pl.col("amount").max().log1p().alias("m_log_in_amount_max"),
        pl.col("nameOrig").n_unique().alias("m_distinct_senders"),
        (pl.col("type") == "TRANSFER").sum().alias("m_in_transfer_count"),
        (pl.col("type") == "CASH_OUT").sum().alias("m_in_cashout_count"),
        (pl.col("type") == "CASH_IN").sum().alias("m_in_cashin_count"),
        (((pl.col("step").min() - 1) % 24)).alias("m_first_hour"),
        (pl.col("step").max() - pl.col("step").min()).alias("m_span_steps"),
        pl.col("oldbalanceDest").get(first).log1p().alias("m_log_opening_balance"),
        (pl.col("oldbalanceDest").get(first) == 0).cast(pl.Int8).alias("m_opening_balance_zero"),
        *[pl.col(src).get(first).alias(dst) for src, dst in HIST.items()],
        drained.sum().alias("mx_drained_sender_count"),
        drained.mean().alias("mx_drained_sender_share"),
        pl.col("isFraud").max().cast(pl.Int8).alias("is_mule"),
        pl.col("isFraud").sum().alias("fraud_inflows"),
    ]
    if graph is not None:
        agg += [pl.col(src).get(first).alias(dst) for src, dst in GRAPH.items()]
    days = inflow.group_by("nameDest", "day").agg(agg).rename({"nameDest": "account"})

    out = (tx.group_by(account="nameOrig", day="day")
           .agg(pl.len().alias("m_out_count"),
                pl.col("amount").sum().log1p().alias("m_log_out_amount_sum")))
    ds = (days.join(out, on=["account", "day"], how="left")
          .with_columns(pl.col("m_out_count").fill_null(0), pl.col("m_log_out_amount_sum").fill_null(0.0))
          .with_columns(
              (pl.col("m_log_out_amount_sum") - pl.col("m_log_in_amount_sum")).alias("m_out_minus_in_log"),
              (pl.col("day") + 1).alias("day_number"),
              assign_day_split(pl.col("day"), train_last_day, val_last_day))
          .sort("day", "account")
          .with_row_index("acct_day_id"))
    return ds
