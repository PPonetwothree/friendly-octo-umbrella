"""Account-history and rolling-window features for PaySim (Phase 2).

Point-in-time rule (README 6.2): a feature for a transaction at step ``s`` uses only
transactions in steps strictly earlier than ``s``. Transactions in the *same* step are
excluded too, because PaySim does not record the order of transactions within a step;
counting them would let a row see events that may have happened after it.

How it is computed, without any row looking forward:

1. Every transaction is two events: an *outgoing* event for ``nameOrig`` and an
   *incoming* event for ``nameDest``.
2. Events are aggregated per (account, step) and turned into running totals per account.
3. For a row at step ``s``, an as-of join fetches the running total at the last step
   ``<= s - 1`` (history before the row) and at the last step ``<= s - 1 - w`` (history
   before the window starts). Their difference is the count or sum inside the window
   ``[s - w, s - 1]``.

Windows are in steps (1 step = 1 simulated hour): 1h, 6h, 24h, 7d.

No feature here uses a label. In particular there is no "destination previously
received fraud" feature: in a real bank fraud labels arrive days or weeks later
(chargebacks, investigations), so the label of a recent transaction is not known at
scoring time. A label-history feature would need a modelled label delay; that is left
for a later, separately labelled experiment (decision D24).

Phase 1 showed that PaySim origins almost never repeat (0.146% appear more than once),
so the origin features are near-constant. They are kept so the same pipeline works on
data where origins do repeat, and because the EDA finding should be confirmed by the
model, not assumed.
"""
from __future__ import annotations

import polars as pl

from fraulice.features.registry import Feature, all_features, register

WINDOWS: dict[str, int] = {"1h": 1, "6h": 6, "24h": 24, "7d": 168}
ACCOUNT_GROUPS = ("account_dest", "account_orig")
ACCOUNT_FEATURE_NAMES: list[str] = []


def _reg(name: str, group: str, desc: str) -> None:
    ACCOUNT_FEATURE_NAMES.append(name)
    if name not in all_features():
        register(Feature(name, group, "before_txn", desc))


# ---- destination: what has this receiver received before? ---------------------------
for _w in WINDOWS:
    _reg(f"dest_in_count_{_w}", "account_dest",
         f"incoming transactions to the destination in the previous {_w} (earlier steps only)")
for _w in ("24h", "7d"):
    _reg(f"log_dest_in_amount_{_w}", "account_dest",
         f"log(1 + total amount received by the destination in the previous {_w})")
_reg("dest_in_count_prior", "account_dest", "all incoming transactions to the destination before this step")
_reg("log_dest_in_amount_prior", "account_dest",
     "log(1 + total amount received by the destination before this step)")
_reg("dest_steps_since_last_in", "account_dest",
     "steps since the destination last received money; null if never")
_reg("dest_in_rate_ratio_6h_7d", "account_dest",
     "incoming rate in the last 6h divided by the smoothed rate over the last 7d (velocity)")
_reg("dest_amount_vs_history", "account_dest",
     "log_amount minus the mean log amount the destination received before; null if no history")
_reg("dest_out_count_prior", "account_dest",
     "transactions the destination account sent before this step (receivers that also send)")

# ---- origin: has this sender been seen before? ---------------------------------------
_reg("orig_out_count_prior", "account_orig", "transactions the origin sent before this step")
_reg("orig_in_count_prior", "account_orig", "transactions the origin received before this step")
_reg("orig_steps_since_last_seen", "account_orig",
     "steps since the origin last appeared in any role; null if never")


def _running_totals(events: pl.DataFrame) -> pl.DataFrame:
    """(acct, step, amount) events -> running totals per account at each step it appears."""
    return (
        events.group_by("acct", "step")
        .agg(n=pl.len(), amt=pl.col("amount").sum(), lamt=pl.col("amount").log1p().sum())
        .sort("acct", "step")
        .with_columns(
            pl.col("n").cum_sum().over("acct").alias("cn"),
            pl.col("amt").cum_sum().over("acct").alias("camt"),
            pl.col("lamt").cum_sum().over("acct").alias("clamt"),
        )
        .select("acct", pl.col("step").alias("cstep"), "cn", "camt", "clamt")
        .sort("cstep")
    )


def _as_of(queries: pl.DataFrame, totals: pl.DataFrame, offset: int, prefix: str) -> pl.DataFrame:
    """Attach the running totals at the last step <= (step - offset) for each query row."""
    q = queries.with_columns((pl.col("step") - offset).alias("_q")).sort("_q")
    # Both sides are sorted on the join key above; polars cannot verify that per group.
    joined = q.join_asof(totals, left_on="_q", right_on="cstep", by="acct", strategy="backward",
                         check_sortedness=False)
    return joined.drop("_q").rename(
        {"cn": f"{prefix}_cn", "camt": f"{prefix}_camt", "clamt": f"{prefix}_clamt",
         "cstep": f"{prefix}_step"}
    )


def build_account_features(clean: pl.DataFrame) -> pl.DataFrame:
    """``row_id`` + every account feature, one row per transaction, ordered by ``row_id``."""
    base = clean.select("row_id", pl.col("step").cast(pl.Int32), "amount", "nameOrig", "nameDest")
    incoming = _running_totals(base.select(acct="nameDest", step="step", amount="amount"))
    outgoing = _running_totals(base.select(acct="nameOrig", step="step", amount="amount"))

    # Destination as receiver.
    d = base.select("row_id", "step", acct=pl.col("nameDest"), log_amount=pl.col("amount").log1p())
    d = _as_of(d, incoming, 1, "b")
    for w, size in WINDOWS.items():
        d = _as_of(d, incoming, 1 + size, f"w{w}")
    d = _as_of(d, outgoing, 1, "o").sort("row_id")

    cn_b = pl.col("b_cn").fill_null(0)
    exprs = [pl.col("row_id")]
    for w in WINDOWS:
        exprs.append((cn_b - pl.col(f"w{w}_cn").fill_null(0)).cast(pl.Int32).alias(f"dest_in_count_{w}"))
    for w in ("24h", "7d"):
        amt = pl.col("b_camt").fill_null(0) - pl.col(f"w{w}_camt").fill_null(0)
        exprs.append(amt.clip(lower_bound=0).log1p().alias(f"log_dest_in_amount_{w}"))
    exprs += [
        cn_b.cast(pl.Int32).alias("dest_in_count_prior"),
        pl.col("b_camt").fill_null(0).log1p().alias("log_dest_in_amount_prior"),
        (pl.col("step") - pl.col("b_step")).cast(pl.Int32).alias("dest_steps_since_last_in"),
        (
            ((cn_b - pl.col("w6h_cn").fill_null(0)) / 6)
            / ((cn_b - pl.col("w7d_cn").fill_null(0) + 1) / WINDOWS["7d"])
        ).alias("dest_in_rate_ratio_6h_7d"),
        pl.when(cn_b > 0)
        .then(pl.col("log_amount") - pl.col("b_clamt") / cn_b)
        .otherwise(None)
        .alias("dest_amount_vs_history"),
        pl.col("o_cn").fill_null(0).cast(pl.Int32).alias("dest_out_count_prior"),
    ]
    dest_feats = d.select(exprs)

    # Origin: sent before, received before, last seen.
    o = base.select("row_id", "step", acct=pl.col("nameOrig"))
    o = _as_of(o, outgoing, 1, "s")
    o = _as_of(o, incoming, 1, "r").sort("row_id")
    last_seen = pl.max_horizontal("s_step", "r_step")
    orig_feats = o.select(
        "row_id",
        pl.col("s_cn").fill_null(0).cast(pl.Int32).alias("orig_out_count_prior"),
        pl.col("r_cn").fill_null(0).cast(pl.Int32).alias("orig_in_count_prior"),
        (pl.col("step") - last_seen).cast(pl.Int32).alias("orig_steps_since_last_seen"),
    )

    out = dest_feats.join(orig_feats, on="row_id", how="left").sort("row_id")
    missing = [n for n in ACCOUNT_FEATURE_NAMES if n not in out.columns]
    extra = [c for c in out.columns if c != "row_id" and c not in ACCOUNT_FEATURE_NAMES]
    if missing or extra:
        raise RuntimeError(f"Account feature mismatch: missing={missing} extra={extra}")
    return out
