"""Transaction-level features for PaySim (Phase 1).

Every feature here is computed from a single row, so none of them can look at other
transactions, past or future. Account history and rolling windows (``before_txn``)
arrive in Phase 2 with their own point-in-time engine.

Time convention (an assumption, stated so it can be challenged): step 1 is hour 0 of
day 0. PaySim documents a step as one hour of simulated time but does not say which
clock hour the simulation starts at, so ``hour_of_day`` is a relative hour.

Merchant destinations have null balances after cleaning (unknown, not zero). Features
built from them stay null; Phase 2 decides imputation inside the training split only.
"""
from __future__ import annotations

import polars as pl

from fraulice.data.schema import PAYSIM_TYPES
from fraulice.features.registry import Feature, all_features, register

KEY_COLUMNS = ("row_id", "step", "type", "nameOrig", "nameDest", "isFraud", "isFlaggedFraud")
TRANSACTION_GROUPS = ("amount", "type", "balance", "time", "counterparty")
TRANSACTION_FEATURE_NAMES: list[str] = []


def _reg(name, group, avail, desc, default=True):
    TRANSACTION_FEATURE_NAMES.append(name)
    if name not in all_features():
        register(Feature(name, group, avail, desc, default))


# ---- at_txn: known when the transaction is authorised -------------------------------
_reg("log_amount", "amount", "at_txn", "log(1 + amount); amounts span several orders of magnitude")
for _t in PAYSIM_TYPES:
    _reg(f"type_{_t}", "type", "at_txn", f"1 if transaction type is {_t}")
_reg("log_orig_old_balance", "balance", "at_txn", "log(1 + origin balance before the transaction)")
_reg("log_dest_old_balance", "balance", "at_txn",
     "log(1 + destination balance before); null for merchants (balance not tracked)")
_reg("orig_old_balance_zero", "balance", "at_txn", "origin balance before is exactly zero")
_reg("dest_old_balance_zero", "balance", "at_txn",
     "destination balance before is exactly zero; null for merchants")
_reg("amount_to_orig_balance", "balance", "at_txn",
     "amount / origin balance before; null when that balance is zero")
_reg("amount_exceeds_orig_balance", "balance", "at_txn", "amount > origin balance before")
_reg("amount_equals_orig_balance", "balance", "at_txn",
     "amount equals the full origin balance (to the cent): the 'drain the account' pattern")
_reg("dest_is_merchant", "counterparty", "at_txn", "destination ID starts with M")
_reg("hour_of_day", "time", "at_txn", "(step - 1) mod 24; relative simulated hour")
_reg("day_of_week", "time", "at_txn", "((step - 1) div 24) mod 7; relative simulated weekday")
_reg("day_index", "time", "at_txn",
     "(step - 1) div 24. Leak-free but excluded by default: test days never appear in training",
     default=False)

# ---- after_txn: only known once the transaction has posted --------------------------
_reg("log_orig_new_balance", "balance", "after_txn", "log(1 + origin balance after)")
_reg("log_dest_new_balance", "balance", "after_txn", "log(1 + destination balance after)")
_reg("balance_error_orig", "balance", "after_txn", "expected minus recorded origin balance after")
_reg("balance_error_dest", "balance", "after_txn",
     "expected minus recorded destination balance after; null for merchants")
_reg("orig_emptied", "balance", "after_txn", "origin had money before and exactly zero after")


def transaction_feature_exprs() -> list[pl.Expr]:
    amt, ob, db = pl.col("amount"), pl.col("oldbalanceOrg"), pl.col("oldbalanceDest")
    day = (pl.col("step").cast(pl.Int32) - 1) // 24
    exprs = [
        amt.log1p().alias("log_amount"),
        *[(pl.col("type") == t).cast(pl.Int8).alias(f"type_{t}") for t in PAYSIM_TYPES],
        ob.log1p().alias("log_orig_old_balance"),
        db.log1p().alias("log_dest_old_balance"),
        (ob == 0).cast(pl.Int8).alias("orig_old_balance_zero"),
        (db == 0).cast(pl.Int8).alias("dest_old_balance_zero"),
        pl.when(ob > 0).then(amt / ob).otherwise(None).alias("amount_to_orig_balance"),
        (amt > ob).cast(pl.Int8).alias("amount_exceeds_orig_balance"),
        ((amt - ob).abs() < 0.005).cast(pl.Int8).alias("amount_equals_orig_balance"),
        pl.col("dest_is_merchant").cast(pl.Int8).alias("dest_is_merchant"),
        ((pl.col("step").cast(pl.Int32) - 1) % 24).cast(pl.Int8).alias("hour_of_day"),
        (day % 7).cast(pl.Int8).alias("day_of_week"),
        day.cast(pl.Int16).alias("day_index"),
        # after_txn
        pl.col("newbalanceOrig").log1p().alias("log_orig_new_balance"),
        pl.col("newbalanceDest").log1p().alias("log_dest_new_balance"),
        pl.col("balance_error_orig"),
        pl.col("balance_error_dest"),
        ((ob > 0) & (pl.col("newbalanceOrig") == 0)).cast(pl.Int8).alias("orig_emptied"),
    ]
    return exprs


def build_transaction_features(clean: pl.DataFrame) -> pl.DataFrame:
    """Key columns + every registered transaction feature (+ ``split`` if present)."""
    keys = [c for c in (*KEY_COLUMNS, "split") if c in clean.columns]
    out = clean.select(*keys, *transaction_feature_exprs())
    unregistered = [c for c in out.columns if c not in keys and c not in TRANSACTION_FEATURE_NAMES]
    if unregistered:
        raise RuntimeError(f"Unregistered feature columns: {unregistered}")
    return out
