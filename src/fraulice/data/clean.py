"""Conservative, logged cleaning for PaySim.

Policy (README section 5.2): **flag, don't delete**. In fraud data an inconsistent
record is often the signal, so the only rows removed are exact duplicates. Everything
else is kept and described by an added column.

Columns added:

``row_id``            position in the original file; the stable tie-breaker for ordering
``orig_is_merchant``  origin ID starts with "M"
``dest_is_merchant``  destination ID starts with "M"
``balance_error_orig`` expected minus recorded new origin balance
``balance_error_dest`` expected minus recorded new destination balance (null for merchants)

The two balance-error columns use ``newbalance*`` and are therefore ``after_txn``
information (README section 6.2). They exist for data-quality analysis and for the
labelled leakage ablation, not for default model features.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import polars as pl

from fraulice.utils.logging import get_logger

log = get_logger(__name__)

# Rounding tolerance when comparing balances (currency units).
BALANCE_TOLERANCE = 0.01

# Transaction types where money arrives in the *origin* account.
# Assumption, checked in EDA: in PaySim, CASH_IN credits the origin account and every
# other type debits it. EDA reports the balance-error rate per type; if this assumption
# were wrong, CASH_IN would show a near-100% error rate.
ORIGIN_CREDIT_TYPES = ("CASH_IN",)


def balance_error_exprs() -> list[pl.Expr]:
    """Expressions for the two balance-error columns.

    Expected new origin balance = old balance - amount (or + amount for CASH_IN).
    Expected new destination balance = old balance + amount.
    Error = expected - recorded. Zero means the record reconciles.
    """
    sign = pl.when(pl.col("type").is_in(list(ORIGIN_CREDIT_TYPES))).then(1.0).otherwise(-1.0)
    orig = (pl.col("oldbalanceOrg") + sign * pl.col("amount") - pl.col("newbalanceOrig")).alias(
        "balance_error_orig"
    )
    dest = (pl.col("oldbalanceDest") + pl.col("amount") - pl.col("newbalanceDest")).alias(
        "balance_error_dest"
    )
    return [orig, dest]


@dataclass
class CleanReport:
    rows_in: int
    exact_duplicates_dropped: int
    rows_out: int
    merchant_dest_rows: int
    merchant_dest_balances_nulled: int
    orig_balance_mismatch_rows: int
    dest_balance_mismatch_rows: int

    def as_dict(self) -> dict:
        return asdict(self)


def clean_paysim(df: pl.DataFrame) -> tuple[pl.DataFrame, CleanReport]:
    """Apply the cleaning policy. Input is the schema-checked raw frame."""
    rows_in = df.height
    if "row_id" not in df.columns:
        df = df.with_row_index("row_id")

    # 1. Exact duplicates: identical in every original column. Keep the first occurrence.
    original_cols = [c for c in df.columns if c != "row_id"]
    df = df.unique(subset=original_cols, keep="first", maintain_order=True)
    dupes = rows_in - df.height

    # 2. Merchant flags.
    df = df.with_columns(
        pl.col("nameOrig").str.starts_with("M").alias("orig_is_merchant"),
        pl.col("nameDest").str.starts_with("M").alias("dest_is_merchant"),
    )

    # 3. Merchant balances are not tracked by the simulator: zero means "unknown".
    merchant_rows = int(df["dest_is_merchant"].sum())
    nulled = int(
        df.filter(
            pl.col("dest_is_merchant")
            & ((pl.col("oldbalanceDest") == 0) & (pl.col("newbalanceDest") == 0))
        ).height
    )
    df = df.with_columns(
        [
            pl.when(pl.col("dest_is_merchant") & (pl.col(c) == 0))
            .then(None)
            .otherwise(pl.col(c))
            .alias(c)
            for c in ("oldbalanceDest", "newbalanceDest")
        ]
    )

    # 4. Balance-consistency flags (kept, not used to drop rows).
    df = df.with_columns(balance_error_exprs())
    orig_mis = int((df["balance_error_orig"].abs() > BALANCE_TOLERANCE).sum())
    dest_mis = int((df["balance_error_dest"].abs() > BALANCE_TOLERANCE).fill_null(False).sum())

    # 5. Chronological order with a stable tie-breaker. PaySim gives no order inside an
    #    hour, so within a step the original file order is used and treated as arbitrary.
    df = df.sort(["step", "row_id"], maintain_order=True)

    report = CleanReport(
        rows_in=rows_in,
        exact_duplicates_dropped=dupes,
        rows_out=df.height,
        merchant_dest_rows=merchant_rows,
        merchant_dest_balances_nulled=nulled,
        orig_balance_mismatch_rows=orig_mis,
        dest_balance_mismatch_rows=dest_mis,
    )
    log.info("Cleaning: %s", report.as_dict())
    return df, report
