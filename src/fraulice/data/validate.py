"""Integrity checks that run before cleaning.

Every check produces a ``CheckResult`` with a count and a severity:

* ``error`` – the pipeline stops. The data cannot be trusted for any later phase.
* ``warn``  – kept and reported. Usually a known quirk that cleaning flags.
* ``info``  – a measurement, not a judgement (for example the balance-mismatch rate).

Checks measure rather than assume. PaySim is known to have unreconciled balances,
but we record how often, per class, so later decisions rest on the actual numbers.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import polars as pl

from fraulice.data.clean import BALANCE_TOLERANCE, balance_error_exprs
from fraulice.data.schema import BALANCE_COLS, PAYSIM_TYPES
from fraulice.utils.io import ensure_dir

ACCOUNT_ID_PATTERN = r"^[CM]\d+$"


@dataclass
class CheckResult:
    name: str
    severity: str  # "error" | "warn" | "info"
    passed: bool
    value: float | int | str
    detail: str = ""


class ValidationError(RuntimeError):
    def __init__(self, failures: list[CheckResult]):
        self.failures = failures
        names = ", ".join(f.name for f in failures)
        super().__init__(f"Blocking validation checks failed: {names}")


def _c(name, severity, passed, value, detail=""):
    return CheckResult(name, severity, bool(passed), value, detail)


def validate_paysim(df: pl.DataFrame) -> list[CheckResult]:
    n = df.height
    out: list[CheckResult] = [_c("row_count", "info", True, n)]

    # Nulls (the raw file should have none).
    for col, cnt in zip(df.columns, df.null_count().row(0)):
        out.append(_c(f"nulls.{col}", "error", cnt == 0, cnt))

    # Exact duplicate rows.
    dupes = int(df.is_duplicated().sum())
    out.append(_c("exact_duplicate_rows", "warn", dupes == 0, dupes,
                  "rows that are part of a duplicate group"))

    # Categorical domain.
    unknown = df.filter(~pl.col("type").is_in(list(PAYSIM_TYPES))).height
    out.append(_c("unknown_transaction_types", "error", unknown == 0, unknown))

    # Labels are binary.
    for col in ("isFraud", "isFlaggedFraud"):
        bad = df.filter(~pl.col(col).is_in([0, 1])).height
        out.append(_c(f"binary.{col}", "error", bad == 0, bad))

    # Amounts.
    neg = df.filter(pl.col("amount") < 0).height
    zero = df.filter(pl.col("amount") == 0).height
    out.append(_c("negative_amounts", "error", neg == 0, neg))
    out.append(_c("zero_amounts", "warn", zero == 0, zero,
                  "kept; reported by class in EDA"))

    # Balances.
    for col in BALANCE_COLS:
        neg_b = df.filter(pl.col(col) < 0).height
        out.append(_c(f"negative.{col}", "warn", neg_b == 0, neg_b))

    # Time.
    smin, smax = int(df["step"].min()), int(df["step"].max())
    out.append(_c("step_min", "error", smin >= 1, smin))
    out.append(_c("step_max", "info", True, smax))
    decreases = int((df["step"].diff().fill_null(0) < 0).sum())
    out.append(_c("step_decreases_in_file_order", "warn", decreases == 0, decreases,
                  "cleaning sorts by (step, row_id) regardless"))

    # Account ID format.
    for col in ("nameOrig", "nameDest"):
        bad = df.filter(~pl.col(col).str.contains(ACCOUNT_ID_PATTERN)).height
        out.append(_c(f"id_format.{col}", "error", bad == 0, bad))
    m_orig = df.filter(pl.col("nameOrig").str.starts_with("M")).height
    out.append(_c("merchant_origin_rows", "info", True, m_orig))

    # Balance consistency, overall and per class (measurement only).
    tmp = df.with_columns(balance_error_exprs()).with_columns(
        (pl.col("balance_error_orig").abs() > BALANCE_TOLERANCE).alias("_mis_o"),
        (pl.col("balance_error_dest").abs() > BALANCE_TOLERANCE).alias("_mis_d"),
    )
    # Deliberately not split by class here: label-conditional analysis is done in EDA
    # on the training period only (see fraulice.eda.paysim).
    for flag, label in (("_mis_o", "orig"), ("_mis_d", "dest")):
        out.append(_c(f"balance_mismatch_rate.{label}", "info", True,
                      round(float(tmp[flag].mean()), 6),
                      "includes merchant rows" if label == "dest" else ""))

    # Rule flag vs label.
    flagged = int(df["isFlaggedFraud"].sum())
    flagged_not_fraud = df.filter((pl.col("isFlaggedFraud") == 1) & (pl.col("isFraud") == 0)).height
    out.append(_c("isFlaggedFraud_count", "info", True, flagged))
    out.append(_c("isFlaggedFraud_but_not_fraud", "info", True, flagged_not_fraud))
    return out


def raise_on_errors(results: list[CheckResult]) -> None:
    failures = [r for r in results if r.severity == "error" and not r.passed]
    if failures:
        raise ValidationError(failures)


def write_report(results: list[CheckResult], path: Path, title: str, source: str) -> None:
    """Write checks as a Markdown table. Values come straight from the checks."""
    ensure_dir(path.parent)
    icon = {True: "pass", False: "FAIL"}
    lines = [
        f"# {title}",
        "",
        f"Source: `{source}`",
        "",
        "| Check | Severity | Result | Value | Note |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        result = icon[r.passed] if r.severity != "info" else "measured"
        lines.append(f"| `{r.name}` | {r.severity} | {result} | {r.value} | {r.detail} |")
    path.write_text("\n".join(lines) + "\n")
