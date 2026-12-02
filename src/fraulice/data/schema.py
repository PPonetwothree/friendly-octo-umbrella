"""Explicit schemas and schema-checked loading.

Types are declared, never inferred. Inference reads a sample of rows and can pick a
narrower or wrong type for a column whose unusual values only appear later in a
6-million-row file.

Account IDs are kept as ``String`` rather than ``Categorical``. Categorical encodings
differ between files unless a global string cache is managed carefully, which makes
joins across train/validation/test fragile. Strings cost more memory but cannot
silently mismatch.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

PAYSIM_SCHEMA: dict[str, pl.DataType] = {
    "step": pl.Int16(),
    "type": pl.String(),
    "amount": pl.Float64(),
    "nameOrig": pl.String(),
    "oldbalanceOrg": pl.Float64(),  # sic: the original file spells it "Org"
    "newbalanceOrig": pl.Float64(),
    "nameDest": pl.String(),
    "oldbalanceDest": pl.Float64(),
    "newbalanceDest": pl.Float64(),
    "isFraud": pl.Int8(),
    "isFlaggedFraud": pl.Int8(),
}

PAYSIM_TYPES: tuple[str, ...] = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")

BALANCE_COLS = ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest")


class SchemaError(ValueError):
    """The file does not have the expected columns or types."""


def read_header(path: Path) -> list[str]:
    with path.open() as fh:
        return [c.strip() for c in fh.readline().rstrip("\n").split(",")]


def check_columns(found: list[str], expected: list[str]) -> None:
    missing = [c for c in expected if c not in found]
    extra = [c for c in found if c not in expected]
    if missing or extra:
        raise SchemaError(f"Column mismatch. Missing: {missing}. Unexpected: {extra}.")
    if found != expected:
        raise SchemaError(f"Columns are present but in a different order: {found}")


def load_paysim_csv(path: Path) -> pl.DataFrame:
    """Load the raw PaySim CSV with the declared schema.

    Fails with SchemaError if columns differ or any value cannot be parsed as its
    declared type (for example text in ``amount``).
    """
    check_columns(read_header(path), list(PAYSIM_SCHEMA))
    try:
        return pl.read_csv(path, schema=PAYSIM_SCHEMA)
    except (pl.exceptions.ComputeError, pl.exceptions.InvalidOperationError) as exc:
        raise SchemaError(f"Could not parse {path.name} with the declared schema: {exc}") from exc
