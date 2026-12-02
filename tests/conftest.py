import polars as pl
import pytest

from fraulice.data.schema import PAYSIM_SCHEMA

COLS = list(PAYSIM_SCHEMA)


def frame(rows):
    """Build a schema-typed PaySim frame from tuples in column order."""
    return pl.DataFrame(rows, schema=PAYSIM_SCHEMA, orient="row")


@pytest.fixture
def tiny():
    # step, type, amount, nameOrig, oldO, newO, nameDest, oldD, newD, isFraud, isFlagged
    return frame([
        (1, "PAYMENT", 100.0, "C1", 500.0, 400.0, "M1", 0.0, 0.0, 0, 0),      # merchant dest
        (1, "TRANSFER", 300.0, "C2", 300.0, 0.0, "C9", 0.0, 300.0, 1, 0),     # drains origin
        (2, "CASH_IN", 50.0, "C3", 10.0, 60.0, "C8", 200.0, 150.0, 0, 0),     # origin credited
        (2, "CASH_OUT", 80.0, "C4", 0.0, 0.0, "C9", 300.0, 380.0, 0, 0),      # origin mismatch
        (3, "TRANSFER", 300.0, "C2", 300.0, 0.0, "C9", 0.0, 300.0, 1, 0),     # exact duplicate of row 2
        (1, "TRANSFER", 300.0, "C2", 300.0, 0.0, "C9", 0.0, 300.0, 1, 0),     # exact duplicate of row 2
    ])
