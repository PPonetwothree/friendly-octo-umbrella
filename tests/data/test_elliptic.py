import polars as pl
import pytest

from fraulice.data.elliptic import N_COLS, load_elliptic, tidy_elliptic, validate_elliptic
from fraulice.data.validate import ValidationError, raise_on_errors
from tests.fixtures.synthetic import write_elliptic

FILES = {"features": "elliptic_txs_features.csv", "classes": "elliptic_txs_classes.csv",
         "edges": "elliptic_txs_edgelist.csv"}


@pytest.fixture
def raw(tmp_path):
    write_elliptic(tmp_path)
    return tmp_path


def test_loads_with_named_columns_and_labels(raw):
    t = load_elliptic(raw, FILES)
    assert t.nodes.columns[:3] == ["txId", "time_step", "local_1"]
    assert t.nodes.width == N_COLS + 2  # + class, label
    mapping = t.nodes.select("class", "label").unique().sort("class").rows()
    assert ("1", 1) in mapping and ("2", 0) in mapping and ("unknown", None) in mapping


def test_valid_fixture_passes(raw):
    raise_on_errors(validate_elliptic(load_elliptic(raw, FILES)))


def test_dangling_edge_is_blocking(raw):
    t = load_elliptic(raw, FILES)
    t.edges = pl.concat([t.edges, pl.DataFrame({"txId1": [1], "txId2": [999_999]})])
    with pytest.raises(ValidationError, match="edges_with_unknown_endpoint"):
        raise_on_errors(validate_elliptic(t))


def test_tidy_removes_duplicate_edges_and_self_loops_only(raw):
    t = load_elliptic(raw, FILES)
    n_nodes = t.nodes.height
    first = t.edges.row(0)
    t.edges = pl.concat([t.edges, t.edges.head(1),
                         pl.DataFrame({"txId1": [first[0]], "txId2": [first[0]]})])
    tidy = tidy_elliptic(t)
    assert tidy.nodes.height == n_nodes
    assert tidy.edges.height == tidy.edges.unique().height
    assert tidy.edges.filter(pl.col("txId1") == pl.col("txId2")).height == 0
