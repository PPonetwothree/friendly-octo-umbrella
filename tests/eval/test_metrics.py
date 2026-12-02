import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from fraulice.eval import metrics as M


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    y = (rng.random(5000) < 0.02).astype(int)
    s = rng.normal(size=5000) + 1.5 * y
    s[:500] = np.round(s[:500], 1)  # introduce ties
    return y, s


def test_average_precision_matches_sklearn(data):
    y, s = data
    assert M.average_precision(y, s) == pytest.approx(average_precision_score(y, s), abs=1e-12)


def test_weighted_ap_equals_ap_on_duplicated_rows(data):
    y, s = data
    w = np.random.default_rng(1).integers(0, 3, len(y))
    dup = np.repeat(np.arange(len(y)), w)
    assert M.average_precision(y, s, w) == pytest.approx(
        average_precision_score(y[dup], s[dup]), abs=1e-12)


def test_cell_compression_preserves_ap(data):
    y, s = data
    pos, neg, trailing = M._ap_cells(y, s)
    assert pos.sum() == y.sum() and neg.sum() + trailing == (1 - y).sum()
    assert M._ap_from_cells(pos, neg) == pytest.approx(average_precision_score(y, s), abs=1e-12)


def test_cell_compression_with_binary_scores():
    y = np.array([0, 1, 0, 0, 1, 0, 0])
    s = np.array([1, 1, 1, 0, 0, 0, 0], dtype=float)
    pos, neg, _ = M._ap_cells(y, s)
    assert M._ap_from_cells(pos, neg) == pytest.approx(average_precision_score(y, s))


def test_multinomial_bootstrap_matches_row_bootstrap(data):
    """Same distribution as resampling rows directly (checked on its mean and spread)."""
    y, s = data
    rng = np.random.default_rng(5)
    row = [M.average_precision(y, s, np.bincount(rng.integers(0, len(y), len(y)),
                                                 minlength=len(y))) for _ in range(400)]
    pos, neg, tr = M._ap_cells(y, s)
    c = np.concatenate([pos, neg, [tr]])
    d = np.random.default_rng(6).multinomial(int(c.sum()), c / c.sum(), size=400).astype(float)
    cell = [M._ap_from_cells(x[:len(pos)], x[len(pos):2 * len(pos)]) for x in d]
    assert np.mean(cell) == pytest.approx(np.mean(row), abs=0.01)
    assert np.std(cell) == pytest.approx(np.std(row), rel=0.2)


def test_bootstrap_ci_brackets_point_estimate(data):
    y, s = data
    lo, hi = M.bootstrap_ap_ci(y, s, n_boot=200, seed=0)
    ap = M.average_precision(y, s)
    assert lo < ap < hi
    assert M.bootstrap_ap_ci(y, s, n_boot=50, seed=3) == M.bootstrap_ap_ci(y, s, n_boot=50, seed=3)


def test_best_f1_threshold_and_confusion():
    y = np.array([0, 0, 0, 1, 1, 0, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.85, 0.7])
    t = M.best_f1_threshold(y, s)
    assert t == pytest.approx(0.7)  # catches all three frauds with one false alarm
    r = M.at_threshold(y, s, t)
    assert r["confusion"] == {"tp": 3, "fp": 1, "fn": 0, "tn": 3}
    assert r["precision"] == pytest.approx(0.75) and r["recall"] == 1.0
    assert r["fpr"] == pytest.approx(0.25)


def test_precision_at_k_and_recall_at_fpr():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 1])
    s = np.arange(10, 0, -1, dtype=float)  # perfectly ranked except the last fraud
    assert M.precision_at_k(y, s, 2) == 1.0
    assert M.precision_at_k(y, s, 4) == 0.5
    assert M.recall_at_fpr(y, s, 0.0) == pytest.approx(2 / 3)


def test_ap_undefined_without_positives():
    assert np.isnan(M.average_precision(np.zeros(5), np.arange(5.0)))
