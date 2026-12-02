"""Preprocessing leakage guards and a fit/score check for every baseline."""
import numpy as np
import pytest

from fraulice.eval.metrics import average_precision
from fraulice.models.baselines import MODELS, make_model
from fraulice.models.preprocess import TrainOnlyPreprocessor

FAST = {
    "logreg": {},
    "random_forest": {"n_estimators": 20, "n_jobs": 1},
    "xgboost": {"n_estimators": 50, "early_stopping_rounds": 10, "n_jobs": 1},
    "isolation_forest": {"n_estimators": 50, "n_jobs": 1},
    "autoencoder": {"epochs": 3, "batch_size": 256, "threads": 1},
}


def make_xy(n, seed):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.05).astype(np.int8)
    X = rng.normal(size=(n, 6)).astype(np.float32)
    X[:, 0] += 3 * y            # a strong, simple signal
    X[:, 1] += 2 * y
    X[rng.random(n) < 0.1, 2] = np.nan  # missing values like merchant balances
    return X, y


def test_preprocessor_uses_train_statistics_only():
    Xtr, _ = make_xy(2000, 0)
    Xte, _ = make_xy(500, 1)
    pre = TrainOnlyPreprocessor().fit(Xtr)
    a = pre.transform(Xte)
    pre2 = TrainOnlyPreprocessor().fit(Xtr)
    b = pre2.transform(Xte * 1000)  # wildly different test data
    assert np.array_equal(pre.mean_, pre2.mean_)
    assert not np.array_equal(a, b)  # transform responds to input...
    assert np.array_equal(pre.transform(Xte), a)  # ...but fitted state never changes


def test_preprocessor_imputes_and_flags_missing():
    X = np.array([[1.0, np.nan], [3.0, 2.0], [5.0, 4.0]], dtype=np.float32)
    Z = TrainOnlyPreprocessor(clip=None).fit_transform(X)
    assert Z.shape == (3, 3)  # two features + one missing indicator
    assert not np.isnan(Z).any()
    assert list(Z[:, 2]) == [1.0, 0.0, 0.0]


def test_every_model_registered():
    assert set(FAST) == set(MODELS)


@pytest.mark.parametrize("name", sorted(FAST))
def test_model_fits_and_ranks_signal(name):
    Xtr, ytr = make_xy(3000, 0)
    Xva, yva = make_xy(1000, 1)
    m = make_model(name, seed=0, params=FAST[name]).fit(Xtr, ytr, Xva, yva)
    s = m.score(Xva)
    assert s.shape == (len(yva),) and np.isfinite(s).all()
    assert average_precision(yva, s) > 2 * yva.mean()  # clearly better than random


def test_xgboost_is_seed_reproducible():
    Xtr, ytr = make_xy(2000, 0)
    Xva, yva = make_xy(500, 1)
    a = make_model("xgboost", 7, FAST["xgboost"]).fit(Xtr, ytr, Xva, yva).score(Xva)
    b = make_model("xgboost", 7, FAST["xgboost"]).fit(Xtr, ytr, Xva, yva).score(Xva)
    assert np.array_equal(a, b)


def test_unknown_model_rejected():
    with pytest.raises(KeyError):
        make_model("svm", 0)
