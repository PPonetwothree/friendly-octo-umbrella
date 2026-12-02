"""Imputation + scaling fitted on the training split only (README 6.3).

Tree models (Random Forest, XGBoost) take the raw matrix: both handle missing values
natively, and a null here means "unknown" (for example a merchant's balance or an
account with no history), which a tree can route on its own. Linear and neural models
need complete, scaled inputs, so they go through this transformer.
"""
from __future__ import annotations

import numpy as np


class TrainOnlyPreprocessor:
    """Median imputation, missing-value indicators, standardisation, clipping.

    Every statistic comes from the matrix passed to :meth:`fit`, which must be the
    training split. :meth:`transform` never looks at its own input's statistics.
    """

    def __init__(self, clip: float | None = 10.0) -> None:
        self.clip = clip

    def fit(self, X: np.ndarray) -> TrainOnlyPreprocessor:
        X = np.asarray(X, dtype=np.float64)
        nan = np.isnan(X)
        self.indicator_cols_ = np.flatnonzero(nan.any(axis=0))
        med = np.nanmedian(np.where(nan.all(axis=0), 0.0, X), axis=0) if X.size else np.array([])
        self.median_ = np.where(np.isnan(med), 0.0, med)
        filled = np.where(nan, self.median_, X)
        self.mean_ = filled.mean(axis=0)
        std = filled.std(axis=0)
        self.std_ = np.where(std > 0, std, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        nan = np.isnan(X)
        Z = (np.where(nan, self.median_, X) - self.mean_) / self.std_
        if self.clip is not None:
            np.clip(Z, -self.clip, self.clip, out=Z)
        ind = nan[:, self.indicator_cols_].astype(np.float64)
        return np.hstack([Z, ind]).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
