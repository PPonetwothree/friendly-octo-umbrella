"""Phase 2 baseline models behind one interface (README 7.2).

Every model exposes ``fit(X_train, y_train, X_val, y_val)`` and ``score(X)``, where a
higher score means "more likely fraud". Validation data is used only where the README
allows it: early stopping (XGBoost, autoencoder). No model sees test data in ``fit``.

Imbalance is handled with class weights, never with synthetic oversampling (README 7.2):

=================  =========================================================
logreg             ``class_weight="balanced"``
random_forest      ``class_weight="balanced_subsample"``
xgboost            ``scale_pos_weight = negatives / positives`` (train only)
isolation_forest   unsupervised; labels unused
autoencoder        trained on non-fraud training rows only; score = reconstruction error
flagged_rule       PaySim's own ``isFlaggedFraud`` column, the rule to beat
=================  =========================================================
"""
from __future__ import annotations

import numpy as np

from fraulice.models.preprocess import TrainOnlyPreprocessor


class Model:
    name = "model"
    needs_labels = True
    deterministic = False

    def fit(self, X, y, X_val=None, y_val=None):  # pragma: no cover - interface
        raise NotImplementedError

    def score(self, X) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def info(self) -> dict:
        return {}


class LogReg(Model):
    name = "logreg"
    deterministic = True

    def __init__(self, seed: int = 0, C: float = 1.0, max_iter: int = 300, **_):
        from sklearn.linear_model import LogisticRegression

        self.pre = TrainOnlyPreprocessor()
        self.clf = LogisticRegression(C=C, class_weight="balanced", max_iter=max_iter,
                                      solver="lbfgs", random_state=seed)

    def fit(self, X, y, X_val=None, y_val=None):
        self.clf.fit(self.pre.fit_transform(X), y)
        return self

    def score(self, X):
        return self.clf.predict_proba(self.pre.transform(X))[:, 1]

    def info(self):
        return {"n_iter": int(np.max(self.clf.n_iter_))}


class RandomForest(Model):
    name = "random_forest"

    def __init__(self, seed: int = 0, n_estimators: int = 100, min_samples_leaf: int = 20,
                 max_samples: float = 0.25, max_features: str = "sqrt", n_jobs: int = -1, **_):
        from sklearn.ensemble import RandomForestClassifier

        self.clf = RandomForestClassifier(
            n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, max_samples=max_samples,
            max_features=max_features, class_weight="balanced_subsample", n_jobs=n_jobs,
            random_state=seed)

    def fit(self, X, y, X_val=None, y_val=None):
        self.clf.fit(X, y)
        return self

    def score(self, X):
        return self.clf.predict_proba(X)[:, 1]


class XGBoost(Model):
    name = "xgboost"

    def __init__(self, seed: int = 0, n_estimators: int = 2000, learning_rate: float = 0.05,
                 max_depth: int = 6, subsample: float = 0.8, colsample_bytree: float = 0.8,
                 early_stopping_rounds: int = 100, n_jobs: int = -1, **_):
        self.params = dict(n_estimators=n_estimators, learning_rate=learning_rate,
                           max_depth=max_depth, subsample=subsample,
                           colsample_bytree=colsample_bytree, tree_method="hist",
                           eval_metric="aucpr", early_stopping_rounds=early_stopping_rounds,
                           n_jobs=n_jobs, random_state=seed)

    def fit(self, X, y, X_val=None, y_val=None):
        from xgboost import XGBClassifier

        pos = max(int(np.sum(y)), 1)
        self.clf = XGBClassifier(scale_pos_weight=(len(y) - pos) / pos, **self.params)
        self.clf.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)
        return self

    def score(self, X):
        return self.clf.predict_proba(X)[:, 1]

    def info(self):
        return {"best_iteration": int(self.clf.best_iteration)}


class IsoForest(Model):
    name = "isolation_forest"
    needs_labels = False

    def __init__(self, seed: int = 0, n_estimators: int = 200, max_samples: int = 256,
                 n_jobs: int = -1, **_):
        from sklearn.ensemble import IsolationForest

        self.pre = TrainOnlyPreprocessor()
        self.clf = IsolationForest(n_estimators=n_estimators, max_samples=max_samples,
                                   n_jobs=n_jobs, random_state=seed)

    def fit(self, X, y=None, X_val=None, y_val=None):
        self.clf.fit(self.pre.fit_transform(X))  # labels deliberately unused
        return self

    def score(self, X):
        return -self.clf.score_samples(self.pre.transform(X))


class AutoEncoder(Model):
    """Small MLP autoencoder; anomaly score = mean squared reconstruction error.

    Trained on non-fraud training rows only. Early stopping watches reconstruction loss
    on non-fraud validation rows, so validation labels are used only to drop frauds
    from that loss, mirroring how the training set is built.
    """

    name = "autoencoder"

    def __init__(self, seed: int = 0, hidden: int = 32, bottleneck: int = 8, epochs: int = 15,
                 batch_size: int = 4096, lr: float = 1e-3, patience: int = 2,
                 val_rows: int = 200_000, threads: int | None = None, **_):
        self.seed, self.hidden, self.bottleneck = seed, hidden, bottleneck
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.patience, self.val_rows, self.threads = patience, val_rows, threads
        self.pre = TrainOnlyPreprocessor(clip=10.0)

    def fit(self, X, y, X_val=None, y_val=None):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        if self.threads:
            torch.set_num_threads(self.threads)
        rng = np.random.default_rng(self.seed)
        self.pre.fit(X)  # statistics from all training rows; labels not involved
        Xt = torch.from_numpy(self.pre.transform(X[np.asarray(y) == 0]))
        Xv_np = X_val[np.asarray(y_val) == 0]
        if len(Xv_np) > self.val_rows:
            Xv_np = Xv_np[rng.choice(len(Xv_np), self.val_rows, replace=False)]
        Xv = torch.from_numpy(self.pre.transform(Xv_np))

        d = Xt.shape[1]
        self.net = nn.Sequential(
            nn.Linear(d, self.hidden), nn.ReLU(), nn.Linear(self.hidden, self.bottleneck), nn.ReLU(),
            nn.Linear(self.bottleneck, self.hidden), nn.ReLU(), nn.Linear(self.hidden, d))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        best, best_state, bad, self.history = float("inf"), None, 0, []
        g = torch.Generator().manual_seed(self.seed)
        for epoch in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), self.batch_size):
                xb = Xt[perm[i:i + self.batch_size]]
                loss = ((self.net(xb) - xb) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                vloss = float(((self.net(Xv) - Xv) ** 2).mean())
            self.history.append(vloss)
            if vloss < best - 1e-5:
                best, bad = vloss, 0
                best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def score(self, X):
        import torch

        out = []
        with torch.no_grad():
            for i in range(0, len(X), 200_000):
                xb = torch.from_numpy(self.pre.transform(X[i:i + 200_000]))
                out.append(((self.net(xb) - xb) ** 2).mean(dim=1).numpy())
        return np.concatenate(out) if out else np.array([])

    def info(self):
        return {"epochs_run": len(self.history), "val_loss": self.history}


MODELS: dict[str, type[Model]] = {
    m.name: m for m in (LogReg, RandomForest, XGBoost, IsoForest, AutoEncoder)
}


def make_model(name: str, seed: int, params: dict | None = None) -> Model:
    if name not in MODELS:
        raise KeyError(f"Unknown model {name!r}; known: {sorted(MODELS)}")
    return MODELS[name](seed=seed, **(params or {}))
