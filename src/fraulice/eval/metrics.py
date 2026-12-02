"""Evaluation metrics (README 9.1).

PR-AUC is reported as *average precision* (AP), the step-wise area that scikit-learn
uses; it does not interpolate between points, so it never flatters a model. Our own AP
implementation is used because it accepts sample weights cheaply, which turns a
bootstrap over ~1M test rows into a few seconds: the rows are sorted once, and each
resample only reweights them. A test checks it matches scikit-learn exactly.

Thresholds are always chosen on validation and applied unchanged to test.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


@dataclass(frozen=True)
class _Sorted:
    """Scores sorted descending, with the last index of each run of tied scores."""
    order: np.ndarray
    group_end: np.ndarray


def _sort(scores: np.ndarray) -> _Sorted:
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    ends = np.flatnonzero(np.diff(s) != 0)
    return _Sorted(order, np.append(ends, len(s) - 1))


def _ap_sorted(y_sorted: np.ndarray, w_sorted: np.ndarray, group_end: np.ndarray) -> float:
    tp = np.cumsum(w_sorted * y_sorted)[group_end]
    fp = np.cumsum(w_sorted * (1 - y_sorted))[group_end]
    if tp[-1] <= 0:
        return float("nan")
    denom = tp + fp
    precision = np.divide(tp, denom, out=np.zeros_like(tp, dtype=float), where=denom > 0)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(recall, prepend=0.0) * precision))


def average_precision(y: np.ndarray, scores: np.ndarray, weights: np.ndarray | None = None) -> float:
    y = np.asarray(y, dtype=float)
    srt = _sort(np.asarray(scores, dtype=float))
    w = np.ones_like(y) if weights is None else np.asarray(weights, dtype=float)
    return _ap_sorted(y[srt.order], w[srt.order], srt.group_end)


def _ap_cells(y: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Compress sorted rows into the cells AP depends on.

    AP only changes at score groups that contain a positive. Between two such groups,
    negatives matter only through their total (they add to the false positives of the
    next positive group). So the rows reduce to, for each positive-containing group k,
    ``neg[k]`` = negatives since the previous such group (including group k's own) and
    ``pos[k]`` = positives in group k, plus a trailing block of negatives that no
    threshold with recall > 0 reaches.
    """
    srt = _sort(np.asarray(scores, dtype=float))
    ys = np.asarray(y, dtype=float)[srt.order]
    pos_g = np.diff(np.cumsum(ys)[srt.group_end], prepend=0.0)
    size_g = np.diff(srt.group_end, prepend=-1).astype(float)
    neg_g = size_g - pos_g
    event = np.flatnonzero(pos_g > 0)
    cum_neg = np.cumsum(neg_g)
    neg_at_event = cum_neg[event]
    neg = np.diff(neg_at_event, prepend=0.0)
    trailing = int(cum_neg[-1] - (neg_at_event[-1] if len(event) else 0.0))
    return pos_g[event], neg, trailing


def _ap_from_cells(pos: np.ndarray, neg: np.ndarray) -> float:
    tp = np.cumsum(pos)
    if len(tp) == 0 or tp[-1] <= 0:
        return float("nan")
    fp = np.cumsum(neg)
    denom = tp + fp
    precision = np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(np.sum(pos / tp[-1] * precision))


def bootstrap_ap_ci(y: np.ndarray, scores: np.ndarray, n_boot: int = 1000, seed: int = 0,
                    alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI for AP from row-level bootstrap resamples (with replacement).

    A row-level resample of n rows, aggregated into AP's cells, is a multinomial draw
    over those cells with probabilities proportional to their row counts. Drawing it
    directly is the same distribution and costs O(#cells) instead of O(n) per resample.
    """
    pos, neg, trailing = _ap_cells(y, scores)
    counts = np.concatenate([pos, neg, [trailing]])
    n = int(counts.sum())
    k = len(pos)
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, counts / n, size=n_boot).astype(float)
    vals = np.array([_ap_from_cells(d[:k], d[k:2 * k]) for d in draws])
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def roc_auc(y: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, scores))


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """Score threshold (predict fraud if score >= t) with the highest F1. Use on validation only."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(scores, dtype=float)
    srt = _sort(s)
    ys = y[srt.order]
    tp = np.cumsum(ys)[srt.group_end]
    fp = np.cumsum(1 - ys)[srt.group_end]
    p = tp / (tp + fp)
    r = tp / max(tp[-1], 1)
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(s[srt.order][srt.group_end][int(np.argmax(f1))])


def at_threshold(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y).astype(bool)
    pred = np.asarray(scores) >= threshold
    tp = int(np.sum(pred & y))
    fp = int(np.sum(pred & ~y))
    fn = int(np.sum(~pred & y))
    tn = int(np.sum(~pred & ~y))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"threshold": float(threshold), "precision": precision, "recall": recall, "f1": f1,
            "fpr": fp / (fp + tn) if fp + tn else 0.0, "alerts": tp + fp,
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def recall_at_fpr(y: np.ndarray, scores: np.ndarray, max_fpr: float) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, scores)
    ok = fpr <= max_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0


def precision_at_k(y: np.ndarray, scores: np.ndarray, k: int) -> float:
    k = min(k, len(y))
    top = np.argsort(-np.asarray(scores), kind="stable")[:k]
    return float(np.asarray(y)[top].mean()) if k else float("nan")


def evaluate(y: np.ndarray, scores: np.ndarray, threshold: float, *, bootstrap: int = 0,
             seed: int = 0, ks: tuple[int, ...] = (500, 1000),
             fprs: tuple[float, ...] = (0.001, 0.01)) -> dict:
    """Every Section 9.1 metric for one set of rows at a threshold chosen elsewhere."""
    y = np.asarray(y)
    out = {
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "pr_auc": average_precision(y, scores),
        "roc_auc": roc_auc(y, scores),
        "at_val_threshold": at_threshold(y, scores, threshold),
        # keys like "0_1pct" (FPR 0.1%): no dots, so report paths can address them
        "recall_at_fpr": {f"{f * 100:g}pct".replace(".", "_"): recall_at_fpr(y, scores, f)
                          for f in fprs},
        "precision_at_k": {str(k): precision_at_k(y, scores, k) for k in ks},
    }
    if bootstrap:
        lo, hi = bootstrap_ap_ci(y, scores, n_boot=bootstrap, seed=seed)
        out["pr_auc_ci95"] = [lo, hi]
    return out
