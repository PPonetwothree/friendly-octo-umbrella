"""Edge-level temporal-neighbourhood GNN for PaySim (Phase 4, decision D35).

A PaySim transaction is an edge u -> v. Its score combines the edge's own features with
learned aggregates of the graph neighbourhood of its endpoints, as of *before* the
transaction (README 7.3: ``MLP([h_orig ‖ h_dest ‖ edge_features])``):

* ``h_dest``: the destination's last ``k_dest`` incoming transactions,
* ``h_orig``: the origin's last ``k_orig`` transactions in either role,

each restricted to steps strictly earlier than the transaction's own step (same rule as
the account features, D24). A neighbour message is that earlier transaction's own
features plus how long ago it happened; neighbours' labels are never used.

This is one-hop message passing with neighbour sampling (most recent first), with edge
features as messages:

* ``edge_sage``: mean of the messages (GraphSAGE-style, with the edge's own features
  playing the role of the root node);
* ``edge_gat``: attention over the messages, queried by the current transaction
  (GAT-style, target-aware).

Phase 3 showed PaySim's account graph is a star forest (97.4% of active accounts) with
almost no two-hop structure, so a second hop is not used (D35).
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fraulice.eval.metrics import average_precision
from fraulice.models.preprocess import TrainOnlyPreprocessor

STEP_KEY = 1000  # PaySim steps are < 1000, so acct * 1000 + step is a sortable key


def recent_neighbours(event_acct: np.ndarray, event_step: np.ndarray, event_row: np.ndarray,
                      query_acct: np.ndarray, query_step: np.ndarray, k: int) -> np.ndarray:
    """For each query, the rows of the account's last ``k`` events in steps < query step.

    Returns an int64 array [n_queries, k] of row indices, most recent first, -1 = padding.
    """
    key = event_acct.astype(np.int64) * STEP_KEY + event_step
    order = np.lexsort((event_row, key))
    key_s, row_s = key[order], event_row[order]
    q_acct = query_acct.astype(np.int64)
    end = np.searchsorted(key_s, q_acct * STEP_KEY + query_step, side="left")   # step < s
    start = np.searchsorted(key_s, q_acct * STEP_KEY, side="left")             # account start
    out = np.full((len(query_acct), k), -1, dtype=np.int64)
    for j in range(k):
        pos = end - 1 - j
        ok = pos >= start
        out[ok, j] = row_s[pos[ok]]
    return out


class TemporalEdgeModel(nn.Module):
    def __init__(self, d_edge: int, d_msg: int, hidden: int = 64, agg: str = "mean",
                 dropout: float = 0.2):
        super().__init__()
        self.agg = agg
        self.edge = nn.Sequential(nn.Linear(d_edge, hidden), nn.ReLU())
        self.msg_d = nn.Sequential(nn.Linear(d_msg + 1, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.msg_o = nn.Sequential(nn.Linear(d_msg + 1, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        self.q_d = nn.Linear(hidden, hidden)
        self.q_o = nn.Linear(hidden, hidden)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(3 * hidden + 2, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.hidden = hidden

    def _aggregate(self, h_e, m, mask, q):
        if self.agg == "mean":
            w = mask.float()
            return (m * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True).clamp(min=1.0)
        scores = (q(h_e).unsqueeze(1) * m).sum(-1) / self.hidden ** 0.5
        scores = scores.masked_fill(~mask, float("-inf"))
        att = torch.softmax(scores, dim=1)
        att = torch.nan_to_num(att, nan=0.0)  # rows with no neighbours
        return (att.unsqueeze(-1) * m).sum(1)

    def forward(self, x_edge, m_d, mask_d, m_o, mask_o):
        h_e = self.edge(x_edge)
        h_d = self._aggregate(h_e, self.msg_d(m_d), mask_d, self.q_d)
        h_o = self._aggregate(h_e, self.msg_o(m_o), mask_o, self.q_o)
        n_d = mask_d.float().sum(1, keepdim=True).log1p()
        n_o = mask_o.float().sum(1, keepdim=True).log1p()
        return self.head(torch.cat([h_e, h_d, h_o, n_d, n_o], 1)).squeeze(-1)


class EdgeData:
    """Everything the edge model needs for a set of rows, built once and reused."""

    def __init__(self, x_edge: np.ndarray, x_msg: np.ndarray, step: np.ndarray,
                 nb_dest: np.ndarray, nb_orig: np.ndarray):
        self.x_edge, self.x_msg, self.step = x_edge, x_msg, step
        self.nb_dest, self.nb_orig = nb_dest, nb_orig

    def batch(self, rows: np.ndarray):
        def gather(nb):
            idx = nb[rows]
            mask = idx >= 0
            safe = np.where(mask, idx, 0)
            age = np.log1p(np.maximum(self.step[rows][:, None] - self.step[safe], 0)) / 6.0
            m = np.concatenate([self.x_msg[safe], age[..., None].astype(np.float32)], -1)
            m[~mask] = 0.0
            return torch.from_numpy(m), torch.from_numpy(mask)

        m_d, k_d = gather(self.nb_dest)
        m_o, k_o = gather(self.nb_orig)
        return torch.from_numpy(self.x_edge[rows]), m_d, k_d, m_o, k_o


def build_edge_data(X_edge: np.ndarray, X_msg: np.ndarray, step: np.ndarray, orig: np.ndarray,
                    dest: np.ndarray, train_mask: np.ndarray, k_dest: int = 10,
                    k_orig: int = 5) -> EdgeData:
    """Neighbour indices over *all* rows (each row only sees strictly earlier steps) and
    inputs scaled with statistics from training rows only."""
    rows = np.arange(len(step))
    nb_dest = recent_neighbours(dest, step, rows, dest, step, k_dest)
    ev_acct = np.concatenate([orig, dest])
    ev_step = np.concatenate([step, step])
    ev_row = np.concatenate([rows, rows])
    nb_orig = recent_neighbours(ev_acct, ev_step, ev_row, orig, step, k_orig)
    pe = TrainOnlyPreprocessor(clip=10.0).fit(X_edge[train_mask])
    pm = TrainOnlyPreprocessor(clip=10.0).fit(X_msg[train_mask])
    return EdgeData(pe.transform(X_edge), pm.transform(X_msg), step.astype(np.int64),
                    nb_dest, nb_orig)


def _score(model, data: EdgeData, rows: np.ndarray, batch: int = 65536) -> np.ndarray:
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            out.append(torch.sigmoid(model(*data.batch(rows[i:i + batch]))).numpy())
    return np.concatenate(out) if out else np.array([])


def train_edge_model(agg: str, data: EdgeData, y: np.ndarray, train_rows: np.ndarray,
                     val_rows: np.ndarray, *, seed: int, params: dict):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if params.get("threads"):
        torch.set_num_threads(int(params["threads"]))
    model = TemporalEdgeModel(data.x_edge.shape[1], data.x_msg.shape[1],
                              hidden=params.get("hidden", 64), agg=agg,
                              dropout=params.get("dropout", 0.2))
    pos = float(y[train_rows].sum())
    pos_weight = torch.tensor((len(train_rows) - pos) / max(pos, 1.0))
    opt = torch.optim.Adam(model.parameters(), lr=params.get("lr", 1e-3),
                           weight_decay=params.get("weight_decay", 1e-5))
    bs = int(params.get("batch_size", 2048))
    yt = torch.from_numpy(y.astype(np.float32))
    best, best_state, bad, history = -1.0, None, 0, []
    t0 = time.perf_counter()
    for epoch in range(int(params.get("epochs", 8))):
        model.train()
        perm = rng.permutation(train_rows)
        for i in range(0, len(perm), bs):
            r = perm[i:i + bs]
            loss = F.binary_cross_entropy_with_logits(model(*data.batch(r)), yt[r],
                                                      pos_weight=pos_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
        ap = average_precision(y[val_rows], _score(model, data, val_rows))
        history.append(ap)
        if ap > best + 1e-6:
            best, bad = ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= int(params.get("patience", 2)):
                break
    model.load_state_dict(best_state)
    info = {"epochs_run": len(history), "best_epoch": int(np.argmax(history)) + 1,
            "val_pr_auc_by_epoch": history, "fit_seconds": time.perf_counter() - t0}
    return model, info


score_edges = _score
