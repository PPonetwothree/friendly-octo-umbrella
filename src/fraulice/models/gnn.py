"""Node-classification GNNs for Elliptic (README 7.3, Phase 4).

Three standard 2-layer architectures from PyTorch Geometric, trained full-batch on CPU:

* **GCN**: neighbour averaging with fixed degree-normalised weights.
* **GraphSAGE**: mean aggregation of neighbours plus a separate weight for the node
  itself, so a node's own features are never washed out by its neighbours.
* **GAT**: learned attention over neighbours (4 heads in the first layer).

Edges are used in both directions (payment flows carry information both ways).
Elliptic edges never cross time steps, so in full-batch training a node only ever
receives messages from transactions in its own step: a test-period node cannot send
information to a training-period node, and no labels are ever used as inputs.

Training: weighted cross-entropy (licit:illicit weights from the training labels only),
Adam, early stopping on validation PR-AUC, best epoch restored. Hyperparameters are fixed
defaults chosen before any run (``configs/models/gnn_elliptic.yaml``).
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from fraulice.eval.metrics import average_precision


class GCN(nn.Module):
    def __init__(self, d_in: int, hidden: int = 64, dropout: float = 0.5):
        super().__init__()
        from torch_geometric.nn import GCNConv

        self.c1, self.c2, self.dropout = GCNConv(d_in, hidden), GCNConv(hidden, 2), dropout

    def forward(self, x, ei):
        x = F.dropout(F.relu(self.c1(x, ei)), self.dropout, self.training)
        return self.c2(x, ei)


class GraphSAGE(nn.Module):
    def __init__(self, d_in: int, hidden: int = 64, dropout: float = 0.5):
        super().__init__()
        from torch_geometric.nn import SAGEConv

        self.c1, self.c2, self.dropout = SAGEConv(d_in, hidden), SAGEConv(hidden, 2), dropout

    def forward(self, x, ei):
        x = F.dropout(F.relu(self.c1(x, ei)), self.dropout, self.training)
        return self.c2(x, ei)


class GAT(nn.Module):
    def __init__(self, d_in: int, hidden: int = 16, heads: int = 4, dropout: float = 0.5):
        super().__init__()
        from torch_geometric.nn import GATConv

        self.c1 = GATConv(d_in, hidden, heads=heads, dropout=dropout)
        self.c2 = GATConv(hidden * heads, 2, heads=1, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, ei):
        x = F.dropout(x, self.dropout, self.training)
        x = F.dropout(F.elu(self.c1(x, ei)), self.dropout, self.training)
        return self.c2(x, ei)


NODE_MODELS = {"gcn": GCN, "graphsage": GraphSAGE, "gat": GAT}


def train_node_classifier(name: str, x: np.ndarray, edge_index: np.ndarray, y: np.ndarray,
                          train_idx: np.ndarray, val_idx: np.ndarray, *, seed: int,
                          params: dict) -> tuple[nn.Module, dict]:
    """Fit on ``train_idx`` (labels 0/1), early-stop on ``val_idx`` PR-AUC."""
    from torch_geometric.utils import to_undirected

    torch.manual_seed(seed)
    np.random.seed(seed)
    if params.get("threads"):
        torch.set_num_threads(int(params["threads"]))
    X = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    ei = to_undirected(torch.from_numpy(np.ascontiguousarray(edge_index, dtype=np.int64)))
    Y = torch.from_numpy(y.astype(np.int64))
    tr, va = torch.from_numpy(train_idx), torch.from_numpy(val_idx)

    arch = {k: v for k, v in params.items()
            if k in ("hidden", "heads", "dropout")}
    model = NODE_MODELS[name](X.shape[1], **arch)
    pos = float(y[train_idx].sum())
    w = torch.tensor([1.0, (len(train_idx) - pos) / max(pos, 1.0)])
    opt = torch.optim.Adam(model.parameters(), lr=params.get("lr", 0.01),
                           weight_decay=params.get("weight_decay", 5e-4))
    best, best_state, bad, history = -1.0, None, 0, []
    t0 = time.perf_counter()
    for epoch in range(int(params.get("epochs", 500))):
        model.train()
        opt.zero_grad()
        out = model(X, ei)
        loss = F.cross_entropy(out[tr], Y[tr], weight=w)
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            p = torch.softmax(model(X, ei), 1)[:, 1].numpy()
        ap = average_precision(y[val_idx], p[val_idx])
        history.append(ap)
        if ap > best + 1e-6:
            best, bad = ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= int(params.get("patience", 50)):
                break
    model.load_state_dict(best_state)
    model.eval()
    info = {"epochs_run": len(history), "best_epoch": int(np.argmax(history)) + 1,
            "best_val_pr_auc": best, "fit_seconds": time.perf_counter() - t0}
    model._fraulice_inputs = (X, ei)  # reused for scoring the whole graph
    return model, info


def score_nodes(model: nn.Module) -> tuple[np.ndarray, float]:
    """Illicit probability for every node, and the seconds one full forward pass takes."""
    X, ei = model._fraulice_inputs
    t0 = time.perf_counter()
    with torch.no_grad():
        p = torch.softmax(model(X, ei), 1)[:, 1].numpy()
    return p, time.perf_counter() - t0
