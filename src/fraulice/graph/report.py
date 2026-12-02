"""Graph statistics reports (Phase 3 exit criterion).

Same rule as the EDA (decision D13): structure is described on all data; anything that
involves labels uses the training period only.
"""
from __future__ import annotations

import numpy as np
import polars as pl
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from fraulice.graph.build import EdgeGraph, adjacency
from fraulice.graph.communities import louvain


def _component_table(A: sparse.csr_matrix) -> pl.DataFrame:
    """Per weakly connected component (with >= 1 edge): nodes, distinct pairs, star or not."""
    U = (A + A.T)
    U.data[:] = 1.0  # distinct undirected pairs
    U = sparse.triu(U, k=1).tocsr()
    n_comp, labels = connected_components(A, directed=True, connection="weak")
    deg = np.asarray((U + U.T).sum(axis=1)).ravel()
    active = deg > 0
    coo = U.tocoo()
    comp_nodes = np.bincount(labels[active], minlength=n_comp)
    comp_pairs = np.bincount(labels[coo.row], minlength=n_comp)
    comp_maxdeg = np.zeros(n_comp)
    np.maximum.at(comp_maxdeg, labels[active], deg[active])
    t = pl.DataFrame({"component": np.arange(n_comp), "nodes": comp_nodes, "pairs": comp_pairs,
                      "max_degree": comp_maxdeg}).filter(pl.col("nodes") > 1)
    return t.with_columns(
        ((pl.col("pairs") == pl.col("nodes") - 1) & (pl.col("max_degree") == pl.col("nodes") - 1))
        .alias("is_star"))


def _size_bins(t: pl.DataFrame) -> list[dict]:
    bins = [(2, 2), (3, 10), (11, 100), (101, 1000), (1001, 10**12)]
    total = int(t["nodes"].sum())
    out = []
    for lo, hi in bins:
        part = t.filter(pl.col("nodes").is_between(lo, hi))
        out.append({"size": f"{lo}" if lo == hi else (f"{lo}+" if hi > 10**9 else f"{lo}-{hi}"),
                    "components": part.height, "nodes": int(part["nodes"].sum()),
                    "share_of_active_nodes": int(part["nodes"].sum()) / total if total else 0,
                    "star_share": float(part["is_star"].mean()) if part.height else None})
    return out


def paysim_graph_stats(g: EdgeGraph, train_end_step: int, louvain_max_nodes: int = 200_000,
                       seed: int = 0) -> dict:
    e = g.edges
    A = adjacency(e, g.n_nodes)
    indeg = np.asarray(A.sum(axis=0)).ravel()
    outdeg = np.asarray(A.sum(axis=1)).ravel()
    both = int(((indeg > 0) & (outdeg > 0)).sum())
    pairs = A.copy()
    pairs.data[:] = 1
    recip = pairs.multiply(pairs.T)
    comps = _component_table(A)
    cust_in = indeg[(indeg > 0)]
    s = {
        "nodes": g.n_nodes, "edges": e.height, "distinct_pairs": int(pairs.nnz),
        "accounts_in_both_roles": both,
        "reciprocal_pairs": int(recip.nnz // 2),
        "in_degree_quantiles_receivers": {q: float(np.quantile(cust_in, q))
                                          for q in (0.5, 0.9, 0.99, 1.0)},
        "out_degree_max": float(outdeg.max()),
        "components_with_edges": comps.height,
        "largest_component": int(comps["nodes"].max()),
        "star_share_of_components": float(comps["is_star"].mean()),
        "nodes_in_star_components": float(
            comps.filter(pl.col("is_star"))["nodes"].sum() / comps["nodes"].sum()),
        "component_size_bins": _size_bins(comps),
    }

    # Training period only from here (labels involved).
    tr = e.filter(pl.col("time") <= train_end_step)
    At = adjacency(tr, g.n_nodes)
    _, lab = connected_components(At, directed=True, connection="weak")
    tcomps = _component_table(At)
    star = dict(zip(tcomps["component"].to_list(), tcomps["is_star"].to_list()))
    fr = tr.filter(pl.col("isFraud") == 1)
    fr_dst = fr["dst"].to_numpy()
    dst_in = np.asarray(At.sum(axis=0)).ravel()
    fraud_in = np.bincount(fr_dst, minlength=g.n_nodes)
    fd = np.unique(fr_dst)
    comp_of_fraud = lab[fd]
    s["train"] = {
        "edges": tr.height, "fraud_edges": fr.height,
        "fraud_destinations": int(len(fd)),
        "fraud_destinations_in_star_components": float(np.mean([star.get(c, True) for c in comp_of_fraud])),
        "fraud_destinations_receiving_more_than_one_fraud": int((fraud_in[fd] > 1).sum()),
        "median_in_degree_fraud_destinations": float(np.median(dst_in[fd])),
        "median_in_degree_all_receivers": float(np.median(dst_in[dst_in > 0])),
        "share_of_fraud_destinations_other_inflows_also_fraud": float(
            np.mean((fraud_in[fd] - 1) / np.maximum(dst_in[fd] - 1, 1))),
    }

    # Louvain on the non-star part of the training graph, if it is small enough.
    non_star = tcomps.filter(~pl.col("is_star"))
    keep = np.isin(lab, non_star["component"].to_numpy()) & ((dst_in + np.asarray(
        At.sum(axis=1)).ravel()) > 0)
    nodes = np.flatnonzero(keep)
    if 0 < len(nodes) <= louvain_max_nodes:
        labels, q = louvain(At, seed=seed, nodes=nodes)
        s["train"]["louvain_non_star"] = {"nodes": int(len(nodes)), "modularity": q,
                                          "communities": int(len(np.unique(labels[nodes]))),
                                          "non_star_components": non_star.height}
    else:
        s["train"]["louvain_non_star"] = {"nodes": int(len(nodes)), "skipped": True}
    return s


def elliptic_graph_stats(nodes: pl.DataFrame, g: EdgeGraph, louvain_by_step: list[dict],
                         train_end_step: int) -> dict:
    A = adjacency(g.edges, g.n_nodes)
    indeg = np.asarray(A.sum(axis=0)).ravel()
    outdeg = np.asarray(A.sum(axis=1)).ravel()
    comps = _component_table(A)
    label = (g.nodes.select("name").join(nodes.select(name="txId", label="label"), on="name",
                                          how="left")["label"].to_numpy())
    time = g.nodes["time_step"].to_numpy()

    src, dst = g.edges["src"].to_numpy(), g.edges["dst"].to_numpy()
    in_train = time[src] <= train_end_step
    ls, ld = label[src], label[dst]
    both = in_train & ~np.isnan(ls.astype(float)) & ~np.isnan(ld.astype(float))
    ls_b, ld_b = ls[both].astype(int), ld[both].astype(int)
    tr_lab = label[(time <= train_end_step) & ~np.isnan(label.astype(float))].astype(int)
    p_ill = tr_lab.mean()
    s = {
        "nodes": g.n_nodes, "edges": g.edges.height,
        "isolated_nodes": int(((indeg + outdeg) == 0).sum()),
        "degree_quantiles_total": {q: float(np.quantile(indeg + outdeg, q))
                                   for q in (0.5, 0.9, 0.99, 1.0)},
        "components_with_edges": comps.height,
        "largest_component": int(comps["nodes"].max()),
        "star_share_of_components": float(comps["is_star"].mean()),
        "louvain_by_step": louvain_by_step,
        "train_homophily": {
            "labelled_edges": int(both.sum()),
            "illicit_illicit": int(((ls_b == 1) & (ld_b == 1)).sum()),
            "licit_licit": int(((ls_b == 0) & (ld_b == 0)).sum()),
            "mixed": int((ls_b != ld_b).sum()),
            "expected_illicit_illicit_share_if_random": float(p_ill ** 2),
            "observed_illicit_illicit_share": float(((ls_b == 1) & (ld_b == 1)).mean()),
            "illicit_share_of_neighbours_of_illicit": _neigh_share(ls_b, ld_b, 1),
            "illicit_share_of_neighbours_of_licit": _neigh_share(ls_b, ld_b, 0),
            "train_illicit_rate": float(p_ill),
        },
    }
    return s


def _neigh_share(ls: np.ndarray, ld: np.ndarray, cls: int) -> float:
    """Among labelled neighbours of nodes of class ``cls`` (either edge direction): share illicit."""
    nb = np.concatenate([ld[ls == cls], ls[ld == cls]])
    return float(nb.mean()) if len(nb) else float("nan")


def to_markdown_paysim(s: dict) -> str:
    t = s["train"]
    def pct(x):
        return "–" if x is None else f"{x:.1%}"

    bins = "\n".join(f"| {b['size']} | {b['components']:,} | {b['nodes']:,} | "
                     f"{b['share_of_active_nodes']:.1%} | {pct(b['star_share'])} |"
                     for b in s["component_size_bins"])
    lv = t["louvain_non_star"]
    if lv.get("skipped"):
        lv_line = f"Louvain skipped: the non-star part has {lv['nodes']:,} accounts."
    else:
        same = lv.get("communities") == lv.get("non_star_components")
        lv_line = (
            f"Louvain on the non-star part of the training graph ({lv['nodes']:,} accounts in "
            f"{lv['non_star_components']:,} components) finds {lv['communities']:,} communities, "
            f"modularity {lv['modularity']:.3f}. "
            + ("Every community is exactly one whole component: Louvain finds no structure "
               "inside components, and the near-1 modularity only reflects that the components "
               "are disconnected from each other. On PaySim, communities add nothing beyond "
               "connected components." if same else
               "Some components split into several communities."))
    q = s["in_degree_quantiles_receivers"]
    return f"""# PaySim graph statistics

Accounts are nodes; each transaction is a directed edge origin -> destination. Structure
uses all data; the "training period" section uses steps <= the frozen train boundary only
(decision D13). Generated by `scripts/graph_report.py`.

## Structure (all data)

| Property | Value |
|---|---:|
| Nodes (accounts) | {s['nodes']:,} |
| Edges (transactions) | {s['edges']:,} |
| Distinct account pairs | {s['distinct_pairs']:,} |
| Accounts that both send and receive | {s['accounts_in_both_roles']:,} |
| Reciprocal pairs (A paid B and B paid A) | {s['reciprocal_pairs']:,} |
| Receiver in-degree: median / 90th / 99th pct / max | {q[0.5]:.0f} / {q[0.9]:.0f} / {q[0.99]:.0f} / {q[1.0]:.0f} |
| Max out-degree of any account | {s['out_degree_max']:.0f} |
| Weakly connected components (with at least one edge) | {s['components_with_edges']:,} |
| Largest component | {s['largest_component']:,} accounts |
| Components that are stars (one hub, every edge touches it) | {s['star_share_of_components']:.1%} |
| Active accounts that sit in star components | {s['nodes_in_star_components']:.1%} |

| Component size | Components | Accounts | Share of active accounts | Share that are stars |
|---|---:|---:|---:|---:|
{bins}

## Training period (labels used)

| Property | Value |
|---|---:|
| Edges / fraud edges | {t['edges']:,} / {t['fraud_edges']:,} |
| Distinct fraud destinations | {t['fraud_destinations']:,} |
| Fraud destinations whose component is a star | {t['fraud_destinations_in_star_components']:.1%} |
| Fraud destinations hit more than once | {t['fraud_destinations_receiving_more_than_one_fraud']:,} |
| Median in-degree: fraud destinations / all receivers | {t['median_in_degree_fraud_destinations']:.0f} / {t['median_in_degree_all_receivers']:.0f} |
| Mean share of a fraud destination's *other* inflows that are also fraud | {t['share_of_fraud_destinations_other_inflows_also_fraud']:.2%} |

{lv_line}
"""


def to_markdown_elliptic(s: dict) -> str:
    h = s["train_homophily"]
    steps = s["louvain_by_step"]
    rows = "\n".join(f"| {r['time_step']} | {r['nodes']:,} | {r['edges']:,} | {r['communities']:,} "
                     f"| {r['modularity']:.3f} |" for r in steps)
    q = s["degree_quantiles_total"]
    lift = h["observed_illicit_illicit_share"] / max(h["expected_illicit_illicit_share_if_random"], 1e-12)
    return f"""# Elliptic graph statistics

Nodes are Bitcoin transactions; edges are payment flows, always within one time step.
Structure uses all data; homophily uses the training steps only (decision D13).
Generated by `scripts/graph_report.py`.

## Structure (all data)

| Property | Value |
|---|---:|
| Nodes / edges | {s['nodes']:,} / {s['edges']:,} |
| Isolated nodes | {s['isolated_nodes']:,} |
| Total degree: median / 90th / 99th pct / max | {q[0.5]:.0f} / {q[0.9]:.0f} / {q[0.99]:.0f} / {q[1.0]:.0f} |
| Weakly connected components (with edges) | {s['components_with_edges']:,} |
| Largest component | {s['largest_component']:,} |
| Components that are stars | {s['star_share_of_components']:.1%} |

## Homophily (training steps only, labelled-labelled edges)

| Property | Value |
|---|---:|
| Labelled-labelled edges | {h['labelled_edges']:,} |
| illicit-illicit / licit-licit / mixed | {h['illicit_illicit']:,} / {h['licit_licit']:,} / {h['mixed']:,} |
| Share illicit-illicit: observed vs expected if labels were random | {h['observed_illicit_illicit_share']:.3%} vs {h['expected_illicit_illicit_share_if_random']:.3%} ({lift:.1f}x) |
| Illicit share among neighbours of illicit nodes | {h['illicit_share_of_neighbours_of_illicit']:.1%} |
| Illicit share among neighbours of licit nodes | {h['illicit_share_of_neighbours_of_licit']:.1%} |
| Training illicit rate (labelled nodes) | {h['train_illicit_rate']:.1%} |

## Louvain communities per time step

| Step | Nodes | Edges | Communities | Modularity |
|---:|---:|---:|---:|---:|
{rows}
"""
