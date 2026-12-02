"""Build the research paper from experiment outputs -> paper/site/{index.html, fraulice_paper.pdf}.

Every number in the paper's tables, and every number in its text written as {{key}}, is
read from ``experiments/`` and ``reports/`` here. Nothing is typed in by hand except the
Phase 1 dataset facts (verified in README section 2).

The PDF is printed from the same HTML with Microsoft Edge (or Chrome) in headless mode.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from fraulice.experiments.report import load_runs, ms  # noqa: E402

E = REPO / "experiments"
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
LABEL = {"flagged_rule": "<code>isFlaggedFraud</code> rule", "logreg": "Logistic regression",
         "random_forest": "Random forest", "xgboost": "XGBoost",
         "isolation_forest": "Isolation forest", "autoencoder": "Autoencoder", "gcn": "GCN",
         "graphsage": "GraphSAGE", "gat": "GAT", "edge_sage": "Edge-SAGE (temporal)",
         "edge_gat": "Edge-GAT (temporal)"}


def get(r, path):
    for k in path.split("."):
        r = r[k]
    return r


def mean(rs, path):
    import numpy as np

    return float(np.nanmean([get(r, path) for r in rs]))


def cell(runs, fs, m, path, digits=3, pct=False):
    rs = runs.get((fs, m))
    if not rs:
        return "–"
    return ms(rs, path, pct=pct, digits=digits).replace(" ± ", "&nbsp;±&nbsp;")


def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>'


def build_values() -> tuple[dict, dict]:
    P = load_runs(E / "phase4/paysim", E / "phase3/paysim", E / "phase2/paysim")
    L = load_runs(E / "phase4/elliptic", E / "phase3/elliptic", E / "phase2/elliptic")
    MU = load_runs(E / "phase3/mule")
    gp = json.loads((REPO / "reports/graph/paysim_graph.json").read_text())
    ge = json.loads((REPO / "reports/graph/elliptic_graph.json").read_text())
    V: dict[str, str] = {}
    T: dict[str, str] = {}
    f3 = lambda x: f"{x:.3f}"  # noqa: E731

    # ---- PaySim results by feature family (Table 3)
    models = ["flagged_rule", "logreg", "random_forest", "xgboost", "isolation_forest", "autoencoder"]
    rows = []
    for m in models:
        if m == "flagged_rule":
            rs = P[("A1", m)]
            c = ms(rs, "test.all.pr_auc")
            rows.append([LABEL[m], c, c, c, c, "–"])
            continue
        rows.append([LABEL[m]] + [cell(P, fs, m, "test.all.pr_auc") for fs in ("A1", "A2", "B1", "B2")]
                    + [cell(P, "L1", m, "test.all.pr_auc")])
    T["paysim_families"] = table(["Model", "A1", "A2", "B1", "B2", "L1"], rows)

    # ---- PaySim B2 operating point (Table 4)
    rows = []
    for m in ["logreg", "random_forest", "xgboost", "isolation_forest", "autoencoder"]:
        rows.append([LABEL[m], cell(P, "B2", m, "val.all.pr_auc"), cell(P, "B2", m, "test.all.pr_auc"),
                     cell(P, "B2", m, "test.all.at_val_threshold.precision", 2),
                     cell(P, "B2", m, "test.all.at_val_threshold.recall", 2),
                     cell(P, "B2", m, "test.all.precision_at_k.1000", 3),
                     cell(P, "B2", m, "test.regimes.high_volume.pr_auc"),
                     cell(P, "B2", m, "test.regimes.low_volume.pr_auc")])
    T["paysim_b2"] = table(["Model", "Val PR-AUC", "Test PR-AUC", "Precision", "Recall",
                            "Prec.@1k", "High-vol.", "Low-vol."], rows)

    # ---- Elliptic baselines + GNNs (Table 5)
    rows = []
    for m in ["logreg", "random_forest", "xgboost", "isolation_forest", "autoencoder",
              "gcn", "graphsage", "gat"]:
        rows.append([LABEL[m], cell(L, "LF", m, "test.all.pr_auc"), cell(L, "AF", m, "val.all.pr_auc"),
                     cell(L, "AF", m, "test.all.pr_auc"),
                     cell(L, "AF", m, "test.all.at_val_threshold.f1"),
                     cell(L, "AF", m, "test.regimes.before_shutdown.pr_auc"),
                     cell(L, "AF", m, "test.regimes.after_shutdown.pr_auc")])
    T["elliptic"] = table(["Model", "LF test", "AF val", "AF test", "AF F1", "Steps 35–42",
                           "Steps 43–49"], rows)

    # ---- A3 (Table 7)
    rows = []
    for ds, runs, pairs in (("PaySim", P, [("B2", "B3")]), ("Elliptic", L, [("LF", "LFG"), ("AF", "AFG")])):
        for a, b in pairs:
            for m in ["logreg", "random_forest", "xgboost"]:
                d = mean(runs[(b, m)], "test.all.pr_auc") - mean(runs[(a, m)], "test.all.pr_auc")
                rows.append([f"{ds} {a}&rarr;{b}", LABEL[m], cell(runs, a, m, "test.all.pr_auc"),
                             cell(runs, b, m, "test.all.pr_auc"), f"{d:+.3f}"])
    T["a3"] = table(["Comparison", "Model", "Without graph", "With graph", "&Delta;"], rows)

    # ---- Mule (Table 8)
    rows = [[LABEL[m], cell(MU, "MB_NOGRAPH", m, "test.all.pr_auc"), cell(MU, "MB", m, "test.all.pr_auc"),
             cell(MU, "MB", m, "test.all.precision_at_k.1000"), cell(MU, "MA", m, "test.all.pr_auc")]
            for m in ["logreg", "random_forest", "xgboost"]]
    T["mule"] = table(["Model", "No graph", "+ graph (MB)", "MB prec.@1k", "+ drained senders (MA)"], rows)

    # ---- Phase 4 PaySim (Table 9)
    rows = []
    for m in ["logreg", "random_forest", "xgboost", "edge_sage", "edge_gat"]:
        rows.append([LABEL[m], cell(P, "B1", m, "val.all.pr_auc"), cell(P, "B1", m, "test.all.pr_auc"),
                     cell(P, "B2", m, "val.all.pr_auc"), cell(P, "B2", m, "test.all.pr_auc"),
                     cell(P, "B2", m, "test.all.precision_at_k.1000")])
    T["paysim_gnn"] = table(["Model", "B1 val", "B1 test", "B2 val", "B2 test", "B2 prec.@1k"], rows)

    # ---- graph statistics (Table 6)
    h = ge["train_homophily"]
    T["graphs"] = table(["", "PaySim (accounts)", "Elliptic (transactions)"], [
        ["Nodes / edges", f"{gp['nodes']:,} / {gp['edges']:,}", f"{ge['nodes']:,} / {ge['edges']:,}"],
        ["Largest weakly connected component", f"{gp['largest_component']:,}", f"{ge['largest_component']:,}"],
        ["Active nodes in star-shaped components", f"{gp['nodes_in_star_components']:.1%}", "0.0%"],
        ["Reciprocal pairs", f"{gp['reciprocal_pairs']:,}", "–"],
        ["Illicit share among neighbours of illicit / licit nodes (train)", "–",
         f"{h['illicit_share_of_neighbours_of_illicit']:.1%} / {h['illicit_share_of_neighbours_of_licit']:.1%}"],
        ["Fraud receivers hit more than once (train)",
         f"{gp['train']['fraud_destinations_receiving_more_than_one_fraud']} of "
         f"{gp['train']['fraud_destinations']:,}", "–"],
    ])

    # ---- values used in the text
    def v(runs, fs, m, path="test.all.pr_auc"):
        return f3(mean(runs[(fs, m)], path)) if (fs, m) in runs else "–"

    V.update({
        "p_b2_xgb": v(P, "B2", "xgboost"), "p_b1_xgb": v(P, "B1", "xgboost"),
        "p_b2_rf": v(P, "B2", "random_forest"), "p_b3_rf": v(P, "B3", "random_forest"),
        "p_l1_xgb": v(P, "L1", "xgboost"), "p_ae_a2": v(P, "A2", "autoencoder"),
        "p_ae_b2": v(P, "B2", "autoencoder"),
        "p_b2_xgb_p1k": f"{mean(P[('B2', 'xgboost')], 'test.all.precision_at_k.1000'):.3f}",
        "p_b1_esage": v(P, "B1", "edge_sage"), "p_b1_egat": v(P, "B1", "edge_gat"),
        "p_b1_esage_val": v(P, "B1", "edge_sage", "val.all.pr_auc"),
        "p_b2_xgb_val": v(P, "B2", "xgboost", "val.all.pr_auc"),
        "p_b1_esage_rec": f"{mean(P[('B1', 'edge_sage')], 'test.all.at_val_threshold.recall'):.2f}"
        if ("B1", "edge_sage") in P else "–",
        "p_b2_xgb_rec": f"{mean(P[('B2', 'xgboost')], 'test.all.at_val_threshold.recall'):.2f}",
        "p_b1_esage_min": f"{min(get(r, 'test.all.pr_auc') for r in P[('B1', 'edge_sage')]):.3f}"
        if ("B1", "edge_sage") in P else "–",
        "p_b1_esage_max": f"{max(get(r, 'test.all.pr_auc') for r in P[('B1', 'edge_sage')]):.3f}"
        if ("B1", "edge_sage") in P else "–",
        "p_xgb_max": f"{max(get(r, 'test.all.pr_auc') for r in P[('B1', 'xgboost')] + P[('B2', 'xgboost')]):.3f}",
        "p_b2_esage": v(P, "B2", "edge_sage"), "p_b2_egat": v(P, "B2", "edge_gat"),
        "e_af_xgb": v(L, "AF", "xgboost"), "e_lf_xgb": v(L, "LF", "xgboost"),
        "e_af_rf": v(L, "AF", "random_forest"),
        "e_af_rf_f1": v(L, "AF", "random_forest", "test.all.at_val_threshold.f1"),
        "e_af_gcn": v(L, "AF", "gcn"), "e_af_sage": v(L, "AF", "graphsage"), "e_af_gat": v(L, "AF", "gat"),
        "e_lf_gcn": v(L, "LF", "gcn"), "e_lf_sage": v(L, "LF", "graphsage"), "e_lf_gat": v(L, "LF", "gat"),
        "e_af_gat_val": v(L, "AF", "gat", "val.all.pr_auc"), "e_af_xgb_val": v(L, "AF", "xgboost", "val.all.pr_auc"),
        "e_xgb_before": v(L, "AF", "xgboost", "test.regimes.before_shutdown.pr_auc"),
        "e_xgb_after": v(L, "AF", "xgboost", "test.regimes.after_shutdown.pr_auc"),
        "e_homo_ill": f"{h['illicit_share_of_neighbours_of_illicit']:.1%}",
        "e_homo_lic": f"{h['illicit_share_of_neighbours_of_licit']:.1%}",
        "g_star": f"{gp['nodes_in_star_components']:.1%}",
        "mu_mb_xgb": v(MU, "MB", "xgboost"), "mu_nog_xgb": v(MU, "MB_NOGRAPH", "xgboost"),
        "mu_mb_p1k": f"{mean(MU[('MB', 'xgboost')], 'test.all.precision_at_k.1000'):.3f}",
    })
    best_gnn = max(("gcn", "graphsage", "gat"), key=lambda m: mean(L[("AF", m)], "test.all.pr_auc"))
    V["e_best_gnn"] = LABEL[best_gnn]
    V["e_best_gnn_af"] = v(L, "AF", best_gnn)
    edges = [m for m in ("edge_sage", "edge_gat") if ("B2", m) in P]
    if edges:
        best_edge = max(edges, key=lambda m: mean(P[("B2", m)], "test.all.pr_auc"))
        V["p_best_edge"], V["p_best_edge_b2"] = LABEL[best_edge], v(P, "B2", best_edge)
    else:  # draft build before the PaySim GNN runs exist
        V["p_best_edge"], V["p_best_edge_b2"] = "the temporal GNN", "–"
    return V, T


def render(template: str, V: dict, T: dict) -> str:
    def sub(m):
        key = m.group(1)
        if key.startswith("table:"):
            return T[key[6:]]
        return V[key]

    out = re.sub(r"\{\{([a-z0-9_:]+)\}\}", sub, template)
    left = re.findall(r"\{\{[^}]*\}\}", out)
    if left:
        raise SystemExit(f"Unfilled placeholders: {left}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="paper/site")
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()
    out = REPO / args.out
    (out / "figures").mkdir(parents=True, exist_ok=True)
    for src, dst in (("reports/results/phase2_paysim_B2_per_period.png", "paysim_b2_per_day.png"),
                     ("reports/results/phase4_elliptic_AF_per_period.png", "elliptic_af_per_step.png"),
                     ("reports/eda/paysim/01_volume_fraud_per_day.png", "paysim_volume.png")):
        shutil.copy(REPO / src, out / "figures" / dst)
    V, T = build_values()
    html = render((REPO / "paper/paper_template.html").read_text(encoding="utf-8"), V, T)
    (out / "index.html").write_text(html, encoding="utf-8")
    print(f"HTML -> {out / 'index.html'}")
    if args.no_pdf:
        return
    browser = next((b for b in BROWSERS if Path(b).exists()), None)
    if browser is None:
        raise SystemExit("No Edge or Chrome found for PDF printing")
    pdf = out / "fraulice_paper.pdf"
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", (out / "index.html").as_uri()], check=True,
                   capture_output=True, timeout=180)
    print(f"PDF  -> {pdf} ({pdf.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
