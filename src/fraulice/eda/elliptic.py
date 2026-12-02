"""Structural EDA for Elliptic: nodes, labels and edges per time step.

No feature-label analysis here: the 165 features are anonymised, so inspecting them
against labels would not inform any design decision and would only risk test-period
peeking.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from fraulice.data.elliptic import EllipticTables
from fraulice.eda.style import FRAUD, LEGIT, TOKENS, apply_style
from fraulice.utils.io import ensure_dir, write_json


def run_elliptic_eda(t: EllipticTables, out_dir: Path, split_cfg: dict) -> dict:
    out = ensure_dir(out_dir)
    per = (
        t.nodes.group_by("time_step")
        .agg(
            pl.len().alias("nodes"),
            (pl.col("label") == 1).sum().alias("illicit"),
            (pl.col("label") == 0).sum().alias("licit"),
            pl.col("label").is_null().sum().alias("unknown"),
        )
        .sort("time_step")
        .with_columns((pl.col("illicit") / (pl.col("illicit") + pl.col("licit"))).alias("illicit_share_labelled"))
    )
    ts = t.nodes.select("txId", "time_step")
    edges_per = t.edges.join(ts, left_on="txId1", right_on="txId").group_by("time_step").agg(
        pl.len().alias("edges")
    )
    per = per.join(edges_per, on="time_step", how="left").sort("time_step")

    def block(lo, hi):
        f = per.filter((pl.col("time_step") >= lo) & (pl.col("time_step") <= hi))
        return {"steps": f"{lo}-{hi}", "nodes": int(f["nodes"].sum()),
                "illicit": int(f["illicit"].sum()), "licit": int(f["licit"].sum())}

    tr, va = split_cfg["train_end_step"], split_cfg["val_end_step"]
    last = int(per["time_step"].max())
    stats = {
        "nodes": t.nodes.height,
        "edges": t.edges.height,
        "split_blocks": {"train": block(1, tr), "val": block(tr + 1, va), "test": block(va + 1, last)},
        "per_step": per.to_dicts(),
    }
    write_json(stats, out / "summary.json")

    apply_style()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    x = per["time_step"].to_list()
    ax.bar(x, per["unknown"], color=TOKENS["kaihaku"], label="unknown")
    ax.bar(x, per["licit"], bottom=per["unknown"], color=LEGIT, label="licit")
    ax.bar(x, per["illicit"], bottom=per["unknown"] + per["licit"], color=FRAUD, label="illicit")
    for b in (tr + 0.5, va + 0.5):
        ax.axvline(b, color=TOKENS["sumi"], lw=0.8, ls="--")
    ax.set_xlabel("time step")
    ax.set_ylabel("transactions")
    ax.set_title("Elliptic labels per time step (dashed: train | val | test)")
    ax.legend(ncols=3, loc="upper right")
    fig.savefig(out / "01_labels_per_step.png")
    plt.close(fig)

    lines = [
        "# Elliptic structural analysis", "",
        f"- Nodes: **{stats['nodes']:,}**; edges: **{stats['edges']:,}** (after tidying).", "",
        "| Split | Steps | Nodes | Illicit | Licit |", "|---|---|---:|---:|---:|",
    ]
    for k, b in stats["split_blocks"].items():
        lines.append(f"| {k} | {b['steps']} | {b['nodes']:,} | {b['illicit']:,} | {b['licit']:,} |")
    lines += ["", "![labels](01_labels_per_step.png)", ""]
    (out / "eda.md").write_text("\n".join(lines))
    return stats
