"""Exploratory analysis of cleaned PaySim, written as a reproducible report.

The report has two parts, and the split between them is a leakage decision:

**Part A – Structure (all data).** Volumes over time, transaction types, account
reuse, graph degree. These describe the data's shape and are needed to choose split
boundaries and graph design. Fraud counts by type and time are included because the
split must contain enough fraud; no feature is compared against the label here.

**Part B – Signal (training period only).** Anything that compares a feature with the
label (amounts by class, balance mismatches by class, the "drain the account" pattern).
This uses only the steps a proposed training split would contain. If we looked at
feature-label relations on the test period, our feature choices would quietly be tuned
to the test set.

Every number in the Markdown report is computed in this module from the input file.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from matplotlib.ticker import MaxNLocator

from fraulice.data.clean import BALANCE_TOLERANCE
from fraulice.data.schema import PAYSIM_TYPES
from fraulice.data.split import propose_split
from fraulice.eda.style import FRAUD, LEGIT, NEUTRAL, TOKENS, apply_style
from fraulice.utils.io import ensure_dir, write_json


def _pct(x: float) -> str:
    return f"{100 * x:.3f}%"


def _reuse(df: pl.DataFrame, col: str) -> dict:
    counts = df.group_by(col).agg(pl.len().alias("n"))["n"]
    n_acc = counts.len()
    return {
        "unique_accounts": n_acc,
        "share_appearing_more_than_once": float((counts > 1).sum() / n_acc) if n_acc else 0.0,
        "max_appearances": int(counts.max()) if n_acc else 0,
        "median_appearances": float(counts.median()) if n_acc else 0.0,
        "p99_appearances": float(counts.quantile(0.99)) if n_acc else 0.0,
    }


# ------------------------------------------------------------------ Part A: structure
def structure_stats(df: pl.DataFrame) -> dict:
    n = df.height
    fraud = int(df["isFraud"].sum())
    by_type = (
        df.group_by("type")
        .agg(pl.len().alias("rows"), pl.col("isFraud").sum().alias("fraud"))
        .sort("type")
    )
    per_step = df.group_by("step").agg(pl.len().alias("rows"), pl.col("isFraud").sum().alias("fraud"))
    orig_ids = set(df["nameOrig"].unique().to_list())
    dest_ids = set(df["nameDest"].unique().to_list())
    cust_dest = df.filter(~pl.col("dest_is_merchant"))

    fraud_df = df.filter(pl.col("isFraud") == 1)
    fraud_dest_counts = fraud_df.group_by("nameDest").agg(pl.len().alias("n"))["n"]

    return {
        "rows": n,
        "first_step": int(df["step"].min()),
        "last_step": int(df["step"].max()),
        "distinct_steps": int(df["step"].n_unique()),
        "fraud_rows": fraud,
        "fraud_rate": fraud / n if n else 0.0,
        "by_type": {
            r["type"]: {"rows": r["rows"], "fraud": r["fraud"],
                        "fraud_rate": r["fraud"] / r["rows"] if r["rows"] else 0.0}
            for r in by_type.iter_rows(named=True)
        },
        "fraud_types": sorted(by_type.filter(pl.col("fraud") > 0)["type"].to_list()),
        "steps_with_any_fraud": int((per_step["fraud"] > 0).sum()),
        "rows_per_step": {
            "min": int(per_step["rows"].min()), "median": float(per_step["rows"].median()),
            "max": int(per_step["rows"].max()),
        },
        "fraud_per_step": {
            "min": int(per_step["fraud"].min()), "median": float(per_step["fraud"].median()),
            "max": int(per_step["fraud"].max()),
        },
        "account_reuse": {
            "origin": _reuse(df, "nameOrig"),
            "destination_all": _reuse(df, "nameDest"),
            "destination_customers": _reuse(cust_dest, "nameDest"),
        },
        "accounts_both_origin_and_destination": len(orig_ids & dest_ids),
        "merchant_destination_share": float(df["dest_is_merchant"].mean()),
        "fraud_destinations": {
            "unique": fraud_dest_counts.len(),
            "receiving_more_than_one_fraud": int((fraud_dest_counts > 1).sum()),
        },
        "isFlaggedFraud": {
            "flagged": int(df["isFlaggedFraud"].sum()),
            "flagged_and_fraud": int(df.filter((pl.col("isFlaggedFraud") == 1) & (pl.col("isFraud") == 1)).height),
            "share_of_fraud_flagged": (
                df.filter((pl.col("isFlaggedFraud") == 1) & (pl.col("isFraud") == 1)).height / fraud
                if fraud else 0.0
            ),
        },
    }


# ------------------------------------------------------------------ Part B: signal
def signal_stats(train: pl.DataFrame) -> dict:
    t = train.with_columns(
        (pl.col("balance_error_orig").abs() > BALANCE_TOLERANCE).alias("mis_o"),
        (pl.col("balance_error_dest").abs() > BALANCE_TOLERANCE).alias("mis_d"),
        ((pl.col("amount") - pl.col("oldbalanceOrg")).abs() < 0.005).alias("drain"),
        (pl.col("amount") == 0).alias("zero_amt"),
    )
    by_class = (
        t.group_by("isFraud")
        .agg(
            pl.len().alias("rows"),
            pl.col("amount").median().alias("amount_median"),
            pl.col("amount").quantile(0.9).alias("amount_p90"),
            pl.col("mis_o").mean().alias("orig_balance_mismatch_rate"),
            pl.col("mis_d").mean().alias("dest_balance_mismatch_rate_customers"),
            pl.col("drain").mean().alias("amount_equals_orig_balance_rate"),
            pl.col("zero_amt").sum().alias("zero_amount_rows"),
        )
        .sort("isFraud")
    )
    mis_by_type = (
        t.group_by("type", "isFraud").agg(pl.col("mis_o").mean().alias("rate"), pl.len().alias("rows"))
        .sort("type", "isFraud")
    )
    return {
        "rows": t.height,
        "by_class": {str(r.pop("isFraud")): r for r in by_class.iter_rows(named=True)},
        "orig_balance_mismatch_by_type_and_class": [r for r in mis_by_type.iter_rows(named=True)],
    }


# ------------------------------------------------------------------ figures
def _save(fig, path: Path) -> str:
    fig.savefig(path)
    plt.close(fig)
    return path.name


def make_figures(df: pl.DataFrame, train: pl.DataFrame, out: Path) -> list[str]:
    apply_style()
    names = []

    # 1. Rows and fraud per simulated day.
    day = df.with_columns(((pl.col("step").cast(pl.Int32) - 1) // 24).alias("day"))
    per_day = day.group_by("day").agg(pl.len().alias("rows"), pl.col("isFraud").sum().alias("fraud")).sort("day")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.bar(per_day["day"], per_day["rows"], color=NEUTRAL, alpha=0.55, width=0.8,
           label="all transactions")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("transactions")
    ax2 = ax.twinx()
    ax2.plot(per_day["day"], per_day["fraud"], color=FRAUD, lw=1.6, label="fraud")
    ax2.set_ylabel("fraud", color=FRAUD)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax.set_xlabel("simulated day")
    ax.set_title("Volume and fraud per day")
    names.append(_save(fig, out / "01_volume_fraud_per_day.png"))

    # 2. Rows and fraud rate by type.
    bt = df.group_by("type").agg(pl.len().alias("rows"), pl.col("isFraud").mean().alias("rate"))
    bt = bt.sort("type")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    axes[0].barh(bt["type"], bt["rows"], color=NEUTRAL)
    axes[0].set_title("Transactions by type")
    axes[1].barh(bt["type"], bt["rate"] * 100, color=[FRAUD if r > 0 else TOKENS["kaihaku"] for r in bt["rate"]])
    axes[1].set_title("Fraud rate by type (%)")
    axes[1].set_yticklabels([])
    names.append(_save(fig, out / "02_type_breakdown.png"))

    # 3. Account reuse: how often each account appears, origin vs customer destination.
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for col, frame, color, label in (
        ("nameOrig", df, TOKENS["yamabuki"], "origin accounts"),
        ("nameDest", df.filter(~pl.col("dest_is_merchant")), LEGIT, "customer destinations"),
    ):
        c = frame.group_by(col).agg(pl.len().alias("n")).group_by("n").agg(pl.len().alias("k")).sort("n")
        ax.loglog(c["n"], c["k"], "o", ms=3, color=color, label=label)
    ax.set_xlabel("appearances per account")
    ax.set_ylabel("number of accounts")
    ax.set_title("Account reuse (log-log)")
    ax.legend()
    names.append(_save(fig, out / "03_account_reuse.png"))

    # 4. Amount distribution by class, training period only.
    fig, ax = plt.subplots(figsize=(7, 3.2))
    bins = np.logspace(0, 8, 60)
    for cls, color, label in ((0, LEGIT, "legitimate"), (1, FRAUD, "fraud")):
        a = train.filter((pl.col("isFraud") == cls) & (pl.col("amount") > 0))["amount"].to_numpy()
        if a.size:
            ax.hist(a, bins=bins, density=True, histtype="step", lw=1.6, color=color, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("amount (log scale)")
    ax.set_ylabel("density")
    ax.set_title("Amount by class (training period only)")
    ax.legend()
    names.append(_save(fig, out / "04_amount_by_class_train.png"))
    return names


# ------------------------------------------------------------------ report
def run_eda(clean: pl.DataFrame, out_dir: Path, source: str, propose_cfg: dict) -> dict:
    out = ensure_dir(out_dir)
    spec, _ = propose_split(
        clean,
        train_frac=propose_cfg["train_frac"],
        val_frac=propose_cfg["val_frac"],
        min_positive_per_split=propose_cfg["min_fraud_per_split"],
    )
    train = clean.filter(pl.col("step") <= spec.train_end_step)
    stats = {
        "source": source,
        "signal_period_last_step": spec.train_end_step,
        "structure": structure_stats(clean),
        "signal_train_only": signal_stats(train),
    }
    stats["figures"] = make_figures(clean, train, out)
    write_json(stats, out / "summary.json")
    (out / "eda.md").write_text(render_markdown(stats))
    return stats


def render_markdown(s: dict) -> str:
    a, b = s["structure"], s["signal_train_only"]
    ar = a["account_reuse"]
    L = [
        "# PaySim exploratory analysis",
        "",
        f"Source: `{s['source']}`. Every number below is computed by `fraulice.eda.paysim`.",
        "",
        "## Part A — Structure (all data)",
        "",
        f"- Rows: **{a['rows']:,}** across steps {a['first_step']}–{a['last_step']} "
        f"({a['distinct_steps']} distinct steps).",
        f"- Fraud: **{a['fraud_rows']:,}** rows ({_pct(a['fraud_rate'])}).",
        f"- Types containing any fraud: {', '.join(a['fraud_types']) or 'none'}.",
        f"- Steps with at least one fraud: {a['steps_with_any_fraud']} of {a['distinct_steps']}.",
        f"- Rows per step: min {a['rows_per_step']['min']:,}, median "
        f"{a['rows_per_step']['median']:,.0f}, max {a['rows_per_step']['max']:,}.",
        f"- Fraud per step: min {a['fraud_per_step']['min']}, median "
        f"{a['fraud_per_step']['median']:.0f}, max {a['fraud_per_step']['max']}.",
        "",
        "| Type | Rows | Fraud | Fraud rate |",
        "|---|---:|---:|---:|",
    ]
    for t in PAYSIM_TYPES:
        if t in a["by_type"]:
            r = a["by_type"][t]
            L.append(f"| {t} | {r['rows']:,} | {r['fraud']:,} | {_pct(r['fraud_rate'])} |")
    L += [
        "",
        "![volume](01_volume_fraud_per_day.png)",
        "![types](02_type_breakdown.png)",
        "",
        "### Account reuse (decides how much graph structure exists)",
        "",
        "| Accounts | Unique | Appear more than once | Median | 99th pct | Max |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in (("origin", "Origin"), ("destination_all", "Destination (all)"),
                       ("destination_customers", "Destination (customers)")):
        r = ar[key]
        L.append(
            f"| {label} | {r['unique_accounts']:,} | {_pct(r['share_appearing_more_than_once'])} | "
            f"{r['median_appearances']:.0f} | {r['p99_appearances']:.0f} | {r['max_appearances']:,} |"
        )
    fd = a["fraud_destinations"]
    L += [
        "",
        f"- Accounts appearing as both origin and destination: {a['accounts_both_origin_and_destination']:,}.",
        f"- Share of transactions sent to merchants: {_pct(a['merchant_destination_share'])}.",
        f"- Distinct destination accounts of fraud: {fd['unique']:,}; of those, "
        f"{fd['receiving_more_than_one_fraud']:,} received more than one fraudulent transfer.",
        f"- `isFlaggedFraud`: {a['isFlaggedFraud']['flagged']:,} flagged, "
        f"{a['isFlaggedFraud']['flagged_and_fraud']:,} of them fraud; the rule catches "
        f"{_pct(a['isFlaggedFraud']['share_of_fraud_flagged'])} of all fraud.",
        "",
        "![reuse](03_account_reuse.png)",
        "",
        f"## Part B — Signal (training period only: steps ≤ {s['signal_period_last_step']})",
        "",
        f"Rows analysed: {b['rows']:,}.",
        "",
        "| Class | Rows | Median amount | 90th pct amount | Origin balance mismatch | "
        "Customer dest. mismatch | Amount = full origin balance | Zero-amount rows |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cls, label in (("0", "Legitimate"), ("1", "Fraud")):
        if cls in b["by_class"]:
            r = b["by_class"][cls]
            dm = r["dest_balance_mismatch_rate_customers"]
            L.append(
                f"| {label} | {r['rows']:,} | {r['amount_median']:,.2f} | {r['amount_p90']:,.2f} | "
                f"{_pct(r['orig_balance_mismatch_rate'])} | "
                f"{_pct(dm) if dm is not None else 'n/a'} | "
                f"{_pct(r['amount_equals_orig_balance_rate'])} | {r['zero_amount_rows']:,} |"
            )
    L += [
        "",
        "Origin balance mismatch by type and class:",
        "",
        "| Type | Class | Rows | Mismatch rate |",
        "|---|---|---:|---:|",
    ]
    for r in b["orig_balance_mismatch_by_type_and_class"]:
        L.append(f"| {r['type']} | {r['isFraud']} | {r['rows']:,} | {_pct(r['rate'])} |")
    L += ["", "![amount](04_amount_by_class_train.png)", ""]
    return "\n".join(L)
