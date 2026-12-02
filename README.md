# Fraulice

**A temporal graph neural network platform for financial fraud detection and investigation.**

Fraulice detects fraudulent transactions, flags risky accounts and surfaces coordinated fraud networks in public transaction data. It combines classical machine learning, graph machine learning and temporal analytics. Every number it reports comes from a reproducible experiment.

> **Status:** Phases 1–4 are done (2026-12-02), and a research paper built from the results is in [`paper/site/`](paper/site/) ([PDF](paper/site/fraulice_paper.pdf)). On Elliptic, GCN, GraphSAGE and GAT stay well below XGBoost (best GNN 0.570 vs 0.790 test PR-AUC). On PaySim (without the sender-balance give-away, D25), temporal-neighbourhood GNNs give a modest, seed-stable test gain over XGBoost (0.564 vs 0.525) that validation does not show. Phase 5 (snapshot GNN / TGN) is next.

### Quick start

```bash
make install        # Python 3.11+; installs pinned Phase 1 dependencies and the package
make test           # unit tests + an end-to-end run on synthetic data
make download       # needs your own ~/.kaggle/kaggle.json (see 5.1)
make ingest eda     # validate + clean PaySim, then write the EDA report
make split          # first run writes a *proposal*; freeze it in configs/data/paysim.yaml
make split features # second run applies the frozen split, then builds features
make elliptic       # validate + tidy Elliptic, structural EDA
```

On Windows without `make`, use `.\tasks.ps1` with the same task names (for example `.\tasks.ps1 install test` or `.\tasks.ps1 ingest eda split elliptic`). It creates and uses a local `.venv`.

`make smoke` runs the whole chain on a small synthetic sample in a temporary folder. That sample is generated noise for testing the code; nothing it produces is a result.

---

## Table of contents

1. [What this project is and is not](#1-what-this-project-is-and-is-not)
2. [The datasets, honestly described](#2-the-datasets-honestly-described)
3. [System architecture](#3-system-architecture)
4. [Repository structure](#4-repository-structure)
5. [Dataset ingestion strategy](#5-dataset-ingestion-strategy)
6. [Leakage: the central design problem](#6-leakage-the-central-design-problem)
7. [Modelling design](#7-modelling-design)
8. [Fraud risk engine](#8-fraud-risk-engine)
9. [Evaluation protocol](#9-evaluation-protocol)
10. [Interface design system](#10-interface-design-system)
11. [Roadmap](#11-roadmap)
12. [Phase 1 implementation plan](#12-phase-1-implementation-plan)
13. [Decision log](#13-decision-log)
14. [Approved decisions](#14-approved-decisions)
15. [Phase 1: what was built and how to run it](#15-phase-1-what-was-built-and-how-to-run-it)
16. [Phase 2: baselines and results](#16-phase-2-baselines-and-results)
17. [Phase 3: graphs, A3 and mule detection](#17-phase-3-graphs-a3-and-mule-detection)
18. [Phase 4: graph neural networks, and the paper](#18-phase-4-graph-neural-networks-and-the-paper)

---

## 1. What this project is and is not

**It is** an academic and portfolio project that asks a specific question: *does modelling transactions as a temporal graph improve fraud detection over strong tabular baselines, and by how much, under a realistic chronological evaluation?*

**It is not** a production fraud system. Both datasets have limits (described below) that cap what any model trained on them can claim about real banking fraud. The project states those limits instead of hiding them.

Three principles govern every decision:

| Principle | What it means in practice |
|---|---|
| **Time is sacred** | Every split, feature and graph is built so that a model at time *t* only sees data from before *t*. |
| **No invented numbers** | No metric appears in this README, the dashboard or a report unless a logged experiment produced it. Placeholders say "not yet run". |
| **Scores are not probabilities** | A weighted risk score is labelled a score. Only a calibrated model output is called a probability. |

---

## 2. The datasets, honestly described

### 2.1 PaySim (primary)

PaySim is a **synthetic** mobile money dataset. An agent-based simulator generated it from one month of aggregated logs of a real African mobile money service.

| Property | Measured in Phase 1 (`reports/eda/paysim/`, `reports/data_quality/paysim.md`) |
|---|---|
| Rows | 6,362,620 transactions; 0 duplicates, 0 nulls |
| Time | `step` from 1 to 743, all 743 present, where 1 step = 1 hour (~31 days) |
| Types | `CASH_IN` 1,399,284 · `CASH_OUT` 2,237,500 · `DEBIT` 41,432 · `PAYMENT` 2,151,495 · `TRANSFER` 532,909 |
| Fraud | 8,213 rows (0.129%): 4,116 `CASH_OUT` (0.184% of that type), 4,097 `TRANSFER` (0.769%) |
| Columns | `step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest, isFraud, isFlaggedFraud` |
| Integrity | Raw file SHA-256 `16910f90577b0d98…` (full hash in `data/manifest.json`). Downloaded from Kaggle `ealaxi/paysim1` on 2026-12-02. 31 of 32 checks pass; the one warning is 16 zero-amount rows, which are kept. |

**What the real file showed (Phase 1 findings):**

- **Volume collapses after day 16, fraud does not.** Days 0–16 carry roughly 400,000 transactions a day; days 17–30 carry 10,000–60,000. Fraud stays at about 220–320 a day throughout. The fraud *rate* therefore jumps about fivefold in the last two weeks. This is a simulator artefact, but it shapes evaluation: any split that puts the tail in the test set changes prevalence between splits (see the split proposal below).
- **Origins essentially never repeat.** 6,353,307 distinct origins; only 0.146% appear more than once, and none more than 3 times. There is no usable origin history, so the **victim label (README 7.1) adds nothing beyond transaction-level detection** on PaySim.
- **Customer destinations do repeat.** 571,961 customer (`C…`) destinations; 80.2% appear more than once (median 4, max 113). Account history and graph structure exist on the receiving side only. But of 8,169 accounts that received fraud, only 44 received more than one fraudulent transfer, so a mule label will be dominated by one-off receivers.
- **Fraud drains the origin.** In the training period, 98.0% of fraudulent rows move exactly the full pre-transaction origin balance (`amount == oldbalanceOrg`), against 0.000% of legitimate rows. `oldbalanceOrg` is known before the transaction, so this is a legitimate feature, but it is a simulator rule and will make PaySim look easier than real fraud.
- **Post-transaction balances leak, as expected.** Origin balance mismatch is 0.9% for fraud vs 59.3% for legitimate rows in training. This confirms holding the five `newbalance*`-derived features out of the default inputs (Section 6).
- **`isFlaggedFraud` is nearly useless as a baseline.** It fires 16 times, all on fraud, and catches 0.195% of fraud.
- Merchants (`M…`) appear only as destinations (2,151,495 rows, 33.8%) and always with zero balances; cleaning sets those balances to null.

Chronological split (70/15/15 by row count; chosen from counts only, not from any model result). **Frozen on 2026-12-02 (decision D21)** in `configs/data/paysim.yaml`; do not change it after seeing results.

| Split | Steps | Rows | Fraud | Fraud rate |
|---|---|---:|---:|---:|
| train | 1–322 | 4,433,703 | 3,633 | 0.082% |
| val | 323–377 | 973,173 | 570 | 0.059% |
| test | 378–743 | 955,744 | 4,010 | 0.420% |

All three splits clear the 200-fraud minimum. Validation falls entirely in the high-volume period and test is mostly in the low-volume tail, so test prevalence is about 7× validation. Thresholds tuned on validation will not carry their precision to test.

**Known quirks that shape the design:**

1. **Fraud appears only in `TRANSFER` and `CASH_OUT`.** The simulated fraud pattern is: take over an account, transfer the balance to a mule, cash it out. A model can learn "type is TRANSFER or CASH_OUT" almost for free. We report results both on all transactions and on the TRANSFER/CASH_OUT subset, so the easy signal does not inflate the headline.
2. **Origin accounts almost never repeat.** In PaySim, nearly every `nameOrig` appears once. Destinations repeat far more often. This means:
   - "account behaviour over time" is mostly available for **destination** accounts (mules), not origins;
   - the graph is closer to many small stars around receivers than a dense web.
   Phase 1 measures this exactly, because it determines how much a graph model *can* add. If the graph is thin, the honest finding may be that GNNs add little on PaySim, and Elliptic becomes the main graph benchmark.
3. **Merchant accounts (`M…`) have no balance information.** Balances are zero for them by construction, so zero is "unknown", not "empty".
4. **Balance columns contain the fraud signature.** Fraudulent transfers often drain the origin account exactly. The post-transaction balances (`newbalance*`) partly encode the outcome. See [Section 6](#6-leakage-the-central-design-problem).
5. **`isFlaggedFraud`** is the output of the simulator's own rule (transfers above 200,000). It is a prior system decision, not a feature we would have independently, and it fires very rarely. It is excluded from training and kept only as a baseline to beat.

### 2.2 Elliptic Bitcoin dataset (secondary)

| Property | Measured in Phase 1 (`reports/eda/elliptic/`, `reports/data_quality/elliptic.md`) |
|---|---|
| Nodes | 203,769 Bitcoin **transactions** |
| Edges | 234,355 directed payment flows between transactions; no self-loops, no duplicates, none crossing time steps |
| Time | 49 time steps, each a connected component about two weeks apart |
| Features | 165 anonymised (93 local, 72 aggregated from neighbours), plus the time step. Published descriptions say "94 local" because they count the time step. |
| Labels | 4,545 illicit (2.2%), 42,019 licit (20.6%), 157,205 unknown (77.1%) |
| Integrity | All 11 data-quality checks pass. Files came from PyG's mirror (`data.pyg.org/datasets/elliptic`) and their node, edge and label counts match the published Kaggle release (not compared byte-for-byte). SHA-256 hashes are in `data/manifest.json`. |

Labelled nodes per split (steps 1–29 / 30–34 / 35–49):

| Split | Steps | Nodes | Illicit | Licit |
|---|---|---:|---:|---:|
| train | 1–29 | 120,804 | 2,871 | 23,510 |
| val | 30–34 | 15,461 | 591 | 2,922 |
| test | 35–49 | 67,504 | 1,083 | 15,587 |

**Why it matters here:** Elliptic is a real (not synthetic) graph with genuine structure. It is the standard public benchmark for fraud GNNs, so our GNN results can be compared with published work.

**How it differs from PaySim:** nodes are transactions, not accounts. Node classification on Elliptic therefore corresponds to *transaction-level* detection, and there is no account-level task. The 72 aggregated features already contain neighbourhood information, so we run GNNs with local features only as well as with all features, to see how much the graph adds beyond pre-aggregation.

**Known event:** a large dark market shut down around time step 43. Models trained on earlier steps degrade after it. Phase 1 confirms the label side of this: illicit counts fall from 239 at step 42 to 24, 24, 5 and 2 over steps 43–46, then recover slightly (22, 36, 56). We report per-time-step performance rather than one averaged number, because this degradation is itself a finding about concept drift.

---

## 3. System architecture

Five layers, each runnable and testable on its own. Data flows downward only; no layer reaches back into an earlier one.

```
┌─────────────────────────────────────────────────────────────────┐
│ 1. INGESTION         raw CSV ─► validated, typed Parquet         │
│    src/fraulice/data          + manifest (SHA-256, row counts)   │
├─────────────────────────────────────────────────────────────────┤
│ 2. FEATURES & GRAPH  point-in-time features, chronological       │
│    src/fraulice/features      splits, graph snapshots, centrality│
│    src/fraulice/graph         and communities                    │
├─────────────────────────────────────────────────────────────────┤
│ 3. MODELS            tabular ML · anomaly · GNN · temporal GNN    │
│    src/fraulice/models        one shared training/eval harness    │
│    src/fraulice/training                                          │
│    src/fraulice/evaluation                                        │
├─────────────────────────────────────────────────────────────────┤
│ 4. RISK ENGINE       calibration, score fusion, thresholds,       │
│    src/fraulice/risk          explanations, suspicious networks   │
│    src/fraulice/inference                                         │
├─────────────────────────────────────────────────────────────────┤
│ 5. SERVING & UI      FastAPI ─► PostgreSQL ─► React dashboard     │
│    api/  frontend/            (React + Vite + Plotly)             │
└─────────────────────────────────────────────────────────────────┘
```

### Storage choices

| Store | Holds | Why |
|---|---|---|
| **Parquet** (`data/`) | Raw-typed, cleaned and feature tables | Columnar, compressed, fast with Polars. The ML pipeline reads only Parquet. |
| **PostgreSQL** | Scored transactions, account risk, alerts, clusters, model registry metadata | Serving layer for the API and dashboard. Indexed lookups by account and time; investigators need queries, not files. |
| **`artifacts/`** | Trained model weights, calibrators, scalers, configs used | Each run gets a folder named by run ID, so any reported result can be traced to its exact model. |
| **`experiments/`** | Metrics JSON, plots, timings per run | Source of truth for every number in reports and the dashboard. |

The training pipeline never depends on PostgreSQL. You can reproduce every experiment without a database. Postgres is loaded *from* the experiment outputs for the dashboard.

### Tooling choices

| Tool | Used for | Reasoning |
|---|---|---|
| **Polars** | Ingestion, cleaning, rolling-window features | 6.3M rows with many window aggregations; Polars is several times faster than Pandas and its lazy engine keeps memory predictable on a laptop. |
| **Pandas** | Only at library boundaries (scikit-learn, Plotly) | Some libraries expect it. |
| **NetworkX** | Centrality and community detection on *subgraphs* and snapshots | Easy and correct, but slow on millions of nodes, so it is applied to bounded snapshots only. |
| **PyTorch Geometric** | GCN, GraphSAGE, GAT, TGN | Standard library; includes Elliptic loaders and neighbour sampling. |
| **scikit-learn, XGBoost** | Baselines, Isolation Forest, calibration | Mature, reproducible. |
| **Hydra-style YAML configs** | All parameters | No magic numbers in code; every run saves its resolved config. |
| **pytest** | Unit tests for data and graph code | Leakage bugs are silent; only tests catch them. |

---

## 4. Repository structure

```
fraulice/
├── README.md                    ← this document
├── LICENSE                      ← MIT
├── requirements.txt             ← pinned versions
├── pyproject.toml               ← package metadata, tool config (ruff, pytest)
├── Makefile                     ← one-command entry points (make ingest, make test …)
├── .env.example                 ← DB URL, Kaggle credentials path (no secrets committed)
│
├── configs/
│   ├── data/paysim.yaml         ← paths, dtypes, split boundaries
│   ├── data/elliptic.yaml
│   ├── features/default.yaml    ← window sizes, feature groups on/off
│   ├── models/*.yaml            ← one file per model family
│   └── experiment/*.yaml        ← ablation definitions
│
├── data/                        ← git-ignored
│   ├── raw/                     ← untouched downloads
│   ├── interim/                 ← validated, typed Parquet
│   ├── processed/               ← features, splits, graph tensors
│   └── manifest.json            ← hashes and row counts of every file
│
├── src/fraulice/
│   ├── data/
│   │   ├── download.py          ← Kaggle / source fetch with checksum
│   │   ├── schema.py            ← expected columns, dtypes, value ranges
│   │   ├── validate.py          ← schema + integrity checks, report
│   │   ├── clean.py             ← duplicates, inconsistencies, flags
│   │   ├── split.py             ← chronological train/val/test
│   │   └── elliptic.py          ← Elliptic load / validate / tidy
│   ├── features/
│   │   ├── transaction.py       ← per-transaction features
│   │   ├── account.py           ← point-in-time account aggregates
│   │   ├── temporal.py          ← rolling windows, velocity, drift
│   │   └── registry.py          ← feature groups + "available at" metadata
│   ├── graph/
│   │   ├── build.py             ← accounts→nodes, transfers→edges
│   │   ├── snapshots.py         ← time-sliced graphs
│   │   ├── metrics.py           ← degree, PageRank, betweenness, etc.
│   │   ├── communities.py       ← Louvain / Leiden
│   │   └── pyg.py               ← conversion to PyG Data / TemporalData
│   ├── models/
│   │   ├── tabular.py           ← LR, RF, XGBoost wrappers
│   │   ├── anomaly.py           ← Isolation Forest, Autoencoder
│   │   ├── gnn.py               ← GCN, GraphSAGE, GAT
│   │   └── temporal_gnn.py      ← TGN extension
│   ├── training/                ← training loops, imbalance handling, seeds
│   ├── evaluation/              ← metrics, thresholds, timing, plots
│   ├── eda/                     ← report generators and figure style
│   ├── risk/                    ← calibration, fusion, alert thresholds
│   ├── explain/                 ← SHAP, GNNExplainer
│   ├── inference/               ← batch + single-transaction scoring
│   └── utils/                   ← logging, config loading, seeding, IO
│
├── scripts/                     ← thin CLI wrappers: ingest.py, train.py, evaluate.py …
├── notebooks/                   ← EDA and exploration only; never imported by src
├── tests/
│   ├── data/                    ← schema, cleaning, split tests
│   ├── features/                ← point-in-time / no-future-leak tests
│   ├── graph/                   ← construction and snapshot tests
│   └── fixtures/                ← tiny hand-made datasets with known answers
├── experiments/                 ← git-ignored run outputs (metrics, plots)
├── artifacts/                   ← git-ignored model files
├── reports/                     ← EDA report, final evaluation, ablation tables
│
├── api/                         ← FastAPI app (separate from training code)
│   ├── main.py
│   ├── routers/
│   └── db/                      ← SQLAlchemy models, migrations (Alembic)
└── frontend/                    ← React + Vite + Plotly dashboard
```

**Why this split:** training, evaluation, inference and frontend are separate packages, as required. The API imports `fraulice.inference` and nothing from `training`. Notebooks may import `src` but `src` never imports notebooks, so exploratory code cannot leak into the pipeline.

---

## 5. Dataset ingestion strategy

### 5.1 Acquisition

| Step | PaySim | Elliptic |
|---|---|---|
| Source | Kaggle (`ealaxi/paysim1`) | Kaggle (`ellipticco/elliptic-data-set`), with PyG's `EllipticBitcoinDataset` as cross-check |
| Method | Kaggle API with user's own `~/.kaggle/kaggle.json` | Same |
| Fallback | Manual download into `data/raw/`; pipeline detects it | Same |
| Integrity | SHA-256 recorded in `data/manifest.json` on first download; later runs fail loudly if the file changes | Same |

Credentials are never stored in the repository.

### 5.2 Pipeline stages

```
raw CSV ─► [load with explicit schema] ─► [validate] ─► [clean + flag] ─► interim Parquet
                                              │
                                              └─► validation report (reports/data_quality/)
```

1. **Load with an explicit schema.** Types are declared, not inferred: `step` as `Int16`, amounts and balances as `Float64`, account IDs as `String`, labels as `Int8`. Inference on 6M rows can silently choose wrong types. Account IDs stay strings rather than categoricals because categorical codes can differ between files, which makes later joins across splits fragile; strings cost memory but cannot silently mismatch. The loader also rejects reordered or renamed columns (the real file spells one column `oldbalanceOrg`, and a "corrected" spelling must not slip through).
2. **Validate.** Each check produces a count and a pass/fail line in the report:
   - expected columns present, no extra columns;
   - nulls per column;
   - exact duplicate rows;
   - `amount > 0`; balances ≥ 0;
   - `step` within range and non-decreasing in file order (checked, not assumed);
   - account ID format (`C…` customer, `M…` merchant);
   - **balance consistency**: does `oldbalanceOrg − amount = newbalanceOrig`? PaySim is known to violate this often. We measure it rather than assume.
3. **Clean.** Cleaning is conservative and logged. We **flag** anomalies instead of deleting them, because in fraud data an "inconsistent record" can be the signal:
   - exact duplicates: dropped, with count logged;
   - balance mismatches: kept, with `balance_error_orig` and `balance_error_dest` columns added;
   - merchant zero balances: marked as missing (`null`) instead of zero;
   - no imputation that uses information from other time steps.
4. **Order.** Data is sorted by `step`, then by original row index as a stable tie-breaker. PaySim gives no order within an hour. We record that limitation: features computed "before this transaction" within the same hour are ambiguous, so the default is to use **only strictly earlier steps** (see 6.2).
5. **Write** to `data/interim/paysim.parquet` and update the manifest.

Elliptic follows the same stages with its own schema; its cleaning is lighter because features are pre-computed.

---

## 6. Leakage: the central design problem

Most published PaySim results with near-perfect scores come from leakage: random splits, future-aware features or outcome-encoding columns. Fraulice treats leakage prevention as a first-class feature with its own tests.

### 6.1 Chronological splits

| Split | Rule |
|---|---|
| Train | earliest steps |
| Validation | next block of steps; used for early stopping, threshold choice and calibration |
| Test | final block of steps; touched once per final model |

Boundaries are set on **step**, never on row shuffles. Exact cut points are chosen in Phase 1 after EDA, so that each split contains enough fraud cases to evaluate (a split with ten frauds produces noisy metrics). The chosen boundaries go into `configs/data/paysim.yaml` and stay frozen.

An optional **gap** of a few steps between splits prevents rolling-window features from straddling the boundary.

For Elliptic we use the standard split from the literature (train on early time steps, test on later ones) so results are comparable, plus a validation block carved from the end of training.

### 6.2 Point-in-time features

Every feature carries metadata in `features/registry.py`:

```python
Feature(name="dest_in_count_24h", group="temporal", available_at="before_txn")
```

`available_at` takes one of:

| Value | Meaning | Used by default? |
|---|---|---|
| `before_txn` | Computable from data strictly before this transaction's step | Yes |
| `at_txn` | Known at authorisation (amount, type, `oldbalance*`) | Yes |
| `after_txn` | Only known after the transaction posts (`newbalance*`, balance errors derived from them) | **No.** Run only in a labelled ablation |

**Why `newbalance*` is excluded by default:** a bank deciding whether to block a transfer knows the amount and current balance, not the resulting balance after the fraud succeeds. Fraud in PaySim often empties the account, so `newbalanceOrig == 0` is close to a label. Including it inflates scores and teaches the model nothing useful. We will run the ablation to show *how much* it inflates results, because that gap is an instructive finding.

### 6.3 Other leakage guards

- Scalers, encoders and imputers are fitted on train only.
- No target encoding of account IDs.
- Class rebalancing (if used) applies to the training set only.
- Graph for training contains only training-period edges. Validation and test nodes are scored **inductively** (see 7.3).
- Account-level labels are defined from transactions up to the prediction time only.
- **Automated tests** construct tiny datasets where the future contains an obvious signal and assert that features do not see it.

---

## 7. Modelling design

### 7.1 Two prediction tasks

| Task | Unit | Label | Datasets |
|---|---|---|---|
| **Transaction-level** | one transaction (an edge in PaySim, a node in Elliptic) | `isFraud` / illicit | PaySim, Elliptic |
| **Account-level** | one account (a node in PaySim) | account was origin or destination of ≥1 fraud up to time *t* | PaySim |

The account label is a **definition we choose**, not given by the data. **Approved: two separate labels from the start.**

| Label | Applies to | Definition at prediction time *t* | Financial meaning |
|---|---|---|---|
| `is_victim` | origin accounts | was the origin of ≥1 fraudulent transaction in steps < *t* | account was taken over; the response is to protect and reimburse the customer |
| `is_mule` | customer destination accounts | received ≥1 fraudulent transaction in steps < *t* | account is moving stolen money; the response is to freeze it and trace onward flows |

Mixing them into one "bad account" label would ask one model to treat a victim and the criminal who robbed them as the same class. Their signatures are opposite: victims are drained once, mules receive repeatedly and pass money on.

One caveat Phase 1 will quantify: if PaySim origins almost never repeat (Section 2.1, quirk 2), a victim has no history before its single fraud, and `is_victim` collapses into the transaction-level task. The account-reuse table in the EDA report answers this directly. `is_mule` is likely to be the more meaningful account-level task on PaySim.

### 7.2 Tabular and anomaly models

| Model | Role | Imbalance handling |
|---|---|---|
| Logistic Regression | Interpretable linear floor | Class weights |
| Random Forest | Non-linear baseline | Class weights, balanced bootstrap |
| XGBoost | Strong tabular baseline; the bar graph models must clear | `scale_pos_weight` |
| Isolation Forest | Unsupervised anomaly score | Trained on train set; labels unused |
| Autoencoder | Reconstruction-error anomaly score | Trained on **non-fraud** training rows only |

**Why no SMOTE by default:** synthetic oversampling creates fake transactions whose features are interpolations, which breaks temporal and graph consistency (a synthetic transaction has no real neighbours and no real history). We use class weights and focal loss instead, and threshold tuning on validation. SMOTE can be added as an ablation for tabular models only.

### 7.3 Graph models

| Model | Idea | Why include it |
|---|---|---|
| **GCN** | Averages neighbour features with fixed degree-based weights | Classic baseline; transductive by nature |
| **GraphSAGE** | Learns to aggregate sampled neighbours | Inductive: can score accounts that appear after training. Scales with neighbour sampling |
| **GAT** | Learns attention weights over neighbours | Can down-weight noisy neighbours; attention gives partial interpretability |

Design points:

- **Edge classification for PaySim transactions.** A transaction is an edge, so its score combines the embeddings of both endpoints with the edge's own features: `MLP([h_orig ‖ h_dest ‖ edge_features])`.
- **Directed edges.** Money flow has direction; a mule receives from many and sends to few. We keep separate in-neighbour and out-neighbour aggregation where the architecture allows.
- **Scale (approved hardware: laptop CPU).** PaySim has several million account nodes, which rules out full-graph training on a CPU. Plan: GraphSAGE with neighbour sampling (small fan-out, for example 10 then 5) over CPU mini-batches; GCN and GAT on sampled subgraphs; edges restricted to the graph that matters for fraud (TRANSFER and CASH_OUT plus the customer accounts they touch) if the full graph is too slow, with the restriction reported. Elliptic (~200k nodes) fits in memory and trains full-batch on CPU, which is another reason it is the primary GNN benchmark. Phase 4 reports wall-clock times and exact subsampling.
- **Inductive evaluation.** Test-period accounts are added to the graph with only edges up to their prediction time.

### 7.4 Temporal models

1. **Rolling-window features** (Phase 1–2): counts, sums, unique counterparties over 1h, 6h, 24h and 7d (in PaySim steps), per account, plus velocity (rate change between windows) and deviation from the account's own history.
2. **Snapshot graphs** (Phase 5): the graph cut into daily (24-step) windows; a static GNN encoder per snapshot plus a sequence model (GRU) across snapshots.
3. **Temporal Graph Networks** (Phase 5, advanced extension): continuous-time memory per node, updated event by event. Most faithful to how transactions arrive, also most expensive. Treated as an experiment, not a guaranteed deliverable.

---

## 8. Fraud risk engine

The engine produces four outputs. Each one is labelled by what it actually is.

| Output | What it is | How it is produced |
|---|---|---|
| **Transaction fraud probability** | A calibrated probability | Best supervised model's output, calibrated with isotonic regression (or Platt scaling if fraud counts are small) on the validation split. Reliability plots and Brier score reported. |
| **Account risk score** | A 0–100 ranking score, **not a probability** | Fusion of: calibrated transaction probabilities aggregated per account, anomaly percentiles, temporal risk features, network position. Weights learned by a small logistic meta-model on validation, or fixed and documented if learned weights are unstable. |
| **Suspicious network** | A set of connected accounts with summary statistics | Communities (Louvain/Leiden) and k-hop subgraphs around high-risk accounts, ranked by risk density and flow patterns such as fan-in → fan-out. |
| **Explanation** | Why something was flagged | SHAP for tree models; GNNExplainer for important neighbours and edges in graph models; plain-language reasons for the top contributing features. |

**Alert thresholds** are configurable and expressed in operational terms, for example "alert on the top 0.5% of transactions" or "operate at 90% recall", rather than raw cut-offs. For each threshold the engine shows the expected precision, recall and false-positive rate measured on the validation set. This is how a fraud operations team actually reasons: alert budget versus missed fraud.

---

## 9. Evaluation protocol

### 9.1 Metrics

| Metric | Why |
|---|---|
| **PR-AUC (primary)** | With ~0.1% fraud, ROC-AUC looks excellent even for weak models. PR-AUC reflects performance on the rare class. |
| ROC-AUC | Reported for comparability with literature |
| Precision, recall, F1 | At a threshold chosen on **validation**, then applied unchanged to test |
| False positive rate | Each false alert costs analyst time and customer friction |
| Confusion matrix | At the operating threshold |
| Recall @ fixed FPR / precision @ top-k | Operationally meaningful |
| Training time, inference latency | Per model, with hardware recorded; latency per transaction and per 10k batch |

### 9.2 Rigour

- Each model run with several seeds; mean and standard deviation reported.
- Bootstrap confidence intervals on test PR-AUC.
- Per-time-step metrics to show drift.
- PaySim results reported on **all types** and on **TRANSFER/CASH_OUT only**.

### 9.3 Ablation studies

| ID | Configuration | Question |
|---|---|---|
| A1 | Tabular ML, transaction features only | Baseline |
| A2 | A1 + account/temporal features | Value of behavioural history |
| A3 | A2 + handcrafted graph features (centrality, community) | Value of graph structure without GNNs |
| A4 | GNNs, raw features | Value of learned graph representation |
| A5 | GNNs + temporal features | Combined |
| A6 | Snapshot / TGN | Value of explicit time modelling |
| A7 | Best model + anomaly scores | Value of unsupervised signals |
| L1 | Best model **with** `after_txn` features | Size of the leakage effect |

Results tables are generated directly from `experiments/` and are empty until runs exist.

---

## 10. Interface design system

### 10.1 Direction

**Approved stack: React + Vite + Plotly, served by FastAPI.** No Streamlit prototype, because Streamlit cannot express this design system.

Calm, dark, cinematic: a streaming-service feel (content in horizontal rows, a large hero summary, generous negative space). Colour and type are drawn from traditional Japanese palettes. Nothing decorative that carries no information: no gradients for their own sake, no glowing cards, no emoji, no generic "AI" iconography.

The dashboard is for an analyst under time pressure. Calm design is a functional choice: red should mean one thing only, fraud, and it should never fight other colours for attention.

### 10.2 Palette (traditional Japanese colours)

| Token | Name | Hex | Use |
|---|---|---|---|
| `--bg` | 墨 Sumi (ink) | `#1B1B1B` | App background |
| `--surface` | 消炭 Keshizumi (charcoal) | `#2A2A2A` | Cards, rows |
| `--line` | 鈍色 Nibi-iro (dull grey) | `#4E4F4F` | Borders, gridlines |
| `--text` | 生成 Kinari (unbleached silk) | `#F3EEE2` | Primary text |
| `--muted` | 灰白 Kaihaku (ash white) | `#A9A59C` | Secondary text |
| `--fraud` | 茜 Akane (madder red) | `#B7282E` | Fraud, alerts. Reserved |
| `--accent` | 藍 Ai (indigo) | `#2E4B71` | Selection, links, neutral series |
| `--ok` | 松葉 Matsuba (pine needle) | `#42602D` | Legitimate class, healthy states |
| `--warn` | 山吹 Yamabuki (golden yellow) | `#D69A2D` | Medium risk |

A light variant inverts on Kinari background with Sumi text. Charts use Ai and Nibi for neutral series, Akane only for fraud. All text and colour pairs will be checked for WCAG AA contrast.

### 10.3 Typography

| Role | Font | Why |
|---|---|---|
| Display / headings | **Shippori Mincho** | Elegant serif with Japanese roots; used sparingly for page titles and hero numbers |
| Body / UI | **Zen Kaku Gothic New** | Quiet, highly legible sans-serif |
| Numbers / IDs | **IBM Plex Mono** | Tabular figures; account IDs and amounts align in tables |

All three are free on Google Fonts.

### 10.4 Motion

- Fades and short translations only (8–12 px), 200–350 ms, `cubic-bezier(0.2, 0, 0, 1)`.
- Rows of cards reveal with a slight stagger, like a streaming catalogue.
- Graph explorer: nodes settle with damped physics, never bounce.
- `prefers-reduced-motion` disables all of it.

### 10.5 Dashboard pages

1. **Executive overview**: hero strip with alert volume, estimated fraud value caught, current operating threshold; rows of key trends.
2. **Transaction investigation**: searchable table, per-transaction probability, explanation panel.
3. **Graph network explorer**: k-hop neighbourhood around an account, edges weighted by amount, coloured by risk.
4. **Fraud cluster analysis**: communities ranked by risk density, flow patterns.
5. **Temporal behaviour**: account timelines, velocity spikes, snapshot comparisons.
6. **Model performance**: PR curves, calibration plots, ablation table (populated only from logged experiments).
7. **Investigation reports**: exportable case summaries.

---

## 11. Roadmap

| Phase | Deliverable | Exit criteria |
|---|---|---|
| **0** | Architecture (this document) | Approved |
| **1** | Data foundation: ingestion, validation, cleaning, EDA, chronological splits, transaction features, test suite | Pipeline runs end to end from raw download; tests pass; EDA report generated from real data |
| **2** | Account + temporal features; LR, RF, XGBoost, Isolation Forest, Autoencoder; shared evaluation harness | Baseline table with real metrics; ablations A1–A2, L1 |
| **3** | Graph construction, snapshots, centrality, community detection | Graph tests pass; A3 run; graph statistics report |
| **4** | GCN, GraphSAGE, GAT on PaySim and Elliptic | A4–A5; Elliptic results comparable to literature setup |
| **5** | Snapshot GNN; TGN extension | A6 (or documented reason if TGN is infeasible) |
| **6** | Risk engine: calibration, fusion, thresholds, explanations | Reliability plots; alert-budget tables |
| **7** | FastAPI + PostgreSQL + React dashboard | All seven pages backed by real outputs |
| **8** | Final ablation report, reproducibility check from clean clone | One-command reproduction documented |

---

## 12. Phase 1 implementation plan

**Goal:** a trustworthy, tested data layer. Every later phase depends on it, so Phase 1 favours correctness over speed.

### 12.1 Tasks

| # | Task | Output |
|---|---|---|
| 1.1 | Repo scaffold: `pyproject.toml`, `requirements.txt`, `Makefile`, config loader, logging, seeding utility | Installable package `fraulice` |
| 1.2 | `download.py`: Kaggle fetch, manual-file detection, SHA-256 manifest | `data/raw/`, `data/manifest.json` |
| 1.3 | `schema.py` + `validate.py`: explicit schema, integrity checks listed in 5.2 | `reports/data_quality/paysim.md` |
| 1.4 | `clean.py`: duplicates, merchant-balance nulls, balance-error flags, stable ordering | `data/interim/paysim.parquet` |
| 1.5 | EDA notebook + script generating figures: fraud by type and step, amount distributions, account reuse (origin vs destination), degree distribution, balance-error prevalence by class | `reports/eda/` |
| 1.6 | `split.py`: chronological splitter with optional gap; choose boundaries from EDA; freeze in config | `data/processed/splits.json` |
| 1.7 | `features/registry.py` and `features/transaction.py`: transaction-level `at_txn` features (log amount, type one-hot, amount/balance ratio, hour-of-day, day index, merchant flag) | `data/processed/features_txn.parquet` |
| 1.8 | Elliptic ingestion through the same validate/clean stages | `data/interim/elliptic_*.parquet` |
| 1.9 | Test suite | `pytest` green |
| 1.10 | README update with real EDA figures and chosen split boundaries | Updated docs |

Account-level and rolling-window features move to Phase 2 because they need the frozen splits and the point-in-time engine, which deserve their own review.

### 12.2 Tests written in Phase 1

- Schema rejects missing or misspelled columns and wrong dtypes.
- Duplicate removal removes exact duplicates only.
- Merchant zero balances become null; customer zero balances stay zero.
- Balance-error columns match hand-calculated values on a fixture.
- Splits: no step appears in two splits; train max step < val min step < test min step; gap respected.
- Feature registry: any feature marked `after_txn` is excluded from the default feature set.
- Manifest: a modified raw file fails the integrity check.

### 12.3 Questions Phase 1 will answer with data

These decide later design choices, so they are measured, not assumed:

1. What share of origin and destination accounts appear more than once? (Decides how much account history and graph structure exist.)
2. How is fraud distributed across steps? (Decides split boundaries.)
3. How often do balances not reconcile, and does that differ by class? (Decides whether balance-error features are signal or artefact.)
4. Are there any exact duplicates or nulls at all?

### 12.4 Expected environment

Python 3.11, CPU is enough for Phase 1. PaySim in Parquet needs roughly 1–2 GB RAM in Polars. A GPU becomes useful from Phase 4.

---

## 13. Decision log

Significant choices, the alternatives considered, and the financial reasoning.

| # | Decision | Alternative rejected | Reasoning |
|---|---|---|---|
| D1 | Chronological splits | Random / stratified splits | Fraud models are deployed forward in time. Random splits let the model learn from the future and from the same fraud campaign it is tested on. |
| D2 | PR-AUC as primary metric | ROC-AUC, accuracy | At ~0.1% fraud, a model that flags nothing is 99.9% accurate, and ROC-AUC is dominated by the easy negatives. |
| D3 | Exclude `newbalance*` by default | Use all columns | Not available at authorisation time; near-direct label encoding in PaySim. |
| D4 | Exclude `isFlaggedFraud` from features | Use as feature | It is another system's decision; we compare against it instead. |
| D5 | Flag inconsistencies, don't delete | Drop "dirty" rows | In fraud data, anomalies are often the signal. |
| D6 | Class weights / focal loss over SMOTE | SMOTE | Synthetic rows have no real history or neighbours, breaking temporal and graph features. |
| D7 | Threshold chosen on validation only | Tune on test | Tuning on test overstates performance. |
| D8 | Calibrate before calling anything a probability | Report raw model scores | Class weighting distorts output scales; analysts and alert budgets need probabilities that mean what they say. |
| D9 | Parquet for ML, Postgres for serving | Postgres for everything | Reproducible experiments should not depend on database state; investigators need indexed queries. |
| D10 | Polars for feature engineering | Pandas | Speed and memory on 6M rows with many windows. |
| D11 | Report TRANSFER/CASH_OUT subset separately | Report only full set | Fraud occurs only in those types; the full-set score is inflated by easy negatives. |
| D12 | Elliptic as main GNN benchmark if PaySim graph is thin | Force a graph story on PaySim | Honest results over a convenient narrative. |
| D13 | EDA in two parts: structure on all data, feature-vs-label analysis on the training period only | One EDA over everything | Looking at feature-label patterns in test steps quietly tunes feature design to the test set, which is leakage through the analyst rather than the code. |
| D14 | Split boundaries proposed from row and fraud counts only, then frozen by a human in config | Pick boundaries that "look good" after modelling | Boundaries can never be tuned to model results; the proposal is reproducible and auditable. |
| D15 | `day_index` registered but excluded from the default feature set | Use it like any other time feature | It is leak-free, but test days never appear in training, so a model can only learn the past calendar, which does not carry forward. |
| D16 | CASH_IN treated as crediting the origin account in balance checks | Assume every type debits the origin | It matches how PaySim models cash deposits. It is an assumption, so EDA reports mismatch rates per type: a wrong assumption would show up as a near-100% CASH_IN mismatch rate. |
| D17 | Separate `is_victim` and `is_mule` account labels | One "fraud-involved" label | Opposite behaviours and opposite operational responses (protect vs. freeze). |
| D18 | Laptop CPU for GNNs: neighbour sampling, Elliptic full-batch | Assume a GPU | Matches the hardware actually available; every subsampling choice is reported. |
| D19 | React + FastAPI dashboard, no Streamlit stage | Streamlit prototype first | The design system needs control Streamlit does not offer, and a throwaway prototype would duplicate work. |
| D20 | Content-addressed raw files (SHA-256 manifest) | Trust the file on disk | A silently replaced raw file breaks reproducibility without any error. |
| D21 | PaySim split frozen at train ≤ 322, val 323–377, test 378–743 (2026-12-02), before any model was trained | Re-pick boundaries to equalise fraud rate across splits | Chosen from counts only (D14). Test prevalence (0.42%) is ~7× validation (0.059%) because legitimate volume collapses after day 16. Phase 2 reports test metrics for the whole test set and separately for the high-volume part (steps 378–408) and the low-volume tail (409–743), and does not assume validation-tuned thresholds keep their precision on test. |
| D22 | Victim label not modelled on PaySim | Build it anyway | Only 0.146% of origin accounts appear more than once (max 3), so the label carries no information beyond transaction-level detection. Mule label kept: 80% of customer destinations repeat. |
| D23 | Elliptic taken from PyG's public mirror (`data.pyg.org/datasets/elliptic`) | Kaggle download | Same files without a Kaggle account; node, edge and label counts match the published release. Hashes pinned in the manifest. |
| D24 | Account features use strictly earlier steps only, never the same step, and no label history | Include same-step rows; add "destination received fraud before" | PaySim does not order rows within a step, so same-step rows may be in the future. Fraud labels arrive late in real banks (chargebacks, investigations), so a label-history feature needs a modelled label delay; deferred to a separately labelled experiment. |
| D25 | PaySim reported on two feature families: A (all pre-transaction features) and B (A without the five sender-balance features); L1 leakage run built on B2 | Report A only; or drop PaySim | In training, 3,560 of 3,633 frauds move exactly the sender's full balance and 0 of 1.93M legitimate TRANSFER/CASH_OUT rows do. Every supervised model on A sits at PR-AUC ≈ 1.0, so A1 vs A2 and any later GNN comparison show nothing. A is kept and reported as a simulator ceiling; B measures what behaviour and history detect without the give-away. The destination-side quirk (99.7% of fraudulent TRANSFERs go to a zero-balance destination vs 11% of legitimate ones) is kept in B: it is strong but not separating, and fresh, empty mule accounts are plausible in reality. |
| D26 | Phase 2 baselines also run on Elliptic, labelled nodes only, with validation carved from steps 30–34 | Literature protocol (train 1–34, threshold 0.5) | Elliptic is real data and the main benchmark (D12). A validation block is needed to choose thresholds and early-stop without touching test; the cost is five fewer training steps than the published setup. |
| D27 | Anomaly scores are never sign-flipped after seeing labels | Flip a detector whose scores rank fraud below random | Choosing the sign from validation labels would turn an unsupervised model into a one-bit supervised one. On Elliptic both detectors rank illicit transactions *below* random; that is reported as a finding. |
| D28 | Test PR-AUC confidence intervals by row bootstrap, computed as a multinomial draw over the cells average precision depends on | Resample all 955k rows each time | Same distribution as a row bootstrap (tested), about 60× faster, so 1,000 resamples per run are affordable. |
| D29 | Account-level `is_mule` task moved to Phase 3 | Train it in Phase 2 | It needs account-level snapshots and graph context (Phase 3). Phase 1 also showed only 44 of 8,169 fraud-receiving accounts received fraud more than once, so the label needs care before it is modelled. |
| D30 | Mule task = one row per customer account per day it receives money, scored at the end of that day; label = received fraud that day; day-aligned split (train days 0–12, validation 13–15, test 16–30), frozen before any mule model was trained | Cumulative "ever received fraud" label at arbitrary times; reuse the transaction split | A daily freeze decision is how mule review works operationally, and a cumulative label would reward re-flagging accounts already caught. The transaction split's boundaries fall mid-day, so account-days need their own whole-day boundaries. |
| D31 | PaySim graph features use the graph of all *earlier days* (one-day lag); PageRank is computed over accounts already seen only | Recompute per step; PageRank over the full node index | Per-day recomputation keeps PageRank and components affordable on 9M nodes (about 9 minutes in total) while staying strictly in the past. Accounts that only appear later would otherwise absorb PageRank mass and leak their existence into earlier scores (tested). |
| D32 | A3 run with supervised models only (LR, RF, XGBoost) | All five models | The question is whether graph structure helps a classifier. The anomaly detectors were weak or give-away-dependent in Phase 2, and the autoencoder costs most of the run time. |
| D33 | Every feature output path is redirected in the smoke run, and a test fails if the smoke run touches `data/` or `reports/` | Override known keys one by one | A new config key (`account_output`) was not overridden, so the synthetic smoke run silently overwrote the real account features after Phase 2 finished. Phase 2 results were unaffected (all runs had completed earlier) and the file was rebuilt, but this must not be possible again. |
| D34 | Elliptic GNNs (GCN, GraphSAGE, GAT): 2 layers, full-batch on CPU, undirected edges, all nodes (labelled and unknown) as message-passing context, weighted cross-entropy, early stopping on validation PR-AUC; common default hyperparameters fixed before any run | Tune on validation; train only on labelled nodes | Matches the standard Elliptic GNN setup and keeps GNNs and trees on equal, untuned footing. Edges never cross time steps, so test-period nodes cannot pass information to training nodes (tested). |
| D35 | PaySim GNNs are edge-level temporal-neighbourhood models: each transaction is scored from its own features plus a learned aggregate (mean: Edge-SAGE; attention queried by the transaction: Edge-GAT) of the destination's last 10 inflows and the origin's last 5 appearances, strictly earlier steps only; one hop; no GCN | Full-graph GCN/SAGE/GAT over the 9M-node account graph | A transaction is an edge (README 7.3). The account graph is a star forest (Phase 3), so a second hop carries almost nothing, and full-graph training on 9M nodes is infeasible on a laptop CPU. GCN's fixed symmetric normalisation has no natural edge-feature form. A test checks that scrambling future transactions leaves every earlier score unchanged. |
| D36 | The research paper is generated from experiment outputs (`scripts/build_paper.py`) as one HTML file printed to PDF, and shipped as a static folder (`paper/site/`) for any host | Hand-written LaTeX | Every table and in-text number comes from saved runs, so the paper cannot drift from the results; no LaTeX installation is needed. |
| D37 | PaySim GNN seeds reduced: Edge-SAGE 3 and Edge-GAT 2 on B1, 1 each on B2 (the config still lists 3) | Full 3 seeds everywhere | Each PaySim GNN run takes about 7 minutes on the laptop CPU; the full grid would have taken another hour. Chosen by the user on 2026-12-02. Single-seed results are labelled as such in the report and the paper. |

---

## 14. Approved decisions

Recorded on 29 November 2026.

| Question | Decision | Where it is applied |
|---|---|---|
| Dashboard path | React + FastAPI, no Streamlit stage | Section 10, Phase 7 |
| GNN hardware | Laptop CPU | Section 7.3, Phase 4 |
| Account label | Separate `is_victim` and `is_mule` labels | Section 7.1, Phases 2–3 |
| Licence | MIT | `LICENSE` |

---

## 15. Phase 1: what was built and how to run it

### 15.1 Modules

| Module | Responsibility | Key design choice |
|---|---|---|
| `data/download.py` | Kaggle fetch with your own credentials; SHA-256 manifest | Registers a hash on first sight, refuses to run if the file later changes |
| `data/schema.py` | Declared schema, column-order and type checks | Fails fast with `SchemaError`; account IDs as strings |
| `data/validate.py` | 30+ integrity checks with `error` / `warn` / `info` severity | Only blocking problems stop the pipeline; quirks are measured and reported |
| `data/clean.py` | Duplicates, merchant-balance nulls, balance-error columns, ordering | Flags instead of deleting; only exact duplicates are removed |
| `data/split.py` | Propose, freeze and apply chronological splits with optional gap | Boundaries fall between whole steps; disjointness and order are checked |
| `data/elliptic.py` | Load, validate and tidy Elliptic | Unknown labels kept as null so they never enter a loss or metric |
| `features/registry.py` | Every feature declares when its information exists | The default set physically cannot include `after_txn` features |
| `features/transaction.py` | 22 single-row transaction features: 16 in the default set, `day_index` held back, 5 `after_txn` for the leakage ablation | Built only from the row itself, so they cannot see other transactions |
| `eda/paysim.py`, `eda/elliptic.py` | Reports written as Markdown + JSON + figures | Every number in a report is computed from the input file |
| `eda/style.py` | Report figures in the project palette | Akane red is used for fraud and nothing else |

### 15.2 Outputs (git-ignored, produced on your machine)

| Path | Contents |
|---|---|
| `data/manifest.json` | Hashes of the raw files |
| `data/interim/paysim.parquet` | Cleaned PaySim with flags |
| `reports/data_quality/paysim.md`, `elliptic.md` | Every validation check and its value |
| `reports/data_quality/paysim_cleaning.json` | What cleaning changed, with the raw-file hash |
| `reports/eda/paysim/eda.md` (+ `summary.json`, figures) | Two-part EDA (Section 13, D13) |
| `reports/splits/paysim_proposal.json` | Proposed boundaries and per-split fraud counts |
| `data/processed/splits.json` | The frozen split and its statistics |
| `data/processed/features_txn.parquet` | Keys, split and transaction features |
| `data/processed/feature_catalog.json` | Every feature with its availability class and description |
| `data/interim/elliptic_*.parquet`, `reports/eda/elliptic/` | Tidied Elliptic tables and structural EDA |

### 15.3 Tests (47, all passing)

Grouped by what they protect:

- **Schema:** missing, extra, misspelled, reordered columns and unparseable values are rejected.
- **Cleaning:** exact duplicates only (a same-valued row at a different step is kept); first occurrence wins; merchant zero balances become null while customer zeros stay zero; balance errors match hand calculations, including the CASH_IN direction; inconsistent rows are never dropped.
- **Validation:** blocking checks fail on unknown types, malformed account IDs and negative amounts; no label-conditional statistics in validation.
- **Splits:** expected boundaries; no step in two splits; gap steps excluded; empty validation rejected; proposal follows cumulative share and reports low fraud counts; out-of-order splits detected.
- **Leakage:** the default feature set contains no `after_txn` feature; every output column is registered; features computed with later steps removed are identical to those computed on the full data; flipping every label leaves every feature unchanged.
- **Integrity:** a modified raw file fails the manifest check.
- **Elliptic:** label mapping, dangling edges blocked, tidying removes only duplicate edges and self-loops.
- **End to end:** every script runs in sequence on synthetic data and produces chronologically ordered splits.

### 15.4 What you need to do before Phase 2

1. `make download` (or place the files manually, Section 5.1).
2. `make ingest eda split elliptic`.
3. Read `reports/eda/paysim/eda.md` and `reports/splits/paysim_proposal.json`. If each split has enough fraud, copy the proposed `train_end_step` and `val_end_step` into `configs/data/paysim.yaml`. From then on, never change them after seeing results.
4. `make split features`.
5. Share the two Markdown reports. The account-reuse table decides how far the graph work can go on PaySim; Section 2.1 claims will be replaced with the measured values.

*(Done on 2026-12-02; see Section 2.)*

---

## 16. Phase 2: baselines and results

Run on 2026-12-02 on a laptop CPU (Intel Core Ultra 9 285H, 16 logical CPUs, no GPU). Full reports, generated from `experiments/` with nothing typed in by hand: [`reports/results/phase2_paysim.md`](reports/results/phase2_paysim.md) and [`reports/results/phase2_elliptic.md`](reports/results/phase2_elliptic.md). Numbers below are mean ± standard deviation over 3 seeds (logistic regression and the rule are deterministic and run once). PR-AUC is average precision; thresholds are chosen on validation (best F1) and applied unchanged to test.

### 16.1 The headline finding: PaySim's pre-transaction fields give fraud away

The first run put every supervised model at PR-AUC ≈ 1.0 using transaction features only. This is not a pipeline leak (the feature-set tests, the future-removal tests and the label-flip tests all pass, and no `after_txn` feature is used). It is a simulator rule: PaySim fraud moves **exactly the sender's full balance**. In the training period 3,560 of 3,633 frauds do this and **0 of 1,934,851** legitimate TRANSFER/CASH_OUT rows do. The sender's balance before the transaction is known at authorisation, so the rule is visible before the money moves.

PaySim is therefore reported on two feature families (decision D25):

| Family | Features | What it measures |
|---|---|---|
| **A1 / A2** | all pre-transaction features (A2 adds account history) | the simulator ceiling |
| **B1 / B2** | A1 / A2 without the five sender-balance features | what amounts, types, destination state and behaviour detect without the give-away |
| **L1** | B2 + post-transaction balances (`after_txn`) | the size of the leakage effect; never a usable model |

### 16.2 PaySim results (test: 955,744 rows, 4,010 fraud, base rate 0.0042)

| Model | A2 test PR-AUC | **B2 val PR-AUC** | **B2 test PR-AUC** | B2 test 95% CI (seed 0) | B2 precision / recall at val threshold | B2 precision @ top 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| `isFlaggedFraud` rule | 0.007 | 0.001 | 0.007 | [0.006, 0.009] | 1.00 / 0.003 (13 alerts) | 0.015 |
| Logistic Regression | 1.000 | 0.079 | 0.246 | [0.233, 0.262] | 0.90 / 0.08 | 0.608 |
| Random Forest | 1.000 ± 0.000 | 0.180 ± 0.018 | 0.506 ± 0.005 | [0.485, 0.519] | 0.70 / 0.35 | 0.851 |
| **XGBoost** | 1.000 ± 0.000 | **0.325 ± 0.039** | **0.525 ± 0.015** | [0.527, 0.557] | 0.74 / 0.43 | 0.929 |
| Isolation Forest | 0.326 ± 0.031 | 0.072 ± 0.011 | 0.251 ± 0.024 | [0.250, 0.282] | 0.78 / 0.09 | 0.572 |
| Autoencoder | 0.987 ± 0.009 | 0.004 ± 0.003 | 0.030 ± 0.024 | [0.005, 0.005] | 0.06 / 0.24 | 0.015 |

What the PaySim numbers say:

- **Without the give-away, PaySim is a real problem.** XGBoost is best: test PR-AUC 0.525, and 929 of its top 1,000 test alerts are fraud. It still misses more than half of fraud at the validation-chosen threshold.
- **Validation and test PR-AUC are not comparable here.** Test has about 7× the fraud rate of validation (0.42% vs 0.059%, decision D21), and PR-AUC rises with the base rate. Comparisons are made within a split.
- **Account history adds nothing measurable on PaySim (A2 vs A1, B2 vs B1).** B1 → B2 test PR-AUC: XGBoost 0.518 → 0.525, Random Forest 0.518 → 0.506, logistic regression 0.247 → 0.246, all within seed noise. This matches the Phase 1 EDA: origins never repeat, and only 44 fraud-receiving accounts were hit more than once. It is also a warning for Phase 4: PaySim's graph has little to offer, as D12 anticipated.
- **The leakage effect is total.** Adding post-transaction balances to B2 (L1, run on XGBoost, the best B2 model on validation) moves test PR-AUC from 0.525 to **1.000**. A score near 1.0 on PaySim is a sign of leakage or of the drain rule, not of a good model.
- **The anomaly detectors depend on the give-away too.** The autoencoder reaches 0.987 with sender balances (an emptied account is very unusual) and collapses to 0.030 without them. Isolation Forest is weaker but steadier (0.33 → 0.25).
- **The simulator's own rule is nearly useless.** `isFlaggedFraud` raises 13 alerts on test, all fraud, catching 0.3% of it.
- **Drift by regime (D21).** B2 XGBoost test PR-AUC is 0.40 in the high-volume days (378–408) and 0.59 in the low-volume tail (409–743), mostly because the tail's base rate is higher. Day 30 (steps 721–743) contains 272 transactions, all fraud, so every model scores 1.0 there trivially.

### 16.3 Elliptic results (test: steps 35–49, 16,670 labelled nodes, 1,083 illicit, base rate 0.065)

| Model | LF test PR-AUC | **AF val PR-AUC** | **AF test PR-AUC** | AF test 95% CI (seed 0) | AF illicit F1 at val threshold | AF PR-AUC before / after shutdown |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.178 | 0.626 | 0.238 | [0.222, 0.257] | 0.322 | 0.392 / 0.045 |
| Random Forest | 0.777 ± 0.001 | 0.990 ± 0.000 | 0.782 ± 0.003 | [0.757, 0.801] | **0.785 ± 0.005** | 0.909 / 0.039 |
| **XGBoost** | 0.778 ± 0.001 | 0.987 ± 0.002 | **0.790 ± 0.002** | [0.766, 0.810] | 0.735 ± 0.027 | 0.915 / 0.034 |
| Isolation Forest | 0.037 ± 0.000 | 0.097 ± 0.001 | 0.036 ± 0.000 | [0.033, 0.038] | 0.122 | 0.049 / 0.021 |
| Autoencoder | 0.040 ± 0.001 | 0.106 ± 0.001 | 0.043 ± 0.001 | [0.039, 0.045] | 0.122 | 0.061 / 0.019 |

LF = 93 local features; AF = local + 72 neighbour-aggregated features.

What the Elliptic numbers say:

- **Tree ensembles are strong and match the literature.** Random Forest on all features reaches illicit-class F1 0.785, in line with the roughly 0.79 commonly cited for the original Elliptic paper (Weber et al., 2019). Our protocol differs (validation carved from steps 30–34, threshold from validation; D26), so this is a sanity check, not a like-for-like replication.
- **The aggregated features add little for trees** (XGBoost 0.778 → 0.790, Random Forest 0.777 → 0.782) but more for the linear model (0.178 → 0.238). This is the bar a GNN has to clear in Phase 4: the graph's neighbourhood information is already partly in the AF features.
- **The dark-market shutdown breaks every model.** Test PR-AUC is about 0.91 on steps 35–42 and about 0.03–0.04 on steps 43–49, where the base rate is 0.025 (169 illicit among 6,687 labelled nodes): barely better than random. Models trained before the shutdown do not recognise what illicit activity looks like after it.
- **Unsupervised detectors rank illicit transactions *below* random** (ROC-AUC 0.16 for Isolation Forest, 0.29 for the autoencoder): illicit transactions look *more* typical than licit ones in this feature space. The scores are not flipped (D27). With such scores the best validation F1 is "flag everything", which is what the table shows.
- **Validation overstates test performance by a lot** (0.99 → 0.78). Validation (steps 30–34) is close in time to training, while test spans the shutdown.

### 16.4 Ablation summary (test PR-AUC)

| Question | Comparison | Answer |
|---|---|---|
| A1 → A2: does behavioural history help? | PaySim, with sender balances | Cannot tell: every supervised model is at the ceiling (1.000) |
| B1 → B2: does it help without the give-away? | PaySim | No: XGBoost 0.518 → 0.525, RF 0.518 → 0.506 (within noise) |
| L1: how much do post-transaction balances inflate scores? | PaySim XGBoost, B2 → L1 | 0.525 → 1.000 |
| LF → AF: does pre-aggregated neighbour information help? | Elliptic | A little for trees (+0.005 to +0.012), more for the linear model (+0.060) |

### 16.5 What was built

| Module | Responsibility |
|---|---|
| `features/account.py` | 15 account-history features (`before_txn`): destination incoming counts and amounts over 1h/6h/24h/7d and all history, recency, velocity, amount vs the destination's history, origin history. Running totals per account plus as-of joins, so a row at step *s* sees only steps < *s* (same-step rows excluded, D24). 29 s for 6.36M rows. |
| `models/preprocess.py` | Median imputation, missing-value indicators and scaling, fitted on train only |
| `models/baselines.py` | Logistic Regression, Random Forest, XGBoost, Isolation Forest and the autoencoder behind one `fit` / `score` interface; class weights, no SMOTE |
| `eval/metrics.py` | Average precision (matches scikit-learn exactly), fast bootstrap CIs (D28), best-F1 threshold, precision/recall/FPR at a threshold, recall @ FPR, precision @ k |
| `experiments/tabular.py` | One harness for both datasets: feature sets, splits, seeds, validation threshold, subset, regimes, per-period drift, timing, leakage-run selection on validation |
| `experiments/report.py` | Markdown reports and per-period figures built from `experiments/` |
| `configs/models/baselines.yaml`, `elliptic_baselines.yaml` | Fixed hyperparameters (chosen before any run, not tuned), feature sets, seeds |

Run it:

```bash
make features baselines report     # or: .\tasks.ps1 features baselines report
```

PaySim takes about 90 minutes on the laptop above (the autoencoder is most of it); Elliptic takes about 3 minutes.

Tests: 79, all passing. New tests cover hand-checked account features, window edges, same-step exclusion, future-removal and label-flip invariance for account features, metrics against scikit-learn, the bootstrap's distribution, train-only preprocessing, every model's fit/score, feature-set exclusions, the validation-only threshold, leakage-run selection, and an end-to-end Elliptic-shaped run.

### 16.6 What this means for the next phases

- **Elliptic is the primary benchmark for graph models** (D12 confirmed). The bar is XGBoost at test PR-AUC 0.790 with all features, or 0.778 with local features only.
- **PaySim graph work should be judged on the B feature sets**; on the A sets there is nothing left to gain.
- **Every result needs per-period reporting.** On both datasets one averaged number hides the largest effect in the data: the shutdown on Elliptic, and the volume collapse on PaySim.
- **The account-level `is_mule` task moves to Phase 3** (D29).

---

## 17. Phase 3: graphs, A3 and mule detection

Run on 2026-12-02 on the same laptop CPU. Reports: [`reports/graph/paysim_graph.md`](reports/graph/paysim_graph.md), [`reports/graph/elliptic_graph.md`](reports/graph/elliptic_graph.md), [`reports/results/phase3_paysim.md`](reports/results/phase3_paysim.md), [`reports/results/phase3_elliptic.md`](reports/results/phase3_elliptic.md), [`reports/results/phase3_mule.md`](reports/results/phase3_mule.md). Phase 2 runs are read for comparison, not re-run.

### 17.1 What the graphs look like

| | PaySim (accounts, all data) | Elliptic (transactions) |
|---|---|---|
| Nodes / edges | 9,073,900 / 6,362,620 | 203,769 / 234,355 |
| Shape | **97.4% of active accounts sit in star components** (one receiver, many one-off senders); largest component 121 accounts | one connected component per time step (largest 7,880); no stars |
| Repeat or two-way pairs | none: every account pair transacts once, never in both directions; max out-degree 3 | – |
| Communities | Louvain on the 4,422 non-star components returns exactly those components: no structure inside them | 26–106 Louvain communities per step, modularity 0.82–0.94 |
| Label signal in the graph (training period) | fraud destinations have median in-degree 7 vs 1 for all receivers; but only 21 of 3,612 were hit more than once, and 0.05% of their *other* inflows are fraud | **strong homophily**: 55.8% of an illicit node's labelled neighbours are illicit, vs 2.6% for a licit node (illicit–illicit edges 2.7× random) |

PaySim's account graph is a star forest, so graph models can exploit receiver fan-in and little else. Elliptic's graph carries real label signal, but in the *neighbours' labels and features*, which is what message passing uses.

### 17.2 A3: handcrafted graph features (test PR-AUC)

PaySim graph features (8): sender and receiver PageRank, component size and two-hop in/out, each from the graph of earlier days (D31). Elliptic graph features (8): in/out degree, PageRank, component size, two-hop in/out, Louvain community size and the share of a node's edges inside its community, each within its own time step.

| Dataset | Model | Without graph | With graph | Change |
|---|---|---:|---:|---:|
| PaySim (B2 → B3) | Logistic Regression | 0.246 | 0.244 | −0.002 |
| | Random Forest | 0.506 ± 0.005 | 0.374 ± 0.003 | **−0.132** |
| | XGBoost | 0.525 ± 0.015 | 0.523 ± 0.005 | −0.002 |
| PaySim (A2 → A3) | all supervised | ≈1.000 | ≈1.000 | ceiling (D25) |
| Elliptic (LF → LFG) | Logistic Regression | 0.178 | 0.194 | +0.016 |
| | Random Forest | 0.777 ± 0.001 | 0.778 ± 0.002 | +0.001 |
| | XGBoost | 0.778 ± 0.001 | 0.772 ± 0.001 | −0.006 |
| Elliptic (AF → AFG) | Logistic Regression | 0.238 | 0.238 | 0.000 |
| | Random Forest | 0.782 ± 0.003 | 0.785 ± 0.002 | +0.003 |
| | XGBoost | 0.790 ± 0.002 | 0.790 ± 0.002 | 0.000 |

**Handcrafted graph structure adds nothing a tree model can use on either dataset.**

- **PaySim: graph features can hurt, through drift.** Cumulative-graph features grow as the graph fills up (mean receiver PageRank among TRANSFER/CASH_OUT rows is 3.69 in training vs 4.59 in test; component sizes grow too), so thresholds a tree learned early in the month mean something different later. Random Forest loses 0.13 PR-AUC; its validation score drops too (0.180 → 0.146), so validation would have caught this. XGBoost is unaffected.
- **Elliptic: the homophily is not in the shape.** Degree, PageRank and communities do not encode neighbours' labels or features, which is where Elliptic's graph signal lives (17.1). The published aggregated features (AF) already carry some of that, and a GNN learns it directly. This is the bar for Phase 4: XGBoost at test PR-AUC 0.790.

### 17.3 Account-level mule detection (PaySim, D29–D30)

One row per customer account per day it receives money (2.52M account-days); label = received fraud that day. Test: days 16–30, 457,946 account-days, 3,944 mule-days, base rate 0.0086.

| Model | No graph (MB_NOGRAPH) | **+ graph (MB)** | MB precision @ top 1,000 | + drained-sender counts (MA) |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.221 | 0.221 | 0.519 | 0.997 |
| Random Forest | 0.474 ± 0.013 | 0.476 ± 0.013 | 0.765 | 1.000 |
| XGBoost | **0.538 ± 0.007** | 0.515 ± 0.014 | 0.912 | 0.997 |

- **Mule accounts can be found from what they receive.** XGBoost reaches test PR-AUC 0.54, and 91% of its top 1,000 test alerts are real mule-days, without any sender-balance information.
- **Graph position does not help here either** (0.538 → 0.515 for XGBoost, the same drift mechanism as B3).
- **The drain give-away carries over** (MA ≈ 1.0): counting how many of today's senders were emptied identifies mules almost perfectly. MB is the meaningful result.

### 17.4 What was built

| Module | Responsibility |
|---|---|
| `graph/build.py` | Accounts → nodes, transactions → directed edges (PaySim); transactions and payment flows (Elliptic); CSR adjacency |
| `graph/snapshots.py` | Lagged cumulative graphs (all earlier days) and per-period slices |
| `graph/metrics.py` | Degrees, PageRank over active nodes only, weakly connected component size, two-hop in/out |
| `graph/communities.py` | Seeded Louvain (NetworkX) on bounded graphs; community sizes |
| `graph/report.py` | Graph statistics: components, stars, reciprocity, fraud concentration (training period), homophily (training steps), Louvain per step |
| `features/graph.py` | 8 registered PaySim graph features (`before_txn`, day-lagged) and 8 Elliptic per-step graph features |
| `tasks/mule.py` | Account-day mule dataset: today's flows, history read before today's first inflow, lagged graph position, and a separate `mx_` prefix for the drain give-away |
| `configs/models/graph_paysim.yaml`, `graph_elliptic.yaml`, `mule_paysim.yaml` | A3 and mule experiments; reports pull Phase 2 runs for comparison |

Run it:

```bash
make phase3        # or: .\tasks.ps1 phase3
```

PaySim graph features take about 9 minutes; the A3 and mule runs about 40 minutes; Elliptic about 2 minutes.

Tests: 94, all passing. New tests cover degrees, two-hop and components on hand-built graphs; PageRank unchanged by accounts that only appear later; seeded Louvain on two cliques; graph features unchanged when later days *or later rows of the same day* are removed, and when labels flip; Elliptic features staying within their time step; the mule label, aggregates, history read before today, the day split, no dependence on later days or on labels; and a guard that the smoke run never modifies real `data/` or `reports/` files (D33).

### 17.5 What this means for Phase 4

- **Elliptic is the GNN benchmark** (D12, now with evidence): its graph carries label homophily that handcrafted structure cannot capture but message passing can. Target: beat XGBoost's 0.790 test PR-AUC (all features) or 0.778 (local features only), especially before the shutdown (steps 35–42), where trees reach about 0.91.
- **PaySim GNNs should be evaluated on the B feature sets**, and the expected gain is small: the graph is a star forest whose only real structure is receiver fan-in, which account features already count.
- **Cumulative graph features drift.** Any PaySim graph input should be normalised per snapshot or used as within-window quantities, or validation will show the same drop as B3.

---

## 18. Phase 4: graph neural networks, and the paper

Run on 2026-12-02 on the same laptop CPU. Reports: [`reports/results/phase4_elliptic.md`](reports/results/phase4_elliptic.md), [`reports/results/phase4_paysim.md`](reports/results/phase4_paysim.md). Tabular runs from Phases 2–3 are read for comparison.

### 18.1 Elliptic: GCN, GraphSAGE, GAT (D34)

| Model | LF test PR-AUC | AF val PR-AUC | **AF test PR-AUC** | AF illicit F1 | AF steps 35–42 / 43–49 |
|---|---:|---:|---:|---:|---:|
| XGBoost (Phase 2) | 0.778 ± 0.001 | 0.987 ± 0.002 | **0.790 ± 0.002** | 0.735 | 0.915 / 0.034 |
| Random Forest (Phase 2) | 0.777 ± 0.001 | 0.990 ± 0.000 | 0.782 ± 0.003 | 0.785 | 0.909 / 0.039 |
| GraphSAGE | 0.437 ± 0.007 | 0.944 ± 0.005 | 0.570 ± 0.008 | 0.571 | 0.738 / 0.029 |
| GAT | 0.507 ± 0.028 | 0.886 ± 0.009 | 0.527 ± 0.032 | 0.412 | 0.678 / 0.035 |
| GCN | 0.287 ± 0.051 | 0.804 ± 0.053 | 0.336 ± 0.052 | 0.409 | 0.504 / 0.033 |

The GNNs are well below the tree ensembles despite the strong label homophily measured in Phase 3, and their gap to the trees grows from validation to test, so message passing generalises less well across the drift into the test period. GraphSAGE, which keeps a separate weight for a node's own features, is the best GNN; GCN, which averages them into the neighbourhood, is the worst. Every model collapses after the dark-market shutdown.

### 18.2 PaySim: temporal-neighbourhood edge GNNs (D35, D37)

| Model | B1 val | **B1 test** | B2 val | **B2 test** | Seeds (B1 / B2) |
|---|---:|---:|---:|---:|---|
| XGBoost (Phase 2) | 0.314 ± 0.054 | 0.518 ± 0.020 | 0.325 ± 0.039 | 0.525 ± 0.015 | 3 / 3 |
| Edge-SAGE | 0.308 ± 0.003 | **0.564 ± 0.008** | 0.255 | 0.512 | 3 / 1 |
| Edge-GAT | 0.308 ± 0.012 | **0.566 ± 0.002** | 0.257 | 0.503 | 2 / 1 |

- **With transaction features only (A4 = B1), both GNNs beat every tabular model on test** (+0.04 over XGBoost), consistently across seeds (Edge-SAGE 0.557–0.572; XGBoost's best single seed 0.542). The learned aggregate of a receiver's recent inflows does a little better than the hand-written rolling features.
- **Validation does not confirm it** (0.308 vs 0.325 for XGBoost B2), so validation-based model selection would still pick XGBoost, and at the validation threshold the GNN recalls less fraud (0.34 vs 0.43).
- **Adding the hand-written history to the GNN (A5 = B2) makes it worse** (0.512 / 0.503, single seeds): the two views of the same neighbourhood compete rather than combine.
- **Attention adds nothing over the mean.**

### 18.3 The paper

A research paper written from these results is generated by `scripts/build_paper.py` (D36): [`paper/site/index.html`](paper/site/index.html) and [`paper/site/fraulice_paper.pdf`](paper/site/fraulice_paper.pdf) (9 A4 pages). The text lives in [`paper/paper_template.html`](paper/paper_template.html); every table and every in-text result is filled from `experiments/` and `reports/`, and the PDF is printed from the same HTML with headless Edge/Chrome. `paper/site/` is a self-contained static folder (page, PDF, figures) that can be uploaded to any static host as-is.

```bash
python scripts/build_paper.py          # rebuild after any rerun
```

### 18.4 What was built

| Module | Responsibility |
|---|---|
| `models/gnn.py` | GCN, GraphSAGE, GAT (PyTorch Geometric), full-batch training with weighted loss and early stopping on validation PR-AUC |
| `models/temporal_edge.py` | Recent-neighbour lookup (strictly earlier steps), the edge-level temporal model (mean or transaction-queried attention), training and scoring |
| `experiments/gnn.py` | Elliptic and PaySim GNN runners writing the same `metrics.json` as the tabular harness |
| `scripts/run_gnn.py`, `configs/models/gnn_*.yaml` | Runs; `--sets`, `--seeds`, `--only` for partial reruns |
| `scripts/build_paper.py`, `paper/` | The paper |

Tests: 102, all passing. New tests cover the neighbour lookup (strictly earlier, most recent first, padding), that no PaySim neighbour is ever from the same or a later step, that scrambling future transactions leaves every earlier edge score unchanged, that changing test-period Elliptic nodes leaves training-period scores unchanged (for each of GCN, GraphSAGE and GAT), and both runners end to end.

---

*Fraulice is an academic project. It uses public, synthetic or anonymised data and makes no claims about the performance of any real-world fraud system.*
