PY ?= python3
.PHONY: install download ingest eda split features elliptic phase1 baselines report phase2 graph mule graph-report phase3 phase4 test smoke

install:            ## install the package and Phase 1 dependencies
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .
	$(PY) -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu

download:           ## fetch PaySim and Elliptic from Kaggle (needs ~/.kaggle/kaggle.json)
	$(PY) scripts/download.py --dataset all

ingest:             ## validate + clean PaySim -> data/interim/paysim.parquet
	$(PY) scripts/ingest_paysim.py

eda:                ## EDA report + figures -> reports/eda/paysim/
	$(PY) scripts/eda_paysim.py

split:              ## propose split boundaries (or apply frozen ones) -> data/processed/splits.json
	$(PY) scripts/split_paysim.py

features:           ## transaction-level features -> data/processed/features_txn.parquet
	$(PY) scripts/build_features.py

elliptic:           ## validate + clean + EDA for Elliptic
	$(PY) scripts/ingest_elliptic.py

phase1: ingest eda split features elliptic

baselines:          ## Phase 2 runs: PaySim (A1, A2, B1, B2, L1) and Elliptic (LF, AF) -> experiments/phase2/
	$(PY) scripts/run_baselines.py
	$(PY) scripts/run_baselines.py --config configs/models/elliptic_baselines.yaml

report:             ## experiments/phase2 -> reports/results/phase2_{paysim,elliptic}.md
	$(PY) scripts/report_baselines.py
	$(PY) scripts/report_baselines.py --config configs/models/elliptic_baselines.yaml

phase2: features baselines report

graph:              ## Phase 3 graph features (PaySim day-lagged, Elliptic per step)
	$(PY) scripts/build_graph_features.py

mule:               ## account-day mule dataset
	$(PY) scripts/build_mule.py

graph-report:       ## graph statistics -> reports/graph/
	$(PY) scripts/graph_report.py

phase3: graph mule graph-report  ## + A3 and mule runs and their reports
	$(PY) scripts/run_baselines.py --config configs/models/graph_paysim.yaml
	$(PY) scripts/run_baselines.py --config configs/models/graph_elliptic.yaml
	$(PY) scripts/run_baselines.py --config configs/models/mule_paysim.yaml
	$(PY) scripts/report_baselines.py --config configs/models/graph_paysim.yaml
	$(PY) scripts/report_baselines.py --config configs/models/graph_elliptic.yaml
	$(PY) scripts/report_baselines.py --config configs/models/mule_paysim.yaml

phase4:             ## GNNs: Elliptic GCN/GraphSAGE/GAT, PaySim temporal edge models + reports
	$(PY) scripts/run_gnn.py --config configs/models/gnn_elliptic.yaml
	$(PY) scripts/run_gnn.py --config configs/models/gnn_paysim.yaml
	$(PY) scripts/report_baselines.py --config configs/models/gnn_elliptic.yaml
	$(PY) scripts/report_baselines.py --config configs/models/gnn_paysim.yaml

test:
	$(PY) -m pytest

smoke:              ## run the whole Phase 1 pipeline on a small synthetic sample (not real data)
	$(PY) scripts/smoke_test.py
