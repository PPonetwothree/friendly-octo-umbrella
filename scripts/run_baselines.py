"""Run Phase 2 baselines for one dataset (README 9.3).

PaySim:   python scripts/run_baselines.py                      (A1, A2, B1, B2, L1)
Elliptic: python scripts/run_baselines.py --config configs/models/elliptic_baselines.yaml
Phase 3:  --config configs/models/graph_paysim.yaml  /  configs/models/graph_elliptic.yaml
"""
import time

import polars as pl
from _common import parser

from fraulice.experiments.tabular import load_elliptic_labelled, load_paysim_features, run_all
from fraulice.utils.config import load_config, resolve
from fraulice.utils.logging import get_logger

log = get_logger("run_baselines")


def main() -> None:
    p = parser(__doc__, "configs/models/baselines.yaml")
    p.add_argument("--only", nargs="*", help="restrict to these model names (for quick checks)")
    args = p.parse_args()
    cfg = load_config(args.config)
    data_cfg = load_config(resolve(cfg["data_config"]))
    if args.only:
        cfg["models"] = {m: cfg["models"][m] for m in args.only}

    name = cfg["dataset"]["name"]
    if name == "paysim":
        if data_cfg["split"]["train_end_step"] is None:
            raise SystemExit("PaySim split is not frozen. Finish Phase 1 first.")
        feats = data_cfg["features"]
        graph = resolve(feats["graph_output"]) if cfg.get("use_graph_features") else None
        df = load_paysim_features(resolve(feats["output"]), resolve(feats["account_output"]), graph)
    elif name == "elliptic":
        sp = data_cfg["split"]
        graph = resolve(data_cfg["graph_features"]) if cfg.get("use_graph_features") else None
        df = load_elliptic_labelled(resolve(data_cfg["interim_nodes"]),
                                    sp["train_end_step"], sp["val_end_step"], graph)
    elif name == "paysim_mule":
        df = pl.read_parquet(resolve(data_cfg["mule"]["output"]))
    else:
        raise SystemExit(f"Unknown dataset {name!r}")

    t0 = time.perf_counter()
    summary = run_all(df, cfg, resolve(cfg["output_dir"]))
    log.info("Finished %d runs in %.1f min", len(summary["runs"]), (time.perf_counter() - t0) / 60)


if __name__ == "__main__":
    main()
