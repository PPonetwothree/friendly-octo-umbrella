"""Phase 4 GNN runs.

Elliptic: python scripts/run_gnn.py --config configs/models/gnn_elliptic.yaml
PaySim:   python scripts/run_gnn.py --config configs/models/gnn_paysim.yaml
"""
import time

import polars as pl
from _common import parser

from fraulice.data.split import SplitSpec, split_expr
from fraulice.experiments.gnn import run_elliptic, run_paysim
from fraulice.experiments.tabular import load_paysim_features
from fraulice.utils.config import load_config, resolve
from fraulice.utils.logging import get_logger

log = get_logger("run_gnn")


def main() -> None:
    p = parser(__doc__, "configs/models/gnn_elliptic.yaml")
    p.add_argument("--only", nargs="*", help="restrict to these model names")
    p.add_argument("--seeds", nargs="*", type=int, help="override seeds")
    p.add_argument("--sets", nargs="*", help="restrict to these feature sets")
    args = p.parse_args()
    cfg = load_config(args.config)
    if args.only:
        cfg["models"] = {m: cfg["models"][m] for m in args.only}
    if args.seeds:
        cfg["seeds"] = args.seeds
    if args.sets:
        cfg["ablation_runs"] = args.sets
    data_cfg = load_config(resolve(cfg["data_config"]))
    out = resolve(cfg["output_dir"])
    t0 = time.perf_counter()
    if cfg["dataset"]["name"] == "elliptic":
        sp = data_cfg["split"]
        nodes = pl.read_parquet(resolve(data_cfg["interim_nodes"])).with_columns(
            split_expr(SplitSpec(sp["train_end_step"], sp["val_end_step"], 0), "time_step"))
        summary = run_elliptic(nodes, pl.read_parquet(resolve(data_cfg["interim_edges"])), cfg, out)
    else:
        f = data_cfg["features"]
        df = load_paysim_features(resolve(f["output"]), resolve(f["account_output"]))
        summary = run_paysim(df, cfg, out)
    log.info("Finished %d runs in %.1f min", len(summary["runs"]), (time.perf_counter() - t0) / 60)


if __name__ == "__main__":
    main()
