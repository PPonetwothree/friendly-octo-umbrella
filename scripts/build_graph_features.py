"""Phase 3 graph features: PaySim (day-lagged, per transaction) and Elliptic (per time step)."""
import time

import polars as pl
from _common import parser

from fraulice.features.graph import build_elliptic_graph_features, build_paysim_graph_features
from fraulice.utils.config import load_config, resolve
from fraulice.utils.io import write_json
from fraulice.utils.logging import get_logger

log = get_logger("build_graph_features")


def main() -> None:
    p = parser(__doc__, "configs/data/paysim.yaml")
    p.add_argument("--elliptic-config", default="configs/data/elliptic.yaml")
    p.add_argument("--dataset", choices=["paysim", "elliptic", "all"], default="all")
    args = p.parse_args()

    if args.dataset in ("paysim", "all"):
        cfg = load_config(args.config)
        t0 = time.perf_counter()
        clean = pl.read_parquet(resolve(cfg["interim_file"]))
        feats = build_paysim_graph_features(clean)
        out = resolve(cfg["features"]["graph_output"])
        feats.write_parquet(out)
        log.info("PaySim graph features: %s rows, %s columns -> %s (%.1fs)", f"{feats.height:,}",
                 feats.width, out, time.perf_counter() - t0)

    if args.dataset in ("elliptic", "all"):
        cfg = load_config(args.elliptic_config)
        t0 = time.perf_counter()
        nodes = pl.read_parquet(resolve(cfg["interim_nodes"]))
        edges = pl.read_parquet(resolve(cfg["interim_edges"]))
        feats, stats = build_elliptic_graph_features(nodes, edges)
        out = resolve(cfg["graph_features"])
        feats.write_parquet(out)
        write_json(stats, out.with_name("elliptic_louvain_by_step.json"))
        log.info("Elliptic graph features: %s rows -> %s (%.1fs)", f"{feats.height:,}", out,
                 time.perf_counter() - t0)


if __name__ == "__main__":
    main()
