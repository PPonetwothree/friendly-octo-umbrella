"""Graph statistics reports -> reports/graph/{paysim,elliptic}_graph.md (+ JSON)."""
import json

import polars as pl
from _common import parser

from fraulice.graph.build import elliptic_graph, paysim_graph
from fraulice.graph.report import (elliptic_graph_stats, paysim_graph_stats, to_markdown_elliptic,
                                   to_markdown_paysim)
from fraulice.utils.config import load_config, resolve
from fraulice.utils.io import ensure_dir, write_json
from fraulice.utils.logging import get_logger

log = get_logger("graph_report")


def main() -> None:
    p = parser(__doc__, "configs/data/paysim.yaml")
    p.add_argument("--elliptic-config", default="configs/data/elliptic.yaml")
    p.add_argument("--out", default="reports/graph")
    args = p.parse_args()
    out = ensure_dir(resolve(args.out))

    cfg = load_config(args.config)
    clean = pl.read_parquet(resolve(cfg["interim_file"]))
    s = paysim_graph_stats(paysim_graph(clean), cfg["split"]["train_end_step"])
    write_json(s, out / "paysim_graph.json")
    (out / "paysim_graph.md").write_text(to_markdown_paysim(s), encoding="utf-8")
    log.info("PaySim graph report written")

    ecfg = load_config(args.elliptic_config)
    nodes = pl.read_parquet(resolve(ecfg["interim_nodes"]))
    edges = pl.read_parquet(resolve(ecfg["interim_edges"]))
    lv = json.loads(resolve(ecfg["graph_features"]).with_name(
        "elliptic_louvain_by_step.json").read_text())
    es = elliptic_graph_stats(nodes, elliptic_graph(nodes, edges), lv,
                              ecfg["split"]["train_end_step"])
    write_json(es, out / "elliptic_graph.json")
    (out / "elliptic_graph.md").write_text(to_markdown_elliptic(es), encoding="utf-8")
    log.info("Elliptic graph report written")


if __name__ == "__main__":
    main()
