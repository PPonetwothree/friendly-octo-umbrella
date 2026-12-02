"""Cleaned PaySim -> EDA report (Markdown, JSON, figures)."""
import polars as pl
from _common import parser

from fraulice.eda.paysim import run_eda
from fraulice.utils.config import load_config, resolve
from fraulice.utils.io import read_json
from fraulice.utils.logging import get_logger

log = get_logger("eda_paysim")


def main() -> None:
    args = parser(__doc__, "configs/data/paysim.yaml").parse_args()
    cfg = load_config(args.config)
    src = resolve(cfg["interim_file"])
    clean = pl.read_parquet(src)
    cleaning = resolve(cfg["quality_report_dir"]) / "paysim_cleaning.json"
    source = src.name
    if cleaning.exists():
        source += f" (raw sha256 {read_json(cleaning)['source_sha256'][:16]}…)"
    run_eda(clean, resolve(cfg["eda_dir"]), source, cfg["split"]["propose"])
    log.info("EDA written to %s", resolve(cfg["eda_dir"]))


if __name__ == "__main__":
    main()
