"""Account-day mule dataset (Phase 3, D29-D30) -> data/processed/mule_account_days.parquet."""
import polars as pl
from _common import parser

from fraulice.tasks.mule import build_mule_dataset
from fraulice.utils.config import load_config, resolve
from fraulice.utils.io import write_json
from fraulice.utils.logging import get_logger

log = get_logger("build_mule")


def main() -> None:
    cfg = load_config(parser(__doc__, "configs/data/paysim.yaml").parse_args().config)
    f, m = cfg["features"], cfg["mule"]
    clean = pl.read_parquet(resolve(cfg["interim_file"]))
    ds = build_mule_dataset(clean, pl.read_parquet(resolve(f["account_output"])),
                            pl.read_parquet(resolve(f["graph_output"])),
                            m["train_last_day"], m["val_last_day"])
    out = resolve(m["output"])
    ds.write_parquet(out)
    stats = (ds.group_by("split").agg(rows=pl.len(), positives=pl.col("is_mule").sum(),
                                      first_day=pl.col("day").min(), last_day=pl.col("day").max())
             .sort("first_day").to_dicts())
    write_json({"splits": stats, "columns": ds.columns}, out.with_name("mule_account_days.json"))
    for s in stats:
        log.info("%s: days %d-%d, %s account-days, %s mule", s["split"], s["first_day"],
                 s["last_day"], f"{s['rows']:,}", f"{s['positives']:,}")


if __name__ == "__main__":
    main()
