"""Propose chronological split boundaries, or apply the frozen ones from the config.

* If train_end_step / val_end_step are null in the config: write a proposal to
  reports/splits/ and stop. A human reviews it and copies the values into the config.
* If they are set: apply them, check the splits are disjoint and ordered, and write
  data/processed/splits.json.
"""
import polars as pl
from _common import parser

from fraulice.data.split import SplitSpec, assign_split, check_disjoint, propose_split, split_stats
from fraulice.utils.config import load_config, resolve
from fraulice.utils.io import write_json
from fraulice.utils.logging import get_logger

log = get_logger("split_paysim")


def main() -> None:
    args = parser(__doc__, "configs/data/paysim.yaml").parse_args()
    cfg = load_config(args.config)
    sc = cfg["split"]
    clean = pl.read_parquet(resolve(cfg["interim_file"]), columns=["step", "isFraud"])

    if sc["train_end_step"] is None or sc["val_end_step"] is None:
        pc = sc["propose"]
        _, diag = propose_split(clean, pc["train_frac"], pc["val_frac"], sc["gap_steps"],
                                pc["min_fraud_per_split"])
        path = resolve(sc["report_dir"]) / "paysim_proposal.json"
        write_json(diag, path)
        log.info("No frozen boundaries yet. Proposal written to %s", path)
        log.info("Proposed: %s | meets minimum fraud per split: %s", diag["spec"], diag["meets_minimum"])
        log.info("Review it, then set train_end_step and val_end_step in %s", args.config)
        return

    spec = SplitSpec(sc["train_end_step"], sc["val_end_step"], sc["gap_steps"])
    df = assign_split(clean, spec)
    check_disjoint(df)
    write_json({"spec": spec.as_dict(), "stats": split_stats(df)}, resolve(sc["output"]))
    log.info("Frozen split applied: %s", split_stats(df))


if __name__ == "__main__":
    main()
