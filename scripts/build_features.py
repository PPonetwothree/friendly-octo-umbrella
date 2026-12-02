"""Cleaned PaySim + frozen split -> transaction-level and account-history feature tables."""
import time

import polars as pl
from _common import parser

from fraulice.data.split import SplitSpec, assign_split
from fraulice.features import registry
from fraulice.features.account import build_account_features
from fraulice.features.transaction import build_transaction_features
from fraulice.utils.config import load_config, resolve
from fraulice.utils.io import write_json
from fraulice.utils.logging import get_logger

log = get_logger("build_features")


def main() -> None:
    args = parser(__doc__, "configs/data/paysim.yaml").parse_args()
    cfg = load_config(args.config)
    sc = cfg["split"]
    if sc["train_end_step"] is None:
        raise SystemExit("Split boundaries are not frozen yet. Run `make split` and update the config.")
    clean = pl.read_parquet(resolve(cfg["interim_file"]))
    clean = assign_split(clean, SplitSpec(sc["train_end_step"], sc["val_end_step"], sc["gap_steps"]))

    t0 = time.perf_counter()
    feats = build_transaction_features(clean)
    out = resolve(cfg["features"]["output"])
    feats.write_parquet(out)
    log.info("Wrote %s (%s rows, %s columns) in %.1fs", out, f"{feats.height:,}", feats.width,
             time.perf_counter() - t0)

    t0 = time.perf_counter()
    acct = build_account_features(clean)
    acct_out = resolve(cfg["features"].get("account_output",
                                           out.with_name("features_account.parquet")))
    acct.write_parquet(acct_out)
    log.info("Wrote %s (%s rows, %s columns) in %.1fs", acct_out, f"{acct.height:,}", acct.width,
             time.perf_counter() - t0)

    catalog = {n: vars(f) for n, f in registry.all_features().items()}
    write_json({"default_feature_set": registry.default_feature_set(), "features": catalog},
               out.with_name("feature_catalog.json"))


if __name__ == "__main__":
    main()
