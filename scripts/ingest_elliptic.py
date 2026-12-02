"""Raw Elliptic CSVs -> verified, validated, tidied Parquet + report + structural EDA."""
from _common import parser

from fraulice.data.download import register_or_verify
from fraulice.data.elliptic import load_elliptic, tidy_elliptic, validate_elliptic
from fraulice.data.validate import raise_on_errors, write_report
from fraulice.eda.elliptic import run_elliptic_eda
from fraulice.utils.config import load_config, resolve
from fraulice.utils.io import ensure_dir
from fraulice.utils.logging import get_logger

log = get_logger("ingest_elliptic")


def main() -> None:
    args = parser(__doc__, "configs/data/elliptic.yaml").parse_args()
    cfg = load_config(args.config)
    raw_dir = resolve(cfg["raw_dir"])
    for f in cfg["files"].values():
        if not (raw_dir / f).exists():
            raise SystemExit(f"{raw_dir / f} not found. Run `make download` or place it manually.")
        register_or_verify(raw_dir / f, resolve(cfg["manifest"]), key="elliptic/" + f)

    tables = load_elliptic(raw_dir, cfg["files"])
    checks = validate_elliptic(tables)
    write_report(checks, resolve(cfg["quality_report_dir"]) / "elliptic.md",
                 "Elliptic data-quality report", str(raw_dir.name))
    raise_on_errors(checks)

    tables = tidy_elliptic(tables)
    ensure_dir(resolve(cfg["interim_nodes"]).parent)
    tables.nodes.write_parquet(resolve(cfg["interim_nodes"]))
    tables.edges.write_parquet(resolve(cfg["interim_edges"]))
    run_elliptic_eda(tables, resolve(cfg["eda_dir"]), cfg["split"])
    log.info("Elliptic ingested: %s nodes, %s edges", tables.nodes.height, tables.edges.height)


if __name__ == "__main__":
    main()
