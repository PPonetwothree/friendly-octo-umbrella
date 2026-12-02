"""Raw PaySim CSV -> verified, validated, cleaned Parquet + data-quality report."""
from _common import parser

from fraulice.data.clean import clean_paysim
from fraulice.data.download import register_or_verify
from fraulice.data.schema import load_paysim_csv
from fraulice.data.validate import raise_on_errors, validate_paysim, write_report
from fraulice.utils.config import load_config, resolve
from fraulice.utils.io import ensure_dir, write_json
from fraulice.utils.logging import get_logger

log = get_logger("ingest_paysim")


def main() -> None:
    args = parser(__doc__, "configs/data/paysim.yaml").parse_args()
    cfg = load_config(args.config)
    raw = resolve(cfg["raw_file"])
    if not raw.exists():
        raise SystemExit(f"{raw} not found. Run `make download` or place the CSV there manually.")

    digest = register_or_verify(raw, resolve(cfg["manifest"]), key="paysim/" + raw.name)
    df = load_paysim_csv(raw)
    log.info("Loaded %s rows", f"{df.height:,}")

    checks = validate_paysim(df)
    qdir = resolve(cfg["quality_report_dir"])
    write_report(checks, qdir / "paysim.md", "PaySim data-quality report",
                 f"{raw.name} (sha256 {digest[:16]}…)")
    raise_on_errors(checks)

    clean, report = clean_paysim(df)
    out = resolve(cfg["interim_file"])
    ensure_dir(out.parent)
    clean.write_parquet(out)
    write_json({"source_sha256": digest, **report.as_dict()}, qdir / "paysim_cleaning.json")
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()
