"""experiments/phase2/<dataset>/ -> reports/results/phase2_<dataset>.md (+ figures).

PaySim:   python scripts/report_baselines.py
Elliptic: python scripts/report_baselines.py --config configs/models/elliptic_baselines.yaml
"""
from _common import parser

from fraulice.experiments.report import build_report
from fraulice.utils.config import load_config, resolve
from fraulice.utils.logging import get_logger

log = get_logger("report_baselines")


def main() -> None:
    args = parser(__doc__, "configs/models/baselines.yaml").parse_args()
    cfg = load_config(args.config)
    out = build_report(resolve(cfg["output_dir"]), resolve(cfg["report_dir"]), cfg,
                       [resolve(d) for d in cfg.get("compare_dirs", [])])
    log.info("Report written to %s", out)


if __name__ == "__main__":
    main()
