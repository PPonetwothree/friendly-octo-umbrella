"""Download PaySim and/or Elliptic from Kaggle, then register hashes in the manifest."""
from _common import parser

from fraulice.data.download import kaggle_download, register_or_verify
from fraulice.utils.config import load_config, resolve


def main() -> None:
    p = parser(__doc__, "configs/data/paysim.yaml")
    p.add_argument("--dataset", choices=["paysim", "elliptic", "all"], default="all")
    args = p.parse_args()

    if args.dataset in ("paysim", "all"):
        cfg = load_config("configs/data/paysim.yaml")
        raw = resolve(cfg["raw_file"])
        if not raw.exists():
            kaggle_download(cfg["kaggle_slug"], raw.parent)
        register_or_verify(raw, resolve(cfg["manifest"]), key="paysim/" + raw.name)

    if args.dataset in ("elliptic", "all"):
        cfg = load_config("configs/data/elliptic.yaml")
        raw_dir = resolve(cfg["raw_dir"])
        if not (raw_dir / cfg["files"]["features"]).exists():
            kaggle_download(cfg["kaggle_slug"], raw_dir.parent)
        for f in cfg["files"].values():
            register_or_verify(raw_dir / f, resolve(cfg["manifest"]), key="elliptic/" + f)


if __name__ == "__main__":
    main()
