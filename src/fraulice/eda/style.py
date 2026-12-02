"""Figure style shared by every report plot.

Colours are the same traditional Japanese tokens as the dashboard (README 10.2), so a
figure in a report and a chart in the app read as one system. Report figures use the
light variant (Kinari paper, Sumi ink) because they are printed and embedded in
Markdown far more often than viewed on a dark screen.

Akane red means fraud and nothing else.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

TOKENS = {
    "sumi": "#1B1B1B",
    "keshizumi": "#2A2A2A",
    "nibi": "#4E4F4F",
    "kaihaku": "#A9A59C",
    "kinari": "#F3EEE2",
    "akane": "#B7282E",   # fraud only
    "ai": "#2E4B71",      # neutral / legitimate series
    "matsuba": "#42602D",
    "yamabuki": "#D69A2D",
}
FRAUD = TOKENS["akane"]
LEGIT = TOKENS["ai"]
NEUTRAL = TOKENS["nibi"]

_PREFERRED_FONTS = ["Zen Kaku Gothic New", "IBM Plex Sans", "DejaVu Sans"]


def _available_font() -> str:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return next((f for f in _PREFERRED_FONTS if f in installed), "sans-serif")


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": TOKENS["kinari"],
            "axes.facecolor": TOKENS["kinari"],
            "savefig.facecolor": TOKENS["kinari"],
            "axes.edgecolor": TOKENS["kaihaku"],
            "axes.labelcolor": TOKENS["sumi"],
            "axes.titlecolor": TOKENS["sumi"],
            "axes.titleweight": "regular",
            "axes.titlesize": 12,
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": TOKENS["kaihaku"],
            "grid.alpha": 0.35,
            "grid.linewidth": 0.6,
            "xtick.color": TOKENS["nibi"],
            "ytick.color": TOKENS["nibi"],
            "text.color": TOKENS["sumi"],
            "font.family": _available_font(),
            "font.size": 10,
            "legend.frameon": False,
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )
