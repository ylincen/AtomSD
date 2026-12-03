"""Make the 1200x630 link-preview image (docs/preview.png) from the demo's own data.

It shows the page's opening view: Toxicity, alpha = 50, the default fold, AtomSD vs SyFlow in the default
feature pair, with each subgroup's members, rule boxes and held-out KL.

    python demo/make_preview.py
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA = REPO_ROOT / "docs" / "data" / "toxicity.json"
OUT = REPO_ROOT / "docs" / "preview.png"

PAGE, SURFACE, INK, INK2, GRID, BG_POINT = "#fbfbfa", "#ffffff", "#191919", "#666666", "#e7e7e7", "#cfcfcf"
COLORS = {"AtomSD": "#257de0", "SyFlow": "#ee7fac"}
ALPHA, COMPARE = 50, "SyFlow"


def edge(hex_color: str, k: float = 0.62) -> tuple[float, float, float]:
    n = int(hex_color[1:], 16)
    return tuple(((n >> s) & 255) * k / 255 for s in (16, 8, 0))


def members(b64: str, n: int) -> np.ndarray:
    raw = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    return np.unpackbits(raw, bitorder="little")[:n].astype(bool)


def main() -> None:
    d = json.loads(DATA.read_text())
    X, n, fold = np.asarray(d["X"], dtype=float), d["n"], d["folds"][str(d["default_fold"])]
    ai = d["alphas"].index(ALPHA)
    test = np.asarray(d["test_fold"]) == d["default_fold"]

    def sub_of(m):
        c = fold["choice"][m][ai]
        return fold["subgroups"][m][c] if c >= 0 else None

    # Default pair, as the page picks it: the two features most constrained by AtomSD's boxes.
    atomsd = sub_of("AtomSD")
    counts = [sum(1 for b in atomsd["boxes"] if b["box"][j][0] is not None or b["box"][j][1] is not None)
              for j in range(len(d["features"]))]
    fx, fy = sorted(sorted(range(len(counts)), key=lambda j: (-counts[j], j))[:2])
    lo, hi = X.min(axis=0), X.max(axis=0)
    pad = (hi - lo) * 0.04
    xr, yr = (lo[fx] - pad[fx], hi[fx] + pad[fx]), (lo[fy] - pad[fy], hi[fy] + pad[fy])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig = plt.figure(figsize=(12, 6.3), dpi=100, facecolor=PAGE)

    # Left: text block
    fig.text(0.055, 0.84, "NeurIPS 2026 Spotlight", family="DejaVu Sans Mono", fontsize=13, color=INK2)
    fig.text(0.055, 0.61, "Optimal Subgroup\nDiscovery at Every\nSupport Threshold", fontsize=31,
             fontweight="bold", color=INK, linespacing=1.12, va="bottom")
    fig.text(0.055, 0.45, "AtomSD vs. baselines at any minimum\nsupport α: an interactive demo",
             fontsize=15, color=INK, linespacing=1.35, va="top")
    fig.text(0.055, 0.12, "ylincen.github.io/AtomSD", family="DejaVu Sans Mono", fontsize=14, color=COLORS["AtomSD"])

    # Right: two panels, AtomSD vs the compared baseline
    for k, m in enumerate(["AtomSD", COMPARE]):
        ax = fig.add_axes([0.47 + k * 0.265, 0.17, 0.24, 0.58], facecolor=SURFACE)
        sub = sub_of(m)
        mem = members(sub["members"], n) if sub else np.zeros(n, bool)
        bg = ~mem
        ax.scatter(X[bg & ~test, fx], X[bg & ~test, fy], s=7, c=BG_POINT, linewidths=0)
        ax.scatter(X[bg & test, fx], X[bg & test, fy], s=9, facecolors="none", edgecolors=BG_POINT, linewidths=0.8)
        col, ed = COLORS[m], edge(COLORS[m])
        ax.scatter(X[mem & ~test, fx], X[mem & ~test, fy], s=20, c=col, edgecolors=[ed], linewidths=0.7, zorder=3)
        ax.scatter(X[mem & test, fx], X[mem & test, fy], s=22, facecolors="none", edgecolors=[ed], linewidths=1.2, zorder=3)
        for b in (sub["boxes"] if sub else []):
            (x0, x1), (y0, y1) = b["box"][fx], b["box"][fy]
            x0, x1 = x0 if x0 is not None else xr[0], x1 if x1 is not None else xr[1]
            y0, y1 = y0 if y0 is not None else yr[0], y1 if y1 is not None else yr[1]
            ls = "--" if b["kind"] == "partial" else "-"
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=col, alpha=0.09, zorder=1))
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=ed, linewidth=1.6,
                                   linestyle=ls, zorder=4))
        ax.set_xlim(*xr); ax.set_ylim(*yr)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.set_xlabel(d["features"][fx], color=INK2, fontsize=11)
        if k == 0:
            ax.set_ylabel(d["features"][fy], color=INK2, fontsize=11)
        kl = sub["KL_test"] if sub else 0.0
        ax.set_title(m, loc="left", fontsize=15, fontweight="bold", color=INK, pad=30)
        ax.text(0, 1.035, f"held-out KL {kl:.3f}", transform=ax.transAxes, family="DejaVu Sans Mono",
                fontsize=12, color=ed)
        ax.add_patch(Rectangle((0, 1.0), 1, 0.012, transform=ax.transAxes, color=col, clip_on=False))

    fig.text(0.47, 0.085, f"Toxicity · minimum support α = {ALPHA} training points · fold {d['default_fold']}",
             family="DejaVu Sans Mono", fontsize=11, color=INK2)
    fig.savefig(OUT, dpi=100, facecolor=PAGE)
    print(f"Wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
