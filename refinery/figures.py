"""One visual language for every figure: a palette, claim titles, and a box-and-arrow diagram helper."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
C5, C6, C7, C8 = "#e87ba4", "#008300", "#4a3aa7", "#e34948"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8880"
SURF, GRID = "#fcfcfb", "#e6e5e1"

mpl.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 120,
})
MONO = ["Consolas", "Microsoft YaHei", "DejaVu Sans Mono"]  # YaHei draws the browser's 【 】 link marks

FIG_DIR = Path("figures")


def finish(fig, name: str, title: str, sub: str | None = None, show: bool = True) -> None:
    """A claim as the title, the evidence as the subtitle, saved as PNG and shown inline. It returns nothing, so
    a cell that ends with it shows the figure and the printed file name, never a path on this machine."""
    w, h = fig.get_size_inches()
    texts = [fig.suptitle(title, x=0.02, y=1 - 0.16 / h, ha="left", va="top", fontsize=11, color=INK, weight="bold")]
    n_lines = 0
    if sub:
        wrapped = textwrap.fill(sub, width=max(40, int(w * 15.5)))
        n_lines = wrapped.count("\n") + 1
        texts.append(fig.text(0.02, 1 - 0.42 / h, wrapped, ha="left", va="top", fontsize=8.5, color=INK2))
    top = 0.34 + 0.17 * n_lines + (0.09 if sub else 0)
    for t in texts:  # tight_layout would reserve room for the title a second time
        t.set_in_layout(False)
    fig.tight_layout(rect=[0, 0, 1, 1 - top / h])
    for t in texts:  # and the saved image must still include it
        t.set_in_layout(True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    print(f"[fig] {FIG_DIR.name}/{path.name}")
    if show:
        plt.show()
    plt.close(fig)


KIND_STYLE = {
    "data": {"fc": "#e7f0fb", "ec": C1, "label": "data"},
    "llm": {"fc": "#fdebe2", "ec": C2, "label": "model call"},
    "code": {"fc": "#e6f6ef", "ec": C3, "label": "plain Python"},
    "guard": {"fc": "#ece9f7", "ec": C7, "label": "safety control"},
    "output": {"fc": "#fdf3dc", "ec": C4, "label": "output"},
    "student": {"fc": "#fbe9f1", "ec": C5, "label": "the student"},
    "step": {"fc": "#f3f2ee", "ec": MUTED, "label": "step"},
}


def _border_point(cx, cy, dx, dy, w, h):
    """Where a ray from a box centre leaves the box, so arrows touch borders, not centres."""
    if dx == 0 and dy == 0:
        return cx, cy
    t = min((w / 2) / abs(dx) if dx else math.inf, (h / 2) / abs(dy) if dy else math.inf)
    return cx + dx * t, cy + dy * t


def draw_flow(nodes: dict, edges: list, name: str, title: str, sub: str | None = None, size=(11, 4.2),
              box=(1.75, 0.62), legend=True, show: bool = True) -> None:
    """nodes: {key: (x, y, label, kind)}; edges: [(src, dst, label_or_None[, style])].

    style is "dashed", "curved" or "dashed curved"; a curved edge bends to the right of its direction, so
    two edges between the same boxes in opposite directions never sit on top of each other.
    """
    fig, ax = plt.subplots(figsize=size)
    ax.set_xlim(0, size[0])
    ax.set_ylim(0, size[1])
    ax.axis("off")
    w, h = box
    for key, (x, y, label, kind) in nodes.items():
        st = KIND_STYLE[kind]
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.09",
                                    fc=st["fc"], ec=st["ec"], lw=1.4, zorder=2))
        ax.text(x, y, label, ha="center", va="center", fontsize=8.2, color=INK, zorder=3)
    for e in edges:
        a, b, lab = e[0], e[1], e[2]
        style = e[3] if len(e) > 3 else ""
        rad = 0.35 if "curved" in style else 0.0
        (x1, y1), (x2, y2) = nodes[a][:2], nodes[b][:2]
        dx, dy = x2 - x1, y2 - y1
        p1 = _border_point(x1, y1, dx, dy, w + 0.08, h + 0.08)
        p2 = _border_point(x2, y2, -dx, -dy, w + 0.08, h + 0.08)
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=11, lw=1.1, color=INK2,
                                     connectionstyle=f"arc3,rad={rad}",
                                     linestyle=(0, (4, 3)) if "dashed" in style else "-", zorder=1))
        if lab:
            mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
            if rad:  # arc3 puts its control point at mid + rad*(dy, -dx); the curve's middle is half of that
                ex, ey = p2[0] - p1[0], p2[1] - p1[1]
                chord = math.hypot(ex, ey) or 1.0
                out = rad * chord / 2 + 0.5  # past the bend, so a label never sits on its own curve
                mx, my = mx + ey / chord * out, my - ex / chord * out
                ax.text(mx, my, lab, ha="center", va="center", fontsize=7.4, color=INK2,
                        bbox=dict(fc=SURF, ec="none", pad=0.6), zorder=3)
            else:
                ax.text(mx, my + 0.12, lab, ha="center", va="bottom", fontsize=7.4, color=INK2,
                        bbox=dict(fc=SURF, ec="none", pad=0.6), zorder=3)
    if legend:
        used = sorted({k for (_, _, _, k) in nodes.values()}, key=list(KIND_STYLE).index)
        for i, kind in enumerate(used):
            st = KIND_STYLE[kind]
            ax.add_patch(FancyBboxPatch((0.15 + i * 1.55, 0.1), 0.3, 0.18, boxstyle="round,pad=0.01",
                                        fc=st["fc"], ec=st["ec"]))
            ax.text(0.55 + i * 1.55, 0.19, st["label"], va="center", fontsize=7.6, color=INK2)
    finish(fig, name, title, sub, show=show)
