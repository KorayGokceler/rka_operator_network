"""Matplotlib renderings of morphed designs (3 orthographic views) and of the region segmentation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = ["render_design", "render_regions", "render_extremes"]

_VIEWS = (("top (x, y)", 0, 1), ("side (x, z)", 0, 2), ("front (y, z)", 1, 2))
_COLORS = ("#8a8a8a", "#2a9d8f", "#e76f51", "#f4a261", "#264653", "#6a4c93")


def _setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _views(plt, title: str):
    """Top view on the left (full height), side and front views stacked on the right."""
    fig = plt.figure(figsize=(9.5, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0])
    axes = [fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])]
    fig.suptitle(title, fontsize=9)
    return fig, axes


def render_design(path: str | Path, v0: np.ndarray, v: np.ndarray, tri: np.ndarray, title: str = "",
                  dpi: int = 72) -> None:
    """Design (red) over the baseline (grey), top / side / front views, millimetres."""
    plt = _setup()
    fig, axes = _views(plt, title)
    a, b = np.asarray(v0) * 1e3, np.asarray(v) * 1e3
    for ax, (name, i, j) in zip(axes, _VIEWS):
        ax.triplot(a[:, i], a[:, j], tri, lw=0.12, color="#b8b8b8")
        ax.triplot(b[:, i], b[:, j], tri, lw=0.15, color="#c1121f")
        ax.set_aspect("equal"); ax.set_title(name, fontsize=8); ax.tick_params(labelsize=6)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def render_regions(path: str | Path, v: np.ndarray, tri: np.ndarray, labels: np.ndarray, names,
                   title: str = "", dpi: int = 72) -> None:
    """Triangles coloured by the region of their majority vertex label."""
    plt = _setup()
    from matplotlib.collections import PolyCollection
    fig, axes = _views(plt, title)
    p = np.asarray(v) * 1e3
    tl = np.asarray(labels)[tri]
    tri_lab = np.where(tl[:, 0] == tl[:, 1], tl[:, 0], np.where(tl[:, 1] == tl[:, 2], tl[:, 1], tl[:, 0]))
    for ax, (name, i, j) in zip(axes, _VIEWS):
        polys = p[tri][:, :, [i, j]]
        ax.add_collection(PolyCollection(polys, facecolors=[_COLORS[k] for k in tri_lab], edgecolors="none",
                                         alpha=0.55))
        ax.autoscale_view(); ax.set_aspect("equal"); ax.set_title(name, fontsize=8); ax.tick_params(labelsize=6)
    handles = [plt.Line2D([0], [0], marker="s", ls="", color=_COLORS[k], label=n) for k, n in enumerate(names)]
    axes[0].legend(handles=handles, fontsize=6, loc="upper right")
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def render_extremes(out_dir: str | Path, morph, params_list=None, dpi: int = 72) -> list[Path]:
    """Region map + the baseline + every parameter at lo / hi (12 PNGs for 5 parameters)."""
    from .morph import REGION_NAMES

    names = getattr(morph, "region_names", REGION_NAMES)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    f = out / "regions.png"
    render_regions(f, morph.v0, morph.triangles, morph.labels(), names, "automatic region segmentation", dpi)
    files.append(f)
    for name, par in (params_list or morph.extreme_designs()):
        f = out / f"{name}.png"
        render_design(f, morph.v0, morph.deform(par), morph.triangles, f"{name}  {par or ''}", dpi)
        files.append(f)
    return files
