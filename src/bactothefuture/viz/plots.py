"""matplotlib plots: lineage trees, growth, colony summaries."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .._utils import require


def plot_lineage(lineage: pd.DataFrame, root: int | None = None,
                 dt_s: float | None = None, ax=None, color_by=None,
                 label: bool = True):
    """Draw lineage trees (time on x, one row per leaf).

    Parameters:
        lineage (pd.DataFrame): label, t1, t2, parent.
        root (int | None): Draw only this founder's family.
        dt_s (float | None): Frame interval; x axis in minutes if given.
        ax: Matplotlib axes (new figure if None).
        color_by (dict | None): track_id -> colour.
        label (bool): Write track ids at the branch starts.

    Returns:
        matplotlib Axes.
    """
    plt = require("matplotlib.pyplot")
    from ..track.lineage import children, descendants

    lin = lineage.set_index("label")
    kids = children(lineage)
    roots = ([root] if root is not None else
             [int(i) for i in lin.index if lin.at[i, "parent"] == 0
              or lin.at[i, "parent"] not in lin.index])
    if ax is None:
        _, ax = plt.subplots(figsize=(8, max(2, 0.25 * len(lin))))
    k = (dt_s / 60) if dt_s else 1.0
    y_of: dict[int, float] = {}
    nxt = [0.0]

    def place(i):
        cs = [c for c in kids.get(i, []) if c in lin.index]
        if not cs:
            y_of[i] = nxt[0]
            nxt[0] += 1
        else:
            for c in cs:
                place(c)
            y_of[i] = float(np.mean([y_of[c] for c in cs]))

    for r in roots:
        if r in lin.index:
            place(r)
    keep = set(roots) | {d for r in roots for d in descendants(lineage, r)}
    for i in keep:
        if i not in y_of:
            continue
        t1, t2 = lin.at[i, "t1"] * k, (lin.at[i, "t2"] + 1) * k
        col = (color_by or {}).get(i, "C0")
        ax.plot([t1, t2], [y_of[i]] * 2, color=col, lw=2)
        for c in kids.get(i, []):
            if c in y_of:
                ax.plot([t2, t2], [y_of[i], y_of[c]], color="0.5", lw=1)
                ax.plot([t2, lin.at[c, "t1"] * k], [y_of[c]] * 2,
                        color="0.5", lw=1)
        if label:
            ax.text(t1, y_of[i] + 0.15, str(i), fontsize=7)
    ax.set_xlabel("time (min)" if dt_s else "frame")
    ax.set_yticks([])
    ax.invert_yaxis()
    return ax


def plot_growth(table: pd.DataFrame, dt_s: float, value: str | None = None,
                track_ids=None, ax=None, log: bool = True):
    """Size over time for some tracks (log scale shows exponential growth).

    Returns:
        matplotlib Axes.
    """
    plt = require("matplotlib.pyplot")
    col = value or ("volume_um3" if "volume_um3" in table else "area_um2")
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    ids = track_ids if track_ids is not None else table.track_id.unique()
    for tid in ids:
        g = table[table.track_id == tid].sort_values("t")
        ax.plot(g.t * dt_s / 60, g[col], "-", lw=1, alpha=0.7)
    if log:
        ax.set_yscale("log")
    ax.set_xlabel("time (min)")
    ax.set_ylabel(col)
    return ax


def plot_summary(summary: pd.DataFrame, axes=None):
    """Cells inside / outside, cumulative exits and speeds over time.

    Parameters:
        summary (pd.DataFrame): From
            :func:`bactothefuture.cluster.summary_per_frame`.

    Returns:
        array of matplotlib Axes.
    """
    plt = require("matplotlib.pyplot")
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(12, 4))
    s = summary
    axes[0].plot(s.time_min, s.n_inside, label="inside cluster")
    axes[0].plot(s.time_min, s.n_outside, label="outside")
    axes[0].plot(s.time_min, s.cum_exits, "--", label="cumulative exits")
    axes[0].set_xlabel("time (min)")
    axes[0].set_ylabel("cells")
    axes[0].legend()
    axes[1].plot(s.time_min, s.speed_inside, label="inside (drift-corrected)")
    axes[1].plot(s.time_min, s.speed_outside, label="outside (raw)")
    axes[1].set_xlabel("time (min)")
    axes[1].set_ylabel("median speed (um/min)")
    axes[1].legend()
    return axes
