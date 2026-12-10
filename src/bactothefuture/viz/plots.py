"""Matplotlib plots: lineage trees, growth, colony summaries.

| function | shows |
| --- | --- |
| `plot_lineage` | Lineage trees, time on x |
| `plot_growth` | Size of tracks over time |
| `plot_summary` | Cells inside / outside the cluster, exits, speeds |
| `plot_qc_summary` | 4-panel quick-look QC figure for a pipeline run |

Needs the optional `matplotlib` package. All functions accept existing
axes and return the axes they draw on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .._utils import require


def plot_lineage(lineage: pd.DataFrame, root: int | None = None,
                 dt_s: float | None = None, ax=None, color_by=None,
                 label: bool = True):
    """Draw lineage trees (time on x, one row per leaf).

    Each track is a horizontal line from its first to its last frame;
    divisions are drawn as vertical connectors to the daughters. Mothers
    are centred on their daughters and the y axis is inverted, so the
    first founder is on top.

    Parameters
    ----------
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    root : int or None, optional
        Draw only this founder's family (default None, every founder).
    dt_s : float or None, optional
        Frame interval in s; the x axis is then in minutes (default None,
        x axis in frames).
    ax : matplotlib.axes.Axes or None, optional
        Axes to draw on (default None, a new figure).
    color_by : dict or None, optional
        Track id to matplotlib colour; tracks not listed use `"C0"`
        (default None).
    label : bool, optional
        Write the track ids at the branch starts (default True).

    Returns
    -------
    matplotlib.axes.Axes
        The axes holding the tree.

    See Also
    --------
    plot_growth : Size of the same tracks over time.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import pandas as pd
    >>> from bactothefuture.viz.plots import plot_lineage
    >>> lin = pd.DataFrame({"label": [1, 2, 3], "t1": [0, 3, 3],
    ...                     "t2": [2, 5, 5], "parent": [0, 1, 1]})
    >>> ax = plot_lineage(lin, dt_s=60)
    >>> ax.get_xlabel()
    'time (min)'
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
        """Assign a row to track `i`: leaves in order, mothers centred.

        Parameters
        ----------
        i : int
            Track id.
        """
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
    """Plot the size of some tracks over time.

    One line per track; a log scale makes exponential growth look
    linear.

    Parameters
    ----------
    table : pd.DataFrame
        Per-cell table with `track_id`, `t` and the size column (as from
        `bactothefuture.track_table`).
    dt_s : float
        Frame interval in s; the x axis is in minutes.
    value : str or None, optional
        Column to plot (default None, `"volume_um3"` if present, else
        `"area_um2"`).
    track_ids : iterable of int or None, optional
        Tracks to draw (default None, all).
    ax : matplotlib.axes.Axes or None, optional
        Axes to draw on (default None, a new figure).
    log : bool, optional
        Use a log scale on the y axis (default True).

    Returns
    -------
    matplotlib.axes.Axes
        The axes holding the curves.

    See Also
    --------
    plot_lineage : Draw the family tree of the tracks.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import pandas as pd
    >>> from bactothefuture.viz.plots import plot_growth
    >>> tab = pd.DataFrame({"track_id": [1, 1, 1], "t": [0, 1, 2],
    ...                     "volume_um3": [1.0, 1.2, 1.5]})
    >>> ax = plot_growth(tab, dt_s=60)
    >>> ax.get_ylabel()
    'volume_um3'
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
    """Plot cells inside / outside, cumulative exits and speeds over time.

    The left panel shows cell counts and cumulative exits, the right panel
    the median speeds inside (drift-corrected) and outside the cluster.

    Parameters
    ----------
    summary : pd.DataFrame
        From `bactothefuture.cluster.summary_per_frame`; needs the columns
        `time_min`, `n_inside`, `n_outside`, `cum_exits`, `speed_inside`
        and `speed_outside`.
    axes : sequence of matplotlib.axes.Axes or None, optional
        Two axes to draw on (default None, a new figure with two
        panels).

    Returns
    -------
    np.ndarray of matplotlib.axes.Axes
        The two axes.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import pandas as pd
    >>> from bactothefuture.viz.plots import plot_summary
    >>> s = pd.DataFrame({"time_min": [0, 5], "n_inside": [3, 4],
    ...                   "n_outside": [1, 1], "cum_exits": [0, 1],
    ...                   "speed_inside": [0.1, 0.2],
    ...                   "speed_outside": [0.5, 0.4]})
    >>> len(plot_summary(s))
    2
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


def _mip(frame: np.ndarray) -> np.ndarray:
    """Return a 2D image or max-intensity projection along Z."""
    arr = np.asarray(frame)
    return arr.max(axis=0) if arr.ndim == 3 else arr


def plot_qc_summary(imgs: np.ndarray, tracked: np.ndarray,
                    lineage: pd.DataFrame, cells: pd.DataFrame,
                    dt_s: float = 60.0, summary: pd.DataFrame | None = None,
                    out_path=None):
    """Build a 4-panel quick-look QC figure for a pipeline run.

    Top row: first and last frame (max projection in 3D) with segmented
    cell contours. Bottom row: lineage tree and cell size over time (or
    per-frame cell counts if no size column is available).

    Parameters
    ----------
    imgs : np.ndarray
        T(Z)YX intensity images.
    tracked : np.ndarray
        T(Z)YX tracked label stack.
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    cells : pd.DataFrame
        Per-cell measurements table.
    dt_s : float, optional
        Frame interval in seconds (default 60.0).
    summary : pd.DataFrame or None, optional
        Per-frame colony summary (unused when size curves are drawn).
    out_path : str or Path or None, optional
        When given, save the PNG figure to this path and close it
        (default None).

    Returns
    -------
    matplotlib.figure.Figure
        The 4-panel figure.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import bactothefuture as bttf
    >>> from bactothefuture.viz.plots import plot_qc_summary
    >>> imgs, labs, lin = bttf.synthetic_movie(n_t=3, shape=(32, 32), n=2)
    >>> cells = bttf.track_table(labs, 0.1)
    >>> fig = plot_qc_summary(imgs, labs, lin, cells, dt_s=60.0)
    >>> len(fig.axes)
    4
    """
    from skimage.segmentation import find_boundaries

    plt = require("matplotlib.pyplot")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))

    n_t = len(imgs)
    for ax, idx, title in (
        (axes[0, 0], 0, f"Frame 0 (n={len(np.unique(tracked[0])) - 1})"),
        (axes[0, 1], max(0, n_t - 1),
         (f"Frame {max(0, n_t - 1)} "
          f"(n={len(np.unique(tracked[max(0, n_t - 1)])) - 1})")),
    ):
        im = _mip(imgs[idx])
        lab = _mip(tracked[idx])
        ax.imshow(im, cmap="gray")
        if lab.max(initial=0) > 0:
            bnd = find_boundaries(lab, mode="outer")
            overlay = np.zeros((*bnd.shape, 4), dtype=np.float32)
            overlay[bnd] = (0.0, 0.78, 1.0, 0.9)
            ax.imshow(overlay)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    if len(lineage):
        plot_lineage(lineage, dt_s=dt_s, ax=axes[1, 0],
                     label=len(lineage) <= 40)
        axes[1, 0].set_title(
            f"Lineage ({len(lineage)} tracks, "
            f"{int((lineage.parent > 0).sum())} daughters)", fontsize=10)
    else:
        axes[1, 0].text(0.5, 0.5, "No tracks", ha="center", va="center")
        axes[1, 0].axis("off")

    size_col = ("volume_um3" if "volume_um3" in cells
                else ("area_um2" if "area_um2" in cells else None))
    if len(cells) and size_col is not None:
        plot_growth(cells, dt_s=dt_s, value=size_col, ax=axes[1, 1])
        axes[1, 1].set_title(f"Track growth ({size_col})", fontsize=10)
    elif summary is not None and len(summary):
        axes[1, 1].plot(summary.time_min, summary.n_inside, label="inside")
        axes[1, 1].plot(summary.time_min, summary.n_outside, label="outside")
        axes[1, 1].set_xlabel("time (min)")
        axes[1, 1].set_ylabel("cells")
        axes[1, 1].legend()
        axes[1, 1].set_title("Cells per frame", fontsize=10)
    else:
        axes[1, 1].text(0.5, 0.5, "No cells measured", ha="center",
                        va="center")
        axes[1, 1].axis("off")

    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    return fig
