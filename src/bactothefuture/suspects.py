"""Find the places where segmentation or tracking is probably wrong.

Checking every cell of a biofilm by eye is not possible. Most errors leave a
trace: a volume that jumps, a cell that appears from nowhere, a division
that comes too early. `find_suspects` lists these places, worst first, so
that only a few have to be checked, e.g. in napari
(`bactothefuture.viz.napari.show(..., suspects=...)`).

Contents:

- `find_suspects`: table of the doubtful places of a tracked movie.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._utils import spatial_axes
from .measure import track_table
from .track.colony import local_motion
from .track.lineage import children


def _spread(x: np.ndarray) -> tuple[float, float]:
    """Return the median and a robust standard deviation (from the MAD)."""
    x = x[np.isfinite(x)]
    if not len(x):
        return 0.0, 0.0
    mid = float(np.median(x))
    return mid, float(1.4826 * np.median(np.abs(x - mid)))


def find_suspects(tracked: np.ndarray, lineage: pd.DataFrame, voxel_um=1.0,
                  table: pd.DataFrame | None = None,
                  tracks: pd.DataFrame | None = None,
                  strictness: float = 4.0,
                  shifts: np.ndarray | None = None) -> pd.DataFrame:
    """List the places of a tracked movie that should be checked by eye.

    Every cell is compared with the other cells of the same movie, so there
    is nothing to tune for a species or a frame rate.

    Parameters
    ----------
    tracked : np.ndarray
        T(Z)YX masks labelled by track id.
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).
    table : pd.DataFrame or None, optional
        Output of `track_table`, to save time (default None).
    tracks : pd.DataFrame or None, optional
        Second output of `track_poles`, to add cells whose poles are not
        sure (default None).
    strictness : float, optional
        How far from the other cells a value must be, in robust standard
        deviations. Lower = more suspects (default 4).
    shifts : np.ndarray or None, optional
        Shifts given to `apply_drift`, if the movie was registered: the
        border of the image has moved with them (default None).

    Returns
    -------
    pd.DataFrame
        One row per place, worst first: `t`, `track_id`, position `z`, `y`,
        `x` in um (no z in 2D), `score` (1 = just suspicious) and `reason`,
        with all the reasons found for this cell at this time:

        - "volume jump": grows or shrinks at once;
        - "moves alone": not like its neighbours;
        - "appears", "disappears": away from the image border;
        - "missing frames": not seen for some frames;
        - "daughters do not add up": their volume is not the mother's;
        - "divides early": much sooner than the other cells;
        - "n daughters": other than two;
        - "very large": perhaps two cells;
        - "poles not sure": see `track_poles`.

    See Also
    --------
    repair_masks : Correct the errors that last a few frames.
    validate_lineage : Errors in the lineage table itself.

    Notes
    -----
    A suspect is not always an error (cells do leave a biofilm), and an
    error that looks normal is not found. Cells cut by the border of the
    image change size all the time, and a daughter can be outside: the
    limits are twice as high there. Remove a strong drift first
    (`apply_drift`).

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> _, masks, lin = bttf.synthetic_movie(n_t=6, shape=(96, 96), n=4)
    >>> tracked = masks.copy()
    >>> tracked[3][tracked[3] == 2] = 0        # a cell missed in one frame
    >>> s = bttf.find_suspects(tracked, lin)
    >>> s[s.track_id == 2].reason.tolist()
    ['missing frames']
    """
    tracked = np.asarray(tracked)
    nd = tracked.ndim - 1
    ax = spatial_axes(nd)
    if table is None:
        table = track_table(tracked, voxel_um)
    columns = ["t", "track_id", *ax, "score", "reason"]
    if not len(table):
        return pd.DataFrame(columns=columns)
    size = "volume_um3" if "volume_um3" in table else "area_um2"
    tab = table.sort_values(["track_id", "t"], ignore_index=True)
    ids, t = tab.track_id.to_numpy(int), tab.t.to_numpy(int)
    pos, vol = tab[ax].to_numpy(float), tab[size].to_numpy(float)
    edge = _at_border(tracked, shifts)
    cut = np.array([(i, k) in edge for i, k in zip(ids, t)], bool)
    row = {(i, k): n for n, (i, k) in enumerate(zip(ids, t))}
    found = []

    def flag(n, score, reason):
        """Note a reason for row `n` of the table."""
        found.append((n, float(score), reason))

    def outliers(value, least, side=0):
        """Return how far each value is, 1 = the limit; `side` 1 = above."""
        mid, sd = _spread(value)
        off = value - mid
        return (off if side else np.abs(off)) / max(strictness * sd, least)

    # from one frame to the next
    a = np.flatnonzero(ids[1:] == ids[:-1])
    b = a + 1
    for n, k in zip(b, t[b] - t[a]):
        if k > 1:
            flag(n, k, "missing frames")
    near = t[b] - t[a] == 1
    a, b = a[near], b[near]
    slack = np.where(cut[a] | cut[b], 2, 1)  # less strict
    grow = np.log(vol[b] / vol[a])
    far = outliers(grow, 0.25) / slack
    for n in np.flatnonzero(far > 1):
        flag(b[n], far[n], "volume jump")
    step, lone = pos[b] - pos[a], np.zeros(len(a))
    for k in np.unique(t[a]):
        here = t[a] == k
        move = local_motion(pos[a[here]], pos[a[here]], step[here])
        lone[here] = np.linalg.norm(step[here] - move, axis=1)
    width = np.median(tab.width_um)
    far = outliers(lone, 0.4 * width, 1) / slack
    for n in np.flatnonzero(far > 1):
        flag(b[n], far[n], "moves alone")

    # single cells
    far = outliers(np.log(vol), 0.4, 1)
    for n in np.flatnonzero(far > 1):
        flag(n, far[n], "very large")

    # starts, ends and divisions
    kids = children(lineage)
    last = len(tracked) - 1
    lin = lineage.set_index("label")
    ratio, cycle = {}, {}
    for r in lineage.itertuples():
        i, ds = int(r.label), kids.get(int(r.label), [])
        n1, n2 = row.get((i, int(r.t1))), row.get((i, int(r.t2)))
        if n1 is None or n2 is None:
            continue
        if not r.parent and r.t1 > 0 and (i, int(r.t1)) not in edge:
            flag(n1, 1.5, "appears")
        if not ds and r.t2 < last and (i, int(r.t2)) not in edge:
            flag(n2, 1.5, "disappears")
        if ds and len(ds) != 2 and not cut[n2]:
            flag(n2, 2, f"{len(ds)} daughter" + "s" * (len(ds) > 1))
        d = [row.get((int(k), int(lin.t1[k]))) for k in ds]
        if len(d) == 2 and None not in d:
            if not cut[[n2, *d]].any():
                ratio[n2] = np.log(vol[d].sum() / vol[n2])
            if r.parent:
                cycle[n2] = r.t2 - r.t1 + 1
    if ratio:
        n, v = np.array(list(ratio)), np.array(list(ratio.values()))
        far = outliers(v, 0.25)
        for k in np.flatnonzero(far > 1):
            flag(n[k], far[k], "daughters do not add up")
    if len(cycle) > 4:
        usual = np.median(list(cycle.values()))
        for n, v in cycle.items():
            if v < 0.5 * usual:
                flag(n, 0.5 * usual / v, "divides early")
    if tracks is not None:
        for r in tracks.itertuples():
            n = row.get((int(r.track_id), int(lin.t1[r.track_id])))
            if n is not None and r.pole_confidence < 0.5:
                flag(n, 1.5 - r.pole_confidence, "poles not sure")

    if not found:
        return pd.DataFrame(columns=columns)
    out = pd.DataFrame(found, columns=["n", "score", "reason"])
    # one row per place; several reasons add up
    out = out.groupby("n").agg(score=("score", "sum"),
                               reason=("reason", ", ".join)).reset_index()
    out[["t", "track_id"]] = np.c_[t[out.n], ids[out.n]]
    out[ax] = pos[out.n]
    out["score"] = out.score.round(2)
    return out.sort_values(["score", "t"], ascending=[False, True],
                           ignore_index=True)[columns]


def _at_border(tracked: np.ndarray, shifts=None) -> set:
    """List the `(track, frame)` of the cells that touch the image border.

    Parameters
    ----------
    tracked : np.ndarray
        T(Z)YX track-labelled masks.
    shifts : np.ndarray or None, optional
        Shift of every frame in voxels: what was moved in is not image
        (default None).

    Returns
    -------
    set of tuple of int
        Track ids and frames.
    """
    out = set()
    for t, frame in enumerate(tracked):
        for axis in range(frame.ndim):
            n = frame.shape[axis]
            by = 0 if shifts is None else int(np.round(shifts[t][axis]))
            for side in (min(max(by, 0), n - 1), max(n - 1 + min(by, 0), 0)):
                for i in np.unique(np.take(frame, side, axis)):
                    if i:
                        out.add((int(i), t))
    return out
