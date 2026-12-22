"""Cell poles: the two tips of every rod, which one is old, and its age.

When a rod divides, each daughter gets one **new pole**, made where the
mother was cut, and one **old pole**, a tip of the mother. Following the
tips through the divisions tells which daughter inherited the older tip,
e.g. to compare the growth of the two (Stewart et al. 2005, PLoS Biol
3(2): e45).

Works in 2D and 3D on the output of any tracker. Cocci have no poles.

Contents:

- `cell_poles`: the two tips of every cell of one frame.
- `track_poles`: old and new pole of every tracked cell, with their age.
"""

from __future__ import annotations

import logging
from itertools import product

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ._utils import as_spacing, log, pmap, spatial_axes
from .track.lineage import children

_TRACK_COLS = ["track_id", "old_pole_age", "old_pole_min_age",
               "new_pole_age", "daughter", "pole_confidence",
               "age_confidence"]


def cell_poles(labels: np.ndarray, voxel_um=1.0) -> pd.DataFrame:
    """Find the two tips of every cell of one (Z)YX label image.

    The tips are the ends of the cell along its long axis, moved sideways
    to the middle of the rounded cap, which follows cells that are bent.
    Which tip is called 1 or 2 is arbitrary.

    Parameters
    ----------
    labels : np.ndarray
        2D or 3D labels.
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).

    Returns
    -------
    pd.DataFrame
        One row per cell: `label`, the tips `pole1_z`, `pole1_y`, `pole1_x`
        and `pole2_z`, `pole2_y`, `pole2_x` in um (no z in 2D), and
        `elongation`, the spread of the cell along its long axis over that
        across it (1 = round).

    See Also
    --------
    track_poles : Old and new poles of tracked cells.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> m = np.zeros((9, 20), int)
    >>> m[3:6, 4:15] = 1
    >>> p = bttf.cell_poles(m, voxel_um=0.1).iloc[0]
    >>> round(float(abs(p.pole1_x - p.pole2_x)), 2)
    1.0
    >>> round(float(p.pole1_y), 2), round(float(p.pole2_y), 2)
    (0.4, 0.4)
    """
    labels = np.asarray(labels)
    nd = labels.ndim
    step = as_spacing(voxel_um, nd)
    names = [f"pole{k}_{a}" for k in (1, 2) for a in spatial_axes(nd)]
    rows = []
    # one cell at a time, on its own crop: a frame can be large
    for i, box in enumerate(ndi.find_objects(labels), 1):
        if box is None:
            continue
        tips, elongation = _tips(labels[box] == i, step)
        tips += [b.start for b in box] * step
        rows.append((i, *tips.ravel(), elongation))
    out = pd.DataFrame(rows, columns=["label", *names, "elongation"])
    return out.astype({"label": int, **dict.fromkeys(out.columns[1:], float)})


def _tips(cell: np.ndarray, step: np.ndarray) -> tuple:
    """Find the two tips of one cell.

    Parameters
    ----------
    cell : np.ndarray
        Mask of the cell, 2D or 3D.
    step : np.ndarray
        Voxel size in um, per axis.

    Returns
    -------
    tuple
        `(tips, elongation)`: tips in um from the first voxel, shape
        (2, nd), and spread along the long axis over that across it.
    """
    x = np.argwhere(cell) * step
    center = x.mean(0)
    d = x - center
    var, vec = np.linalg.eigh(d.T @ d / len(d))  # ascending
    var = np.clip(var, 0, None)
    axis = vec[:, -1]
    along = d @ axis
    side = d - along[:, None] * axis
    # radius of a disc with this spread: height of the rounded caps
    radius = 2 * np.sqrt(var[-2])
    tips = np.empty((2, len(step)))
    for k, sign in enumerate((1, -1)):
        h = sign * along
        cap = h >= h.max() - radius - 1e-9
        tips[k] = center + sign * h.max() * axis + side[cap].mean(0)
        gap = np.sqrt(((x - tips[k]) ** 2).sum(1))
        if gap.min() > step.max():  # beside a strongly bent cell
            tips[k] = x[gap.argmin()]
    if var[-2] > 0:
        return tips, float(np.sqrt(var[-1] / var[-2]))
    return tips, np.inf if var[-1] > 0 else 1.0


def _margin(costs: np.ndarray) -> tuple:
    """Return the index of the lowest cost and how clearly it wins.

    Parameters
    ----------
    costs : np.ndarray
        Cost (sum of squared distances) of every way to match the tips.

    Returns
    -------
    tuple
        `(index, margin)`; the margin goes from 0 (the second best is as
        good) to 1. For one cell seen twice it is the cosine of the angle
        it turned.
    """
    order = np.argsort(costs)
    a, b = costs[order[0]], costs[order[1]]
    return int(order[0]), float((b - a) / (b + a)) if a + b > 0 else 0.0


def _link(tips: np.ndarray, times: np.ndarray) -> tuple:
    """Order the tips of one cell the same way in all its frames.

    Parameters
    ----------
    tips : np.ndarray
        Tips, shape (n_frames, 2, nd).
    times : np.ndarray
        Frame numbers, increasing.

    Returns
    -------
    tuple
        `(tips, confidence)`: reordered tips and the smallest margin,
        lowered across missing frames.
    """
    tips = tips.copy()
    conf = 1.0
    for k in range(1, len(tips)):
        # without the displacement, which tells nothing about the tips
        a, b = (p - p.mean(0) for p in tips[k - 1:k + 1])
        best, m = _margin(np.array([((a - b) ** 2).sum(),
                                    ((a - b[::-1]) ** 2).sum()]))
        if best:
            tips[k] = tips[k][::-1]
        conf = min(conf, m / np.sqrt(times[k] - times[k - 1]))
    return tips, conf


def _match_division(mother: np.ndarray, d1: np.ndarray, d2: np.ndarray):
    """Find which tip of the mother each daughter inherited.

    Among the 8 possibilities, the old poles should be where the tips of
    the mother were, and the new poles next to each other. The movement of
    the whole family is ignored.

    Parameters
    ----------
    mother, d1, d2 : np.ndarray
        Tips of the mother (last frame) and daughters, shape (2, nd).

    Returns
    -------
    tuple
        `(tip, old1, old2, margin)`: the mother's tip that daughter 1 got
        (daughter 2 has the other one), and the index of the old pole of
        each daughter.
    """
    mother = mother - mother.mean(0)
    mid = (d1.mean(0) + d2.mean(0)) / 2
    d1, d2 = d1 - mid, d2 - mid
    cases = list(product((0, 1), repeat=3))
    costs = [((d1[a] - mother[m]) ** 2).sum()
             + ((d2[b] - mother[1 - m]) ** 2).sum()
             + ((d1[1 - a] - d2[1 - b]) ** 2).sum() for m, a, b in cases]
    best, margin = _margin(np.array(costs))
    return (*cases[best], margin)


def track_poles(tracked: np.ndarray, lineage: pd.DataFrame, voxel_um=1.0,
                min_elongation: float = 1.3):
    """Follow the old and new pole of every cell through the divisions.

    The two tips of a cell are followed from frame to frame. At a division,
    the tips of the daughters that face each other are their new poles; the
    other ones are old poles, inherited from the mother.

    Parameters
    ----------
    tracked : np.ndarray
        T(Z)YX masks labelled by track id.
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`. Correct false divisions
        first (`clean_tracks`): they give wrong ages to all descendants.
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).
    min_elongation : float, optional
        Frames where a cell is rounder than this have no poles: its axis
        would be noise (default 1.3, see `cell_poles`).

    Returns
    -------
    positions : pd.DataFrame
        One row per cell and frame: `track_id`, `t`, `old_pole_z`,
        `old_pole_y`, `old_pole_x`, `new_pole_z`, `new_pole_y`,
        `new_pole_x` in um (no z in 2D) and `poles_known`. When it is
        False (cells whose birth was not seen), the names old and new are
        arbitrary, but still follow the same two tips. Round cells have no
        positions (NaN).
    tracks : pd.DataFrame
        One row per track:

        - `old_pole_age`: divisions since the old pole was made; NaN when
          it was made before the movie, or is not known.
        - `old_pole_min_age`: divisions this pole was seen to go through,
          so its age is at least this.
        - `new_pole_age`: 0 for a cell whose birth was seen, else NaN.
        - `daughter`: "old_pole" or "new_pole", the pole of the mother
          that the cell inherited; missing when not known.
        - `pole_confidence`: 0 to 1, how clearly the old pole was told
          from the new one. It is the worst case of the birth and of all
          frames; within a track, the cosine of the angle between the axes
          in two frames. Missing frames lower it.
        - `age_confidence`: the worst `pole_confidence` of the cell and its
          ancestors, for `old_pole_age` and `daughter`.

    See Also
    --------
    cell_poles : The tips in one frame.
    clean_tracks : Remove implausible divisions first.

    Notes
    -----
    A cell that turns more than 90 degrees between two frames gets its
    poles swapped: both tips look alike, so a half turn cannot be told
    from no turn, and the confidence is high again for turns near 180
    degrees. In simulations with cells turning by 30 to 50 degrees, a
    confidence above 0.5 was right in at least 94% of the divisions; image
    faster if it is often lower. Poles are not known after a "division"
    with one daughter or more than two, nor for cells already there in the
    first frame: `daughter` is only known from the second
    division seen in a family.

    Labels stretched in z (blur, or a wrong voxel size) make cells rounder,
    or give them poles along z.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import bactothefuture as bttf
    >>> m = np.zeros((3, 9, 40), int)
    >>> m[0, 3:6, 4:36] = 1                       # divides twice
    >>> m[1, 3:6, 4:19], m[1, 3:6, 21:36] = 2, 3
    >>> m[2, 3:6, 4:11], m[2, 3:6, 12:19] = 4, 5  # daughters of 2
    >>> m[2, 3:6, 21:36] = 3
    >>> lin = pd.DataFrame({"label": [1, 2, 3, 4, 5], "t1": [0, 1, 1, 2, 2],
    ...                     "t2": [0, 1, 2, 2, 2], "parent": [0, 1, 1, 2, 2]})
    >>> positions, tracks = bttf.track_poles(m, lin)
    >>> tracks.set_index("track_id").daughter.loc[[4, 5]].tolist()
    ['old_pole', 'new_pole']
    >>> tracks.old_pole_min_age.tolist()
    [0, 1, 1, 2, 1]
    """
    nd = np.asarray(tracked[0]).ndim
    ax = spatial_axes(nd)
    frames = pmap(cell_poles, len(tracked),
                  lambda t: (np.asarray(tracked[t]), voxel_um), what="poles")
    tab = [f.assign(t=t) for t, f in enumerate(frames)]
    # empty frames only if there is nothing else (pandas warns)
    tab = pd.concat([f for f in tab if len(f)] or tab, ignore_index=True)
    cols = [f"pole{k}_{a}" for k in (1, 2) for a in ax]
    names = [f"{k}_pole_{a}" for k in ("old", "new") for a in ax]
    xy = np.array(tab[cols], float).reshape(-1, 2, nd)  # a copy
    usable = tab.elongation.to_numpy(float) >= min_elongation
    xy[~usable] = np.nan
    times = tab.t.to_numpy(int)
    rows = {int(k): v for k, v in tab.groupby("label").indices.items()}

    # the tips of every cell, in the same order in all its frames
    seen, conf = {}, {}
    for i, r in rows.items():
        r = r[usable[r]]
        if len(r):
            xy[r], conf[i] = _link(xy[r], times[r])
            seen[i] = r

    kids = children(lineage)
    # poles of a cell: age of (old, new), at least and exactly
    info = {int(i): dict(known=False, low=(0, 0), age=(np.nan, np.nan),
                         daughter=None, conf=np.nan, chain=np.nan)
            for i in lineage.label}
    n_div = n_round = 0
    for m in lineage.sort_values("t1").label.astype(int):
        ds = kids.get(m, [])
        if len(ds) != 2:
            continue
        n_div += 1
        if any(i not in seen for i in (m, *ds)):
            n_round += 1
            continue
        # daughters as close as possible to their birth
        end, first = seen[m][-1], [seen[d][0] for d in ds]
        tip, *old, margin = _match_division(xy[end], *xy[first])
        margin /= np.sqrt(max(times[first].max() - times[end], 1))
        if times[first[0]] != times[first[1]]:
            # not seen together: both daughters may have moved in between
            both = np.intersect1d(*(times[seen[d]] for d in ds))
            if len(both):
                same = [seen[d][np.searchsorted(times[seen[d]], both[0])]
                        for d in ds]
                if _match_division(xy[end], *xy[same])[:3] != (tip, *old):
                    margin = 0.0
        mi = info[m]
        for d, k, o in zip(ds, (tip, 1 - tip), old):
            if o:
                xy[seen[d]] = xy[seen[d]][:, ::-1]
            c = min(margin, conf[d])
            info[d] = dict(
                known=True, low=(mi["low"][k] + 1, 0),
                age=(mi["age"][k] + 1, 0.0), conf=c,
                daughter=(("old_pole", "new_pole")[k] if mi["known"]
                          else None),
                # the two tips of a founder have the same (unknown) age
                chain=min(c, mi["chain"]) if mi["known"] else c)
    if n_round:
        # round cells are normal in cocci, a problem in rods
        log.log(logging.WARNING if n_round > 0.2 * n_div else logging.INFO,
                "poles: %d of %d divisions have a cell that is too round. If "
                "these are rods, check the voxel size, above all in z",
                n_round, n_div)

    pos = pd.DataFrame({"track_id": tab.label.astype(int), "t": times})
    pos[names] = xy.reshape(-1, 2 * nd)
    known = {i for i, v in info.items() if v["known"]}
    pos["poles_known"] = pos.track_id.isin(known) & usable
    pos = pos.sort_values(["track_id", "t"], ignore_index=True)
    trk = pd.DataFrame(
        [(i, v["age"][0], v["low"][0], v["age"][1], v["daughter"],
          v["conf"], v["chain"]) for i, v in info.items()],
        columns=_TRACK_COLS)
    return pos, trk
