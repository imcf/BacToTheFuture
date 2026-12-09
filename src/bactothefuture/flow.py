"""Speeds without tracking: optical flow averaged inside each cell.

The flux capacitor of the package: no links between frames are needed,
so segmentation flicker cannot corrupt the speeds. A good cross-check of
tracking-based speeds, and the only option when tracking fails.

Contents:

| Name | Purpose |
| --- | --- |
| `flow_cell_speeds` | Per-cell velocity table from a movie and masks. |
| `optical_flow` | Dense displacement field between two frames. |
"""

from __future__ import annotations

import os
import time
from functools import partial
from itertools import combinations_with_replacement
from concurrent.futures import (ALL_COMPLETED, FIRST_COMPLETED,
                                ProcessPoolExecutor, wait)

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ._utils import as_spacing, pmap
from .cluster import cluster_membership


def _solve_sym(A: dict, r: list) -> np.ndarray:
    """Solve many small symmetric systems `A x = r` in closed form.

    Same result as scikit-image's `np.linalg.solve` step (systems with
    `|det| < 1e-14` give 0), about 10x faster for 2x2 / 3x3.

    Parameters
    ----------
    A : dict
        `(i, j)` to array, the upper triangle of A (i <= j).
    r : list of np.ndarray
        Right-hand side, one array per axis.

    Returns
    -------
    np.ndarray
        Solution, shape (ndim, ...).
    """
    if len(r) == 2:
        a, b, d = A[0, 0], A[0, 1], A[1, 1]
        adj = [[d, -b], [-b, a]]
        det = a * d - b * b
    else:
        a, b, c = A[0, 0], A[0, 1], A[0, 2]
        d, e, f = A[1, 1], A[1, 2], A[2, 2]
        c00, c01, c02 = d * f - e * e, c * e - b * f, b * e - c * d
        c11, c12, c22 = a * f - c * c, b * c - a * e, a * d - b * b
        adj = [[c00, c01, c02], [c01, c11, c12], [c02, c12, c22]]
        det = a * c00 + b * c01 + c * c02
    ok = np.abs(det) >= 1e-14
    inv = np.divide(1, det, out=np.zeros_like(det), where=ok)
    return np.stack([sum(row[j] * r[j] for j in range(len(r))) * inv
                     for row in adj])


def _ilk(ref: np.ndarray, mov: np.ndarray, flow: np.ndarray, radius: int,
         num_warp: int) -> np.ndarray:
    """Run scikit-image's iterative Lucas-Kanade, with a closed-form solve.

    Uniform window, no prefilter (scikit-image's defaults).

    Parameters
    ----------
    ref : np.ndarray
        Reference image.
    mov : np.ndarray
        Image warped onto `ref`.
    flow : np.ndarray
        Initial flow, shape (ndim, ...).
    radius : int
        Window radius in voxels.
    num_warp : int
        Number of warps.

    Returns
    -------
    np.ndarray
        Refined flow, shape (ndim, ...).
    """
    from skimage.registration._optical_flow_utils import _get_warp_points
    from skimage.transform import warp

    nd = ref.ndim
    filt = partial(ndi.uniform_filter, size=2 * radius + 1, mode="mirror")
    grid = np.meshgrid(*[np.arange(n, dtype=ref.dtype) for n in ref.shape],
                       indexing="ij", sparse=True)
    for _ in range(num_warp):
        w = warp(mov, _get_warp_points(grid, flow), mode="edge")
        grad = np.gradient(w)
        err = sum(g * f for g, f in zip(grad, flow)) + ref - w
        A = {(i, j): filt(grad[i] * grad[j])
             for i, j in combinations_with_replacement(range(nd), 2)}
        flow = _solve_sym(A, [filt(g * err) for g in grad])
    return flow


def optical_flow(a: np.ndarray, b: np.ndarray, method: str = "ilk",
                 radius: int = 7, num_warp: int = 10,
                 **kwargs) -> np.ndarray:
    """Compute the dense displacement field from image `a` to image `b`.

    The default "ilk" method uses a faster closed-form version of the
    scikit-image Lucas-Kanade solver; the result is the same as
    `skimage.registration.optical_flow_ilk`.

    Parameters
    ----------
    a : np.ndarray
        (Z)YX image of a frame.
    b : np.ndarray
        (Z)YX image of the next frame.
    method : str, optional
        "ilk" (Lucas-Kanade, fast) or "tvl1" (sharper motion boundaries,
        slower) (default "ilk").
    radius : int, optional
        Lucas-Kanade window radius in voxels, "ilk" only (default 7).
    num_warp : int, optional
        Warps per pyramid level, "ilk" only (default 10).
    **kwargs
        Passed to scikit-image's `optical_flow_tvl1`, or to `optical_flow_ilk`
        (then its own, slower solver is used).

    Returns
    -------
    np.ndarray
        Flow of shape (ndim, (Z), Y, X) in voxels per frame, v such that
        b(x + v) ~ a(x).

    See Also
    --------
    flow_cell_speeds : Per-cell speeds from the flow.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> from scipy import ndimage as ndi
    >>> y, x = np.mgrid[:32, :32]
    >>> a = np.exp(-((y - 16) ** 2 + (x - 14) ** 2) / 30.0)
    >>> b = ndi.shift(a, (0, 1.0), order=1)
    >>> from bactothefuture.flow import optical_flow
    >>> optical_flow(a, b).shape
    (2, 32, 32)
    """
    from skimage.registration import optical_flow_ilk, optical_flow_tvl1

    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    if method != "ilk":
        return optical_flow_tvl1(a, b, **kwargs)
    try:  # private scikit-image helper (pyramid); public API if it moves
        from skimage.registration._optical_flow_utils import _coarse_to_fine
    except ImportError:
        _coarse_to_fine = None
    if kwargs or _coarse_to_fine is None or a.ndim not in (2, 3):
        return optical_flow_ilk(a, b, radius=radius, num_warp=num_warp,
                                **kwargs)
    return _coarse_to_fine(a, b, partial(_ilk, radius=radius,
                                         num_warp=num_warp))


def _frame_pair(a: np.ndarray, b: np.ndarray, m: np.ndarray, d: int,
                voxel_um, link_um: float, method: str,
                kw: dict) -> tuple | None:
    """Compute the mean flow per cell of one frame pair (in a worker process).

    `a` and `b` are already downsampled (stride `d`), `m` is not.

    Parameters
    ----------
    a : np.ndarray
        Downsampled image of frame t.
    b : np.ndarray
        Downsampled image of frame t+1.
    m : np.ndarray
        Full-resolution labels of frame t.
    d : int
        Downsampling stride.
    voxel_um : float or sequence of float
        Voxel size in um.
    link_um : float
        Cluster definition, in um.
    method : str
        "ilk" or "tvl1".
    kw : dict
        Extra arguments for `optical_flow`.

    Returns
    -------
    tuple or None
        `(labels, velocity, inside)`: the labels, their velocity in voxels
        (n, ndim) and the inside-the-main-cluster flags; None if the frame
        has no cells.
    """
    md = m[(slice(None, None, d),) * m.ndim]
    labs = np.unique(md[md > 0])
    if labs.size == 0:
        return None
    v = optical_flow(a, b, method, **kw)
    vel = np.stack([ndi.mean(v[i], md, labs) for i in range(m.ndim)], 1)
    inside = cluster_membership(m, voxel_um, link_um)
    return labs, vel, [inside.get(int(lab), False) for lab in labs]


def flow_cell_speeds(imgs: np.ndarray, masks: np.ndarray, voxel_um,
                     dt_s: float, link_um: float = 1.0, downsample: int = 2,
                     radius: int = 5, method: str = "ilk",
                     n_jobs: int | None = None) -> pd.DataFrame:
    """Measure per-cell velocity from optical flow between consecutive frames.

    The flow field from frame t to t+1 is averaged over each segmented cell
    of frame t. Frame pairs run in parallel worker processes, see
    `bactothefuture._utils.pmap`.

    Parameters
    ----------
    imgs : np.ndarray
        T(Z)YX normalised images.
    masks : np.ndarray
        T(Z)YX labels; they need not be tracked.
    voxel_um : float or sequence of float
        Voxel size in um.
    dt_s : float
        Time between frames in s.
    link_um : float, optional
        Cluster definition, see `bactothefuture.cluster.cluster_labels`
        (default 1.0).
    downsample : int, optional
        Stride for the flow; 2 means 4x (2D) or 8x (3D) fewer voxels
        (default 2).
    radius : int, optional
        Lucas-Kanade window radius in downsampled voxels; should exceed the
        typical displacement between frames (default 5).
    method : str, optional
        "ilk" or "tvl1" (default "ilk").
    n_jobs : int or None, optional
        Worker processes, see `bactothefuture._utils.pmap`; 1 = no workers
        (default None).

    Returns
    -------
    pd.DataFrame
        One row per cell of frames 0..T-2 with columns `t`, `label`,
        `inside`, `v<axis>` (um/min), `speed_um_min` and `speed_rel_um_min`
        (speed minus the mean velocity of cluster cells in that frame).
        Empty, with the same columns, if no frame has any cell.

    See Also
    --------
    optical_flow : The flow between two frames.

    Notes
    -----
    Works on 2D + t and 3D + t.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> imgs, masks, _ = bttf.synthetic_movie(n_t=3, shape=(48, 48), n=2)
    >>> df = bttf.flow_cell_speeds(imgs, masks, 0.1, dt_s=60, n_jobs=1)
    >>> sorted(df.t.unique().tolist())
    [0, 1]
    """
    d = max(1, int(downsample))
    nd = np.asarray(imgs[0]).ndim
    ax = ["z", "y", "x"][-nd:]
    vcols = [f"v{a}" for a in ax]
    per_min = d * as_spacing(voxel_um, nd) / dt_s * 60
    kw = {"radius": radius} if method == "ilk" else {}
    n = len(imgs) - 1
    sl = (slice(None, None, d),) * nd
    res = pmap(_frame_pair, n, lambda t: (
        np.asarray(imgs[t])[sl], np.asarray(imgs[t + 1])[sl],
        np.asarray(masks[t]), d, voxel_um, link_um, method, kw),
        n_jobs, "optical flow (frame pairs)")
    rows = []
    for t in range(n):
        if res[t] is None:
            continue
        labs, vel, inside = res[t]
        p = pd.DataFrame(vel * per_min, columns=vcols)
        p["t"], p["label"], p["inside"] = t, labs, inside
        rows.append(p)
    if not rows:  # no cell in any frame
        return pd.DataFrame(columns=[*vcols, "t", "label", "inside",
                                     "speed_um_min", "speed_rel_um_min"])
    df = pd.concat(rows, ignore_index=True)
    df["speed_um_min"] = np.linalg.norm(df[vcols], axis=1)
    drift = df[df.inside].groupby("t")[vcols].mean()
    rel = df[vcols].to_numpy() - drift.reindex(df.t).to_numpy()
    df["speed_rel_um_min"] = np.linalg.norm(rel, axis=1)
    return df
