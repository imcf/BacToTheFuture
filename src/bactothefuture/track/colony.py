"""Motion of a whole colony: drift, and neighbours that move together.

Used by the trackers and by `repair_masks` to predict where a cell will be
in the next frame. Works in voxels or in um, in 2D and 3D.

Contents:

- `mask_shifts`: drift of the stage or the colony, from the masks.
- `local_motion`: motion around a point, from the linked cells near it.
- `colony_motion`: both, for every pair of frames.
- `predict`: where some points will be in the next frame.
- `frame_props`: position and volume of the cells of one frame.
"""

from __future__ import annotations

import numpy as np
from scipy import fft
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def frame_props(m: np.ndarray, spacing: np.ndarray):
    """Measure the cells of one frame.

    Parameters
    ----------
    m : np.ndarray
        (Z)YX labels of the frame.
    spacing : np.ndarray
        Voxel size per axis, in um.

    Returns
    -------
    labs : np.ndarray
        Label ids.
    pos : np.ndarray
        (N, ndim) centroids in um.
    vol : np.ndarray
        Volumes in um^3 (um^2 in 2D).
    """
    labs = np.unique(m[m > 0])
    if labs.size == 0:
        return labs, np.zeros((0, m.ndim)), np.zeros(0)
    pos = np.array(ndi.center_of_mass(np.ones_like(m), m, labs)) * spacing
    vol = ndi.sum(np.ones_like(m), m, labs) * float(np.prod(spacing))
    return labs, pos.reshape(len(labs), m.ndim), np.asarray(vol, float)


def mask_shifts(masks: np.ndarray) -> np.ndarray:
    """Measure the y / x drift from each frame to the next.

    Finds the shift that best overlays the areas covered by cells (seen
    from above). A division leaves the covered area in place, whereas it
    moves every centroid by a quarter of a cell: matching centroids, as
    TabulaTrack does, fails when many cells divide at once. Every cell
    has the same weight, so one large object (a clump, a missed cell)
    does not decide for the others.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels.

    Returns
    -------
    np.ndarray
        Displacement (y, x) from frame t to t + 1 in voxels, shape (T, 2);
        0 next to an empty frame and for the last frame.
    """
    out = np.zeros((len(masks), 2))
    size = [fft.next_fast_len(2 * n, real=True) for n in masks.shape[-2:]]
    prev = None
    for t, frame in enumerate(masks):
        ids, where, count = np.unique(frame, return_inverse=True,
                                      return_counts=True)
        weight = np.where(ids > 0, count ** -0.5, 0).astype(np.float32)
        area = weight[where].reshape(frame.shape)
        if area.ndim == 3:
            area = area.sum(0)
        cur = None
        if area.any():
            cur = fft.rfft2(ndi.gaussian_filter(area, 1), size)
        if prev is not None and cur is not None:
            score = fft.irfft2(cur * np.conj(prev), size)
            best = np.unravel_index(score.argmax(), score.shape)
            out[t - 1] = [b - n if b > n // 2 else b
                          for b, n in zip(best, size)]
        prev = cur
    return out


def local_motion(at: np.ndarray, pos: np.ndarray, step: np.ndarray,
                 k: int = 15) -> np.ndarray:
    """Estimate how the colony moves around some points.

    A growing colony pushes its cells outwards: neighbours move together,
    but not all cells by the same amount. The motion at a point is the
    median displacement of the `k` nearest linked cells, without the cell
    that sits at this very point, which would only confirm its own link.

    Parameters
    ----------
    at : np.ndarray
        Points, shape (n, ndim).
    pos, step : np.ndarray
        Positions and displacements of the linked cells, shape (m, ndim).
    k : int, optional
        Number of neighbours (default 15).

    Returns
    -------
    np.ndarray
        Displacement at every point; 0 with fewer than 4 linked cells.

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.track.lap import local_motion
    >>> pos = np.arange(10.0)[:, None]
    >>> local_motion(np.array([[4.5]]), pos, np.full((10, 1), 0.3))
    array([[0.3]])
    """
    if len(pos) < 4 or not len(at):
        return np.zeros((len(at), pos.shape[1]))
    d, i = cKDTree(pos).query(at, min(k + 1, len(pos)))
    near = np.array(step[i], float)
    near[d < 1e-9] = np.nan
    return np.nanmedian(near, axis=1)


def colony_motion(masks: np.ndarray) -> list:
    """Measure how the cells move from each frame to the next.

    Links the cells of similar size after removing the drift, twice, the
    second time following the neighbours (`local_motion`).

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels.

    Returns
    -------
    list of dict
        Per frame: `drift` (y, x), and `pos` and `step` (z, y, x) of the
        linked cells, all in voxels. `step` does not include the drift.
    """
    nd = masks.ndim - 1
    props = []
    for m in masks:
        _, p, v = frame_props(m, np.ones(nd))
        props.append((np.pad(p, ((0, 0), (3 - nd, 0))), v))
    out = []
    for t, drift in enumerate(mask_shifts(masks)):
        pos = step = np.zeros((0, 3))
        if t + 1 < len(masks) and len(props[t][1]) and len(props[t + 1][1]):
            (pa, va), (pb, vb) = props[t], props[t + 1]
            pb = pb - [0, *drift]
            # a dividing cell says little about its neighbours
            size = np.abs(np.log(vb / va[:, None]))
            reach = 1.5 * np.median(va) ** (1 / nd)
            shift = np.zeros_like(pa)
            for _ in range(3):
                d = cdist(pa + shift, pb)
                c = np.where((d < reach) & (size < 0.4), d, 1e9)
                r, k = linear_sum_assignment(c)
                r, k = r[c[r, k] < 1e9], k[c[r, k] < 1e9]
                pos, step = pa[r], pb[k] - pa[r]
                shift = local_motion(pa, pos, step)
        out.append(dict(drift=drift.tolist(), pos=pos.tolist(),
                        step=step.tolist()))
    return out


def predict(at: np.ndarray, motion: dict) -> np.ndarray:
    """Predict the displacement of some points to the next frame.

    Parameters
    ----------
    at : np.ndarray
        Points (z, y, x) in voxels, shape (n, 3); z = 0 in 2D.
    motion : dict
        One entry of `colony_motion`.

    Returns
    -------
    np.ndarray
        Displacements, shape (n, 3).
    """
    pos, step = (np.reshape(motion[k], (-1, 3)) for k in ("pos", "step"))
    return local_motion(at, pos, step) + [0, *motion["drift"]]
