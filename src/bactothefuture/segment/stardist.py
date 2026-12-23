"""StarDist 2D / 3D (star-convex shapes: cocci, short rods).

StarDist describes every cell as a star-convex polygon (polyhedron in
3D), which suits round and short cells but not long, curved ones. Install
with `pip install 'bactothefuture[stardist]'`. There is no general
pretrained 3D model: train one on your data (StarDist docs) and pass its
folder.

With `opp=True`, `segment_stardist` joins the overlapping star-convex
pieces of one cell (OPP) instead of keeping a single piece, so that long,
non-star-convex bacteria are not cut. A 3D network trained on real
biofilms is available: `bactothefuture.datasets.download_stardist_opp`.

Contents:

- `load_stardist`: load a pretrained or custom model.
- `segment_stardist`: segment a 2D image or 3D volume.
- `fuse_shapes`: the OPP step alone.
"""

from __future__ import annotations

import heapq
from pathlib import Path

import numpy as np

from .._utils import require


def load_stardist(model: str = "2D_versatile_fluo", ndim: int = 2):
    """Load a StarDist model.

    Parameters
    ----------
    model : str, optional
        Pretrained name ("2D_versatile_fluo", "3D_demo") or a model
        folder (`.../my_model` with `config.json`)
        (default "2D_versatile_fluo").
    ndim : int, optional
        2 or 3: selects `StarDist2D` or `StarDist3D` (default 2).

    Returns
    -------
    stardist.models.StarDist2D or stardist.models.StarDist3D
        The loaded model, to pass to `segment_stardist`.

    See Also
    --------
    segment_stardist : Run the model on an image.

    Examples
    --------
    >>> from bactothefuture.segment.stardist import load_stardist
    >>> model = load_stardist("2D_versatile_fluo")  # doctest: +SKIP
    """
    sd = require("stardist.models")
    cls = sd.StarDist3D if ndim == 3 else sd.StarDist2D
    p = Path(model)
    if p.exists():
        return cls(None, name=p.name, basedir=str(p.parent))
    return cls.from_pretrained(model)


def segment_stardist(model, img: np.ndarray, prob_thresh=None,
                     nms_thresh=None, n_tiles=None,
                     normalize: bool = True, opp: bool = False,
                     opp_patience: int = 2,
                     **kwargs) -> np.ndarray:
    """Segment a 2D image or 3D volume with StarDist.

    Parameters
    ----------
    model : stardist.models.StarDist2D or stardist.models.StarDist3D
        Model from `load_stardist`.
    img : np.ndarray
        (Z)YX image.
    prob_thresh : float or None, optional
        Object probability threshold; None = the model's default
        (default None).
    nms_thresh : float or None, optional
        Non-maximum suppression overlap threshold; None = the model's
        default (default None). Not used with `opp=True`.
    n_tiles : tuple or None, optional
        Tiles per axis, for large images (default None, no tiling).
    normalize : bool, optional
        Percentile-normalise (1-99.8) the image first (default True).
    opp : bool, optional
        Fuse overlapping predictions (OPP, Jelli et al. 2023) instead of
        non-maximum suppression, for long or curved cells (default False).
    opp_patience : int, optional
        See `patience` in `fuse_shapes`: raise it, e.g. to 30, if long
        cells are cut (default 2).
    **kwargs
        Passed to `predict_instances`, or to `predict` with `opp=True`.

    Returns
    -------
    np.ndarray
        Labels (int32), 0 = background.

    Raises
    ------
    ValueError
        If `nms_thresh` is given together with `opp=True`.

    Notes
    -----
    With `opp=True` some label numbers may be unused.

    References
    ----------
    Jelli et al. (2023), Mol. Microbiol., doi:10.1111/mmi.15064.

    See Also
    --------
    load_stardist : Load the model.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment.stardist import (
    ...     load_stardist, segment_stardist)
    >>> image, _ = bttf.synthetic_cells((64, 64), n=6, kind="coccus")
    >>> model = load_stardist()  # doctest: +SKIP
    >>> labels = segment_stardist(model, image)  # doctest: +SKIP
    >>> rods = segment_stardist(model, image, opp=True)  # doctest: +SKIP
    """
    from ..preprocess import normalize as norm

    if opp and nms_thresh is not None:
        raise ValueError("nms_thresh is not used with opp=True")
    x = norm(img) if normalize else np.asarray(img, np.float32)
    if opp:
        return _segment_opp(model, x, prob_thresh, n_tiles,
                            opp_patience, kwargs)
    lab, _ = model.predict_instances(x, prob_thresh=prob_thresh,
                                     nms_thresh=nms_thresh,
                                     n_tiles=n_tiles, **kwargs)
    return np.asarray(lab).astype(np.int32)


def _segment_opp(model, x: np.ndarray, prob_thresh, n_tiles,
                 patience: int, predict_kwargs: dict) -> np.ndarray:
    """Predict with StarDist and fuse the overlapping shapes (OPP).

    Parameters
    ----------
    model : stardist.models.StarDist2D or stardist.models.StarDist3D
        Model from `load_stardist`.
    x : np.ndarray
        Normalised (Z)YX image.
    prob_thresh : float or None
        Object probability threshold; None = the model's default.
    n_tiles : tuple or None
        Tiles per axis.
    patience : int
        See `fuse_shapes`.
    predict_kwargs : dict
        Options of `model.predict`.

    Returns
    -------
    np.ndarray
        Labels (int32), same spatial shape as `x`.
    """
    grid = tuple(int(g) for g in model.config.grid)
    rays = None
    if len(grid) == 3:
        # the rays carry the anisotropy the 3D model was trained with
        rays3d = require("stardist.rays3d")
        rays = rays3d.rays_from_json(model.config.rays_json)
    if prob_thresh is None:
        prob_thresh = model.thresholds.prob
    prob, dist = model.predict(x, n_tiles=n_tiles, **predict_kwargs)[:2]
    return fuse_shapes(prob, dist, x.shape[:len(grid)], grid, prob_thresh,
                       rays, patience)


def fuse_shapes(prob: np.ndarray, dist: np.ndarray, shape: tuple,
                grid: tuple, prob_thresh: float = 0.5, rays=None,
                patience: int = 2) -> np.ndarray:
    """Join the overlapping shapes StarDist predicts for one cell (OPP).

    Starting from the most probable point, the shapes predicted at the
    points inside the cell are added one after the other, most probable
    first, until they add nothing new. Then the next cell starts, among
    the points no cell covers yet.

    Parameters
    ----------
    prob : np.ndarray
        Object probability of every grid point.
    dist : np.ndarray
        Distances to the border along the rays (last axis).
    shape : tuple of int
        Shape of the image.
    grid : tuple of int
        Step between the grid points, per axis.
    prob_thresh : float, optional
        Points below are not used (default 0.5).
    rays : stardist.rays3d.Rays_Base or None, optional
        Rays of a 3D model (default None, 2D).
    patience : int, optional
        A cell is complete after this many shapes in a row, plus one, that
        add nothing (default 2, as published). More keeps rods over about
        six times longer than wide in one piece, but merges more
        neighbours: on two real *V. cholerae* biofilms, 2 was better than
        30.

    Returns
    -------
    np.ndarray
        Labels (int32), 0 = background.

    References
    ----------
    Method of Jelli et al. (2023), doi:10.1111/mmi.15064, as in their
    package merge-stardist-masks (MIT licence, (c) Niklas Netter).

    See Also
    --------
    segment_stardist : Prediction and this step in one call.

    Examples
    --------
    >>> from bactothefuture.segment.stardist import fuse_shapes
    >>> prob, dist = model.predict(x)  # doctest: +SKIP
    >>> labels = fuse_shapes(prob, dist, x.shape, (2, 2))  # doctest: +SKIP
    """
    prob = np.asarray(prob)
    step = np.asarray(grid)
    shape = np.asarray(shape)
    if rays is None:
        polygons = require("stardist.geometry").polygons_to_label
        angles = np.linspace(0, 2 * np.pi, dist.shape[-1], endpoint=False)
        ends = np.stack([np.sin(angles), np.cos(angles)], 1)
    else:
        polyhedron = require("stardist.geometry").polyhedron_to_label
        ends = np.asarray(rays.vertices)

    index = np.argwhere(prob > prob_thresh)
    order = np.argsort(-prob[tuple(index.T)], kind="stable")
    index = index[order]  # most probable first
    points = index * step
    inside = (points < shape).all(1)
    index, points = index[inside], points[inside]
    dists = np.maximum(dist[tuple(index.T)], 1e-3).astype(np.float32)
    rank = np.full(prob.shape, -1, np.int64)
    rank[tuple(index.T)] = np.arange(len(index))

    def draw(i):
        """Shape predicted at point `i`: its box and its mask in it."""
        reach = dists[i][:, None] * ends
        lo = np.maximum(points[i] + np.floor(reach.min(0)).astype(int) - 1,
                        0)
        hi = np.minimum(points[i] + np.ceil(reach.max(0)).astype(int) + 2,
                        shape)
        size, centre = tuple(int(n) for n in hi - lo), (points[i] - lo)[None]
        if rays is None:
            m = polygons(dists[i][None], centre, size)
        else:
            m = polyhedron(dists[i][None], centre, rays, size, verbose=False)
        return tuple(slice(a, b) for a, b in zip(lo, hi)), m > 0

    labels = np.zeros(shape, np.int32)
    cell = np.zeros(shape, bool)  # the cell under construction
    free = np.ones(len(index), bool)
    n = 0
    for first in range(len(index)):
        if not free[first]:
            continue
        n += 1
        queue, queued, boxes, useless, i = [], {first}, [], 0, first
        while True:
            free[i] = False
            box, m = draw(i)
            if (m & ~cell[box]).any():
                useless = 0
                cell[box] |= m
                boxes.append(box)
                # points of the grid the new shape covers
                start = [-(-b.start // g) for b, g in zip(box, step)]
                on_grid = tuple(slice(a * g - b.start, None, g) for a, b, g
                                in zip(start, box, step))
                part = m[on_grid]
                at = tuple(slice(a, a + k)
                           for a, k in zip(start, part.shape))
                for j in rank[at][part]:
                    if j >= 0 and free[j] and j not in queued:
                        queued.add(j)
                        heapq.heappush(queue, j)
            elif i != first:
                useless += 1
            if not queue or useless > patience:
                break
            i = heapq.heappop(queue)
        free[list(queued)] = False
        if boxes:
            box = tuple(slice(min(b[k].start for b in boxes),
                              max(b[k].stop for b in boxes))
                        for k in range(len(shape)))
            labels[box][cell[box] & (labels[box] == 0)] = n
            cell[box] = False
    return labels
