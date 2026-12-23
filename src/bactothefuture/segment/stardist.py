"""StarDist 2D / 3D (star-convex shapes: cocci, short rods).

StarDist describes every cell as a star-convex polygon (polyhedron in
3D), which suits round and short cells but not long, curved ones. Install
with `pip install 'bactothefuture[stardist]'`. There is no general
pretrained 3D model: train one on your data (StarDist docs) and pass its
folder.

With `opp=True`, `segment_stardist` fuses the overlapping star-convex
pieces of one cell (OPP, package `merge-stardist-masks`) instead of
non-maximum suppression, so that long, non-star-convex bacteria are not
cut. Install `merge-stardist-masks` as well (Python < 3.13, numpy < 2).

Contents:

- `load_stardist`: load a pretrained or custom model.
- `segment_stardist`: segment a 2D image or 3D volume.
"""

from __future__ import annotations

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
                     opp_kwargs: dict | None = None,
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
    opp_kwargs : dict or None, optional
        Options of `naive_fusion`, e.g. `no_slicing=True` if very long,
        curved filaments come out truncated. `max_full_overlaps` is set to
        30 here (the package's 2 cuts long rods); raise it if cells are
        still cut (default None).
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
    With `opp=True` at most 65535 cells per image can be labelled, and
    some label numbers may be unused.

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
                            opp_kwargs or {}, kwargs)
    lab, _ = model.predict_instances(x, prob_thresh=prob_thresh,
                                     nms_thresh=nms_thresh,
                                     n_tiles=n_tiles, **kwargs)
    return np.asarray(lab).astype(np.int32)


def _segment_opp(model, x: np.ndarray, prob_thresh, n_tiles,
                 opp_kwargs: dict, predict_kwargs: dict) -> np.ndarray:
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
    opp_kwargs : dict
        Options of `naive_fusion`.
    predict_kwargs : dict
        Options of `model.predict`.

    Returns
    -------
    np.ndarray
        Labels (int32), same spatial shape as `x`.
    """
    fusion = require("merge_stardist_masks.naive_fusion")
    grid = tuple(int(g) for g in model.config.grid)
    rays = None
    if len(grid) == 3:
        # the rays carry the anisotropy the 3D model was trained with
        rays3d = require("stardist.rays3d")
        rays = rays3d.rays_from_json(model.config.rays_json)
    if prob_thresh is None:
        prob_thresh = model.thresholds.prob
    prob, dist = model.predict(x, n_tiles=n_tiles, **predict_kwargs)[:2]
    # The package stops growing a cell after `max_full_overlaps` + 1
    # candidates in a row add nothing; along a rod this happens early.
    opts = {"max_full_overlaps": 30, **opp_kwargs}
    # picks the isotropic or anisotropic grid version itself
    lab = fusion.naive_fusion(dist, prob, rays, prob_thresh=prob_thresh,
                              grid=grid, **opts)
    # the output is (prediction shape x grid), which can exceed the image
    shape = x.shape[:len(grid)]
    return np.asarray(lab)[tuple(slice(s) for s in shape)].astype(np.int32)
