"""StarDist 2D / 3D (star-convex shapes: cocci, short rods).

StarDist describes every cell as a star-convex polygon (polyhedron in
3D), which suits round and short cells but not long, curved ones. Install
with `pip install 'bactothefuture[stardist]'`. There is no general
pretrained 3D model: train one on your data (StarDist docs) and pass its
folder.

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
                     normalize: bool = True, **kwargs) -> np.ndarray:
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
        default (default None).
    n_tiles : tuple or None, optional
        Tiles per axis, for large images (default None, no tiling).
    normalize : bool, optional
        Percentile-normalise (1-99.8) the image first (default True).
    **kwargs
        Passed to `predict_instances`.

    Returns
    -------
    np.ndarray
        Labels (int32), 0 = background.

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
    """
    from ..preprocess import normalize as norm

    x = norm(img) if normalize else np.asarray(img, np.float32)
    lab, _ = model.predict_instances(x, prob_thresh=prob_thresh,
                                     nms_thresh=nms_thresh,
                                     n_tiles=n_tiles, **kwargs)
    return np.asarray(lab).astype(np.int32)
