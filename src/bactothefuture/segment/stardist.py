"""StarDist 2D / 3D (star-convex shapes: cocci, short rods).

Install with ``pip install 'bactothefuture[stardist]'``. There is no
general pretrained 3D model: train one on your data (StarDist docs) and
pass its folder.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .._utils import require


def load_stardist(model: str = "2D_versatile_fluo", ndim: int = 2):
    """Load a StarDist model.

    Parameters:
        model (str): Pretrained name ("2D_versatile_fluo", "3D_demo") or
            a model folder (``.../my_model`` with ``config.json``).
        ndim (int): 2 or 3.

    Returns:
        stardist.models.StarDist2D | StarDist3D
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
    """Segment with StarDist.

    Parameters:
        model: From :func:`load_stardist`.
        img (np.ndarray): (Z)YX image.
        prob_thresh, nms_thresh (float | None): None = model defaults.
        n_tiles (tuple | None): Tiles per axis for large images.
        normalize (bool): Percentile-normalise (1-99.8) first.
        **kwargs: Passed to ``predict_instances``.

    Returns:
        np.ndarray: Labels (int32).
    """
    from ..preprocess import normalize as norm

    x = norm(img) if normalize else np.asarray(img, np.float32)
    lab, _ = model.predict_instances(x, prob_thresh=prob_thresh,
                                     nms_thresh=nms_thresh,
                                     n_tiles=n_tiles, **kwargs)
    return np.asarray(lab).astype(np.int32)
