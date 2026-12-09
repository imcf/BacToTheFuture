"""Cellpose (v3 models or Cellpose-SAM in v4).

Generalist deep-learning segmentation of cells, in 2D and 3D. Install
with `pip install 'bactothefuture[cellpose]'`. Cellpose and Omnipose ship
different packages (`cellpose` / `cellpose_omni`) and can live in the same
environment. A GPU is strongly recommended.

Contents:

- `load_cellpose`: load a pretrained or custom model.
- `segment_cellpose`: segment a 2D image or 3D volume.
"""

from __future__ import annotations

import numpy as np

from .._utils import require


def load_cellpose(model: str | None = None, gpu: bool = True):
    """Load a Cellpose model.

    Parameters
    ----------
    model : str or None, optional
        Pretrained name ("cyto3", "nuclei", ...) or a path to your own
        model. None = the package default, Cellpose-SAM in cellpose >= 4
        (default None).
    gpu : bool, optional
        Use the GPU when available (default True).

    Returns
    -------
    cellpose.models.CellposeModel
        The loaded model, to pass to `segment_cellpose`.

    See Also
    --------
    segment_cellpose : Run the model on an image.

    Examples
    --------
    >>> from bactothefuture.segment.cellpose import load_cellpose
    >>> model = load_cellpose(gpu=False)  # doctest: +SKIP
    """
    models = require("cellpose.models")
    if model is None:
        return models.CellposeModel(gpu=gpu)
    try:
        return models.CellposeModel(gpu=gpu, pretrained_model=model)
    except (TypeError, ValueError, FileNotFoundError):  # v3 names
        return models.CellposeModel(gpu=gpu, model_type=model)


def segment_cellpose(model, img: np.ndarray, voxel_um=None,
                     diameter: float | None = None,
                     flow_threshold: float = 0.4,
                     cellprob_threshold: float = 0.0, min_size: int = 15,
                     do_3D: bool | None = None, **kwargs) -> np.ndarray:
    """Segment a 2D image or 3D volume with Cellpose.

    For 3D input the model is run with `do_3D=True`; with a (z, y, x)
    `voxel_um`, `anisotropy` is set to the z step over the xy pixel.

    Parameters
    ----------
    model : cellpose.models.CellposeModel
        Model from `load_cellpose`.
    img : np.ndarray
        (Z)YX image, single channel.
    voxel_um : float or sequence of float or None, optional
        Voxel size in um. A (z, y, x) sequence sets `anisotropy` for 3D
        (z step / xy pixel); a single value means cubic voxels, so
        Cellpose's default anisotropy of 1 is right (default None).
    diameter : float or None, optional
        Typical cell diameter in pixels; None = model default or
        automatic (default None).
    flow_threshold : float, optional
        Maximum flow error (2D only) (default 0.4).
    cellprob_threshold : float, optional
        Lower = larger, more masks (default 0.0).
    min_size : int, optional
        Minimum object size, in voxels (default 15).
    do_3D : bool or None, optional
        Run in 3D; None = True for 3D input (default None).
    **kwargs
        Passed to `model.eval`.

    Returns
    -------
    np.ndarray
        Labels (int32), 0 = background.

    See Also
    --------
    load_cellpose : Load the model.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment.cellpose import (
    ...     load_cellpose, segment_cellpose)
    >>> image, _ = bttf.synthetic_cells((64, 64), n=6, seed=0)
    >>> model = load_cellpose(gpu=False)  # doctest: +SKIP
    >>> labels = segment_cellpose(model, image)  # doctest: +SKIP
    """
    do_3D = img.ndim == 3 if do_3D is None else do_3D
    kw = dict(diameter=diameter, flow_threshold=flow_threshold,
              cellprob_threshold=cellprob_threshold, min_size=min_size)
    if do_3D:
        kw.update(do_3D=True, z_axis=0)
        if voxel_um is not None and np.ndim(voxel_um):
            kw["anisotropy"] = float(voxel_um[0]) / float(voxel_um[-1])
    kw.update(kwargs)
    out = model.eval(img, **kw)
    return np.asarray(out[0]).astype(np.int32)
