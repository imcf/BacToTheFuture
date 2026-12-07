"""Cellpose (v3 models or Cellpose-SAM in v4).

Install with ``pip install 'bactothefuture[cellpose]'``. Cellpose and
Omnipose ship different packages (``cellpose`` / ``cellpose_omni``) and can
live in the same environment.
"""

from __future__ import annotations

import numpy as np

from .._utils import require


def load_cellpose(model: str | None = None, gpu: bool = True):
    """Load a Cellpose model.

    Parameters:
        model (str | None): Pretrained name ("cyto3", "nuclei", ...) or a
            path to your own model. None = the package default
            (Cellpose-SAM in cellpose >= 4).
        gpu (bool): Use the GPU when available.

    Returns:
        cellpose.models.CellposeModel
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

    Parameters:
        model: From :func:`load_cellpose`.
        img (np.ndarray): (Z)YX image (single channel).
        voxel_um (sequence | None): (z, y, x) voxel size; sets
            ``anisotropy`` for 3D (z step / xy pixel).
        diameter (float | None): Typical cell diameter (pixels); None =
            model default / automatic.
        flow_threshold (float): Max flow error (2D only).
        cellprob_threshold (float): Lower = larger, more masks.
        min_size (int): Minimum object size (voxels).
        do_3D (bool | None): None = True for 3D input.
        **kwargs: Passed to ``model.eval``.

    Returns:
        np.ndarray: Labels (int32).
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
