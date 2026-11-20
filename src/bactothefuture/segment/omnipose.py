"""Omnipose: bacteria-specific Cellpose variant (rods, filaments, cocci).

Install with ``pip install 'bactothefuture[omnipose]'``.
"""

from __future__ import annotations

import numpy as np

from .._utils import require


def load_omnipose(model_type: str = "bact_fluor_omni", gpu: bool = True,
                  pretrained_model: str | None = None):
    """Load an Omnipose model.

    Parameters:
        model_type (str): Pretrained model, e.g. "bact_fluor_omni",
            "bact_phase_omni", "plant_omni" (3D).
        gpu (bool): Use the GPU when available.
        pretrained_model (str | None): Path to your own model (overrides
            ``model_type``).

    Returns:
        cellpose_omni.models.CellposeModel
    """
    models = require("cellpose_omni.models")
    if pretrained_model:
        return models.CellposeModel(gpu=gpu, pretrained_model=pretrained_model)
    return models.CellposeModel(gpu=gpu, model_type=model_type)


def segment_omnipose(model, img: np.ndarray, mask_threshold: float = 0.0,
                     flow_threshold: float = 0.0, min_size: int = 15,
                     do_3D: bool | None = None, **kwargs) -> np.ndarray:
    """Segment a 2D image or a 3D volume with Omnipose.

    A 2D model on a 3D volume (``do_3D=True``) runs on YX, ZY and ZX planes
    and merges the flows; this needs roughly isotropic voxels.

    Parameters:
        model: From :func:`load_omnipose`.
        img (np.ndarray): (Z)YX image.
        mask_threshold (float): Higher = tighter / fewer masks (2-3 worked
            well on dense 3D colonies).
        flow_threshold (float): Flow error cut-off (0 = off, as for 3D).
        min_size (int): Minimum object size (voxels).
        do_3D (bool | None): None = True for 3D input.
        **kwargs: Passed to ``model.eval``.

    Returns:
        np.ndarray: Labels (int32).
    """
    do_3D = img.ndim == 3 if do_3D is None else do_3D
    kw = dict(channels=None, omni=True, flow_threshold=flow_threshold,
              mask_threshold=mask_threshold, min_size=min_size,
              show_progress=False)
    if do_3D:
        kw.update(z_axis=0, do_3D=True)
    kw.update(kwargs)
    masks, *_ = model.eval(img, **kw)
    return np.asarray(masks).astype(np.int32)
