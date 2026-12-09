"""Omnipose: bacteria-specific Cellpose variant (rods, filaments, cocci).

Omnipose predicts flows and a distance field that handle elongated and
curved bacteria well, in 2D and 3D. It needs the optional `omnipose`
extra (`pip install 'bactothefuture[omnipose]'`) and a pretrained model;
a GPU is strongly recommended.

Contents:

- `load_omnipose`: load a pretrained or custom model.
- `segment_omnipose`: segment a 2D image or 3D volume.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from .._utils import quiet_others, require


@contextmanager
def _masks_device(device: str | None):
    """Run Omnipose's mask reconstruction on `device` (None = unchanged).

    `model.eval` follows the predicted flows on the model's device. On a
    large 3D volume one step of that is a single long GPU kernel, which
    the Windows display watchdog (TDR, 2 s by default) kills with "CUDA
    error: the launch timed out". The network itself runs as many short
    kernels and is fine, so only this step is moved.

    Parameters
    ----------
    device : str or None
        Torch device for the reconstruction, e.g. "cpu"; None leaves
        Omnipose untouched.
    """
    if device is None:
        yield
        return
    import torch
    core = require("omnipose.core")
    orig = core.compute_masks  # looked up at call time by cellpose_omni
    dev = torch.device(device)

    def compute_masks(*args, **kwargs):
        """Call the original `compute_masks` on the chosen device.

        Parameters
        ----------
        *args
            Passed through.
        **kwargs
            Passed through, with `device` and `use_gpu` overridden.

        Returns
        -------
        tuple
            Whatever the original function returns.
        """
        kwargs.update(device=dev, use_gpu=dev.type != "cpu")
        return orig(*args, **kwargs)

    core.compute_masks = compute_masks
    try:
        yield
    finally:
        core.compute_masks = orig


def load_omnipose(model_type: str = "bact_fluor_omni", gpu: bool = True,
                  pretrained_model: str | None = None):
    """Load an Omnipose model.

    Pretrained weights are downloaded by Omnipose on first use.

    Parameters
    ----------
    model_type : str, optional
        Pretrained model, e.g. "bact_fluor_omni", "bact_phase_omni" or
        "plant_omni" (3D) (default "bact_fluor_omni").
    gpu : bool, optional
        Use the GPU when available (default True).
    pretrained_model : str or None, optional
        Path to your own model; overrides `model_type` (default None).

    Returns
    -------
    cellpose_omni.models.CellposeModel
        The loaded model, to pass to `segment_omnipose`.

    See Also
    --------
    segment_omnipose : Run the model on an image.

    Examples
    --------
    >>> from bactothefuture.segment.omnipose import load_omnipose
    >>> model = load_omnipose("bact_phase_omni")  # doctest: +SKIP
    """
    models = require("cellpose_omni.models")  # before quieting (see there)
    with quiet_others():
        if pretrained_model:
            return models.CellposeModel(gpu=gpu,
                                        pretrained_model=pretrained_model)
        return models.CellposeModel(gpu=gpu, model_type=model_type)


def segment_omnipose(model, img: np.ndarray, mask_threshold: float = 0.0,
                     flow_threshold: float = 0.0, min_size: int = 15,
                     do_3D: bool | None = None,
                     masks_device: str | None = None,
                     **kwargs) -> np.ndarray:
    """Segment a 2D image or a 3D volume with Omnipose.

    A 2D model on a 3D volume (`do_3D=True`) runs on YX, ZY and ZX planes
    and merges the flows; this needs roughly isotropic voxels.

    Parameters
    ----------
    model : cellpose_omni.models.CellposeModel
        Model from `load_omnipose`.
    img : np.ndarray
        (Z)YX image.
    mask_threshold : float, optional
        Higher = tighter / fewer masks; 2-3 worked well on dense 3D
        colonies (default 0.0).
    flow_threshold : float, optional
        Flow error cut-off; 0 = off, as for 3D (default 0.0).
    min_size : int, optional
        Minimum object size, in voxels (default 15).
    do_3D : bool or None, optional
        Run in 3D; None = True for 3D input (default None).
    masks_device : str or None, optional
        Device for the mask reconstruction (flow following), e.g. "cpu"
        while the network stays on the GPU: avoids "CUDA error: the
        launch timed out" on Windows with large volumes. None = the
        model's device (default None).
    **kwargs
        Passed to `model.eval`.

    Returns
    -------
    np.ndarray
        Labels (int32), 0 = background.

    See Also
    --------
    load_omnipose : Load the model.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment.omnipose import (
    ...     load_omnipose, segment_omnipose)
    >>> image, _ = bttf.synthetic_cells((64, 64), n=6, seed=0)
    >>> model = load_omnipose(gpu=False)  # doctest: +SKIP
    >>> labels = segment_omnipose(model, image)  # doctest: +SKIP
    """
    do_3D = img.ndim == 3 if do_3D is None else do_3D
    kw = dict(channels=None, omni=True, flow_threshold=flow_threshold,
              mask_threshold=mask_threshold, min_size=min_size,
              show_progress=False)
    if do_3D:
        kw.update(z_axis=0, do_3D=True)
    kw.update(kwargs)
    # Omnipose logs every plane and progress tick: keep only errors
    with _masks_device(masks_device), quiet_others():
        masks, *_ = model.eval(img, **kw)
    return np.asarray(masks).astype(np.int32)
