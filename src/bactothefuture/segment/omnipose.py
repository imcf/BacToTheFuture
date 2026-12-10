"""Omnipose: bacteria-specific Cellpose variant (rods, filaments, cocci).

Omnipose predicts flows and a distance field that handle elongated and
curved bacteria well, in 2D and 3D. It needs the optional `omnipose`
extra (`pip install 'bactothefuture[omnipose]'`) and a pretrained model;
a GPU is strongly recommended.

Contents:

- `load_omnipose`: load a pretrained or custom model.
- `segment_omnipose`: segment a 2D image or 3D volume.
- `omnipose_jobs`: how many frames to segment at once on the GPU.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

import numpy as np

from .._utils import n_cpus, quiet_others, require


def _gaussian(a: np.ndarray, sigma: float, **kwargs) -> np.ndarray:
    """Gaussian filter on all cores; same result as scipy's.

    Omnipose smooths five whole volumes on one core (~8 s per 3D frame).
    Each thread filters a z slab with a halo of the kernel radius, so the
    kept part sees exactly the voxels a single call would.

    Parameters
    ----------
    a : np.ndarray
        Volume (or image) to filter.
    sigma : float
        Gaussian sigma, in voxels, on every axis.
    **kwargs
        Passed to `scipy.ndimage.gaussian_filter` (`truncate` excepted).

    Returns
    -------
    np.ndarray
        Filtered array, float.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy import ndimage as ndi
    >>> a = np.random.default_rng(0).random((40, 30, 30))
    >>> bool(np.array_equal(_gaussian(a, 1.5), ndi.gaussian_filter(a, 1.5)))
    True
    """
    from scipy import ndimage as ndi

    halo = int(4.0 * sigma + 0.5)  # scipy's kernel radius (truncate=4)
    edges = np.linspace(0, len(a), n_cpus() + 1).astype(int)
    out = np.empty(a.shape, np.result_type(a, np.float32))

    def slab(z0: int, z1: int) -> None:
        """Filter z planes [z0, z1) into `out`.

        Parameters
        ----------
        z0, z1 : int
            First and past-last plane of the slab.
        """
        a0, a1 = max(0, z0 - halo), min(len(a), z1 + halo)
        out[z0:z1] = ndi.gaussian_filter(a[a0:a1], sigma, **kwargs)[
            z0 - a0:z1 - a0]

    with ThreadPoolExecutor(len(edges) - 1) as ex:  # scipy frees the GIL
        list(ex.map(slab, edges[:-1], edges[1:]))
    return out


@contextmanager
def _fast_eval(bf16: bool = False):
    """Speed up `model.eval` without changing its masks.

    - The flows are smoothed on all cores (`_gaussian`).
    - The RGB flow picture, which we discard, is not drawn (~6 s per 3D
      frame).
    - With `bf16`, the network runs in bfloat16 (~10% faster; masks
      nearly identical, not bit-identical).

    Parameters
    ----------
    bf16 : bool, optional
        Run the network in bfloat16 on CUDA (default False).
    """
    import torch

    core = require("cellpose_omni.core")
    models = require("cellpose_omni.models")
    plot = require("cellpose_omni.plot")
    saved = models.gaussian_filter, plot.dx_to_circ, core.UnetModel.network
    network = saved[2]

    def network_bf16(self, x, return_conv=False, to_numpy=True):
        """Run the net in bfloat16 when on CUDA, return float32.

        Parameters
        ----------
        self : cellpose_omni.core.UnetModel
            The model (this replaces one of its methods).
        x : np.ndarray or torch.Tensor
            Batch of tiles.
        return_conv : bool, optional
            Passed to the original method on CPU (default False).
        to_numpy : bool, optional
            Return numpy arrays (default True).

        Returns
        -------
        tuple
            Network output and style vectors, float32.
        """
        if self.device.type != "cuda":
            return network(self, x, return_conv, to_numpy)
        X = self._to_device(x)
        self.net.eval()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            y, style = self.net(X)
        y, style = y.float(), style.float()
        if to_numpy:
            y, style = self._from_device(y), self._from_device(style)
        return y, style

    models.gaussian_filter = _gaussian
    plot.dx_to_circ = lambda *args, **kwargs: None
    if bf16:
        core.UnetModel.network = network_bf16
    try:
        yield
    finally:
        models.gaussian_filter, plot.dx_to_circ, core.UnetModel.network = saved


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


_shared = {"lock": threading.Lock(), "n": 0, "stack": None, "key": None}


@contextmanager
def _patched(masks_device: str | None, bf16: bool):
    """Apply the eval patches once for all threads that segment.

    The patches replace module attributes and redirect standard output,
    so two threads must not each apply and undo them: the first call in
    applies them, the last one out removes them.

    Parameters
    ----------
    masks_device : str or None
        See `segment_omnipose`.
    bf16 : bool
        See `segment_omnipose`.

    Raises
    ------
    ValueError
        If calls running at the same time ask for different settings.
    """
    key = (masks_device, bf16)
    with _shared["lock"]:
        if _shared["n"] == 0:
            stack = ExitStack()
            stack.enter_context(_masks_device(masks_device))
            stack.enter_context(_fast_eval(bf16))
            stack.enter_context(quiet_others())
            _shared.update(stack=stack, key=key)
        elif _shared["key"] != key:
            raise ValueError("segment_omnipose calls running at the same "
                             "time need the same masks_device and bf16")
        _shared["n"] += 1
    try:
        yield
    finally:
        with _shared["lock"]:
            _shared["n"] -= 1
            if _shared["n"] == 0:
                _shared["stack"].close()


def omnipose_jobs(shape, max_jobs: int = 3,
                  bytes_per_voxel: float = 100.0) -> int:
    """How many frames of `shape` to segment at once on the GPU.

    While one frame is in Omnipose's CPU steps, another can use the GPU:
    two frames at once segment ~1.6x faster than one after the other
    (102 x 714 x 649 voxels, identical masks). Each frame needs about
    70 bytes of GPU memory per voxel (3.2 GiB there); `bytes_per_voxel`
    adds a margin. Without CUDA this returns 1.

    Parameters
    ----------
    shape : tuple of int
        Shape of one (Z)YX frame, as given to `segment_omnipose`.
    max_jobs : int, optional
        Upper limit (default 3).
    bytes_per_voxel : float, optional
        GPU memory to plan per voxel and frame (default 100).

    Returns
    -------
    int
        Number of frames to run at once, at least 1.

    See Also
    --------
    bactothefuture.segment.segment_stack : Its `n_jobs` runs them.

    Examples
    --------
    >>> from bactothefuture.segment.omnipose import omnipose_jobs
    >>> omnipose_jobs((102, 714, 649)) >= 1
    True
    """
    try:
        import torch
    except ImportError:
        return 1

    if not torch.cuda.is_available():
        return 1
    free, _ = torch.cuda.mem_get_info()
    need = bytes_per_voxel * float(np.prod(shape))
    return int(max(1, min(max_jobs, free // need)))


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
                     bf16: bool = False, **kwargs) -> np.ndarray:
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
    bf16 : bool, optional
        Run the network in bfloat16 on the GPU: ~10% faster on a 3D
        frame, masks nearly but not exactly identical (mean IoU 0.998 on
        synthetic rods); check on your data (default False).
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
    with _patched(masks_device, bf16):
        masks, *_ = model.eval(img, **kw)
    return np.asarray(masks).astype(np.int32)
