"""Segmentation: one interface over classical and deep-learning methods.

Every method is reached through `get_segmenter`, which returns a function
`fn(image) -> labels`, or through `segment` (one image) and
`segment_stack` (a T(Z)YX movie). Deep-learning models are loaded once,
when the segmenter is built, and then reused for every frame.

The available methods are listed in `METHODS`:

| name | good for | needs |
| --- | --- | --- |
| `threshold` | sparse, separated cells | core |
| `watershed` | touching cells of any shape, 2D / 3D | core |
| `spots` | packed cocci | core |
| `omnipose` | rods, filaments, phase / fluorescence | `[omnipose]` |
| `cellpose` | general cells, Cellpose-SAM | `[cellpose]` |
| `stardist` | star-convex cells (cocci, short rods) | `[stardist]` |
| `bcm3d` | dense 3D biofilms (100 nm isotropic voxels) | `[bcm3d]` |
| `delta` | 2D phase contrast: agar pads, mother machine | `[delta]` |
| `nnunet` | your kind of cells: trained on your images | `[nnunet]` |
| `microsam` | single 2D planes, corrections with clicks | `[microsam]` |

Examples
--------
>>> import numpy as np
>>> import bactothefuture as bttf
>>> from bactothefuture.segment import get_segmenter, segment_stack
>>> image, _ = bttf.synthetic_cells((64, 64), n=6, seed=0)
>>> seg = get_segmenter("watershed", voxel_um=0.1, seed_h_um=0.15)
>>> labels = seg(image)                     # one frame
>>> print(labels.shape, labels.dtype)
(64, 64) int32
>>> masks = segment_stack(np.stack([image, image]), seg)    # T(Z)YX
>>> print(masks.shape)
(2, 64, 64)
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .._utils import Progress
from .classical import (foreground, segment_spots, segment_threshold,
                        segment_watershed)

METHODS = ("threshold", "watershed", "spots", "omnipose", "cellpose",
           "stardist", "bcm3d", "delta", "nnunet", "microsam")

# load_* keyword arguments of the deep-learning backends
_LOAD_KW = {
    "omnipose": ("model_type", "gpu", "pretrained_model"),
    "cellpose": ("model", "gpu"),
    "stardist": ("model", "ndim"),
    "bcm3d": ("model_dir", "name", "device", "download"),
    "delta": ("presets", "config", "overrides"),
    "nnunet": ("model_dir", "device", "mirroring"),
    "microsam": ("model", "device"),
}


def get_segmenter(method: str = "watershed", **params) -> Callable:
    """Build a `fn(image) -> labels` function for one method.

    Deep-learning models are loaded once here and reused by every call of
    the returned function, so build the segmenter once and apply it to
    all the frames.

    Parameters
    ----------
    method : str, optional
        One of `METHODS` (default "watershed").
    **params
        Model loading options (see the `load_*` functions of the backend)
        and segmentation options (see the `segment_*` functions), mixed:
        they are routed automatically. For "delta", `voxel_um` is
        dropped because DeLTA works in pixels.

    Returns
    -------
    callable
        Takes a (Z)YX image and returns int32 labels.

    Raises
    ------
    ValueError
        If `method` is not in `METHODS`.

    See Also
    --------
    segment : Segment one image (loads the model every call).
    segment_stack : Segment every frame of a movie.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment import get_segmenter
    >>> image, _ = bttf.synthetic_cells((64, 64), n=6, seed=0)
    >>> seg = get_segmenter("threshold")
    >>> print(seg(image).shape)
    (64, 64)
    >>> seg = get_segmenter("omnipose", gpu=False)  # doctest: +SKIP
    """
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    load_kw = {k: params.pop(k) for k in _LOAD_KW.get(method, ())
               if k in params}
    if method == "threshold":
        return lambda img: segment_threshold(img, **params)
    if method == "watershed":
        return lambda img: segment_watershed(img, **params)
    if method == "spots":
        return lambda img: segment_spots(img, **params)
    if method == "omnipose":
        from .omnipose import load_omnipose, segment_omnipose

        model = load_omnipose(**load_kw)
        return lambda img: segment_omnipose(model, img, **params)
    if method == "cellpose":
        from .cellpose import load_cellpose, segment_cellpose

        model = load_cellpose(**load_kw)
        return lambda img: segment_cellpose(model, img, **params)
    if method == "stardist":
        from .stardist import load_stardist, segment_stardist

        model = load_stardist(**load_kw)
        return lambda img: segment_stardist(model, img, **params)
    if method == "delta":
        from ..delta import load_delta, segment_delta

        cfg, model = load_delta(load_kw.get("presets", "2D"),
                                load_kw.get("config"),
                                **load_kw.get("overrides", {}))
        params.pop("voxel_um", None)  # DeLTA works in pixels
        return lambda img: segment_delta(img, cfg, model, **params)
    if method == "nnunet":
        from .nnunet import load_nnunet, segment_nnunet

        model = load_nnunet(**load_kw)
        return lambda img: segment_nnunet(model, img, **params)
    if method == "microsam":
        from .microsam import load_microsam, segment_microsam

        model = load_microsam(**load_kw)
        return lambda img: segment_microsam(model, img, **params)
    from .bcm3d import load_bcm3d, segment_bcm3d

    model = load_bcm3d(**load_kw)
    return lambda img: segment_bcm3d(model, img, **params)


def segment(img: np.ndarray, method: str = "watershed",
            **params) -> np.ndarray:
    """Segment one (Z)YX image (loads the model every call).

    Convenience wrapper around `get_segmenter`. For time series use
    `get_segmenter` and `segment_stack`, so that the model is loaded only
    once.

    Parameters
    ----------
    img : np.ndarray
        (Z)YX image.
    method : str, optional
        One of `METHODS` (default "watershed").
    **params
        Passed to `get_segmenter`.

    Returns
    -------
    np.ndarray
        Labels (int32), same shape as `img`.

    See Also
    --------
    get_segmenter : Build a reusable segmenter.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment import segment
    >>> image, _ = bttf.synthetic_cells((64, 64), n=6, seed=0)
    >>> print(segment(image, "threshold").shape)
    (64, 64)
    """
    return get_segmenter(method, **params)(img)


def segment_stack(imgs, segmenter: Callable | str = "watershed",
                  postprocess: Callable | None = None,
                  **params) -> np.ndarray:
    """Segment every frame of a T(Z)YX stack.

    Frames are read and segmented one at a time, so dask arrays are not
    loaded whole. Labels are unique within a frame; they are not tracked
    across frames.

    Parameters
    ----------
    imgs : array-like
        T(Z)YX images (numpy, dask, or a list of frames).
    segmenter : callable or str, optional
        Function from `get_segmenter`, or a method name (then `params`
        configure it; default "watershed").
    postprocess : callable or None, optional
        `fn(labels) -> labels` applied to every frame, e.g.
        `lambda m: filter_by_size(m, 500)` (default None).
    **params
        Passed to `get_segmenter` when `segmenter` is a method name.

    Returns
    -------
    np.ndarray
        T(Z)YX int32 labels (unique per frame, not tracked).

    See Also
    --------
    get_segmenter : Build the segmenter.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment import segment_stack
    >>> image, _ = bttf.synthetic_cells((64, 64), n=6, seed=0)
    >>> movie = np.stack([image, image])
    >>> print(segment_stack(movie, "threshold").shape)
    (2, 64, 64)
    """
    seg = get_segmenter(segmenter, **params) if isinstance(
        segmenter, str) else segmenter
    out = None
    progress = Progress(segmenter if isinstance(segmenter, str)
                        else "segmentation", len(imgs))
    for t in range(len(imgs)):
        m = seg(np.asarray(imgs[t]))
        if postprocess is not None:
            m = postprocess(m)
        if out is None:
            out = np.zeros((len(imgs), *m.shape), np.int32)
        out[t] = m
        progress(f"{len(np.unique(m)) - 1} objects")
    return out


__all__ = ["METHODS", "foreground", "get_segmenter", "segment",
           "segment_stack", "segment_spots", "segment_threshold",
           "segment_watershed"]
