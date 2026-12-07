"""Segmentation: one interface over classical and deep-learning methods.

>>> seg = get_segmenter("watershed", voxel_um=0.1, seed_h_um=0.15)
>>> labels = seg(image)                     # one frame
>>> masks = segment_stack(images, seg)      # T(Z)YX

Methods (``METHODS``):

=============  ===========================================  ===========
name           good for                                     needs
=============  ===========================================  ===========
threshold      sparse, separated cells                      core
watershed      touching cells of any shape, 2D / 3D         core
spots          packed cocci                                 core
omnipose       rods, filaments, phase / fluorescence        [omnipose]
cellpose       general cells, Cellpose-SAM                  [cellpose]
stardist       star-convex cells (cocci, short rods)        [stardist]
bcm3d          dense 3D biofilms (100 nm isotropic voxels)  [bcm3d]
delta          2D phase contrast: agar pads, mother machine [delta]
=============  ===========================================  ===========
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from .._utils import log
from .classical import (foreground, segment_spots, segment_threshold,
                        segment_watershed)

METHODS = ("threshold", "watershed", "spots", "omnipose", "cellpose",
           "stardist", "bcm3d", "delta")

# load_* keyword arguments of the deep-learning backends
_LOAD_KW = {
    "omnipose": ("model_type", "gpu", "pretrained_model"),
    "cellpose": ("model", "gpu"),
    "stardist": ("model", "ndim"),
    "bcm3d": ("model_dir", "name", "device", "download"),
    "delta": ("presets", "config", "overrides"),
}


def get_segmenter(method: str = "watershed", **params) -> Callable:
    """A ``fn(image) -> labels`` for ``method``; models load only once.

    Parameters:
        method (str): One of :data:`METHODS`.
        **params: Model loading options (see ``load_*``) and segmentation
            options (see ``segment_*``), mixed: they are routed
            automatically.

    Returns:
        Callable: Takes a (Z)YX image, returns int32 labels.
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
    from .bcm3d import load_bcm3d, segment_bcm3d

    model = load_bcm3d(**load_kw)
    return lambda img: segment_bcm3d(model, img, **params)


def segment(img: np.ndarray, method: str = "watershed",
            **params) -> np.ndarray:
    """Segment one (Z)YX image (loads the model every call).

    For time series use :func:`get_segmenter` + :func:`segment_stack`.
    """
    return get_segmenter(method, **params)(img)


def segment_stack(imgs, segmenter: Callable | str = "watershed",
                  postprocess: Callable | None = None,
                  **params) -> np.ndarray:
    """Segment every frame of a T(Z)YX stack.

    Parameters:
        imgs: T(Z)YX images (numpy, dask, or a list of frames).
        segmenter (Callable | str): From :func:`get_segmenter`, or a method
            name (then ``params`` configure it).
        postprocess (Callable | None): ``fn(labels) -> labels`` per frame,
            e.g. ``lambda m: filter_by_size(m, 500)``.

    Returns:
        np.ndarray: T(Z)YX int32 labels (unique per frame, not tracked).
    """
    seg = get_segmenter(segmenter, **params) if isinstance(
        segmenter, str) else segmenter
    out = None
    for t in range(len(imgs)):
        m = seg(np.asarray(imgs[t]))
        if postprocess is not None:
            m = postprocess(m)
        if out is None:
            out = np.zeros((len(imgs), *m.shape), np.int32)
        out[t] = m
        log.info("frame %d: %d objects", t, len(np.unique(m)) - 1)
    return out


__all__ = ["METHODS", "foreground", "get_segmenter", "segment",
           "segment_stack", "segment_spots", "segment_threshold",
           "segment_watershed"]
