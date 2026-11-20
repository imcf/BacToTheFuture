"""DeLTA: deep-learning segmentation and tracking of 2D bacteria movies.

DeLTA (https://gitlab.com/delta-microscopy/delta) segments **phase
contrast** images with a U-Net and tracks cells with a second U-Net, for
agar pads ("2D" preset) and mother machines ("mothermachine" preset: one
region per growth channel, rotation and drift corrected).

Install with ``pip install 'bactothefuture[delta]'`` (DeLTA 3 needs
Python >= 3.12 and a Keras backend; the extra installs the PyTorch CPU
one, use ``delta-microscopy[torch-gpu]`` for CUDA). Pretrained models
are downloaded on first use (cache: ``DELTA_ASSETS_CACHE``).

Cite: Andreani et al. (2026) DeLTA 3.0, JOSS; O'Connor et al. (2022)
PLoS Comput Biol 18(1): e1009797; Lugagne et al. (2020) PLoS Comput Biol
16(4): e1007673.
"""

from __future__ import annotations

import numpy as np

from ._utils import log, require
from .track.lineage import split_at_divisions

PRESETS = ("2D", "mothermachine")


def delta_config(presets: str = "2D", **overrides):
    """DeLTA configuration with optional overrides.

    Parameters:
        presets (str): "2D" (agar pads) or "mothermachine".
        **overrides: Config attributes (``correct_drift=False``) or model
            settings as ``"<model>.<attr>"`` keys, e.g.
            ``{"seg.min_area": 50, "seg.model_path": "my_seg.keras"}``.

    Returns:
        delta.config.Config
    """
    cfg_mod = require("delta.config")
    if presets not in PRESETS:
        raise ValueError(f"presets must be one of {PRESETS}")
    cfg = cfg_mod.Config.default(presets)
    for key, val in overrides.items():
        if "." in key:
            model, attr = key.split(".", 1)
            setattr(cfg.models[model], attr, val)
        else:
            setattr(cfg, key, val)
    return cfg


def _as_xarray(frames: np.ndarray):
    """T(C)YX numpy -> DataArray (frame, channel, y, x), float32."""
    xr = require("xarray")
    a = np.asarray(frames, np.float32)
    if a.ndim == 2:      # one YX frame
        a = a[None, None]
    elif a.ndim == 3:    # TYX
        a = a[:, None]
    if a.ndim != 4:
        raise ValueError("DeLTA works on 2D images: give (T, [C,] Y, X)")
    t, c, y, x = a.shape
    return xr.DataArray(a, dims=("frame", "channel", "y", "x"),
                        coords={"frame": np.arange(t), "channel": np.arange(c),
                                "y": np.arange(y), "x": np.arange(x)})


def _position(frames: np.ndarray, config):
    """Pre-processed DeLTA Position for in-memory frames."""
    pipeline = require("delta.pipeline")
    da = _as_xarray(frames)
    pos = pipeline.Position(position_nb=0, config=config)
    pos.preprocess(da, frames=range(len(da.frame)))
    return pos, range(len(da.frame))


def _assemble(pos, frame: int, per_roi, offsets) -> np.ndarray:
    """Full-frame image from per-ROI arrays, corrections undone."""
    from delta import imgops

    full = np.zeros(pos.shape, np.int32)
    for roi, off in zip(pos.rois, offsets):
        lab = np.asarray(per_roi(roi, frame)).astype(np.int32)
        if lab.shape != tuple(roi.box.shape):
            # segmentation masks stay at network size when DeLTA resized
            from skimage.transform import resize

            lab = resize(lab, roi.box.shape, order=0, preserve_range=True,
                         anti_aliasing=False).astype(np.int32)
        lab[lab > 0] += off
        roi.box.patch(full, lab)
    shift, angle = (0, 0), 0.0
    if pos.config.correct_drift and pos.drift_values:
        d = pos.drift_values[frame - pos.rois[0].first_frame]
        shift = (-d[0], -d[1])
    if pos.config.correct_rotation:
        angle = -pos.rotate
    if shift != (0, 0) or angle:
        full = np.asarray(imgops.affine_transform(full, shift=shift,
                                                  angle=angle, order=0))
    return full.astype(np.int32)


def load_delta(presets: str = "2D", config=None, **overrides):
    """Config + segmentation model, loaded once (for :func:`segment_delta`).

    Returns:
        tuple: (config, keras segmentation model).
    """
    cfg = config or delta_config(presets, **overrides)
    return cfg, cfg.models["seg"].model()


def segment_delta(img: np.ndarray, config=None, model=None,
                  presets: str = "2D") -> np.ndarray:
    """Segment one 2D phase-contrast frame with DeLTA.

    DeLTA resizes the image to the network size when that changes it
    little, else runs on windows at native resolution, and returns a
    binary mask; connected cells are then labelled.

    Parameters:
        img (np.ndarray): YX (or CYX, channel 0 = phase contrast) image.
        config: From :func:`delta_config` (default: ``presets``).
        model: Keras model from :func:`load_delta` (avoids reloading).
        presets (str): Used when ``config`` is None.

    Returns:
        np.ndarray: Labels (int32).

    Works on:
        2D only.
    """
    from skimage.measure import label

    cfg = config or delta_config(presets)
    a = np.asarray(img)
    pos, frames = _position(a[None] if a.ndim in (2, 3) else a, cfg)
    for roi in pos.rois:
        roi.segment(frames, model=model)
    seg = _assemble(pos, 0, lambda r, f: r.get_seg(f) > 0,
                    [0] * len(pos.rois))
    return label(seg > 0, connectivity=1).astype(np.int32)


def track_delta(imgs: np.ndarray, config=None, presets: str = "2D",
                progress_bar: bool = False, return_position: bool = False):
    """Segment and track a 2D movie with DeLTA (its full pipeline).

    DeLTA keeps the mother's id after a division; the result is converted
    to the Cell Tracking Challenge convention used in this package (the
    mother's track ends, both daughters start new tracks). In mother
    machine mode cell ids are made unique across growth channels.

    Parameters:
        imgs (np.ndarray): T(C)YX movie; channel 0 = phase contrast, other
            channels are only used by DeLTA's own fluorescence features.
        config: From :func:`delta_config` (default: ``presets``).
        presets (str): "2D" or "mothermachine".
        progress_bar (bool): Show DeLTA's progress bars.
        return_position (bool): Also return the DeLTA ``Position`` (its
            lineage with poles, lengths, growth rates per ROI).

    Returns:
        tuple: (lineage DataFrame [label, t1, t2, parent], TYX int32 masks
        labelled by track id[, delta Position]).
    """
    cfg = config or delta_config(presets)
    pos, frames = _position(imgs, cfg)
    pos.segment(frames, progress_bar=progress_bar)
    pos.track(frames, progress_bar=progress_bar)
    offsets, births, off = [], [], 0
    for roi in pos.rois:
        offsets.append(off)
        cells = roi.lineage.cells
        for cid, cell in cells.items():
            if cell.motherid is not None:
                births.append((cid + off, cell.motherid + off,
                               cell.first_frame))
        off += max(cells, default=0)
    tracked = np.stack([_assemble(pos, f, lambda r, k: r.get_labels(k),
                                  offsets) for f in frames])
    tracked, lineage = split_at_divisions(tracked, births)
    log.info("DeLTA: %d ROI(s), %d tracks, %d divisions", len(pos.rois),
             len(lineage), len(births))
    if return_position:
        return lineage, tracked, pos
    return lineage, tracked
