"""DeLTA: deep-learning segmentation and tracking of 2D bacteria movies.

DeLTA (https://gitlab.com/delta-microscopy/delta) segments **phase
contrast** images with a U-Net and tracks cells with a second U-Net, for
agar pads ("2D" preset) and mother machines ("mothermachine" preset: one
region per growth channel, rotation and drift corrected).

Install with `pip install 'bactothefuture[delta]'` (DeLTA 3 needs
Python >= 3.12 and a Keras backend; the extra installs the PyTorch CPU
one, use `delta-microscopy[torch-gpu]` for CUDA). Pretrained models
are downloaded on first use (cache: `DELTA_ASSETS_CACHE`).

Contents:

- `delta_config`: build a DeLTA configuration from a preset.
- `load_delta`: load the configuration and segmentation model once.
- `segment_delta`: segment one phase-contrast frame.
- `track_delta`: segment and track a whole movie.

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
    """Build a DeLTA configuration with optional overrides.

    Parameters
    ----------
    presets : str, optional
        "2D" (agar pads) or "mothermachine" (default "2D").
    **overrides
        Config attributes (`correct_drift=False`) or model settings as
        `"<model>.<attr>"` keys, e.g.
        `{"seg.min_area": 50, "seg.model_path": "my_seg.keras"}`.

    Returns
    -------
    delta.config.Config
        The configuration.

    Raises
    ------
    ValueError
        If `presets` is not in `PRESETS`.

    See Also
    --------
    load_delta : Load the configuration and model.

    Examples
    --------
    >>> from bactothefuture.delta import delta_config
    >>> cfg = delta_config("2D", correct_drift=False)  # doctest: +SKIP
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
    """Convert YX, TYX or TCYX frames to a float32 xarray DataArray.

    Parameters
    ----------
    frames : np.ndarray
        2D (YX), 3D (TYX) or 4D (TCYX) array.

    Returns
    -------
    xarray.DataArray
        Dims (frame, channel, y, x).

    Raises
    ------
    ValueError
        If the array is not 2D to 4D.
    """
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
    """Build a pre-processed DeLTA Position for in-memory frames.

    Parameters
    ----------
    frames : np.ndarray
        T(C)YX frames.
    config : delta.config.Config
        DeLTA configuration.

    Returns
    -------
    tuple
        The `Position` and the `range` of frame indices.
    """
    pipeline = require("delta.pipeline")
    da = _as_xarray(frames)
    pos = pipeline.Position(position_nb=0, config=config)
    pos.preprocess(da, frames=range(len(da.frame)))
    return pos, range(len(da.frame))


def _assemble(pos, frame: int, per_roi, offsets) -> np.ndarray:
    """Assemble a full-frame int32 image from per-ROI label arrays.

    Rotation and drift corrections applied by DeLTA are undone.

    Parameters
    ----------
    pos : delta.pipeline.Position
        Processed position.
    frame : int
        Frame index.
    per_roi : callable
        `fn(roi, frame)` returning the labels of one ROI.
    offsets : sequence of int
        Label offset added to every ROI, so ids stay unique.

    Returns
    -------
    np.ndarray
        Label image (int32) with the shape of the position.
    """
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
    """Load the DeLTA configuration and segmentation model once.

    Load once and pass the result to `segment_delta` to avoid reloading the
    model for every frame.

    Parameters
    ----------
    presets : str, optional
        "2D" or "mothermachine"; used when `config` is None
        (default "2D").
    config : delta.config.Config or None, optional
        Ready-made configuration (default None, built from `presets`).
    **overrides
        Passed to `delta_config` when `config` is None.

    Returns
    -------
    config : delta.config.Config
        The configuration.
    model : keras.Model
        The segmentation model.

    See Also
    --------
    segment_delta : Use the loaded model.

    Examples
    --------
    >>> from bactothefuture.delta import load_delta
    >>> cfg, model = load_delta("2D")  # doctest: +SKIP
    """
    cfg = config or delta_config(presets, **overrides)
    return cfg, cfg.models["seg"].model()


def segment_delta(img: np.ndarray, config=None, model=None,
                  presets: str = "2D") -> np.ndarray:
    """Segment one 2D phase-contrast frame with DeLTA.

    DeLTA resizes the image to the network size when that changes it
    little, else runs on windows at native resolution, and returns a
    binary mask; connected cells are then labelled.

    Parameters
    ----------
    img : np.ndarray
        YX image, or CYX with channel 0 = phase contrast.
    config : delta.config.Config or None, optional
        From `delta_config` (default None, built from `presets`).
    model : keras.Model or None, optional
        Segmentation model from `load_delta`, to avoid reloading it
        (default None).
    presets : str, optional
        Used when `config` is None (default "2D").

    Returns
    -------
    np.ndarray
        Labels (int32), 0 = background; touching cells are not split.

    See Also
    --------
    track_delta : Segment and track a whole movie.

    Notes
    -----
    Works on 2D images only.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.delta import load_delta, segment_delta
    >>> frame, _ = bttf.synthetic_cells((256, 256), n=10)
    >>> cfg, model = load_delta("2D")  # doctest: +SKIP
    >>> labels = segment_delta(frame, cfg, model)  # doctest: +SKIP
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

    Parameters
    ----------
    imgs : np.ndarray
        T(C)YX movie; channel 0 = phase contrast, other channels are only
        used by DeLTA's own fluorescence features.
    config : delta.config.Config or None, optional
        From `delta_config` (default None, built from `presets`).
    presets : str, optional
        "2D" or "mothermachine"; used when `config` is None
        (default "2D").
    progress_bar : bool, optional
        Show DeLTA's progress bars (default False).
    return_position : bool, optional
        Also return the DeLTA `Position`, holding its lineage with poles,
        lengths and growth rates per ROI (default False).

    Returns
    -------
    lineage : pd.DataFrame
        Lineage with one row per track and columns `label`, `t1`, `t2`
        and `parent`.
    tracked : np.ndarray
        TYX int32 masks labelled by track id.
    position : delta.pipeline.Position
        Only when `return_position` is True.

    See Also
    --------
    segment_delta : Segment a single frame.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.delta import track_delta
    >>> movie, _ = bttf.synthetic_movie(n_t=6, shape=(96, 96))[:2]
    >>> lineage, tracked = track_delta(movie)  # doctest: +SKIP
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
