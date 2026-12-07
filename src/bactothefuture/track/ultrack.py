"""Ultrack: joint segmentation + tracking (integer linear program).

Per frame, Ultrack builds a hierarchy of candidate segments from a contour
map (from over- to under-segmented) and picks the candidates that give the
most consistent tracks. This fixes the split / merge flicker that breaks
frame-by-frame tracking in dense colonies.

Install with ``pip install 'bactothefuture[ultrack]'``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .._utils import as_spacing, require


def labels_to_maps(masks: np.ndarray, sigma: float = 1.0):
    """Foreground + contour maps from one or several label stacks.

    Parameters:
        masks (np.ndarray | list): T(Z)YX labels, or a list of them (e.g.
            several segmentation methods / parameters): Ultrack picks the
            most consistent cells among all of them.
        sigma (float): Contour smoothing (voxels).

    Returns:
        tuple: (foreground, contours), T(Z)YX float32 in [0, 1].
    """
    stacks = masks if isinstance(masks, (list, tuple)) else [masks]
    fg = np.zeros(np.shape(stacks[0]), np.float32)
    ct = np.zeros_like(fg)
    from scipy import ndimage as ndi
    from skimage.segmentation import find_boundaries

    for st in stacks:
        for t, m in enumerate(st):
            m = np.asarray(m)
            fg[t] += m > 0
            b = find_boundaries(m, mode="outer").astype(np.float32)
            ct[t] += ndi.gaussian_filter(b, sigma) if sigma else b
    fg /= len(stacks)
    ct /= max(ct.max(), 1e-9)
    return fg, ct


def track_ultrack(foreground: np.ndarray, contours: np.ndarray,
                  voxel_um=1.0, min_cell_um3: float = 0.2,
                  max_cell_um3: float = 6.0, max_step_um: float = 3.0,
                  division_weight: float = -0.5, n_workers: int = 4,
                  working_dir: str = "ultrack_work", **config):
    """Segment and track jointly with Ultrack.

    Parameters:
        foreground (np.ndarray): T(Z)YX foreground in [0, 1].
        contours (np.ndarray): T(Z)YX contours in [0, 1] (high on edges).
            From :func:`labels_to_maps` or
            :func:`bactothefuture.segment.bcm3d.bcm3d_maps`.
        voxel_um (float | sequence): Voxel size (um); the mean is used
            for distances.
        min_cell_um3, max_cell_um3 (float): Plausible cell sizes (um^3, or
            um^2 for 2D).
        max_step_um (float): Max displacement between frames.
        division_weight (float): More negative = fewer divisions.
        n_workers (int): Parallel workers.
        working_dir (str): Folder for Ultrack's database.
        **config: ``"section.key": value`` overrides of ``MainConfig``,
            e.g. ``{"tracking_config.appear_weight": -0.1}``.

    Returns:
        tuple: (lineage DataFrame [label, t1, t2, parent], T(Z)YX masks
        labelled by track id).
    """
    ul = require("ultrack")
    nd = np.asarray(foreground).ndim - 1
    s = as_spacing(voxel_um, nd)
    v = float(np.prod(s))
    cfg = ul.MainConfig()
    cfg.data_config.working_dir = working_dir
    cfg.segmentation_config.min_area = int(min_cell_um3 / v)
    cfg.segmentation_config.max_area = int(max_cell_um3 / v)
    cfg.segmentation_config.n_workers = n_workers
    cfg.linking_config.max_distance = max_step_um / float(s.mean())
    cfg.linking_config.n_workers = n_workers
    cfg.tracking_config.division_weight = division_weight
    for key, val in config.items():
        sec, k = key.split(".")
        setattr(getattr(cfg, sec), k, val)
    try:
        ul.track(cfg, foreground=foreground, contours=contours,
                 overwrite=True)
    except TypeError:  # older Ultrack argument names
        ul.track(cfg, detection=foreground, edges=contours, overwrite=True)
    tracks_df, _ = ul.to_tracks_layer(cfg)
    labels = np.asarray(ul.tracks_to_zarr(cfg, tracks_df))
    g = tracks_df.groupby("track_id")
    par = g.parent_track_id.first().clip(lower=0)
    lin = pd.DataFrame({"label": g.t.min().index.astype(int),
                        "t1": g.t.min().to_numpy(),
                        "t2": g.t.max().to_numpy(),
                        "parent": par.to_numpy().astype(int)})
    return lin, labels.astype(np.int32)
