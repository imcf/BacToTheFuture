"""Tracking: link per-frame masks into tracks with divisions.

>>> lineage, tracked = track(masks, method="lap", voxel_um=0.1)

=============  ==============================================  ============
method         how                                             needs
=============  ==============================================  ============
lap            Hungarian linking + divisions + gap closing      core
trackastra     pretrained transformer (2D / 3D)                 [trackastra]
ultrack        joint segmentation + tracking (ILP)              [ultrack]
delta          DeLTA U-Nets, 2D phase contrast (own masks)      [delta]
=============  ==============================================  ============

Every method returns ``(lineage, tracked)``: a lineage DataFrame
(label, t1, t2, parent) and T(Z)YX masks relabelled by track id.
"""

from __future__ import annotations

import numpy as np

from .lap import track_lap
from .lineage import (add_generations, ancestors, children, clean_tracks,
                      descendants, filter_tracks, lineage_from_masks,
                      split_at_divisions, to_networkx, validate_lineage)

METHODS = ("lap", "trackastra", "ultrack", "delta")


def track(masks: np.ndarray, imgs: np.ndarray | None = None,
          method: str = "lap", voxel_um=1.0, **params):
    """Track T(Z)YX masks with ``method``.

    Parameters:
        masks (np.ndarray): T(Z)YX labels, unique per frame.
        imgs (np.ndarray | None): T(Z)YX images (Trackastra needs them).
        method (str): One of :data:`METHODS`.
        voxel_um (float | sequence): Voxel size (um).
        **params: Options of ``track_<method>``.

    Returns:
        tuple: (lineage DataFrame, T(Z)YX int32 masks by track id).
    """
    if method == "lap":
        return track_lap(masks, voxel_um, **params)
    if method == "trackastra":
        from .trackastra import track_trackastra

        if imgs is None:
            raise ValueError("Trackastra needs the images (imgs=...)")
        return track_trackastra(imgs, masks, **params)
    if method == "ultrack":
        from .ultrack import labels_to_maps, track_ultrack

        sigma = params.pop("sigma", 1.0)
        fg, ct = labels_to_maps(masks, sigma)
        return track_ultrack(fg, ct, voxel_um, **params)
    if method == "delta":
        # DeLTA segments and tracks in one go: ``masks`` is not used
        from ..delta import delta_config, track_delta

        if imgs is None:
            raise ValueError("DeLTA needs the images (imgs=...)")
        ov = params.pop("overrides", {})
        if ov:
            params["config"] = delta_config(params.pop("presets", "2D"),
                                            **ov)
        return track_delta(imgs, **params)
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


__all__ = ["METHODS", "track", "track_lap", "clean_tracks",
           "lineage_from_masks", "children", "ancestors", "descendants",
           "add_generations", "filter_tracks", "to_networkx",
           "split_at_divisions", "validate_lineage"]
