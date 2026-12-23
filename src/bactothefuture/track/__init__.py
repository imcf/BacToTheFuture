"""Tracking: link per-frame masks into tracks with divisions.

`track` is the single entry point: it dispatches to one of seven
methods and always returns the same pair, a lineage DataFrame (`label`, `t1`,
`t2`, `parent`) and T(Z)YX masks relabelled by track id. The module also
re-exports the lineage helpers (`children`, `ancestors`, `descendants`,
`add_generations`, `filter_tracks`, `clean_tracks`, `validate_lineage`,
...).

| method | how | needs |
| --- | --- | --- |
| `lap` | Hungarian linking + divisions + gap closing | core |
| `joint` | links and divisions chosen together (ILP), biofilms | core |
| `trackastra` | pretrained transformer (2D / 3D) | `[trackastra]` |
| `ultrack` | joint segmentation + tracking (ILP) | `[ultrack]` |
| `delta` | DeLTA U-Nets, 2D phase contrast (own masks) | `[delta]` |
| `tabulatrack` | tabular model + ILP, synthetic context | `[tabulatrack]` |
| `btrack` | learns each cell's speed: fast, loose cells | `[btrack]` |

Examples
--------
>>> import bactothefuture as bttf
>>> imgs, masks, truth = bttf.synthetic_movie(n_t=4, shape=(64, 64),
...                                           n=1, growth=0.4, seed=0)
>>> lineage, tracked = bttf.track(masks, method="lap", voxel_um=1.0,
...                               max_step_um=4.0)
>>> lineage.columns.tolist()
['label', 't1', 't2', 'parent']
>>> print(tracked.shape)
(4, 64, 64)
"""

from __future__ import annotations

import numpy as np

from .edit import (cut_track, join_tracks, load_examples,
                   refresh_lineage, save_examples, set_division)
from .joint import track_joint
from .lap import track_lap
from .lineage import (add_generations, ancestors, children, clean_tracks,
                      descendants, filter_tracks, lineage_from_masks,
                      split_at_divisions, to_networkx, validate_lineage)

METHODS = ("lap", "joint", "trackastra", "ultrack", "delta", "tabulatrack",
           "btrack")


def track(masks: np.ndarray, imgs: np.ndarray | None = None,
          method: str = "lap", voxel_um=1.0, **params):
    """Track T(Z)YX masks with the chosen method.

    Dispatch to `track_lap`, `track_joint`, `track_trackastra`,
    `track_ultrack` (after `labels_to_maps`), `track_delta`,
    `track_tabulatrack` or `track_btrack`. Optional backends are imported
    only when selected. With `"ultrack"`, the masks are first turned into
    foreground and contour maps; `sigma` (contour smoothing, voxels,
    default 1.0) is taken from `params`. With `"delta"`, the masks are
    not used (DeLTA segments and tracks in one go); `overrides` and
    `presets` in `params` build the DeLTA configuration.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels, unique per frame.
    imgs : np.ndarray or None, optional
        T(Z)YX images (required by `"trackastra"`, `"delta"` and
        `"tabulatrack"`).
    method : str, optional
        One of `METHODS`: `"lap"`, `"joint"`, `"trackastra"`,
        `"ultrack"`, `"delta"`, `"tabulatrack"` or `"btrack"` (default
        `"lap"`).
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).
    **params
        Options of the chosen `track_<method>` function.

    Returns
    -------
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    tracked : np.ndarray
        T(Z)YX int32 masks labelled by track id.

    Raises
    ------
    ValueError
        If `method` is unknown, or `imgs` is missing for `"trackastra"`,
        `"delta"` or `"tabulatrack"`.

    See Also
    --------
    track_lap : CPU linear-assignment tracker.
    track_joint : Better in biofilms, also on the CPU.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> imgs, masks, truth = bttf.synthetic_movie(
    ...     n_t=4, shape=(64, 64), n=1, growth=0.4, seed=0)
    >>> lineage, tracked = bttf.track(masks, method="lap", voxel_um=1.0,
    ...                               max_step_um=4.0)
    >>> print(len(lineage), tracked.dtype)
    3 int32
    >>> lineage, tracked = bttf.track(
    ...     masks, imgs, method="trackastra", device="cpu")  # doctest: +SKIP
    """
    if method == "lap":
        return track_lap(masks, voxel_um, **params)
    if method == "joint":
        return track_joint(masks, voxel_um, **params)
    if method == "btrack":
        from .btrack import track_btrack

        return track_btrack(masks, voxel_um, **params)
    if method == "trackastra":
        from .trackastra import track_trackastra

        if imgs is None:
            raise ValueError("Trackastra needs the images (imgs=...)")
        return track_trackastra(imgs, masks, **{"voxel_um": voxel_um,
                                                **params})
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
    if method == "tabulatrack":
        from .tabulatrack import track_tabulatrack

        if imgs is None:
            raise ValueError("TabulaTrack needs the images (imgs=...)")
        return track_tabulatrack(imgs, masks, voxel_um, **params)
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


__all__ = ["METHODS", "track", "track_lap", "track_joint", "clean_tracks",
           "lineage_from_masks", "children", "ancestors", "descendants",
           "add_generations", "filter_tracks", "to_networkx",
           "split_at_divisions", "validate_lineage", "refresh_lineage",
           "join_tracks", "set_division", "cut_track", "save_examples",
           "load_examples"]
