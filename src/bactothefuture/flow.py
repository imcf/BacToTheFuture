"""Speeds without tracking: optical flow averaged inside each cell.

The flux capacitor of the package: no links between frames are needed,
so segmentation flicker cannot corrupt the speeds. A good cross-check of
tracking-based speeds, and the only option when tracking fails.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ._utils import as_spacing
from .cluster import cluster_membership


def optical_flow(a: np.ndarray, b: np.ndarray, method: str = "ilk",
                 **kwargs) -> np.ndarray:
    """Dense displacement field from image ``a`` to image ``b`` (voxels).

    Parameters:
        a, b (np.ndarray): (Z)YX images of consecutive frames.
        method (str): "ilk" (Lucas-Kanade, fast) or "tvl1" (sharper
            motion boundaries, slower).
        **kwargs: Passed to scikit-image (e.g. ``radius`` for ilk).

    Returns:
        np.ndarray: (ndim, (Z), Y, X) flow, v such that b(x + v) ~ a(x).
    """
    from skimage.registration import optical_flow_ilk, optical_flow_tvl1

    fn = optical_flow_ilk if method == "ilk" else optical_flow_tvl1
    return fn(np.asarray(a, np.float32), np.asarray(b, np.float32), **kwargs)


def flow_cell_speeds(imgs: np.ndarray, masks: np.ndarray, voxel_um,
                     dt_s: float, link_um: float = 1.0, downsample: int = 2,
                     radius: int = 5, method: str = "ilk") -> pd.DataFrame:
    """Per-cell velocity from optical flow between consecutive frames.

    The flow field from frame t to t+1 is averaged over each segmented cell
    of frame t.

    Parameters:
        imgs (np.ndarray): T(Z)YX normalised images.
        masks (np.ndarray): T(Z)YX labels (need not be tracked).
        voxel_um (float | sequence): Voxel size (um).
        dt_s (float): Time between frames (s).
        link_um (float): Cluster definition, see
            :func:`bactothefuture.cluster.cluster_labels`.
        downsample (int): Stride for the flow (2 = 4x / 8x fewer voxels).
        radius (int): Lucas-Kanade window radius (downsampled voxels);
            should exceed the typical displacement between frames.
        method (str): "ilk" or "tvl1".

    Returns:
        pd.DataFrame: one row per cell of frames 0..T-2: t, label, inside,
        v<axis> (um/min), speed_um_min, speed_rel_um_min (minus the mean
        velocity of cluster cells in that frame).
    """
    d = max(1, int(downsample))
    nd = np.asarray(imgs[0]).ndim
    ax = ["z", "y", "x"][-nd:]
    vcols = [f"v{a}" for a in ax]
    sl = (slice(None, None, d),) * nd
    per_min = d * as_spacing(voxel_um, nd) / dt_s * 60
    kw = {"radius": radius} if method == "ilk" else {}
    rows = []
    for t in range(len(imgs) - 1):
        v = optical_flow(imgs[t][sl], imgs[t + 1][sl], method, **kw)
        m = np.asarray(masks[t])
        md = m[sl]
        labs = np.unique(md[md > 0])
        if labs.size == 0:
            continue
        vel = np.stack([ndi.mean(v[i], md, labs) for i in range(nd)], 1)
        inside = cluster_membership(m, voxel_um, link_um)
        p = pd.DataFrame(vel * per_min, columns=vcols)
        p["t"], p["label"] = t, labs
        p["inside"] = [inside.get(int(lab), False) for lab in labs]
        rows.append(p)
    df = pd.concat(rows, ignore_index=True)
    df["speed_um_min"] = np.linalg.norm(df[vcols], axis=1)
    drift = df[df.inside].groupby("t")[vcols].mean()
    rel = df[vcols].to_numpy() - drift.reindex(df.t).to_numpy()
    df["speed_rel_um_min"] = np.linalg.norm(rel, axis=1)
    return df
