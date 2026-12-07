"""Remove stage / colony drift from time series before tracking."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def estimate_drift(imgs: np.ndarray, downsample: int = 2,
                   upsample_factor: int = 4,
                   reference: str = "previous") -> np.ndarray:
    """Translation of every frame relative to frame 0 (voxels).

    Parameters:
        imgs (np.ndarray): T(Z)YX images.
        downsample (int): Stride used for the correlation (speed).
        upsample_factor (int): Sub-voxel precision (1 / factor).
        reference (str): "previous" matches frame t to t-1 and sums the
            shifts (robust to slow changes of the colony); "first"
            matches every frame to frame 0 (no accumulated error).

    Returns:
        np.ndarray: (T, ndim) shifts. ``ndi.shift(imgs[t], shifts[t])``
        aligns frame t onto frame 0; a point p of frame t maps to
        p + shifts[t].

    Works on:
        2D + t and 3D + t.
    """
    from skimage.registration import phase_cross_correlation

    d = max(1, int(downsample))
    nd = np.asarray(imgs[0]).ndim
    sl = (slice(None, None, d),) * nd
    shifts = np.zeros((len(imgs), nd))
    ref0 = np.asarray(imgs[0][sl], np.float32)
    for t in range(1, len(imgs)):
        ref = ref0 if reference == "first" else np.asarray(
            imgs[t - 1][sl], np.float32)
        s, _, _ = phase_cross_correlation(
            ref, np.asarray(imgs[t][sl], np.float32),
            upsample_factor=upsample_factor, normalization=None)
        s = np.asarray(s) * d
        shifts[t] = s if reference == "first" else shifts[t - 1] + s
    return shifts


def cluster_drift(masks, voxel_um=1.0, link_um: float = 1.0,
                  downsample: int = 2) -> np.ndarray:
    """Shifts that keep the main colony (largest cluster) in place.

    The colony is filled into one blob per frame
    (:func:`bactothefuture.cluster.cluster_footprint`). In y / x its
    outline seen from above is matched frame to frame (phase correlation,
    shifts summed); in z its mean height is kept. Cells outside the colony
    and cells moving inside it do not pull the registration, and the blob
    drifts much less over time than with whole-image registration.

    Parameters:
        masks: T(Z)YX labels.
        voxel_um (float | sequence): Voxel size (um).
        link_um (float): Cluster definition (max gap between cells).
        downsample (int): Stride for the blobs (2 = same result, ~10x
            faster on 0.1 um voxels).

    Returns:
        np.ndarray: (T, ndim) shifts in voxels, as :func:`estimate_drift`.

    Works on:
        2D + t and 3D + t.
    """
    from ._utils import as_spacing
    from .cluster import cluster_footprint

    d = max(1, int(downsample))
    nd = np.asarray(masks[0]).ndim
    sl = (slice(None, None, d),) * nd
    vox = as_spacing(voxel_um, nd) * d
    blob = [cluster_footprint(np.asarray(m)[sl], vox, link_um)
            for m in masks]
    top = np.stack([ndi.gaussian_filter(
        (b.any(0) if nd == 3 else b).astype(np.float32), 2) for b in blob])
    shifts = np.zeros((len(blob), nd))
    shifts[:, -2:] = estimate_drift(top, downsample=1, upsample_factor=10)
    if nd == 3:  # z: keep the blob's mean height
        zc = np.array([ndi.center_of_mass(b)[0] if b.any() else np.nan
                       for b in blob])
        shifts[:, 0] = np.nan_to_num(zc[0] - zc)
    return shifts * d


def apply_drift(stack: np.ndarray, shifts: np.ndarray,
                labels: bool = False, inplace: bool = True) -> np.ndarray:
    """Shift every frame of a T(Z)YX stack by ``shifts[t]``.

    Labels are shifted by whole voxels (no interpolation). Voxels moved in
    from outside the image are 0.

    Parameters:
        stack (np.ndarray): T(Z)YX images or labels.
        shifts (np.ndarray): From :func:`estimate_drift`.
        labels (bool): Nearest-voxel shifts for label images.
        inplace (bool): Modify ``stack`` (saves memory) or work on a copy.

    Returns:
        np.ndarray: The shifted stack.
    """
    out = stack if inplace else np.array(stack, copy=True)
    for t, s in enumerate(shifts):
        if not np.any(s):
            continue
        if labels:
            out[t] = ndi.shift(out[t], np.round(s), order=0,
                               prefilter=False)
        else:  # float32 copy: ndimage cannot shift float16
            out[t] = ndi.shift(np.asarray(out[t], np.float32), s,
                               order=1, prefilter=False)
    return out


def drift_to_um(shifts: np.ndarray, voxel_um) -> np.ndarray:
    """Colony position relative to frame 0, in um (``-shifts * voxel``)."""
    from ._utils import as_spacing

    return -np.asarray(shifts) * as_spacing(voxel_um, shifts.shape[1])
