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
