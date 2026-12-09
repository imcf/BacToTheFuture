"""Remove stage / colony drift from time series before tracking.

Drift is estimated as one shift per frame (in voxels) and applied by
shifting each frame back.

Contents:

| Name | Purpose |
| --- | --- |
| `estimate_drift` | Phase correlation of the images. |
| `cluster_drift` | Follow the main colony in the masks instead. |
| `apply_drift` | Shift every frame of a stack. |
| `drift_to_um` | Convert shifts to colony position in um. |
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def estimate_drift(imgs: np.ndarray, downsample: int = 2,
                   upsample_factor: int = 4,
                   reference: str = "previous") -> np.ndarray:
    """Estimate the translation of every frame relative to frame 0.

    Uses phase cross-correlation on a strided copy of the images.

    Parameters
    ----------
    imgs : np.ndarray
        T(Z)YX images.
    downsample : int, optional
        Stride used for the correlation, for speed (default 2).
    upsample_factor : int, optional
        Sub-voxel precision, 1 / factor of a voxel (default 4).
    reference : str, optional
        "previous" matches frame t to t-1 and sums the shifts (robust to
        slow changes of the colony); "first" matches every frame to frame 0
        (no accumulated error) (default "previous").

    Returns
    -------
    np.ndarray
        Shifts in voxels, shape (T, ndim). `ndi.shift(imgs[t], shifts[t])`
        aligns frame t onto frame 0; a point p of frame t maps to
        p + shifts[t].

    See Also
    --------
    cluster_drift : Drift of the main colony, from the masks.
    apply_drift : Apply the shifts.

    Notes
    -----
    Works on 2D + t and 3D + t.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> rng = np.random.default_rng(0)
    >>> img = rng.random((32, 32))
    >>> movie = np.stack([img, np.roll(img, (2, 0), axis=(0, 1))])
    >>> bttf.estimate_drift(movie, downsample=1).round(1).tolist()
    [[0.0, 0.0], [-2.0, 0.0]]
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
    """Estimate shifts that keep the main colony (largest cluster) in place.

    The colony is filled into one blob per frame
    (`bactothefuture.cluster.cluster_footprint`). In y / x its outline seen
    from above is matched frame to frame (phase correlation, shifts summed);
    in z its mean height is kept. Cells outside the colony and cells moving
    inside it do not pull the registration, and the blob drifts much less
    over time than with whole-image registration. Blobs are computed in
    parallel worker processes.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels.
    voxel_um : float or sequence of float, optional
        Voxel size in um (default 1.0).
    link_um : float, optional
        Cluster definition: largest gap between cells of one cluster, in um
        (default 1.0).
    downsample : int, optional
        Stride for the blobs; 2 gives the same result and is about 10x
        faster on 0.1 um voxels (default 2).

    Returns
    -------
    np.ndarray
        Shifts in voxels, shape (T, ndim), as `estimate_drift`.

    See Also
    --------
    estimate_drift : Drift from the images.
    apply_drift : Apply the shifts.

    Notes
    -----
    Works on 2D + t and 3D + t.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> _, m = bttf.synthetic_cells((64, 64), n=5)  # doctest: +SKIP
    >>> movie = np.stack([m, m])  # doctest: +SKIP
    >>> bttf.cluster_drift(movie, 0.1).shape  # doctest: +SKIP
    (2, 2)
    """
    from ._utils import as_spacing, pmap
    from .cluster import cluster_footprint

    d = max(1, int(downsample))
    nd = np.asarray(masks[0]).ndim
    sl = (slice(None, None, d),) * nd
    vox = as_spacing(voxel_um, nd) * d
    blob = pmap(cluster_footprint, len(masks), lambda t: (
        np.asarray(masks[t])[sl], vox, link_um), what="colony outlines")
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
    """Shift every frame of a T(Z)YX stack by `shifts[t]`.

    Labels are shifted by whole voxels (no interpolation). Voxels moved in
    from outside the image are 0. Frames are shifted in threads.

    Parameters
    ----------
    stack : np.ndarray
        T(Z)YX images or labels.
    shifts : np.ndarray
        Shifts in voxels, shape (T, ndim), from `estimate_drift` or
        `cluster_drift`.
    labels : bool, optional
        Use nearest-voxel shifts, for label images (default False).
    inplace : bool, optional
        Modify `stack` (saves memory) or work on a copy (default True).

    Returns
    -------
    np.ndarray
        The shifted stack (`stack` itself if `inplace`).

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> st = np.zeros((2, 1, 5), np.float32)
    >>> st[:, 0, 1] = 1
    >>> out = bttf.apply_drift(st, np.array([[0, 0], [0, 2.0]]))
    >>> out[1, 0].tolist()
    [0.0, 0.0, 0.0, 1.0, 0.0]
    """
    from concurrent.futures import ThreadPoolExecutor

    from ._utils import n_cpus

    out = stack if inplace else np.array(stack, copy=True)

    def one(t):
        """Shift frame `t` in place.

        Parameters
        ----------
        t : int
            Frame index.
        """
        s = shifts[t]
        if not np.any(s):
            return
        if labels:
            out[t] = ndi.shift(out[t], np.round(s), order=0,
                               prefilter=False)
        else:  # float32 copy: ndimage cannot shift float16
            out[t] = ndi.shift(np.asarray(out[t], np.float32), s,
                               order=1, prefilter=False)

    # threads: ndi.shift releases the GIL, frames are shifted in place
    with ThreadPoolExecutor(n_cpus()) as ex:
        list(ex.map(one, range(len(shifts))))
    return out


def drift_to_um(shifts: np.ndarray, voxel_um) -> np.ndarray:
    """Convert shifts to the colony position relative to frame 0, in um.

    Parameters
    ----------
    shifts : np.ndarray
        Shifts in voxels, shape (T, ndim).
    voxel_um : float or sequence of float
        Voxel size in um.

    Returns
    -------
    np.ndarray
        Position in um, `-shifts * voxel`, shape (T, ndim).

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.registration import drift_to_um
    >>> drift_to_um(np.array([[0.0, 2.0]]), 0.5).tolist()
    [[-0.0, -1.0]]
    """
    from ._utils import as_spacing

    return -np.asarray(shifts) * as_spacing(voxel_um, shifts.shape[1])
