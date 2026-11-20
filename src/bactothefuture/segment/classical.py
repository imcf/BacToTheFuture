"""Classical segmentation (no deep learning, no GPU), 2D and 3D.

* :func:`segment_threshold`: global / local threshold + connected parts.
  Enough for sparse, well separated cells.
* :func:`segment_watershed`: threshold + distance-transform watershed.
  Splits touching cells of any shape (rods, cocci, curved cells).
* :func:`segment_spots`: Laplacian-of-Gaussian seeds + watershed, for
  small round cells (cocci) packed in clusters.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .._utils import as_spacing

THRESHOLDS = ("otsu", "li", "triangle", "yen", "mean", "isodata", "local")


def foreground(img: np.ndarray, threshold="otsu", voxel_um=1.0,
               smooth_um: float = 0.0, local_um: float = 5.0,
               fill: bool = True) -> np.ndarray:
    """Binary foreground mask.

    Parameters:
        img (np.ndarray): (Z)YX image.
        threshold (str | float): A method in :data:`THRESHOLDS` or an
            absolute intensity.
        voxel_um (float | sequence): Voxel size (for smoothing / local).
        smooth_um (float): Gaussian sigma before thresholding (um).
        local_um (float): Window for ``threshold="local"`` (um).
        fill (bool): Fill holes in the mask.

    Returns:
        np.ndarray: Boolean mask.
    """
    from skimage import filters

    s = as_spacing(voxel_um, img.ndim)
    v = np.asarray(img, np.float32)
    if smooth_um:
        v = ndi.gaussian_filter(v, smooth_um / s)
    if isinstance(threshold, (int, float)):
        fg = v > threshold
    elif threshold == "local":
        k = np.maximum(3, np.round(local_um / s)).astype(int) | 1
        fg = v > filters.threshold_local(v, tuple(k))
    else:
        fg = v > getattr(filters, f"threshold_{threshold}")(v)
    if fill:
        fg = ndi.binary_fill_holes(fg)
    return fg


def h_dome_seeds(land: np.ndarray, h: float) -> np.ndarray:
    """Top ``h`` of every peak of ``land`` (boolean caps).

    Two peaks get one connected cap if the saddle between them is less
    than ``h`` below the lower peak, else separate caps. Unlike
    ``skimage.morphology.h_maxima`` (which keeps only the exact top
    voxels), the small voxel-scale ripples along a rod's ridge do not
    break it into several seeds.
    """
    from skimage.morphology import reconstruction

    land = np.asarray(land, np.float64)
    rec = reconstruction(land - h, land, method="dilation")
    return (land - rec) > 1e-3 * h


def segment_threshold(img: np.ndarray, threshold="otsu", voxel_um=1.0,
                      smooth_um: float = 0.0, min_size: int = 0,
                      connectivity: int = 1) -> np.ndarray:
    """Threshold + connected components.

    Parameters:
        img (np.ndarray): (Z)YX image.
        threshold (str | float): See :func:`foreground`.
        voxel_um (float | sequence): Voxel size (um).
        smooth_um (float): Gaussian sigma before thresholding (um).
        min_size (int): Smallest object (voxels).
        connectivity (int): 1 = faces only (fewer merges).

    Returns:
        np.ndarray: Labels (int32).
    """
    from skimage.measure import label
    from skimage.morphology import remove_small_objects

    fg = foreground(img, threshold, voxel_um, smooth_um)
    lab = label(fg, connectivity=connectivity)
    if min_size:
        lab = remove_small_objects(lab, min_size)
    return lab.astype(np.int32)


def segment_watershed(img: np.ndarray, voxel_um=1.0, threshold="otsu",
                      smooth_um: float = 0.0, seed_h_um: float = 0.1,
                      intensity_weight: float = 0.0,
                      compactness: float = 0.0, min_size: int = 0,
                      mask: np.ndarray | None = None) -> np.ndarray:
    """Split touching cells by a watershed on the distance transform.

    The distance to the background (in um, so anisotropic voxels are
    handled) peaks in the middle of each cell. Seeds are its h-maxima: a
    rod's long ridge gives a single seed, while the neck between two
    touching cells must be ``seed_h_um`` shallower than both centres to
    split them.

    Parameters:
        img (np.ndarray): (Z)YX image.
        voxel_um (float | sequence): Voxel size (um).
        threshold (str | float): Foreground threshold, see
            :func:`foreground`. Ignored if ``mask`` is given.
        smooth_um (float): Gaussian sigma before thresholding (um).
        seed_h_um (float): Neck depth needed to split two cells (um).
            Smaller = more splitting.
        intensity_weight (float): Mix the normalised intensity into the
            landscape (0 = distance only; helps when cells touch broadly
            but are dimmer at the contact).
        compactness (float): Compact watershed (> 0 = rounder regions).
        min_size (int): Smallest object (voxels).
        mask (np.ndarray | None): Precomputed foreground.

    Returns:
        np.ndarray: Labels (int32).

    Works on:
        2D and 3D, any cell shape.
    """
    from skimage.measure import label
    from skimage.morphology import remove_small_objects
    from skimage.segmentation import watershed

    s = as_spacing(voxel_um, img.ndim)
    fg = mask if mask is not None else foreground(img, threshold, s,
                                                  smooth_um)
    if not fg.any():
        return np.zeros(fg.shape, np.int32)
    dist = ndi.distance_transform_edt(fg, sampling=s).astype(np.float32)
    land = dist
    if intensity_weight:
        v = np.asarray(img, np.float32)
        lo, hi = np.percentile(v[fg], [1, 99])
        vn = np.clip((v - lo) / max(hi - lo, 1e-9), 0, 1)
        land = dist / max(dist.max(), 1e-9) * (1 - intensity_weight) \
            + vn * intensity_weight
        h = seed_h_um / max(dist.max(), 1e-9)
    else:
        h = seed_h_um
    seeds = label(h_dome_seeds(land, h) & fg)
    lab = watershed(-land, seeds, mask=fg, compactness=compactness)
    if min_size:
        lab = remove_small_objects(lab, min_size)
    return lab.astype(np.int32)


def segment_spots(img: np.ndarray, radius_um: float, voxel_um=1.0,
                  threshold="otsu", min_rel_peak: float = 0.1,
                  min_size: int = 0) -> np.ndarray:
    """Round cells (cocci): LoG peaks as seeds, watershed on intensity.

    Parameters:
        img (np.ndarray): (Z)YX image.
        radius_um (float): Typical cell radius (um).
        voxel_um (float | sequence): Voxel size (um).
        threshold (str | float): Foreground threshold, see
            :func:`foreground`.
        min_rel_peak (float): Discard LoG peaks below this fraction of the
            strongest one.
        min_size (int): Smallest object (voxels).

    Returns:
        np.ndarray: Labels (int32).
    """
    from skimage.feature import peak_local_max
    from skimage.morphology import remove_small_objects
    from skimage.segmentation import watershed

    s = as_spacing(voxel_um, img.ndim)
    v = np.asarray(img, np.float32)
    sigma = radius_um / np.sqrt(img.ndim) / s
    log_img = -ndi.gaussian_laplace(v, sigma) * (sigma.mean() ** 2)
    fg = foreground(v, threshold, s)
    r_vox = np.maximum(1, np.round(radius_um / s * 0.7)).astype(int)
    fp = np.ones(tuple(2 * r_vox + 1), bool)
    pk = peak_local_max(log_img, footprint=fp, labels=fg.astype(int),
                        threshold_rel=min_rel_peak, exclude_border=False)
    markers = np.zeros(v.shape, np.int32)
    markers[tuple(pk.T)] = np.arange(1, len(pk) + 1)
    lab = watershed(-v, markers, mask=fg)
    if min_size:
        lab = remove_small_objects(lab, min_size)
    return lab.astype(np.int32)
