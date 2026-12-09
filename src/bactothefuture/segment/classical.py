"""Classical segmentation (no deep learning, no GPU), 2D and 3D.

All methods run on the CPU with scikit-image and SciPy, work on (Z)YX
images and return int32 label images. Sizes are given in um and converted
to voxels with the voxel size, so anisotropic stacks are handled.

Contents:

- `segment_threshold`: global / local threshold + connected parts.
  Enough for sparse, well separated cells.
- `segment_watershed`: threshold + distance-transform watershed.
  Splits touching cells of any shape (rods, cocci, curved cells).
- `segment_spots`: Laplacian-of-Gaussian seeds + watershed, for
  small round cells (cocci) packed in clusters.
- `foreground`: the binary mask shared by all of them.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .._utils import as_spacing

THRESHOLDS = ("otsu", "li", "triangle", "yen", "mean", "isodata", "local")


def foreground(img: np.ndarray, threshold="otsu", voxel_um=1.0,
               smooth_um: float = 0.0, local_um: float = 5.0,
               fill: bool = True) -> np.ndarray:
    """Return a binary foreground mask.

    The image is optionally smoothed, thresholded globally (any
    scikit-image `threshold_*` method or an absolute value) or locally,
    and holes are filled.

    Parameters
    ----------
    img : np.ndarray
        (Z)YX image.
    threshold : str or float, optional
        A method in `THRESHOLDS` ("otsu", "li", "triangle", "yen",
        "mean", "isodata", "local") or an absolute intensity
        (default "otsu").
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis; used for smoothing
        and the local window (default 1.0).
    smooth_um : float, optional
        Gaussian sigma applied before thresholding, in um (default 0.0,
        no smoothing).
    local_um : float, optional
        Window size for `threshold="local"`, in um (default 5.0).
    fill : bool, optional
        Fill holes in the mask (default True).

    Returns
    -------
    np.ndarray
        Boolean mask, same shape as `img`.

    See Also
    --------
    segment_threshold : Label the connected parts of this mask.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment import foreground
    >>> image, _ = bttf.synthetic_cells((64, 64), n=6, seed=0)
    >>> fg = foreground(image)
    >>> print(fg.dtype, bool(fg.any()))
    bool True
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
    """Return the top `h` of every peak of `land` (boolean caps).

    Two peaks get one connected cap if the saddle between them is less
    than `h` below the lower peak, else separate caps. Unlike
    `skimage.morphology.h_maxima` (which keeps only the exact top
    voxels), the small voxel-scale ripples along a rod's ridge do not
    break it into several seeds.

    Parameters
    ----------
    land : np.ndarray
        Landscape whose peaks are wanted (e.g. a distance map).
    h : float
        Height of the cap, in the units of `land`.

    Returns
    -------
    np.ndarray
        Boolean mask of the caps, same shape as `land`.
    """
    from skimage.morphology import reconstruction

    land = np.asarray(land, np.float64)
    rec = reconstruction(land - h, land, method="dilation")
    return (land - rec) > 1e-3 * h


def segment_threshold(img: np.ndarray, threshold="otsu", voxel_um=1.0,
                      smooth_um: float = 0.0, min_size: int = 0,
                      connectivity: int = 1) -> np.ndarray:
    """Segment by threshold and connected components.

    The foreground (see `foreground`) is split into its connected parts,
    each one becoming a label. Touching cells stay merged: use
    `segment_watershed` for those.

    Parameters
    ----------
    img : np.ndarray
        (Z)YX image.
    threshold : str or float, optional
        Threshold method or absolute intensity, see `foreground`
        (default "otsu").
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).
    smooth_um : float, optional
        Gaussian sigma applied before thresholding, in um (default 0.0).
    min_size : int, optional
        Smallest object kept, in voxels (default 0, keep all).
    connectivity : int, optional
        1 = faces only (fewer merges), higher values also join edges or
        corners (default 1).

    Returns
    -------
    np.ndarray
        Labels (int32), 0 = background.

    See Also
    --------
    segment_watershed : Also splits touching cells.

    Notes
    -----
    Works on 2D and 3D images.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment import segment_threshold
    >>> image, _ = bttf.synthetic_cells((64, 64), n=6, seed=0)
    >>> labels = segment_threshold(image, min_size=20)
    >>> print(labels.dtype, int(labels.max()))
    int32 3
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
    touching cells must be `seed_h_um` shallower than both centres to
    split them.

    Parameters
    ----------
    img : np.ndarray
        (Z)YX image.
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).
    threshold : str or float, optional
        Foreground threshold, see `foreground`. Ignored if `mask` is
        given (default "otsu").
    smooth_um : float, optional
        Gaussian sigma applied before thresholding, in um (default 0.0).
    seed_h_um : float, optional
        Neck depth needed to split two cells, in um. Smaller = more
        splitting (default 0.1).
    intensity_weight : float, optional
        Mix the normalised intensity into the landscape: 0 = distance
        only, 1 = intensity only. Helps when cells touch broadly but are
        dimmer at the contact (default 0.0).
    compactness : float, optional
        Compact watershed; values above 0 give rounder regions
        (default 0.0).
    min_size : int, optional
        Smallest object kept, in voxels (default 0, keep all).
    mask : np.ndarray or None, optional
        Precomputed boolean foreground (default None, computed from
        `threshold`).

    Returns
    -------
    np.ndarray
        Labels (int32), 0 = background. All zeros if the foreground is
        empty.

    See Also
    --------
    segment_threshold : Without splitting.
    segment_spots : Seeds from blob detection, for packed cocci.

    Notes
    -----
    Works on 2D and 3D images, any cell shape.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment import segment_watershed
    >>> image, truth = bttf.synthetic_cells((64, 64), n=6, seed=0)
    >>> labels = segment_watershed(image, voxel_um=0.1, seed_h_um=0.15)
    >>> print(labels.dtype, int(labels.max()))
    int32 4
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
    """Segment round cells (cocci) from LoG peaks and an intensity watershed.

    A Laplacian-of-Gaussian filter tuned to `radius_um` highlights cell
    centres; its local maxima inside the foreground seed a watershed on
    the (inverted) image intensity.

    Parameters
    ----------
    img : np.ndarray
        (Z)YX image.
    radius_um : float
        Typical cell radius, in um.
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).
    threshold : str or float, optional
        Foreground threshold, see `foreground` (default "otsu").
    min_rel_peak : float, optional
        Discard LoG peaks below this fraction of the strongest one
        (default 0.1).
    min_size : int, optional
        Smallest object kept, in voxels (default 0, keep all).

    Returns
    -------
    np.ndarray
        Labels (int32), 0 = background.

    See Also
    --------
    segment_watershed : Seeds from the distance transform.

    Notes
    -----
    Works on 2D and 3D images.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment import segment_spots
    >>> image, _ = bttf.synthetic_cells((64, 64), n=6, kind="coccus",
    ...                                 seed=0)
    >>> labels = segment_spots(image, radius_um=4.0)
    >>> print(labels.dtype, int(labels.max()))
    int32 6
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
