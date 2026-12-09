"""Resampling, normalisation, denoising, background and depth correction.

Image clean-up applied before segmentation. Each function takes one
(Z)YX image (apply it per timepoint for time series); `preprocess` chains
the usual steps.

Contents:

| Name | Purpose |
| --- | --- |
| `to_isotropic` | Resample to cubic voxels. |
| `norm_limits`, `apply_norm`, `normalize` | Percentile normalisation. |
| `background` | Smooth background estimate (grey opening). |
| `depth_gain` | Per-z gain to compensate loss of signal with depth. |
| `gaussian_psf`, `deconvolve` | Richardson-Lucy deconvolution. |
| `preprocess` | Denoise, deconvolve, background, depth, CLAHE. |
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from ._utils import as_spacing


def to_isotropic(img: np.ndarray, voxel_um, target_um: float | None = None,
                 order: int = 1) -> np.ndarray:
    """Resample a (Z)YX image to cubic voxels of `target_um`.

    Uses spline interpolation (`scipy.ndimage.zoom`). If the voxels are
    already cubic and equal to the target, the image is returned without
    resampling.

    Parameters
    ----------
    img : np.ndarray
        2D or 3D image.
    voxel_um : float or sequence of float
        Input voxel size in um, one value or one per axis ((z,) y, x).
    target_um : float or None, optional
        Output voxel side in um; None = the finest input axis, so only the
        coarse axes are upsampled (default None).
    order : int, optional
        Spline order, 1 for images and 0 for labels (default 1).

    Returns
    -------
    np.ndarray
        Resampled image: float32, or the input dtype if `order` is 0.

    Notes
    -----
    Works on 2D (YX) and 3D (ZYX).

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> img = np.zeros((4, 8, 8))
    >>> bttf.to_isotropic(img, voxel_um=(2.0, 1.0, 1.0)).shape
    (8, 8, 8)
    """
    s = as_spacing(voxel_um, img.ndim)
    target_um = float(s.min()) if target_um is None else target_um
    zoom = s / target_um
    img = img if order == 0 else np.asarray(img, np.float32)
    if np.allclose(zoom, 1):
        return np.asarray(img)
    return ndi.zoom(img, zoom, order=order)


def norm_limits(img: np.ndarray, lo: float = 1,
                hi: float = 99.8) -> tuple[float, float]:
    """Return the percentile limits used by `apply_norm`.

    Compute them once (e.g. on the first frame) and reuse them for every
    frame, so the same intensity maps to the same value over time.

    Parameters
    ----------
    img : np.ndarray
        Image of any shape.
    lo : float, optional
        Lower percentile, 0 to 100 (default 1).
    hi : float, optional
        Upper percentile, 0 to 100 (default 99.8).

    Returns
    -------
    tuple of float
        Intensities at the `lo` and `hi` percentiles.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> bttf.norm_limits(np.arange(101), lo=10, hi=90)
    (10.0, 90.0)
    """
    a, b = np.percentile(img, [lo, hi])
    return float(a), float(b)


def apply_norm(img: np.ndarray, a: float, b: float,
               clip: bool = False) -> np.ndarray:
    """Map intensity `a` to 0 and `b` to 1 (float32).

    Parameters
    ----------
    img : np.ndarray
        Image of any shape.
    a : float
        Intensity mapped to 0.
    b : float
        Intensity mapped to 1 (the range `b - a` is at least 1e-6).
    clip : bool, optional
        Clip the result to [0, 1] (default False).

    Returns
    -------
    np.ndarray
        Normalised float32 image.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> bttf.apply_norm(np.array([0, 5, 10]), 0, 10).tolist()
    [0.0, 0.5, 1.0]
    >>> bttf.apply_norm(np.array([-5, 15]), 0, 10, clip=True).tolist()
    [0.0, 1.0]
    """
    out = ((np.asarray(img, np.float32) - a) / max(b - a, 1e-6))
    return np.clip(out, 0, 1) if clip else out.astype(np.float32)


def normalize(img: np.ndarray, lo: float = 1, hi: float = 99.8,
              clip: bool = False) -> np.ndarray:
    """Percentile-normalise one image to roughly [0, 1] (float32).

    Shortcut for `apply_norm` with the limits from `norm_limits`. For a time
    series, compute the limits once and use `apply_norm` on every frame.

    Parameters
    ----------
    img : np.ndarray
        Image of any shape.
    lo : float, optional
        Lower percentile, mapped to 0 (default 1).
    hi : float, optional
        Upper percentile, mapped to 1 (default 99.8).
    clip : bool, optional
        Clip the result to [0, 1] (default False).

    Returns
    -------
    np.ndarray
        Normalised float32 image.

    See Also
    --------
    norm_limits : Percentile limits.
    apply_norm : Normalise with given limits.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> out = bttf.normalize(np.arange(101), lo=0, hi=100)
    >>> float(out.min()), float(out.max())
    (0.0, 1.0)
    """
    return apply_norm(img, *norm_limits(img, lo, hi), clip=clip)


def background(img: np.ndarray, radius_vox) -> np.ndarray:
    """Estimate a smooth background: grey opening with a box wider than a cell.

    Done on a downsampled copy (fast) and resized back. Bright objects
    smaller than the box are removed; broad haze stays.

    Parameters
    ----------
    img : np.ndarray
        2D or 3D image.
    radius_vox : float or sequence of float
        Box half-width per axis, in voxels.

    Returns
    -------
    np.ndarray
        Background estimate, float32, same shape as `img`.

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.preprocess import background
    >>> img = np.full((32, 32), 5.0)
    >>> img[16, 16] = 100.0
    >>> round(float(background(img, 4).max()), 1)
    5.0
    """
    from skimage.transform import resize

    r = as_spacing(radius_vox, img.ndim)
    f = np.maximum(1, (r // 4).astype(int))
    small = img[tuple(slice(None, None, k) for k in f)]
    rs = np.maximum(1, np.round(r / f).astype(int))
    bg = ndi.grey_opening(small, size=tuple(2 * rs + 1))
    bg = ndi.gaussian_filter(bg, rs)
    return resize(bg, img.shape, order=1, preserve_range=True,
                  anti_aliasing=False).astype(np.float32)


def depth_gain(vol: np.ndarray, max_gain: float,
               pct: float = 99.0) -> np.ndarray:
    """Return a per-z gain that brings each slice's bright signal to the top.

    Uses the `pct` percentile of each z slice, smoothed along z. The gain is
    capped at `max_gain` so near-empty slices are not blown up.

    Parameters
    ----------
    vol : np.ndarray
        3D (ZYX) image.
    max_gain : float
        Largest gain allowed.
    pct : float, optional
        Percentile taken as the bright signal of a slice (default 99.0).

    Returns
    -------
    np.ndarray
        One gain per z slice, float32, between 1 and `max_gain`.

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.preprocess import depth_gain
    >>> vol = np.ones((10, 4, 4)) * np.linspace(1, 0.5, 10)[:, None, None]
    >>> g = depth_gain(vol, max_gain=3.0)
    >>> g.shape, bool(g.min() >= 1), bool(g.max() <= 3)
    ((10,), True, True)
    """
    ref = np.percentile(vol.reshape(vol.shape[0], -1), pct, axis=1)
    ref = ndi.gaussian_filter1d(ref, 2)
    gain = ref.max() / np.maximum(ref, 1e-6)
    return np.clip(gain, 1, max_gain).astype(np.float32)


def gaussian_psf(sigma_vox, size: int | None = None) -> np.ndarray:
    """Build a normalised Gaussian point spread function (2D or 3D).

    Meant for `deconvolve`.

    Parameters
    ----------
    sigma_vox : sequence of float
        Sigma per axis in voxels, e.g. `(2, 1, 1)`.
    size : int or None, optional
        Kernel side in voxels; None = 6 sigma + 1 per axis, made odd
        (default None).

    Returns
    -------
    np.ndarray
        PSF, float32, summing to 1.

    Examples
    --------
    >>> from bactothefuture.preprocess import gaussian_psf
    >>> psf = gaussian_psf((1.0, 1.0))
    >>> psf.shape, round(float(psf.sum()), 3)
    ((7, 7), 1.0)
    """
    sigma = np.asarray(sigma_vox, float)
    shape = [size or int(6 * s) | 1 for s in sigma]
    grids = np.meshgrid(*[np.arange(n) - n // 2 for n in shape],
                        indexing="ij")
    psf = np.exp(-sum(g ** 2 / (2 * max(s, 1e-6) ** 2)
                      for g, s in zip(grids, sigma)))
    return (psf / psf.sum()).astype(np.float32)


def deconvolve(img: np.ndarray, psf: np.ndarray,
               n_iter: int = 20) -> np.ndarray:
    """Deconvolve an image with Richardson-Lucy (scikit-image).

    Sharpens blurred cells so touching ones separate better. Use a measured
    PSF if available, else `gaussian_psf`. The image is rescaled to [0, 1]
    for the iterations and back afterwards.

    Parameters
    ----------
    img : np.ndarray
        2D or 3D image, non-negative.
    psf : np.ndarray
        Point spread function, same number of dimensions as `img`.
    n_iter : int, optional
        Number of iterations; more is sharper and noisier (default 20).

    Returns
    -------
    np.ndarray
        Deconvolved float32 image, in the intensity range of `img`.

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.preprocess import deconvolve, gaussian_psf
    >>> img = np.zeros((16, 16), np.float32)
    >>> img[8, 8] = 1.0
    >>> deconvolve(img, gaussian_psf((1.0, 1.0)), n_iter=3).shape
    (16, 16)
    """
    from skimage.restoration import richardson_lucy

    a = np.asarray(img, np.float32)
    lo, hi = float(a.min()), float(a.max())
    a01 = (a - lo) / max(hi - lo, 1e-9)
    out = richardson_lucy(a01, psf, num_iter=n_iter, clip=False)
    return (out * (hi - lo) + lo).astype(np.float32)


def preprocess(img: np.ndarray, voxel_um, denoise_um: float = 0.05,
               background_um: float | None = 1.0,
               depth_max_gain: float | None = 3.0,
               clahe_um: float | None = None,
               deconv_sigma_um=None, deconv_iter: int = 20) -> np.ndarray:
    """Denoise, deconvolve, remove background and even out depth.

    Steps run in this order; set any parameter to `None` or 0 to skip it.

    1. Gaussian denoise (`denoise_um` sigma).
    2. Richardson-Lucy deconvolution with a Gaussian PSF of
       `deconv_sigma_um` ((z,) y, x sigma in um).
    3. Background subtraction: grey opening with a box of radius
       `background_um` (a bit more than half a cell's width), then
       subtract and clip at 0. Removes haze between packed cells.
    4. Depth correction (3D only): scale each z slice so its bright signal
       matches the brightest slice (gain capped at `depth_max_gain`).
       Compensates for signal loss deep in a colony.
    5. CLAHE (local contrast) with a `clahe_um` kernel (slow in 3D).

    Parameters
    ----------
    img : np.ndarray
        (Z)YX image, raw intensities.
    voxel_um : float or sequence of float
        Voxel size in um, one value or one per axis.
    denoise_um : float, optional
        Gaussian sigma in um, 0 = off (default 0.05).
    background_um : float or None, optional
        Opening radius in um, None = off (default 1.0).
    depth_max_gain : float or None, optional
        Largest per-slice gain, None = off (default 3.0).
    clahe_um : float or None, optional
        CLAHE kernel size in um, None = off (default None).
    deconv_sigma_um : float or sequence of float or None, optional
        PSF sigma in um, None = off (default None).
    deconv_iter : int, optional
        Richardson-Lucy iterations (default 20).

    Returns
    -------
    np.ndarray
        Preprocessed float32 image, not normalised.

    See Also
    --------
    normalize : Percentile normalisation of the result.

    Notes
    -----
    Works on 2D (YX) and 3D (ZYX). Apply per timepoint for time series.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> img = np.random.default_rng(0).random((8, 32, 32))
    >>> out = bttf.preprocess(img, voxel_um=(0.3, 0.1, 0.1),
    ...                       background_um=None)
    >>> out.shape, out.dtype.name
    ((8, 32, 32), 'float32')
    """
    v = np.asarray(img, np.float32)
    s = as_spacing(voxel_um, v.ndim)
    if denoise_um:
        v = ndi.gaussian_filter(v, denoise_um / s)
    if deconv_sigma_um is not None:
        sig = as_spacing(deconv_sigma_um, v.ndim) / s
        v = deconvolve(np.clip(v, 0, None), gaussian_psf(sig), deconv_iter)
    if background_um:
        v = np.clip(v - background(v, background_um / s), 0, None)
    if depth_max_gain and v.ndim == 3:
        v = v * depth_gain(v, depth_max_gain)[:, None, None]
    if clahe_um:
        from skimage.exposure import equalize_adapthist

        a, b = np.percentile(v, [0.1, 99.9])
        v01 = np.clip((v - a) / max(b - a, 1e-6), 0, 1)
        k = np.maximum(8, np.round(clahe_um / s)).astype(int)
        v = equalize_adapthist(v01, kernel_size=tuple(k)).astype(np.float32)
    return v
