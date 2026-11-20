"""Resampling, normalisation, denoising, background and depth correction."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from ._utils import as_spacing


def to_isotropic(img: np.ndarray, voxel_um, target_um: float | None = None,
                 order: int = 1) -> np.ndarray:
    """Resample a (Z)YX image to cubic voxels of ``target_um``.

    Parameters:
        img (np.ndarray): 2D or 3D image.
        voxel_um (float | sequence): Input voxel size ((z,) y, x) in um.
        target_um (float | None): Output voxel side; None = the finest
            input axis (only the coarse axes are upsampled).
        order (int): Spline order (1 for images, 0 for labels).

    Returns:
        np.ndarray: Resampled image (float32, or input dtype if order=0).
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
    """Percentile limits used by :func:`apply_norm`.

    Compute them once (e.g. on the first frame) and reuse them for every
    frame, so the same intensity maps to the same value over time.
    """
    a, b = np.percentile(img, [lo, hi])
    return float(a), float(b)


def apply_norm(img: np.ndarray, a: float, b: float,
               clip: bool = False) -> np.ndarray:
    """Map ``a`` -> 0 and ``b`` -> 1 (float32)."""
    out = ((np.asarray(img, np.float32) - a) / max(b - a, 1e-6))
    return np.clip(out, 0, 1) if clip else out.astype(np.float32)


def normalize(img: np.ndarray, lo: float = 1, hi: float = 99.8,
              clip: bool = False) -> np.ndarray:
    """Percentile-normalise one image to roughly [0, 1] (float32)."""
    return apply_norm(img, *norm_limits(img, lo, hi), clip=clip)


def background(img: np.ndarray, radius_vox) -> np.ndarray:
    """Smooth background: grey opening with a box wider than a cell.

    Done on a downsampled copy (fast) and resized back. Bright objects
    smaller than the box are removed; broad haze stays.

    Parameters:
        img (np.ndarray): 2D or 3D image.
        radius_vox (float | sequence): Box half-width per axis (voxels).

    Returns:
        np.ndarray: Background estimate (float32).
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
    """Per-z gain that brings each slice's bright signal to the top level.

    Uses the ``pct`` percentile of each z slice, smoothed along z. The gain
    is capped at ``max_gain`` so near-empty slices are not blown up.

    Returns:
        np.ndarray: One gain per z slice (float32).
    """
    ref = np.percentile(vol.reshape(vol.shape[0], -1), pct, axis=1)
    ref = ndi.gaussian_filter1d(ref, 2)
    gain = ref.max() / np.maximum(ref, 1e-6)
    return np.clip(gain, 1, max_gain).astype(np.float32)


def gaussian_psf(sigma_vox, size: int | None = None) -> np.ndarray:
    """Normalised Gaussian PSF (2D or 3D) for :func:`deconvolve`.

    Parameters:
        sigma_vox (sequence): Sigma per axis (voxels), e.g. (2, 1, 1).
        size (int | None): Kernel side; default 6 sigma + 1 per axis.

    Returns:
        np.ndarray: PSF summing to 1.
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
    """Richardson-Lucy deconvolution (scikit-image).

    Sharpens blurred cells so touching ones separate better. Use a
    measured PSF if available, else :func:`gaussian_psf`.

    Parameters:
        img (np.ndarray): 2D or 3D image (non-negative).
        psf (np.ndarray): Point spread function, same ndim.
        n_iter (int): Iterations (more = sharper and noisier).

    Returns:
        np.ndarray: Deconvolved image (float32).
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

    Steps run in this order; set any parameter to ``None`` / 0 to skip it.

    1. Gaussian denoise (``denoise_um`` sigma).
    2. Richardson-Lucy deconvolution with a Gaussian PSF of
       ``deconv_sigma_um`` ((z,) y, x sigma in um).
    3. Background subtraction: grey opening with a box of radius
       ``background_um`` (a bit more than half a cell's width), then
       subtract and clip at 0. Removes haze between packed cells.
    4. Depth correction (3D only): scale each z slice so its bright signal
       matches the brightest slice (gain capped at ``depth_max_gain``).
       Compensates for signal loss deep in a colony.
    5. CLAHE (local contrast) with a ``clahe_um`` kernel (slow in 3D).

    Parameters:
        img (np.ndarray): (Z)YX image, raw intensities.
        voxel_um (float | sequence): Voxel size in um.
        denoise_um (float): Gaussian sigma in um (0 = off).
        background_um (float | None): Opening radius in um (None = off).
        depth_max_gain (float | None): Max per-slice gain (None = off).
        clahe_um (float | None): CLAHE kernel size in um (None = off).
        deconv_sigma_um (float | sequence | None): PSF sigma (None = off).
        deconv_iter (int): Richardson-Lucy iterations.

    Returns:
        np.ndarray: Preprocessed image (float32, not normalised).

    Works on:
        2D (YX) and 3D (ZYX). Apply per timepoint for time series.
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
