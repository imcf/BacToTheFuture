"""Train the BCM3D 2.0 network on simulated copies of your own stack.

For a 3D fluorescence stack of a dense biofilm, without any manual
annotation. Rough masks of a few frames give the size, shape, crowding
and brightness of the cells; simulated biofilms with these settings are
blurred and made noisy like the images of a microscope; the network
learns from them, as the true cells are known.

The two images the network learns to predict follow BCM3D 2.0
(https://github.com/GahlmannLab/BCM3D-2.0,
`src/IntermediateImageGenerate.py`, MIT licence, (c) GahlmannLab).

Contents:

- `train_on_stack`: everything in one call, from a stack to a network.
- `estimate_optics`: background, signal, noise and depth loss of a stack.
- `estimate_blur`: blur of the microscope, from the images of the cells.
- `simulate_optics`: microscope image of a label volume.
- `bcm3d_targets`: distance and boundary maps of a label volume.
- `train_on_masks`: train or fine-tune on masks you corrected.
- `train_bcm3d`: train or fine-tune the network on (image, labels) pairs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .._utils import Progress, as_spacing, log, require
from .bcm3d import (_BCM3D_CONVS, BCM3D_MODELS, _bcm3d_torch, _net_input,
                    bcm3d_net, segment_bcm3d)

PSF_SIGMA_UM = (0.35, 0.12, 0.12)
FAR = 16  # voxels: cells further apart do not count as neighbours


# -- optics -------------------------------------------------------------------
def _blur(img: np.ndarray, voxel: np.ndarray, sigma_um, psf) -> np.ndarray:
    """Blur a volume with a Gaussian or with a measured PSF.

    Parameters
    ----------
    img : np.ndarray
        Float volume.
    voxel : np.ndarray
        Voxel size per axis, in um.
    sigma_um : sequence of float
        Gaussian sigma per axis, in um; not used with `psf`.
    psf : np.ndarray or None
        Measured PSF, at the same voxel size.

    Returns
    -------
    np.ndarray
        Blurred float32 volume.
    """
    if psf is None:
        return ndi.gaussian_filter(img, as_spacing(sigma_um, img.ndim)
                                   / voxel, mode="nearest")
    from scipy.signal import fftconvolve

    psf = np.clip(np.asarray(psf, np.float32), 0, None)
    if psf.ndim != img.ndim or not psf.any():
        raise ValueError(f"the PSF must be a {img.ndim}D image")
    psf = psf[tuple(slice(0, n - 1 + n % 2) for n in psf.shape)]  # odd
    pad = [(n // 2, n // 2) for n in psf.shape]
    out = fftconvolve(np.pad(img, pad, mode="edge"), psf / psf.sum(),
                      mode="valid")
    return np.clip(out, 0, None).astype(np.float32)


def simulate_optics(labels: np.ndarray, voxel_um=0.1,
                    psf_sigma_um=PSF_SIGMA_UM, psf: np.ndarray | None = None,
                    gain=0.2, membrane: float = 0.0,
                    attenuation_um: float | None = None,
                    background: float = 100.0, signal: float = 500.0,
                    read_noise: float = 20.0, photon: float = 2.0,
                    sample_um=None, seed: int = 0) -> np.ndarray:
    """Make a microscope image of a label volume.

    The cells are filled with dye, dimmed with depth, blurred by the
    microscope (more along z than in the plane, so that cells on top of
    each other merge) and recorded by a noisy camera. `estimate_optics`
    measures most settings on a real stack and `estimate_blur` the blur;
    the image of a small bead (`psf`) is better still.

    Parameters
    ----------
    labels : np.ndarray
        ZYX labels (2D works too), 0 = background.
    voxel_um : float or sequence of float, optional
        Voxel size of the labels in um, one value or one per axis
        (default 0.1).
    psf_sigma_um : sequence of float, optional
        Blur of the microscope along z, y, x: sigma of a Gaussian, in um.
        The default, (0.35, 0.12, 0.12), is a typical confocal with an
        oil objective.
    psf : np.ndarray or None, optional
        Measured blur, used in place of `psf_sigma_um`: background-free
        image of a bead, in its centre, with voxels of `voxel_um`
        (default None).
    gain : float or np.ndarray, optional
        Cell-to-cell brightness: sigma of its logarithm, or the brightness
        of every label, indexed by label (default 0.2).
    membrane : float, optional
        Share of the dye in the outer layer of the cells (one voxel):
        0 = in the cytosol, 1 = membrane only (default 0).
    attenuation_um : float or None, optional
        Depth at which the signal has dropped to 37 %, counted from the
        first plane; negative = counted from the last plane; None = no
        loss (default None).
    background : float, optional
        Intensity without cells (default 100).
    signal : float, optional
        Mean intensity of a typical cell in the blurred image, above the
        background and before the loss with depth (default 500).
    read_noise : float, optional
        Noise of the background, sigma in intensity units (default 20).
    photon : float, optional
        Intensity of one detected photon, which sets the noise of the
        bright parts; 0 = no photon noise (default 2).
    sample_um : float or sequence of float or None, optional
        Voxel size of the camera image, e.g. (0.3, 0.1, 0.1) for a stack
        with thick z steps; None = as the labels (default None).
    seed : int, optional
        Random seed (default 0).

    Returns
    -------
    np.ndarray
        Float32 image, with the shape of `labels` unless `sample_um` is
        given.

    See Also
    --------
    estimate_optics : Measure the settings on a real stack.
    bactothefuture.synthetic.render : A simpler image, for demos.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment.training import simulate_optics
    >>> _, labels = bttf.synthetic_cells((24, 48, 48), n=6)
    >>> simulate_optics(labels, 0.1).shape
    (24, 48, 48)
    >>> simulate_optics(labels, 0.1, sample_um=(0.3, 0.1, 0.1)).shape
    (8, 48, 48)
    """
    labels = np.asarray(labels)
    vox = as_spacing(voxel_um, labels.ndim)
    rng = np.random.default_rng(seed)
    top = int(labels.max(initial=0))
    if np.ndim(gain) == 0:
        g = np.exp(rng.normal(0, float(gain), top + 1)).astype(np.float32)
    else:
        g = np.array(gain, np.float32)
        if len(g) <= top:
            raise ValueError(f"gain has {len(g)} values for labels up to "
                             f"{top}")
    g[0] = 0
    size = np.bincount(labels.ravel(), minlength=top + 1)
    ids = np.flatnonzero(size[1:]) + 1
    dye = (labels > 0).astype(np.float32)
    if membrane > 0:
        inner = labels == ndi.minimum_filter(labels, 3)
        inner &= labels == ndi.maximum_filter(labels, 3)
        shell = (labels > 0) & ~inner
        n_shell = np.bincount(labels[shell], minlength=top + 1)
        per = size / np.maximum(n_shell, 1)  # same total dye in every cell
        dye *= 1 - membrane
        dye[shell] += (membrane * per[labels[shell]]).astype(np.float32)
    lit = g[labels]  # brightness of the cell, where the light gets
    if attenuation_um and labels.ndim == 3:
        z = np.arange(labels.shape[0]) * vox[0]
        z = z if attenuation_um > 0 else z[-1] - z
        lit *= np.exp(-z / abs(attenuation_um)).astype(
            np.float32)[:, None, None]
    img = _blur(dye * lit, vox, psf_sigma_um, psf)
    if len(ids):
        # a typical cell reaches `signal` once blurred
        got, full = (np.bincount(labels.ravel(), v.ravel(), top + 1)[ids]
                     for v in (img, lit))
        img *= signal / max(float(np.median(got / np.maximum(full, 1e-9))),
                            1e-9)
    if sample_um is not None:
        zoom = vox / as_spacing(sample_um, labels.ndim)
        if not np.allclose(zoom, 1):
            img = np.clip(ndi.zoom(img, zoom, order=1), 0, None)
    if photon > 0:
        img = rng.poisson(img / photon) * float(photon)
    img = img + background + rng.normal(0, read_noise, img.shape)
    return img.astype(np.float32)


def _noise_model(img: np.ndarray, background: float) -> tuple[float, float]:
    """Measure the noise of the background and of the bright parts.

    A filter blind to flat and evenly rising areas leaves the noise of
    each YX plane; its variance grows with the intensity as
    `read_noise ** 2 + photon * (intensity - background)`.

    Parameters
    ----------
    img : np.ndarray
        (Z)YX image, raw (not denoised).
    background : float
        Background intensity.

    Returns
    -------
    tuple of float
        `(read_noise, photon)`.
    """
    from scipy.optimize import nnls

    res = np.asarray(img, np.float32)
    local = ndi.uniform_filter(res, (0,) * (res.ndim - 2) + (5, 5))
    for ax in (-1, -2):
        res = ndi.correlate1d(res, [1.0, -2.0, 1.0], axis=ax)
    res = np.abs(res) / 6
    edges = np.linspace(background, np.percentile(local, 99.9), 13)
    which = np.digitize(local, edges[1:-1])
    x, var, weight = [], [], []
    for i in range(12):
        here = which == i
        n = int(here.sum())
        if n >= 200:
            v = (1.4826 * float(np.median(res[here]))) ** 2
            x.append(max(float(local[here].mean()) - background, 0))
            var.append(v)
            weight.append(n ** 0.25 / max(v, 1e-12))
    if not x:
        return 1.4826 * float(np.median(res)), 0.0
    w = np.array(weight)
    a = np.stack([np.ones(len(x)), x], 1) * w[:, None]
    (read2, photon), _ = nnls(a, np.array(var) * w)
    return float(read2 ** 0.5), float(photon)


def estimate_optics(imgs, masks, voxel_um) -> dict:
    """Measure the image settings of `simulate_optics` on a real stack.

    What the images show: background, brightness of the cells and how much
    it varies, noise, loss of signal with depth. Not measured: the blur of
    the microscope (see `estimate_blur`) and where the dye is in the
    cells. The noise is right for raw images only; denoised or deconvolved
    ones have a noise of another kind.

    Parameters
    ----------
    imgs : array-like
        TZYX images (or one ZYX volume).
    masks : array-like
        Labels of the same shape; rough ones are enough.
    voxel_um : float or sequence of float
        Voxel size in um, one value or one per axis.

    Returns
    -------
    dict
        `background`, `signal`, `gain`, `read_noise`, `photon` and
        `attenuation_um`, to pass to `simulate_optics`.

    Raises
    ------
    ValueError
        If the masks hold no cell brighter than the background.

    Notes
    -----
    Cells deep in the sample that the masks miss make the loss with depth
    look weaker than it is.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment.training import (
    ...     estimate_optics, simulate_optics)
    >>> _, labels = bttf.synthetic_cells((32, 96, 96), n=30)
    >>> img = simulate_optics(labels, 0.1, background=200)
    >>> optics = estimate_optics(img, labels, 0.1)
    >>> 190 < optics["background"] < 210
    True
    """
    from scipy.stats import theilslopes

    if np.ndim(masks) == 3:
        imgs, masks = [imgs], [masks]
    vox = as_spacing(voxel_um, 3)
    bgs, noise, depth, light = [], [], [], []
    for img, lab in zip(imgs, masks):
        img, lab = np.asarray(img, np.float32), np.asarray(lab)
        ids = np.unique(lab[lab > 0])
        if not len(ids):
            continue
        # background: away from the cells and their halo, if there is any
        size = 2 * np.ceil(0.5 / vox).astype(int) + 1
        out = ndi.maximum_filter(lab > 0, tuple(size)) == 0
        if out.sum() < 1000:
            out = lab == 0
        b = float(np.median(img[out])) if out.any() else float(img.min())
        mean = np.asarray(ndi.mean(img, lab, ids), float) - b
        z = np.array([c[0] for c in ndi.center_of_mass(
            np.ones(lab.shape, np.uint8), lab, ids)]) * vox[0]
        ok = mean > 0
        bgs.append(b)
        noise.append(_noise_model(img, b))
        depth.append(z[ok])
        light.append(np.log(mean[ok]))
    if not light or not sum(len(v) for v in light):
        raise ValueError("no cell brighter than the background in the masks")
    # one brightness per frame (bleaching), one slope for all
    z, y = np.concatenate(depth), np.concatenate(
        [v - np.median(v) if len(v) else v for v in light])
    slope, att = 0.0, None
    if len(z) >= 10 and np.ptp(z) > 1:
        keep = np.random.default_rng(0).permutation(len(z))[:2000]
        fit = theilslopes(y[keep], z[keep])
        if fit[2] > 0 or fit[3] < 0:  # clearly not flat
            slope = float(fit[0])
            att = -1 / slope
    zmax = np.shape(masks[0])[0] * vox[0]
    ref = zmax if slope > 0 else 0.0  # the plane with the full signal
    flat = [v - slope * (d - ref) for v, d in zip(light, depth) if len(v)]
    rest = np.concatenate([v - np.median(v) for v in flat])
    read, photon = np.median(np.array(noise), axis=0)
    return dict(background=float(np.median(bgs)),
                signal=float(np.exp(np.median([np.median(v)
                                               for v in flat]))),
                gain=min(float(1.4826 * np.median(np.abs(rest))), 0.8),
                read_noise=float(read), photon=float(photon),
                attenuation_um=att)


def _plane_spectrum(imgs, voxel: np.ndarray, box) -> tuple:
    """Sum the 3D power spectra of some volumes, averaged on rings.

    Parameters
    ----------
    imgs : sequence of np.ndarray
        ZYX images of the same shape.
    voxel : np.ndarray
        Voxel size per axis, in um.
    box : tuple of slice
        Part of the images to look at.

    Returns
    -------
    tuple of np.ndarray
        `(kz, kr, power, n)`, 1D arrays: spatial frequency along z and in
        the plane (rad / um), mean power and number of values.
    """
    from scipy import fft

    total = 0.0
    for img in imgs:
        v = np.array(img[box], np.float32)
        v -= v.mean()
        for ax, n in enumerate(v.shape):  # fade out at the borders
            w = np.hanning(n + 2)[1:-1].astype(np.float32)
            v *= w.reshape([-1 if a == ax else 1 for a in range(3)])
        total = total + np.abs(fft.rfftn(v)) ** 2
    shape = v.shape
    kz, ky = (2 * np.pi * np.abs(np.fft.fftfreq(n, d))
              for n, d in zip(shape[:2], voxel))
    kx = 2 * np.pi * np.fft.rfftfreq(shape[2], voxel[2])
    kr = np.hypot(ky[:, None], kx[None]).ravel()
    step = 2 * np.pi / min(shape[1] * voxel[1], shape[2] * voxel[2])
    ring = (kr / step + 0.5).astype(int)
    ring[kr > min(ky.max(), kx.max())] = -1
    ok = ring >= 0
    n = np.bincount(ring[ok])
    r = np.bincount(ring[ok], kr[ok]) / np.maximum(n, 1)
    power = np.array([np.bincount(ring[ok], p.ravel()[ok])
                      for p in total]) / np.maximum(n, 1)
    keep = np.broadcast_to(n > 0, power.shape)
    return tuple(np.broadcast_to(v, power.shape)[keep]
                 for v in (kz[:, None], r[None], power, n[None]))


def _inner_radius(masks: np.ndarray, voxel: np.ndarray) -> float:
    """Return the radius of the largest disc in a typical cell, in um.

    The disc lies in the plane of the image.

    Large labels weigh more, so that the crumbs of rough masks do not
    count; cells cut across or merged keep their width.

    Parameters
    ----------
    masks : np.ndarray
        TZYX labels.
    voxel : np.ndarray
        Voxel size per axis, in um.

    Returns
    -------
    float
        Median over the voxels of the cells.
    """
    radii, sizes = [], []
    vox = voxel[1:]
    for lab in masks:
        n = np.bincount(lab.ravel())
        n[0] = 0
        ids = np.flatnonzero(n)
        best = np.zeros(len(n))
        for plane in lab:  # planes only: thick z steps do not matter
            pad = np.pad(plane, 1, mode="edge")
            inner = (pad > 0) & (pad == ndi.minimum_filter(pad, 3))
            inner &= pad == ndi.maximum_filter(pad, 3)
            if inner.any() and not inner.all():
                deep = ndi.distance_transform_edt(inner, vox)
                np.maximum.at(best, pad[inner], deep[inner])
        # half a voxel outwards, and the layer left out
        radii.append(best[ids] + 1.5 * vox.min())
        sizes.append(n[ids])
    radii, sizes = np.concatenate(radii), np.concatenate(sizes)
    order = np.argsort(radii)
    half = np.searchsorted(np.cumsum(sizes[order]), sizes.sum() / 2)
    return float(radii[order][half])


def estimate_blur(imgs, masks, voxel_um, cell_um=None) -> tuple:
    """Measure the blur of the microscope on images of cells.

    No bead is needed. In a sharp image of objects with a clear outline,
    the finer the detail, the weaker it is, by a law that does not depend
    on the shape of the objects (power = 1 / frequency ** 4, Porod's law).
    Blur weakens the fine details further, along each axis; camera noise
    adds the same power everywhere. Fitting the three together on the
    details finer than a cell gives the blur, whatever the width of the
    cells.

    Parameters
    ----------
    imgs : array-like
        TZYX raw fluorescence images (or one ZYX volume), not denoised,
        not deconvolved, not resampled.
    masks : array-like
        Labels of the same shape; rough ones are enough: they tell where
        the cells are and about how wide.
    voxel_um : float or sequence of float
        Voxel size in um, one value or one per axis.
    cell_um : tuple of float or None, optional
        `(width, length)` of a typical cell in um, if you know it; None =
        measured on the masks (default None).

    Returns
    -------
    tuple of float
        Sigma of the Gaussian blur along z, y and x, in um (y = x), for
        `simulate_optics` and `train_on_stack`.

    Raises
    ------
    ValueError
        If there is no cell in the masks, or if the noise hides every
        detail finer than a cell.

    See Also
    --------
    estimate_optics : The other settings of the microscope.

    Notes
    -----
    On simulated biofilms the blur along z is found within about 10 %, and
    10 to 25 % too small when its sigma is about half a cell width; the
    one in the plane is within 20 %, up to 35 % off then. The blur along z
    is taken as 1.5 times the one in the plane at least, as with any
    single objective. A real microscope also has a wide, faint halo,
    which is not measured.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment.training import (
    ...     estimate_blur, simulate_optics)
    >>> _, labels = bttf.synthetic_cells((48, 96, 96), n=60)
    >>> img = simulate_optics(labels, 0.1, (0.3, 0.15, 0.15))
    >>> z, y, x = estimate_blur(img, labels, 0.1)
    >>> 0.25 < z < 0.35 and 0.12 < y < 0.18
    True
    """
    from scipy.optimize import minimize

    if np.shape(imgs) != np.shape(masks) or np.ndim(masks) not in (3, 4):
        raise ValueError(f"images {np.shape(imgs)} and masks "
                         f"{np.shape(masks)} must be (T)ZYX stacks of the "
                         "same shape")
    if np.ndim(masks) == 3:
        imgs, masks = [imgs], [masks]
    vox = as_spacing(voxel_um, 3)
    used = [t for t in range(len(masks)) if np.any(np.asarray(masks[t]))]
    if not used:
        raise ValueError("no cells in the masks")
    masks = np.stack([np.asarray(masks[t]) for t in used])
    radius = _inner_radius(masks, vox) if cell_um is None else cell_um[0] / 2
    # the part with the cells, 300 voxels wide at most
    box = []
    for ax in range(3):
        c = np.flatnonzero((masks > 0).any(
            tuple(a for a in range(4) if a != ax + 1)))
        lo, hi = c[0], c[-1] + 1
        if hi - lo > 300:
            lo = (lo + hi) // 2 - 150
            hi = lo + 300
        box.append(slice(int(lo), int(hi)))
    kz, kr, power, n = _plane_spectrum([np.asarray(imgs[t]) for t in used],
                                       vox, tuple(box))
    unit = 2.4 / radius
    fine = np.hypot(kz, kr) > unit
    if fine.sum() < 50:
        raise ValueError("the voxels are too large to measure the blur of "
                         f"cells {2 * radius:.2f} um wide")
    kz, kr, power, n = (v[fine] for v in (kz, kr, power, n))
    far = np.hypot(kz, kr)
    floor = float(np.median(power[far > np.quantile(far, 0.8)]))
    # thick z steps fold the details they cannot show onto coarser ones
    turn = 2 * np.pi / vox[0]

    def curve(q):
        """Return the expected power for (cells, z, plane, noise)."""
        out = np.exp(q[3])
        for z in (kz, turn - kz):
            out = out + (np.exp(q[0] - np.exp(2 * q[1]) * z ** 2
                                - np.exp(2 * q[2]) * kr ** 2)
                         * ((z ** 2 + kr ** 2) / unit ** 2) ** -2)
        return out

    def misfit(q):
        """Return the misfit of the curve (Whittle likelihood)."""
        if not (abs(q[1]) < 7 and abs(q[2]) < 7 and abs(q[0]) < 700
                and abs(q[3]) < 700):
            return np.inf
        m = np.maximum(curve(q), 1e-300)
        return float((n * (np.log(m) + power / m)).sum() / n.sum())

    top = np.log(max(float(power.max()), 1e-300))
    fits = [minimize(misfit, [top, np.log(s), np.log(s / 2),
                              np.log(max(floor, 1e-300))],
                     method="Nelder-Mead",
                     options=dict(maxiter=4000, xatol=1e-3, fatol=1e-9))
            for s in (0.1, 0.25, 0.6)]
    q = min(fits, key=lambda r: r.fun).x
    z, plane = float(np.exp(q[1])), float(np.exp(q[2]))
    clear = n[curve(q) > 2 * np.exp(q[3])].sum()
    if clear < 100:
        raise ValueError("the noise hides the details finer than a cell: "
                         "the blur cannot be measured on these images")
    # no single objective sees as finely along z as in the plane
    return max(z, 1.5 * plane), plane, plane


# -- targets ------------------------------------------------------------------
def bcm3d_targets(labels: np.ndarray) -> np.ndarray:
    """Compute the two images the BCM3D 2.0 network learns to predict.

    1. Distance map: distance to the outside of the cell, 1 in its middle,
       cubed and slightly blurred. High in the core of every cell.
    2. Boundary map: high at the surface of a cell where another cell is
       near, low elsewhere.

    `bcm3d_postprocess` finds the cells in the first minus the second.

    Parameters
    ----------
    labels : np.ndarray
        ZYX labels with cubic voxels, 0 = background.

    Returns
    -------
    np.ndarray
        ZCYX float32 maps, C = (distance, boundary), between 0 and 1:
        same layout as the output of `bcm3d_predict`.

    See Also
    --------
    bactothefuture.segment.bcm3d.bcm3d_postprocess : Maps to labels.

    Notes
    -----
    As the original code, with two differences: the proximity 1 / distance
    is not divided by its maximum in the volume (which is 1 as soon as two
    cells touch), and cells more than 16 voxels apart are not neighbours.
    The closing (radius 2 voxels) and the blur (sigma 1 voxel) suit cells
    about 10 voxels wide, e.g. 1 um with 0.1 um voxels.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment.training import bcm3d_targets
    >>> _, labels = bttf.synthetic_cells((24, 48, 48), n=6)
    >>> bcm3d_targets(labels).shape
    (24, 2, 48, 48)
    """
    from skimage.morphology import ball

    labels = np.asarray(labels)
    if labels.ndim != 3:
        raise ValueError(f"expected ZYX labels, got {labels.ndim}D")
    dist = np.zeros(labels.shape, np.float32)
    edge = np.zeros(labels.shape, np.float32)
    for i, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        big = tuple(slice(max(s.start - FAR, 0), s.stop + FAR) for s in sl)
        lab = labels[big]
        cell = lab == i
        if cell.all():  # the cell fills the volume: no surface in sight
            dist[big] = 1
            continue
        d = ndi.distance_transform_edt(cell)
        d = d[cell] / d.max()
        dist[big][cell] = d
        other = (lab > 0) & ~cell
        if other.any():
            near = ndi.distance_transform_edt(~other)[cell]
            edge[big][cell] = np.where(near <= FAR, (1 - d) / near, 0)
    dist = ndi.gaussian_filter(dist ** 3, 1, mode="nearest")
    edge = ndi.grey_closing(edge, footprint=ball(2))
    edge = ndi.gaussian_filter(edge, 1, mode="nearest")
    return np.stack([dist, edge], axis=1)


# -- training -----------------------------------------------------------------
def _save_bcm3d(net, path: Path) -> None:
    """Write the weights in the `.h5` layout that `load_bcm3d` reads.

    The file is written under another name, then moved in place, so an
    interrupted run never leaves half a file.

    Parameters
    ----------
    net : torch.nn.Module
        Network from `bcm3d_net`.
    path : Path
        File to write.
    """
    h5py = require("h5py")
    layers = [(n, net.c[n]) for n, *_ in _BCM3D_CONVS]
    tmp = path.with_name(path.name + ".tmp")
    with h5py.File(tmp, "w") as f:
        for name, conv in layers + [("conv3d_1", net.last)]:
            g = f.create_group(name).create_group(name)
            w = conv.weight.detach().float().cpu().numpy()
            g["kernel:0"] = w.transpose(2, 3, 4, 1, 0)  # (z, y, x, in, out)
            g["bias:0"] = conv.bias.detach().float().cpu().numpy()
    os.replace(tmp, path)


def _weights_file(start) -> Path:
    """Return the weights file meant by `start`, a file or its folder.

    Parameters
    ----------
    start : str or Path
        A `.h5` file, or the folder of a model.

    Returns
    -------
    Path
        The existing `.h5` file.

    Raises
    ------
    FileNotFoundError
        If there is none.
    """
    p = Path(start)
    p = p / "weights_best.h5" if p.is_dir() else p
    if not p.is_file():
        raise FileNotFoundError(
            f"no weights in {start}; `bttf download-bcm3d models` fetches "
            "the published ones (models/bcm3d_ecoli)")
    return p


def _output_file(out_dir, name: str, start: Path | None) -> Path:
    """Return the file to write, never one of the pretrained models.

    Parameters
    ----------
    out_dir : str or Path
        Folder of the models.
    name : str
        Name of the new model.
    start : Path or None
        Weights the training starts from.

    Returns
    -------
    Path
        `<out_dir>/<name>/weights_best.h5`, its folder created.

    Raises
    ------
    ValueError
        If the file is a published model or `start` itself.
    """
    if name in BCM3D_MODELS:
        raise ValueError(f"{name!r} is a published model: choose another "
                         "name for yours")
    path = Path(out_dir) / name / "weights_best.h5"
    if start is not None and path.exists() and path.samefile(start):
        raise ValueError(f"the training would overwrite {start}: choose "
                         "another name or out_dir")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _prepare(pair) -> np.ndarray:
    """Stack the network input and the scaled targets of one pair.

    Parameters
    ----------
    pair : tuple of np.ndarray
        `(image, labels)`, ZYX with cubic voxels; labels below 0 = not
        annotated.

    Returns
    -------
    np.ndarray
        CZYX float16, C = (image, distance, boundary, known). The image is
        normalised as in `bcm3d_predict`; each target goes from 0 to 1
        between its 2 and 99.8 percentiles, as for the published models.
        Known is 1 where there are annotations, else 0; the parts far
        from any annotation are cut off.
    """
    img, lab = np.asarray(pair[0]), np.asarray(pair[1])
    if img.shape != lab.shape or img.ndim != 3:
        raise ValueError(f"image {img.shape} and labels {lab.shape} must be "
                         "ZYX volumes of the same shape")
    known = lab >= 0
    if not known.any():
        raise ValueError("a volume without any annotated voxel")
    out = [_net_input(img)[0]]
    for t in np.moveaxis(bcm3d_targets(np.maximum(lab, 0)), 1, 0):
        lo, hi = np.percentile(t[known], [2, 99.8])
        out.append((t - lo) / max(hi - lo, 0.1))  # 0.1: hardly any cell
    # the annotated part and what the network sees around it
    box = tuple(slice(max(b.start - FAR, 0), b.stop + FAR)
                for b in ndi.find_objects(known.astype(np.uint8))[0])
    return np.stack([np.asarray(v[box], np.float16)
                     for v in (*out, known)])


def _crop(vol: np.ndarray, patch, rng, augment: bool = True) -> np.ndarray:
    """Cut a random annotated patch, on a cell nine times out of ten.

    Parameters
    ----------
    vol : np.ndarray
        CZYX output of `_prepare`.
    patch : tuple of int
        ZYX size.
    rng : np.random.Generator
        Random generator.
    augment : bool, optional
        Also flip and turn the patch in the plane and vary its contrast
        (default True).

    Returns
    -------
    np.ndarray
        CZYX patch.
    """
    size, room = np.array(patch), np.array(vol.shape[1:]) - patch
    least = 0.2 if rng.random() < 0.9 else -np.inf
    for _ in range(20):
        c = rng.integers(0, vol.shape[1:])
        if vol[(3, *c)] and vol[(1, *c)] > least:
            break
    lo = np.clip(c - rng.integers(0, size), 0, room)
    z, y, x = lo
    p = vol[:, z:z + size[0], y:y + size[1], x:x + size[2]]
    if augment:
        if rng.random() < 0.5:
            p = p[:, :, ::-1]
        if rng.random() < 0.5:
            p = p[:, :, :, ::-1]
        if size[1] == size[2] and rng.random() < 0.5:
            p = p.swapaxes(2, 3)
        p = p.astype(np.float32)
        p[0] = p[0] * rng.uniform(0.8, 1.25) + rng.uniform(-0.05, 0.05)
    return p


def train_bcm3d(pairs, out_dir, name: str = "bcm3d_trained", start=None,
                steps: int = 3000, patch=(48, 64, 64), batch: int = 4,
                lr: float | None = None, validation: float = 0.2,
                val_pairs=None, val_every: int | None = None,
                width: int = 32, device: str | None = None,
                seed: int = 0, work_um: float | None = None) -> dict:
    """Train or fine-tune the BCM3D 2.0 network.

    The network that does best on volumes kept aside (validation) is
    saved as soon as it is found, in the format of the published models.
    The file the training starts from is only read.

    Parameters
    ----------
    pairs : sequence of tuple of np.ndarray
        `(image, labels)` ZYX volumes with cubic voxels, all of the same
        voxel size. The network learns nothing from voxels labelled -1
        (not annotated). A pair listed twice is used twice as often.
    out_dir : str or Path
        Folder of the models; the weights go to
        `<out_dir>/<name>/weights_best.h5`.
    name : str, optional
        Name of the new model (default "bcm3d_trained").
    start : str or Path or None, optional
        Weights to start from: a `.h5` file or its folder, e.g.
        "models/bcm3d_ecoli"; None = from scratch, which needs many more
        steps (default None).
    steps : int, optional
        Number of training steps (default 3000).
    patch : tuple of int, optional
        ZYX size of the training patches, in voxels; reduced to the
        smallest volume and to multiples of 4 (default (48, 64, 64)).
    batch : int, optional
        Patches per step; lower it if the GPU runs out of memory
        (default 4).
    lr : float or None, optional
        Learning rate, slowly reduced to 0; None = 1e-4 with `start`,
        1e-3 without (default None).
    validation : float, optional
        Share of the pairs kept aside, at least one (default 0.2).
    val_pairs : sequence of tuple of np.ndarray or None, optional
        Pairs to keep aside, instead of a share of `pairs` (default None).
    val_every : int or None, optional
        Steps between two validations; None = 20 times in all (default
        None).
    width : int, optional
        Size of a network trained from scratch, see `bcm3d_net` (default
        32); not used with `start`.
    device : str or None, optional
        "cuda" or "cpu"; None = GPU if there is one (default None).
    seed : int, optional
        Random seed (default 0).
    work_um : float or None, optional
        Voxel side of the pairs in um, written next to the weights for a
        later `train_on_masks` (default None, not written).

    Returns
    -------
    dict
        `model_dir` and `name` (for `load_bcm3d` or
        `get_segmenter("bcm3d", ...)`), `weights` (the file), `best_step`
        and `history`, a table with `step`, `train_loss`, `val_loss`.

    Raises
    ------
    ValueError
        If there are fewer than two pairs, or if the result would replace
        a pretrained model.

    See Also
    --------
    train_on_stack : Also makes the pairs, from a real stack.
    train_on_masks : Makes the pairs from your corrected masks.

    Notes
    -----
    Mean absolute error and Adam, as BCM3D 2.0. Half precision is used
    where it is faster. On a CPU the result only depends on the seed; on a
    GPU two runs may differ a little.

    Examples
    --------
    >>> from bactothefuture.segment.training import train_bcm3d
    >>> r = train_bcm3d(pairs, "models", "mine",
    ...                 start="models/bcm3d_ecoli")  # doctest: +SKIP
    """
    torch = require("torch")
    require("h5py")

    start = None if start is None else _weights_file(start)
    path = _output_file(out_dir, name, start)
    rng = np.random.default_rng(seed)
    pairs = list(pairs)
    if val_pairs is None:
        if len(pairs) < 2:
            raise ValueError("at least two pairs are needed, one of them "
                             "for the validation")
        order = rng.permutation(len(pairs))
        k = min(max(1, round(validation * len(pairs))), len(pairs) - 1)
        val_pairs = [pairs[i] for i in order[:k]]
        pairs = [pairs[i] for i in order[k:]]
    if not len(pairs) or not len(val_pairs):
        raise ValueError("no pair to train on, or none for the validation")
    once = {id(p): _prepare(p) for p in pairs}  # some are listed twice
    train = [once[id(p)] for p in pairs]
    val = [_prepare(p) for p in val_pairs]
    patch, val_patch = (
        tuple(int(v) for v in np.minimum(patch, np.min(
            [v.shape[1:] for v in vols], axis=0)) // 4 * 4)
        for vols in (train, val))
    if min(patch + val_patch) < 8:
        raise ValueError("every side of the volumes and of the patch must "
                         "be 8 voxels or more")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = str(device).startswith("cuda")
    # recent Intel server processors: 3 times faster in half precision
    amx = getattr(torch.cpu, "_is_amx_tile_supported", bool)
    half = (dict(device_type="cuda", enabled=amp) if amp else
            dict(device_type="cpu", dtype=torch.bfloat16,
                 enabled=bool(amx())))
    if start is None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            net = bcm3d_net(width)
    else:
        net = _bcm3d_torch(str(start))
    net = net.to(device, memory_format=torch.channels_last_3d)
    lr = lr or (1e-3 if start is None else 1e-4)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    # half precision overflows without a scaler
    scaler = getattr(torch.amp, "GradScaler", torch.cuda.amp.GradScaler)
    scaler = scaler() if amp else None

    def loss_of(patches):
        """Return the mean absolute error on a list of CZYX patches."""
        b = torch.from_numpy(np.stack(patches).astype(np.float32)).to(device)
        with torch.autocast(**half):
            pred = net(b[:, :1].expand(-1, 2, -1, -1, -1).contiguous(
                memory_format=torch.channels_last_3d))
        known = b[:, 3:]
        error = (pred.float() - b[:, 1:3]).abs() * known
        return error.sum() / (2 * known.sum()).clamp(min=1)

    fixed = np.random.default_rng(seed + 1)
    n_val = max(1, 16 // len(val))
    held = [_crop(v, val_patch, fixed, augment=False) for v in val
            for _ in range(n_val)]

    def validate():
        """Return the mean error on the patches kept aside."""
        with torch.no_grad():
            return float(np.mean([float(loss_of([p])) for p in held]))

    val_every = val_every or max(1, steps // 20)
    best, best_step = validate(), 0
    _save_bcm3d(net, path)
    if work_um is not None:
        _save_settings(path.parent, work_um)
    rows = [(0, np.nan, best)]
    log.info("training on %d volumes (%d for validation), patches %s, %s; "
             "validation error %.4f", len(train), len(val), patch, device,
             best)
    progress = Progress("BCM3D training", steps, "step", val_every)
    total, seen = 0.0, 0
    for step in range(1, steps + 1):
        rate = lr * 0.5 * (1 + np.cos(np.pi * (step - 1) / steps))
        for group in opt.param_groups:
            group["lr"] = rate * min(1, step / 20)
        loss = loss_of([_crop(train[rng.integers(len(train))], patch, rng)
                        for _ in range(batch)])
        opt.zero_grad(set_to_none=True)
        if scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
        else:
            loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if scaler:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        total, seen = total + float(loss.detach()), seen + 1
        if step % val_every == 0 or step == steps:
            v = validate()
            rows.append((step, total / seen, v))
            total, seen = 0.0, 0
            if v < best:
                best, best_step = v, step
                _save_bcm3d(net, path)
        progress(f"validation error {rows[-1][2]:.4f}, best {best:.4f}")
    if best_step == 0 and steps:
        log.warning("the training did not improve the network: the saved "
                    "weights are those it started from")
    return dict(model_dir=str(out_dir), name=name, weights=str(path),
                best_step=best_step,
                history=pd.DataFrame(rows, columns=["step", "train_loss",
                                                    "val_loss"]))


# -- from a real stack --------------------------------------------------------
def _isolated(masks: np.ndarray) -> np.ndarray:
    """Keep the labels that touch neither another one nor the image border.

    Parameters
    ----------
    masks : np.ndarray
        TZYX labels.

    Returns
    -------
    np.ndarray
        Copy with the other labels, and debris (less than a quarter of
        the volume of the large ones), set to 0.
    """
    out = np.zeros_like(masks)
    for t, lab in enumerate(masks):
        low = np.where(lab > 0, lab, lab.max() + 1)
        bad = (lab > 0) & ((ndi.maximum_filter(lab, 3) != lab)
                           | (ndi.minimum_filter(low, 3) != lab))
        for ax in range(1, 3):  # cells may lie on the glass (z)
            side = np.moveaxis(bad, ax, 0)
            side[[0, -1]] = True
        n = np.bincount(lab.ravel())
        n[np.unique(lab[bad])] = 0
        n[0] = 0
        if n.any():
            n[n < 0.25 * np.percentile(n[n > 0], 90)] = 0
        out[t] = np.where(n[lab] > 0, lab, 0)
    return out


def _without_crumbs(masks: np.ndarray, voxel: np.ndarray) -> np.ndarray:
    """Remove the labels too small to be a cell.

    Parameters
    ----------
    masks : np.ndarray
        TZYX rough masks.
    voxel : np.ndarray
        Voxel size per axis, in um.

    Returns
    -------
    np.ndarray
        Copy without the labels smaller than half the largest ball that
        fits in a typical cell.
    """
    ball = 4 / 3 * np.pi * _inner_radius(masks, voxel) ** 3 / np.prod(voxel)
    out = np.empty_like(masks)
    for t, lab in enumerate(masks):
        small = np.bincount(lab.ravel()) < ball / 2
        out[t] = np.where(small[lab], 0, lab)
    return out if out.any() else masks


def _cell_settings(masks, voxel, cell_um=None) -> dict:
    """Measure the cells and their crowding on rough masks.

    Rough masks cut and merge cells that touch. The size is therefore
    measured on the cells that touch no other one, and the number and the
    spacing of the cells are corrected for it.

    Parameters
    ----------
    masks : np.ndarray
        TZYX rough masks.
    voxel : np.ndarray
        Voxel size per axis, in um.
    cell_um : tuple of float or None, optional
        Known `(width, length)` of a typical cell, in um (default None).

    Returns
    -------
    dict
        Settings from `synthetic_params`, in voxels of `voxel_um` (one of
        the entries).
    """
    from ..synthetic import _length_for, synthetic_params

    masks = _without_crumbs(masks, voxel)
    p = synthetic_params(masks, voxel)
    vox = p["voxel_um"]
    alone = _isolated(masks)
    volume = [np.count_nonzero(m) / max(sum(len(np.unique(f)) - 1
                                            for f in m), 1)
              for m in (masks, alone)]
    n_alone = sum(len(np.unique(f)) - 1 for f in alone)
    if cell_um is not None:
        width, total = np.asarray(cell_um, float) / vox
        rad, straight = width / 2, max(total - width, 0)
        rod = straight > 0.3 * width
        p.update(kind="rod" if rod else "coccus", radius=rad,
                 length=_length_for(straight, rad) if rod else None)
        volume[1] = (np.pi * rad ** 2 * (straight + 4 / 3 * rad)
                     * vox ** 3 / np.prod(voxel))
    elif n_alone >= 8:
        q = synthetic_params(alone, voxel)
        p.update({k: q[k] for k in ("kind", "radius", "length")})
    else:
        log.warning("only %d cells touch no other one in the masks: the "
                    "cell size is a rough guess, give `cell_um` if you "
                    "know it", n_alone)
        volume[1] = volume[0]
    ratio = float(np.clip(volume[1] / volume[0], 0.3, 3))
    p["n"] = max(2, int(round(p["n"] / ratio)))
    if p["spacing"] is not None:
        p["spacing"] *= ratio ** (1 / 3)
    return p


def _simulated_labels(p: dict, work_um: float, n: int, seed: int) -> tuple:
    """Simulate label volumes with the cells and crowding of a stack.

    Size and spacing vary around the measured ones, as these are rough.

    Parameters
    ----------
    p : dict
        Output of `_cell_settings`.
    work_um : float
        Side of the cubic voxels to simulate, in um.
    n : int
        Number of volumes.
    seed : int
        Random seed.

    Returns
    -------
    labels : list of np.ndarray
        ZYX uint16 volumes.
    params : dict
        Settings from `synthetic_params`, in voxels of `work_um`.
    """
    from ..synthetic import synthetic_movie

    p = dict(p)
    f = p.pop("voxel_um") / work_um
    for k in ("radius", "length", "spacing"):
        p[k] = None if p[k] is None else round(p[k] * f, 2)
    p["shape"] = tuple(max(16, int(round(s * f))) for s in p["shape"])
    for k in ("n_links", "levels", "drift"):
        p.pop(k)
    p.update(n_t=3, jitter=0.5, growth=0.2)
    rng = np.random.default_rng(seed)
    out = []
    progress = Progress("simulated biofilms", n, "volume")
    for i in range(n):
        q = dict(p, seed=int(rng.integers(2 ** 31)),
                 radius=p["radius"] * rng.uniform(0.9, 1.1))
        if p["length"] is not None:
            q["length"] = p["length"] * rng.uniform(0.8, 1.25)
        if p["spacing"] is not None:
            q["spacing"] = p["spacing"] * rng.uniform(0.8, 1.1)
        lab = synthetic_movie(**q)[1][-1]
        # free space above and below, as in most stacks
        pad = rng.integers(0, int(2 * p["radius"]) + 2, 2)
        out.append(np.pad(lab, (tuple(pad), (0, 0), (0, 0))))
        progress()
    return out, p


def _simulated_pair(labels, work_um: float, voxel, optics: dict, psf_sigma,
                    psf, membrane, rng,
                    blur_range: float = 1.15) -> tuple[np.ndarray, np.ndarray]:
    """Image a label volume like the stack, then make its voxels cubic.

    The image is recorded with the voxels of the stack (thick z steps
    included) and resampled as `to_isotropic` does with the real images.
    Blur and noise vary around the settings.

    Parameters
    ----------
    labels : np.ndarray
        ZYX labels with voxels of `work_um`.
    work_um : float
        Side of the cubic voxels, in um.
    voxel : np.ndarray
        Voxel size of the stack per axis, in um.
    optics : dict
        Output of `estimate_optics`.
    psf_sigma, psf, membrane
        See `simulate_optics`.
    rng : np.random.Generator
        Random generator.
    blur_range : float, optional
        The blur along z, and the one in the plane, are each up to this
        many times smaller or larger than `psf_sigma` (default 1.15).

    Returns
    -------
    tuple of np.ndarray
        `(image, labels)`, of the same shape.
    """
    o = dict(optics)
    o["signal"] *= rng.uniform(0.75, 1.25)
    z, plane = blur_range ** rng.uniform(-1, 1, 2)
    sigma = (None if psf is not None
             else as_spacing(psf_sigma, 3) * (z, plane, plane))
    img = simulate_optics(labels, work_um, sigma, psf, membrane=membrane,
                          sample_um=voxel, seed=int(rng.integers(2 ** 31)),
                          **o)
    if img.shape != labels.shape:
        img = ndi.zoom(img, np.divide(labels.shape, img.shape), order=1)
    return img, labels


def _f1(segment, pairs) -> float:
    """Return the F1 of a segmenter over all the cells of some pairs.

    Parameters
    ----------
    segment : callable
        Image to labels.
    pairs : list of tuple of np.ndarray
        `(image, true labels)`; nothing counts where the labels are -1.

    Returns
    -------
    float
        F1 at an IoU of 0.5.
    """
    from ..evaluate import seg_scores

    s = pd.DataFrame([seg_scores(np.maximum(lab, 0), np.where(
        lab < 0, 0, segment(img))) for img, lab in pairs])
    return float(2 * s.tp.sum() / max(s.n_gt.sum() + s.n_pred.sum(), 1))


def _segmenter(weights, work_um: float, device=None):
    """Return the segmenter (image to labels) of a weights file.

    Parameters
    ----------
    weights : str or Path
        `.h5` file.
    work_um : float
        Voxel side of the images it will get, in um.
    device : str or None, optional
        "cuda" or "cpu"; None = GPU if there is one (default None).

    Returns
    -------
    callable
        ZYX image to labels.
    """
    import torch

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = _bcm3d_torch(str(weights)).to(dev)
    return lambda v: segment_bcm3d(net, v, work_um)


def _save_settings(folder: Path, work_um: float) -> None:
    """Write the voxel size of a network next to its weights.

    Parameters
    ----------
    folder : Path
        Folder of the model.
    work_um : float
        Side of the cubic voxels it works on, in um.
    """
    (folder / "settings.json").write_text(json.dumps(dict(work_um=work_um)))


def _saved_work_um(weights: Path) -> float:
    """Return the voxel size a network works on, in um.

    Parameters
    ----------
    weights : Path
        `.h5` file; without `settings.json` next to it, it is taken for a
        published model.

    Returns
    -------
    float
        Side of its cubic voxels.
    """
    file = weights.with_name("settings.json")
    return json.loads(file.read_text())["work_um"] if file.exists() else 0.1


def train_on_masks(imgs, masks, voxel_um, out_dir,
                   name: str = "bcm3d_finetuned", start=None,
                   steps: int = 1500, test: float = 0.2,
                   work_um: float | None = None, seed: int = 0,
                   **train_kw) -> dict:
    """Train or fine-tune a BCM3D network on your own corrected masks.

    Correct the masks of a part of a stack (in napari for instance), then
    start from a network that already does well, e.g. the one of
    `train_on_stack`. One end of every volume is kept aside, never used to
    learn, to count how many cells the network finds before and after.

    Parameters
    ----------
    imgs : sequence of array-like
        Raw ZYX images: a TZYX stack, or a list of volumes of any sizes
        (crops), all with the same voxel size.
    masks : sequence of array-like
        Corrected labels, same shapes. Inside the annotated parts every
        cell must be labelled; write -1 in the parts you did not correct:
        they are ignored. Better than cutting them off: the brightness is
        scaled on the whole image, as when the network is used. Leave out
        the frames without any correction.
    voxel_um : float or sequence of float
        Voxel size in um, one value or one per axis (z, y, x).
    out_dir : str or Path
        Folder of the models; the network goes to `<out_dir>/<name>/`.
    name : str, optional
        Name of the new model (default "bcm3d_finetuned").
    start : str or Path or None, optional
        Network to start from: its folder or `.h5` file; None = from
        scratch, which needs more steps and more cells (default None).
    steps : int, optional
        Training steps, see `train_bcm3d` (default 1500).
    test : float, optional
        Share of the cells kept aside, at one end of the annotated part
        (default 0.2).
    work_um : float or None, optional
        Side of the cubic voxels the network works on, in um; None = as
        the network of `start`, or the finest voxel side of the images
        (default None).
    seed : int, optional
        Random seed (default 0).
    **train_kw
        Passed to `train_bcm3d` (`batch`, `patch`, `lr`, `device`...).

    Returns
    -------
    dict
        `model_dir`, `name`, `weights`, `best_step` and `history` of
        `train_bcm3d`; `work_um`, the voxel size to resample your images
        to; `f1_before` (None without `start`) and `f1_after`, the scores
        on the part kept aside.

    Raises
    ------
    ValueError
        If images and masks do not match, or if there is no annotated
        cell.

    See Also
    --------
    train_on_stack : Without annotation.
    train_bcm3d : The training alone, on cubic voxels.

    Notes
    -----
    A few hundred cells are needed, spread over the whole depth: with 146
    cells from one corner of a real biofilm the network got worse
    elsewhere, although better in that corner. Look at the result in
    another place than the annotated one.

    The part kept aside also chooses the best step, so its score is a
    little too good. All frames keep the same end aside: the next frame
    shows the same cells.

    Examples
    --------
    >>> from bactothefuture.segment.training import train_on_masks
    >>> masks = masks.astype("int32")  # doctest: +SKIP
    >>> masks[:, :, :, 200:] = -1  # not corrected  # doctest: +SKIP
    >>> r = train_on_masks(imgs, masks, (0.3, 0.1, 0.1), "models", "tuned",
    ...                    start="models/mine")  # doctest: +SKIP
    >>> r["f1_before"], r["f1_after"]  # doctest: +SKIP
    """
    from ..preprocess import to_isotropic

    require("torch")
    if len(imgs) != len(masks):
        raise ValueError(f"{len(imgs)} images but {len(masks)} masks")
    if not 0 < test < 1:
        raise ValueError(f"test must be between 0 and 1, not {test}")
    vox = as_spacing(voxel_um, 3)
    first = None if start is None else _weights_file(start)
    _output_file(out_dir, name, first)  # fail early
    if work_um is None:
        work_um = float(vox.min()) if first is None else _saved_work_um(
            first)
    learn, held = [], []
    for img, lab in zip(imgs, masks):
        img, lab = np.asarray(img), np.asarray(lab)
        if img.shape != lab.shape or img.ndim != 3:
            raise ValueError(f"image {img.shape} and masks {lab.shape} must "
                             "be ZYX volumes of the same shape")
        img = to_isotropic(img, vox, work_um)
        lab = to_isotropic(lab, vox, work_um, order=0).astype(np.int32)
        cells = lab > 0
        if not cells.any():
            continue
        # cut the longer side of the annotated part, in the plane
        along = [np.flatnonzero(cells.any((0, 3 - ax))) for ax in (1, 2)]
        ax = 1 + int(np.ptp(along[1]) >= np.ptp(along[0]))
        n = cells.sum((0, 3 - ax)).cumsum()
        cut = int(np.searchsorted(n, (1 - test) * n[-1]))
        side = np.arange(lab.shape[ax]) < cut
        side = np.expand_dims(side, tuple(a for a in range(3) if a != ax))
        for part, to in ((side, learn), (~side, held)):
            to.append((img, np.where(part, lab, -1)))
    if not learn or not any((lab > 0).any() for _, lab in learn):
        raise ValueError("no annotated cell to learn from")
    out = train_bcm3d(learn, out_dir, name, start=first, steps=steps,
                      val_pairs=held, seed=seed, work_um=work_um, **train_kw)
    before, after = (
        None if w is None else _f1(
            _segmenter(w, work_um, train_kw.get("device")), held)
        for w in (first, out["weights"]))
    out.update(work_um=work_um, f1_before=before, f1_after=after)
    log.info("cells found in the part kept aside (F1): %.2f%s", after,
             "" if before is None else f", {before:.2f} before")
    if before is not None and after <= before:
        log.warning("the new network is not better than the one it started "
                    "from: keep that one, or correct more cells")
    return out


def train_on_stack(imgs, masks, voxel_um, out_dir,
                   name: str = "bcm3d_trained", start=None,
                   n_volumes: int = 40, steps: int = 3000,
                   psf_sigma_um=None, psf: np.ndarray | None = None,
                   blur_range: float = 1.5,
                   membrane: float = 0.0, work_um: float | None = None,
                   cell_um=None, optics: dict | None = None, compare=None,
                   seed: int = 0, **train_kw) -> dict:
    """Train a BCM3D network for your own biofilm, without annotation.

    1. measures the cells and the images of the stack (rough masks of a
       few frames are enough);
    2. simulates biofilms that look alike, with known cells;
    3. trains the network on them;
    4. counts the cells it finds in simulated biofilms it never saw.

    Two images, `simulated.tif` and `simulated_labels.tif`, are written
    next to the weights. Open the first one beside your stack before
    trusting the network: if they do not look alike (blur along z,
    crowding, noise), correct the settings and train again.

    Parameters
    ----------
    imgs : array-like
        TZYX fluorescence images, raw (or one ZYX volume). At most six
        frames are used.
    masks : array-like
        Rough labels of the same shape, e.g. from "watershed" or "bcm3d".
        Only the typical size, spacing and brightness are read from them;
        a dozen cells that touch no other one make the size reliable.
    voxel_um : float or sequence of float
        Voxel size in um, one value or one per axis (z, y, x).
    out_dir : str or Path
        Folder of the models; everything goes to `<out_dir>/<name>/`.
    name : str, optional
        Name of the new model (default "bcm3d_trained").
    start : str or Path or None, optional
        Published model to start from, e.g. "models/bcm3d_ecoli"
        (recommended; see `download_bcm3d`); None = from scratch (default
        None).
    n_volumes : int, optional
        Simulated volumes; one in five is kept for the final test
        (default 40).
    steps : int, optional
        Training steps, see `train_bcm3d` (default 3000).
    psf_sigma_um : sequence of float or None, optional
        Blur of the microscope along z, y, x: Gaussian sigma in um; None =
        measured on the images by `estimate_blur` (default None). The most
        important setting: too little blur along z gives a network that
        merges stacked cells.
    psf : np.ndarray or None, optional
        Image of a bead taken like the stack (same voxel size), without
        its background, in place of `psf_sigma_um` (default None).
    blur_range : float, optional
        The network learns blurs up to this many times weaker and stronger
        than `psf_sigma_um`, along z and in the plane; 1 = this blur only.
        Not used with `psf` (default 1.5).
    membrane : float, optional
        Share of the dye in the membrane, 0 to 1 (default 0).
    work_um : float or None, optional
        Side of the cubic voxels the network works on, in um; None = 0.1
        with `start` (as the published models), else the finest voxel
        side of the stack, or a tenth of the cell width if that is larger
        (default None).
    cell_um : tuple of float or None, optional
        `(width, length)` of a typical cell in um, if you know it; None =
        measured on the cells of the masks that touch no other one
        (default None).
    optics : dict or None, optional
        Replaces some of the settings of `estimate_optics`, e.g.
        `{"attenuation_um": 10}` (default None).
    compare : callable or None, optional
        Another segmenter to test on the same simulated volumes, e.g.
        the one that made the masks; it gets images with voxels of
        `work_um` (default None).
    seed : int, optional
        Random seed (default 0).
    **train_kw
        Passed to `train_bcm3d` (`batch`, `patch`, `lr`, `device`...).

    Returns
    -------
    dict
        `model_dir`, `name`, `weights` and `history` of `train_bcm3d`;
        `work_um`, the voxel size to resample your images to; `f1_before`,
        `f1_after` and `f1_compare`, the scores on the simulated volumes
        kept aside (None if there is nothing to score); `optics`,
        `psf_sigma_um` (None with `psf`) and `cells`, the settings of the
        simulation.

    See Also
    --------
    train_bcm3d : The training alone, on your own pairs.
    simulate_optics : The microscope.

    Notes
    -----
    When the blur along z reaches about half the width of a cell, stacked
    cells cannot be told apart, whatever the network was trained for.

    The scores come from simulated images. They tell if the training
    worked, not how good the network is on your images: check a few real
    frames by eye, or against a few cells outlined by hand.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment.training import train_on_stack
    >>> r = train_on_stack(imgs, rough, (0.3, 0.1, 0.1), "models", "mine",
    ...                    start="models/bcm3d_ecoli")  # doctest: +SKIP
    >>> cubic = [bttf.to_isotropic(f, (0.3, 0.1, 0.1), r["work_um"])
    ...          for f in imgs]  # doctest: +SKIP
    >>> masks = bttf.segment_stack(
    ...     cubic, "bcm3d", model_dir="models", name="mine",
    ...     voxel_um=r["work_um"])  # doctest: +SKIP
    """
    from ..io import save_tif
    from ..preprocess import to_isotropic

    require("torch")
    if np.shape(imgs) != np.shape(masks) or np.ndim(masks) not in (3, 4):
        raise ValueError(f"images {np.shape(imgs)} and masks "
                         f"{np.shape(masks)} must be (T)ZYX stacks of the "
                         "same shape")
    if n_volumes < 2:
        raise ValueError("n_volumes must be 2 or more")
    if np.ndim(masks) == 3:
        imgs, masks = [imgs], [masks]
    vox = as_spacing(voxel_um, 3)
    first = None if start is None else _weights_file(start)
    folder = _output_file(out_dir, name, first).parent  # fail early

    full = [t for t in range(len(masks)) if np.any(np.asarray(masks[t]))]
    if not full:
        raise ValueError("no cells in the masks")
    keep = np.unique(np.linspace(0, len(full) - 1, min(len(full), 6))
                     .astype(int))
    imgs = np.stack([np.asarray(imgs[full[k]]) for k in keep])
    masks = np.stack([np.asarray(masks[full[k]]) for k in keep])
    found = dict(estimate_optics(imgs, masks, vox), **(optics or {}))
    if psf is not None:
        psf_sigma_um = None
    elif psf_sigma_um is None:
        try:
            psf_sigma_um = estimate_blur(imgs, masks, vox, cell_um)
        except ValueError as err:
            psf_sigma_um = PSF_SIGMA_UM
            log.warning("%s; using %s um", err, psf_sigma_um)
    cells = _cell_settings(masks, vox, cell_um)
    if work_um is None:
        work_um = _saved_work_um(first) if first is not None else max(
            vox.min(), round(0.2 * cells["radius"] * cells["voxel_um"], 3))
    work_um = float(work_um)
    if psf is not None:
        psf = to_isotropic(psf, vox, work_um)
    labels, cells = _simulated_labels(cells, work_um, n_volumes, seed)
    rng = np.random.default_rng(seed)
    pairs = [_simulated_pair(lab, work_um, vox, found, psf_sigma_um, psf,
                             membrane, rng, blur_range) for lab in labels]
    n_test = max(1, n_volumes // 5)
    test, pairs = pairs[:n_test], pairs[n_test:]
    save_tif(folder / "simulated.tif", test[0][0], "ZYX", work_um)
    save_tif(folder / "simulated_labels.tif", test[0][1], "ZYX", work_um)
    log.info("cells: %s", cells)
    log.info("images: %s, blur (z, y, x) %s um", found,
             "from the PSF" if psf is not None
             else np.round(psf_sigma_um, 3))

    out = train_bcm3d(pairs, out_dir, name, start=first, steps=steps,
                      val_pairs=test, seed=seed, work_um=work_um, **train_kw)

    def score(weights):
        """Return the F1 of the network of one weights file."""
        return _f1(_segmenter(weights, work_um, train_kw.get("device")),
                   test)

    out.update(work_um=work_um,
               f1_before=None if first is None else score(first),
               f1_after=score(out["weights"]),
               f1_compare=None if compare is None else _f1(compare, test),
               optics=found, psf_sigma_um=psf_sigma_um, cells=cells)
    log.info("cells found in %d simulated volumes kept aside (F1): %.2f"
             "%s%s", len(test), out["f1_after"],
             "" if first is None else f", {out['f1_before']:.2f} before",
             "" if compare is None
             else f", {out['f1_compare']:.2f} with the other method")
    return out


__all__ = ["simulate_optics", "estimate_optics", "bcm3d_targets",
           "estimate_blur", "train_bcm3d", "train_on_stack",
           "train_on_masks"]
