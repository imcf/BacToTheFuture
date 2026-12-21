"""Synthetic bacteria: single frames and growing, dividing movies.

Every cell is a capsule (a segment of length `length` swept by a ball
of `radius`): `length = 0` gives a coccus, a long one a filament. Works
in 2D and 3D. Used for tests, demos and sanity checks of a pipeline.

Contents:

- `synthetic_cells`, `synthetic_rods`: one frame of non-overlapping
  cells with its labels.
- `synthetic_movie`: growing, dividing, moving cells with ground-truth
  tracks and lineage.
- `synthetic_params`, `synthetic_from_stack`: movies that mimic a real
  stack (cell size, shape, density, motion, growth), e.g. as labelled
  examples for `bactothefuture.track.tabulatrack`.
- `draw_capsule`, `render`: building blocks (rasterise a capsule, fake
  a fluorescence image).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

SHAPES = {  # radius, length (voxels) of a "typical" cell of each kind
    "rod": (4.5, 18.0),
    "coccus": (5.0, 0.0),
    "filament": (3.5, 60.0),
}


def draw_capsule(labels: np.ndarray, center, direction, length: float,
                 radius: float, value: int, overwrite: bool = True) -> int:
    """Rasterise one capsule into a label array, in place.

    Parameters
    ----------
    labels : np.ndarray
        2D or 3D label array, modified in place.
    center : array-like
        Capsule centre, in voxel coordinates.
    direction : array-like
        Axis direction (normalised internally).
    length : float
        Length of the straight part, in voxels (0 = sphere).
    radius : float
        Radius, in voxels.
    value : int
        Label to write.
    overwrite : bool, optional
        Overwrite other labels; otherwise only background is written
        (default True).

    Returns
    -------
    int
        Number of voxels written.

    See Also
    --------
    synthetic_cells : Many capsules in one image.

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.synthetic import draw_capsule
    >>> lab = np.zeros((20, 20), np.uint16)
    >>> n = draw_capsule(lab, (10, 10), (0, 1), 6, 2, value=3)
    >>> n == int((lab == 3).sum()) and n > 0
    True
    """
    c = np.asarray(center, float)
    d = np.asarray(direction, float)
    d = d / max(np.linalg.norm(d), 1e-9)
    half = length / 2 * np.abs(d) + radius + 1
    lo = np.maximum(np.floor(c - half).astype(int), 0)
    hi = np.minimum(np.ceil(c + half).astype(int) + 1, labels.shape)
    if np.any(hi <= lo):
        return 0
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    grid = np.indices(hi - lo, dtype=np.float32)
    p = np.moveaxis(grid, 0, -1) + lo - c
    t = np.clip(p @ d, -length / 2, length / 2)
    inside = np.linalg.norm(p - t[..., None] * d, axis=-1) < radius
    view = labels[sl]
    if not overwrite:
        inside &= view == 0
    view[inside] = value
    return int(inside.sum())


def render(labels: np.ndarray, noise: float = 0.05, blur=(1.5, 1, 1),
           seed: int = 0) -> np.ndarray:
    """Make a fake fluorescence image of a label array.

    The foreground is blurred, noise is added and the result is rescaled to
    [0, 1].

    Parameters
    ----------
    labels : np.ndarray
        2D or 3D labels.
    noise : float, optional
        Gaussian noise sigma, before rescaling (default 0.05).
    blur : tuple of float, optional
        Gaussian blur sigma per axis, in voxels; the last `labels.ndim`
        entries are used (default (1.5, 1, 1)).
    seed : int, optional
        Random seed (default 0).

    Returns
    -------
    np.ndarray
        Image, float32 in [0, 1], same shape as `labels`.

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.synthetic import render
    >>> lab = np.zeros((16, 16), int)
    >>> lab[4:8, 4:8] = 1
    >>> img = render(lab)
    >>> img.shape, img.dtype.name, float(img.max())
    ((16, 16), 'float32', 1.0)
    """
    rng = np.random.default_rng(seed)
    blur = tuple(blur)[-labels.ndim:]
    img = ndi.gaussian_filter((labels > 0).astype(np.float32), blur)
    img += rng.normal(0, noise, labels.shape).astype(np.float32)
    lo, hi = img.min(), img.max()
    return ((img - lo) / max(hi - lo, 1e-9)).astype(np.float32)


def _random_direction(rng, ndim: int, flat: float = 0.4) -> np.ndarray:
    """Return a random unit vector, flattened in z in 3D.

    Parameters
    ----------
    rng : np.random.Generator
        Random generator.
    ndim : int
        Number of dimensions (2 or 3).
    flat : float, optional
        Factor applied to the z component in 3D, so cells lie mostly
        in-plane (default 0.4).

    Returns
    -------
    np.ndarray
        Unit vector of length `ndim`.
    """
    d = rng.normal(size=ndim)
    if ndim == 3:
        d[0] *= flat
    return d / np.linalg.norm(d)


def synthetic_cells(shape=(48, 128, 128), n: int = 60, kind: str = "rod",
                    radius: float | None = None, length: float | None = None,
                    shift=None, seed: int = 0, noise: float = 0.05):
    """Make an image of randomly placed, non-overlapping bacteria.

    Cells are drawn one by one at random positions and orientations and
    rejected when they would touch an earlier one, so fewer than `n` cells
    may be placed in a crowded volume.

    Parameters
    ----------
    shape : tuple of int, optional
        (Z,) Y, X in voxels; 2D or 3D (default (48, 128, 128)).
    n : int, optional
        Number of cells to try to place (default 60).
    kind : str, optional
        "rod", "coccus", "filament" or "mixed" (default "rod").
    radius : float or None, optional
        Override the radius of `kind`, in voxels (default None).
    length : float or None, optional
        Override the length of `kind`, in voxels (default None).
    shift : array-like or None, optional
        Offset added to every cell, in voxels (fake motion between frames;
        default None).
    seed : int, optional
        Random seed (default 0).
    noise : float, optional
        Image noise sigma (default 0.05).

    Returns
    -------
    image : np.ndarray
        Image, float32 in [0, 1].
    labels : np.ndarray
        Labels, uint16, 0 = background.

    See Also
    --------
    synthetic_movie : Growing, dividing cells over time.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> img, labs = bttf.synthetic_cells((32, 32), n=3, kind="coccus")
    >>> img.shape, labs.dtype.name, int(labs.max())
    ((32, 32), 'uint16', 3)
    """
    rng = np.random.default_rng(seed)
    ndim = len(shape)
    shift = np.zeros(ndim) if shift is None else np.asarray(shift, float)
    labels = np.zeros(shape, np.uint16)
    kinds = list(SHAPES) if kind == "mixed" else [kind]
    lab = 0
    for _ in range(n * 10):
        if lab == n:
            break
        k = kinds[rng.integers(len(kinds))]
        r, ln = SHAPES[k]
        r = radius if radius is not None else r
        ln = length if length is not None else ln
        margin = np.minimum(r + ln / 2, np.array(shape) / 2 - 1)
        c = rng.uniform(margin, np.array(shape) - margin) + shift
        d = _random_direction(rng, ndim)
        trial = np.zeros(shape, bool)
        tmp = trial.view(np.uint8)
        if draw_capsule(tmp, c, d, ln, r, 1) == 0:
            continue
        if (labels[trial] > 0).any():
            continue
        lab += 1
        labels[trial] = lab
    return render(labels, noise, seed=seed), labels


# backwards-compatible name used by the original notebook
def synthetic_rods(shape=(48, 128, 128), n: int = 60, radius: float = 4.5,
                   length: float = 18.0, shift=(0.0, 0.0, 0.0),
                   seed: int = 0):
    """Make rod-shaped cells; thin wrapper around `synthetic_cells`.

    Kept under its original name for the first notebook.

    Parameters
    ----------
    shape : tuple of int, optional
        (Z,) Y, X in voxels (default (48, 128, 128)).
    n : int, optional
        Number of cells to try to place (default 60).
    radius : float, optional
        Rod radius, in voxels (default 4.5).
    length : float, optional
        Length of the straight part, in voxels (default 18.0).
    shift : array-like, optional
        Offset added to every cell, in voxels; the last `len(shape)`
        entries are used (default (0.0, 0.0, 0.0)).
    seed : int, optional
        Random seed (default 0).

    Returns
    -------
    image : np.ndarray
        Image, float32 in [0, 1].
    labels : np.ndarray
        Labels, uint16, 0 = background.

    See Also
    --------
    synthetic_cells : The general version.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> img, labs = bttf.synthetic_rods((32, 32), n=2, radius=3, length=8)
    >>> img.shape, int(labs.max())
    ((32, 32), 2)
    """
    return synthetic_cells(shape, n, "rod", radius, length,
                           shift[-len(shape):], seed)


@dataclass
class _Cell:
    """State of one cell of `synthetic_movie` (one track)."""

    track_id: int
    center: np.ndarray
    direction: np.ndarray
    length: float
    radius: float
    birth_length: float
    parent: int = 0
    t1: int = 0
    push: np.ndarray | None = None  # unit vector away from the sister


def synthetic_movie(n_t: int = 8, shape=(32, 96, 96), n: int = 6,
                    kind: str = "rod", growth: float = 0.15,
                    drift=None, jitter: float = 0.5, seed: int = 0,
                    noise: float = 0.05, radius: float | None = None,
                    length: float | None = None, flat: float = 0.1,
                    blur=(1.5, 1, 1)):
    """Simulate growing, dividing, moving bacteria with ground-truth tracks.

    Each frame a cell's length (rods, filaments) or volume (cocci) grows by
    `growth` (exponential growth). A rod divides into two halves when it
    reaches twice its birth length; a coccus splits into two touching
    spheres when its volume doubles. Daughters get new track ids and their
    mother as parent (Cell Tracking Challenge convention).

    Parameters
    ----------
    n_t : int, optional
        Number of frames (default 8).
    shape : tuple of int, optional
        (Z,) Y, X in voxels (default (32, 96, 96)).
    n : int, optional
        Cells in the first frame (default 6).
    kind : str, optional
        "rod", "coccus", "filament" or "mixed" (default "rod").
    growth : float, optional
        Relative growth per frame, 0.15 = 15 % (default 0.15).
    drift : array-like or None, optional
        Global displacement per frame, in voxels (default None).
    jitter : float, optional
        Random motion per frame, in voxels (sigma; default 0.5).
    seed : int, optional
        Random seed (default 0).
    noise : float, optional
        Image noise sigma (default 0.05).
    radius : float or None, optional
        Cell radius, in voxels, for every kind; None = the typical radius
        of the kind in `SHAPES` (default None).
    length : float or None, optional
        Typical length of the straight part of rods and filaments, in
        voxels (birth lengths are drawn at 60-90 % of it); None = `SHAPES`
        (default None).
    flat : float, optional
        Factor on the z component of the cell axes in 3D: 0 = all cells
        lie in the YX plane, 1 = random 3D orientations (default 0.1).
    blur : tuple of float, optional
        Gaussian blur of the images per axis, in voxels (default
        (1.5, 1, 1), see `render`).

    Returns
    -------
    images : np.ndarray
        Images, TZYX float32.
    labels : np.ndarray
        Labels by track id, TZYX uint16.
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.

    See Also
    --------
    synthetic_cells : A single frame.

    Notes
    -----
    Works on 2D (`shape = (Y, X)`) and 3D (`shape = (Z, Y, X)`).

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> imgs, labs, lin = bttf.synthetic_movie(n_t=3, shape=(32, 32), n=2)
    >>> imgs.shape, labs.shape
    ((3, 32, 32), (3, 32, 32))
    >>> lin.columns.tolist()
    ['label', 't1', 't2', 'parent']
    """
    rng = np.random.default_rng(seed)
    ndim = len(shape)
    size = np.array(shape, float)
    drift = np.zeros(ndim) if drift is None else np.asarray(drift, float)
    kinds = list(SHAPES) if kind == "mixed" else [kind]

    def size_of(k):
        """Return (radius, length) of a cell kind, with the overrides."""
        r0, ln0_ = SHAPES[k]
        r0 = r0 if radius is None else float(radius)
        if length is not None and ln0_ > 0:
            ln0_ = float(length)
        return r0, ln0_

    coccus_r = size_of("coccus")[0]
    cells: list[_Cell] = []
    next_id = 1
    # place the first generation on a loose grid so cells do not overlap
    k = int(np.ceil(n ** (1 / ndim)))
    grid = np.stack(np.meshgrid(*[np.linspace(0.2, 0.8, k)] * ndim,
                                indexing="ij"), -1).reshape(-1, ndim)
    for g in rng.permutation(len(grid))[:n]:
        kk = kinds[rng.integers(len(kinds))]
        r, ln = size_of(kk)
        ln0 = ln * rng.uniform(0.6, 0.9)
        cells.append(_Cell(next_id, grid[g] * size + rng.normal(0, 1, ndim),
                           _random_direction(rng, ndim, flat), ln0, r, ln0))
        next_id += 1
    lineage = {}
    imgs = np.zeros((n_t, *shape), np.float32)
    labs = np.zeros((n_t, *shape), np.uint16)
    for t in range(n_t):
        if t > 0:
            new = []
            for c in cells:
                c.center = c.center + drift + rng.normal(0, jitter, ndim)
                if c.birth_length > 0:  # rod / filament: grows in length
                    grow = c.length * growth
                    c.length += grow
                    divide = c.length >= 2 * c.birth_length + 2 * c.radius
                else:  # coccus: grows in volume
                    r0 = c.radius
                    c.radius *= (1 + growth) ** (1 / 3)
                    grow = 2 * (c.radius - r0)
                    divide = c.radius >= coccus_r * 2 ** (1 / 3)
                if c.push is not None:  # sisters slide apart as they grow
                    c.center = c.center + c.push * (grow / 2 + 0.5)
                if not divide:
                    new.append(c)
                    continue
                lineage[c.track_id] = (c.t1, t - 1, c.parent)
                if c.birth_length > 0:
                    half = (c.length - 2 * c.radius) / 2
                    offs = (half / 2 + c.radius) * c.direction
                    dl, dr = half, c.radius
                else:
                    dr = c.radius / 2 ** (1 / 3)
                    offs = dr * c.direction
                    dl = 0.0
                for s in (-1, 1):
                    new.append(_Cell(next_id, c.center + s * offs,
                                     c.direction, dl, dr, dl,
                                     parent=c.track_id, t1=t,
                                     push=s * c.direction))
                    next_id += 1
            cells = new
        for c in cells:
            c.center = np.clip(c.center, 0, size - 1)
            draw_capsule(labs[t], c.center, c.direction, c.length, c.radius,
                         c.track_id, overwrite=False)
        imgs[t] = render(labs[t], noise, blur, seed=seed + t)
    for c in cells:
        lineage[c.track_id] = (c.t1, n_t - 1, c.parent)
    lin = pd.DataFrame([(k_, *v) for k_, v in sorted(lineage.items())],
                       columns=["label", "t1", "t2", "parent"])
    return imgs, labs, _present_lineage(labs, lin)


def _present_lineage(labs: np.ndarray, lin: pd.DataFrame) -> pd.DataFrame:
    """Restrict a lineage to the cells drawn in `labs`, fixing t1 / t2.

    Cells squeezed out of a frame entirely (or lost by resampling) are
    absent from the labels; parents that vanished become 0.

    Parameters
    ----------
    labs : np.ndarray
        T(Z)YX labels by track id.
    lin : pd.DataFrame
        Lineage with `label`, `t1`, `t2`, `parent`.

    Returns
    -------
    pd.DataFrame
        The corrected lineage.
    """
    present = {}
    for t in range(len(labs)):
        for i in np.unique(labs[t][labs[t] > 0]).tolist():
            a, _ = present.get(i, (t, t))
            present[i] = (a, t)
    lin = lin[lin.label.isin(present)].copy()
    lin["t1"] = [present[i][0] for i in lin.label]
    lin["t2"] = [present[i][1] for i in lin.label]
    lin.loc[~lin.parent.isin(lin.label), "parent"] = 0
    return lin.reset_index(drop=True)


# -- synthetic movies that mimic a real stack ---------------------------------
def _centroids_volumes(frame: np.ndarray):
    """Return ids, centroids (voxels) and voxel counts of one label frame.

    Parameters
    ----------
    frame : np.ndarray
        (Z)YX labels.

    Returns
    -------
    tuple
        `(ids, centroids, counts)`; centroids has one row per id.
    """
    frame = np.asarray(frame)
    ids = np.unique(frame[frame > 0])
    if ids.size == 0:
        return ids, np.zeros((0, frame.ndim)), np.zeros(0)
    cen = np.asarray(ndi.center_of_mass(np.ones(frame.shape, np.uint8),
                                        frame, ids), float)
    counts = np.bincount(frame.ravel())[ids].astype(float)
    return ids, cen.reshape(len(ids), frame.ndim), counts


def _motion_growth(tracked: np.ndarray, scale: np.ndarray):
    """Robust drift, jitter and growth per frame from track-labelled masks.

    Parameters
    ----------
    tracked : np.ndarray
        T(Z)YX masks labelled by track id (daughters get new ids).
    scale : np.ndarray
        Factor per axis from input voxels to synthetic voxels.

    Returns
    -------
    tuple or None
        `(drift, jitter, growth, n_links)` in synthetic voxels, or None
        when fewer than 10 cells are followed from one frame to the next.
    """
    steps, drifts, logv = [], [], []
    prev = _centroids_volumes(tracked[0])
    for t in range(1, len(tracked)):
        cur = _centroids_volumes(tracked[t])
        common, ia, ib = np.intersect1d(prev[0], cur[0],
                                        return_indices=True)
        if common.size:
            d = (cur[1][ib] - prev[1][ia]) * scale
            med = np.median(d, axis=0)
            drifts.append(med)
            steps.append(d - med)
            logv.append(np.log(cur[2][ib] / prev[2][ia]))
        prev = cur
    if not steps or sum(len(s) for s in steps) < 10:
        return None
    res = np.concatenate(steps)
    # sigma per axis from the median absolute residual (robust to the odd
    # wrong link of the first pass), averaged over the axes
    jitter = float(np.mean(1.4826 * np.median(np.abs(res), axis=0)))
    drift = np.median(np.stack(drifts), axis=0)
    growth = float(np.expm1(np.median(np.concatenate(logv))))
    return drift, jitter, growth, len(res)


def _flat_for(dir_z: np.ndarray, rng) -> float:
    """Return the `flat` factor whose orientations match the measured ones.

    Parameters
    ----------
    dir_z : np.ndarray
        z components of the measured cell axes (3D unit vectors).
    rng : np.random.Generator
        Random generator.

    Returns
    -------
    float
        `flat` in [0, 1] whose median |z| is closest to the measured one.
    """
    target = float(np.median(np.abs(dir_z)))
    d = rng.normal(size=(4000, 3))
    best, err = 1.0, np.inf
    for f in np.linspace(0, 1, 41):
        v = d * [f, 1, 1]
        z = np.abs(v[:, 0]) / np.linalg.norm(v, axis=1)
        e = abs(float(np.median(z)) - target)
        if e < err:
            best, err = float(f), e
    return best


def synthetic_params(masks: np.ndarray, voxel_um=1.0,
                     tracked: np.ndarray | None = None,
                     n_t_max: int = 12, max_side: int = 160,
                     n_measure: int = 6, seed: int = 0) -> dict:
    """Estimate `synthetic_movie` settings that mimic a real stack.

    Cell size, shape and orientation come from `measure` on a few frames
    of `masks`, the density from the first frame within the bounding box
    of the colony. Drift, random motion (jitter) and growth per frame
    come from `tracked`, the result of a first tracking pass (e.g. LAP
    or Trackastra); they are medians, so a few wrong links matter little.
    Without `tracked`, motion and growth keep the `synthetic_movie`
    defaults.

    The synthetic movie is a small crop (at most `max_side` voxels per
    axis) at the same density, enough for a few hundred labelled links.
    Sizes are in synthetic voxels: cubes of the finest input voxel size
    (`min(voxel_um)`); `synthetic_from_stack` resamples to the input
    voxel size.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels of the real stack, unique per frame.
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).
    tracked : np.ndarray or None, optional
        T(Z)YX masks labelled by track id from a first tracking pass
        (default None: no motion or growth estimate).
    n_t_max : int, optional
        Most frames of the synthetic movie (default 12).
    max_side : int, optional
        Largest crop side, in synthetic voxels (default 160).
    n_measure : int, optional
        Frames measured for the cell shape, spread over the movie
        (default 6).
    seed : int, optional
        Random seed of the orientation fit (default 0).

    Returns
    -------
    dict
        Keyword arguments of `synthetic_movie` (`n_t`, `shape`, `n`,
        `kind`, `radius`, `length`, `flat`, `growth`, `drift`, `jitter`)
        plus `voxel_um`, the synthetic voxel size, and `n_links`, the
        number of first-pass links behind the motion estimate (0 = none).

    See Also
    --------
    synthetic_from_stack : Make the movies.
    synthetic_movie : The simulator.

    Notes
    -----
    Works on 2D (TYX) and 3D (TZYX). The estimate is rough by design: the
    movies serve as labelled examples for a learned linker (see
    `bactothefuture.track.tabulatrack`), where a range of settings around
    the real values is wanted anyway.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> imgs, labs, lin = bttf.synthetic_movie(n_t=6, shape=(64, 64), n=4,
    ...                                        jitter=1.0, seed=0)
    >>> p = bttf.synthetic_params(labs, 0.1, tracked=labs)
    >>> p["kind"], p["n_t"], len(p["shape"])
    ('rod', 6, 2)
    >>> 2.5 < p["radius"] < 6.5
    True
    """
    from .measure import classify_shape, measure_stack

    masks = np.asarray(masks)
    nd = masks.ndim - 1
    sp = np.atleast_1d(np.asarray(voxel_um, float))
    sp = np.repeat(sp, nd) if sp.size == 1 else sp
    vox = float(sp.min())
    scale = sp / vox  # input voxels -> synthetic voxels
    rng = np.random.default_rng(seed)

    frames = np.unique(np.linspace(0, len(masks) - 1,
                                   min(len(masks), n_measure)).astype(int))
    tab = measure_stack(masks[frames], sp, frames=frames.tolist())
    if tab.empty:
        raise ValueError("no cells in the masks")
    kind = classify_shape(tab).value_counts().idxmax()
    radius = float(np.median(tab.width_um)) / 2 / vox
    total = float(np.median(tab.length_um)) / vox
    length = None
    if kind != "coccus":
        # mean straight part over a cell cycle ~ 1.09 * length + radius
        length = max((total - 2 * radius - radius) / 1.09, radius)
    flat = 0.1
    if nd == 3 and kind != "coccus" and "dir_z" in tab:
        flat = _flat_for(tab.dir_z.to_numpy(), rng)

    # density: first-frame cells per volume of the colony's bounding box
    fg = np.any(masks > 0, axis=0)
    lo = np.array([np.flatnonzero(fg.any(axis=tuple(j for j in range(nd)
                                                     if j != i))).min()
                   for i in range(nd)])
    hi = np.array([np.flatnonzero(fg.any(axis=tuple(j for j in range(nd)
                                                     if j != i))).max()
                   for i in range(nd)]) + 1
    extent = (hi - lo) * scale
    n0 = len(np.unique(masks[0][masks[0] > 0]))
    density = n0 / float(np.prod(extent))
    side = float(np.clip(8 * (total + 2 * radius), 48, max_side))
    shape = tuple(int(max(min(e, side), 4 * radius + 8)) for e in extent)
    n = int(np.clip(round(density * np.prod(shape)), 2, 150))

    p = dict(n_t=int(min(len(masks), n_t_max)), shape=shape, n=n,
             kind=str(kind), radius=round(radius, 2),
             length=None if length is None else round(length, 2),
             flat=round(flat, 3), growth=0.15, drift=None, jitter=0.5,
             voxel_um=vox, n_links=0)
    if tracked is not None:
        mg = _motion_growth(np.asarray(tracked), scale)
        if mg is not None:
            drift, jitter, growth, n_links = mg
            if length is not None:
                # measured: volume growth; simulated: growth of the
                # straight part. V = pi r^2 L + 4/3 pi r^3, so dV/V =
                # dL/L * L / (L + 4/3 r), at the mean straight length
                mean_len = 1.09 * length + radius
                growth *= 1 + 4 * radius / (3 * mean_len)
            p.update(drift=tuple(round(float(x), 3) for x in drift),
                     jitter=round(max(jitter, 0.1), 3),
                     growth=round(float(np.clip(growth, 0.02, 0.6)), 3),
                     n_links=int(n_links))
    return p


def synthetic_from_stack(masks: np.ndarray, voxel_um=1.0,
                         tracked: np.ndarray | None = None, n: int = 4,
                         spread: float = 0.25, seed: int = 0,
                         params: dict | None = None, **kwargs) -> list:
    """Simulate movies that look like a real stack, with ground truth.

    Settings come from `synthetic_params` (or `params`). The `n` movies
    spread around them: random motion from (1 - `spread`) to
    (1 + 2 `spread`) times the estimate (too much motion in the examples
    hurts less than too little) and growth alternately x1, x0.8, x1.25.
    With anisotropic voxels, the movies are simulated on cubic voxels and
    resampled to `voxel_um`.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels of the real stack.
    voxel_um : float or sequence of float, optional
        Voxel size in um (default 1.0).
    tracked : np.ndarray or None, optional
        Track-labelled masks from a first tracking pass, for motion and
        growth (default None).
    n : int, optional
        Number of movies (default 4).
    spread : float, optional
        Relative spread of the settings (default 0.25).
    seed : int, optional
        Seed of the first movie; movie i uses `seed + i` (default 0).
    params : dict or None, optional
        Output of `synthetic_params`, to skip the estimate (default None).
    **kwargs
        Passed to `synthetic_params`.

    Returns
    -------
    list of tuple
        One `(images, labels, lineage, settings)` per movie, at the input
        voxel size; `settings` are the `synthetic_movie` arguments used.

    See Also
    --------
    synthetic_params : The estimate.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> imgs, labs, lin = bttf.synthetic_movie(n_t=5, shape=(64, 64), n=3)
    >>> movies = bttf.synthetic_from_stack(labs, 1.0, tracked=labs, n=2)
    >>> len(movies), movies[0][1].ndim
    (2, 3)
    """
    masks = np.asarray(masks)
    nd = masks.ndim - 1
    p = dict(params or synthetic_params(masks, voxel_um, tracked, **kwargs))
    sp = np.atleast_1d(np.asarray(voxel_um, float))
    sp = np.repeat(sp, nd) if sp.size == 1 else sp
    zoom = p.pop("voxel_um", float(sp.min())) / sp
    p.pop("n_links", None)
    jit = (np.linspace(1 - spread, 1 + 2 * spread, n) if n > 1
           else np.ones(1))
    gro = np.resize([1.0, 0.8, 1.25], n)
    out = []
    for i in range(n):
        q = dict(p, jitter=float(p["jitter"] * jit[i]),
                 growth=float(p["growth"] * gro[i]), seed=seed + i)
        imgs, labs, lin = synthetic_movie(**q)
        if not np.allclose(zoom, 1):
            imgs = np.stack([ndi.zoom(f, zoom, order=1) for f in imgs])
            labs = np.stack([ndi.zoom(f, zoom, order=0) for f in labs])
            lin = _present_lineage(labs, lin)
        out.append((imgs, labs, lin, q))
    return out
