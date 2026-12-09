"""Synthetic bacteria: single frames and growing, dividing movies.

Every cell is a capsule (a segment of length `length` swept by a ball
of `radius`): `length = 0` gives a coccus, a long one a filament. Works
in 2D and 3D. Used for tests, demos and sanity checks of a pipeline.

Contents:

- `synthetic_cells`, `synthetic_rods`: one frame of non-overlapping
  cells with its labels.
- `synthetic_movie`: growing, dividing, moving cells with ground-truth
  tracks and lineage.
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
                    noise: float = 0.05):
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
    cells: list[_Cell] = []
    next_id = 1
    # place the first generation on a loose grid so cells do not overlap
    k = int(np.ceil(n ** (1 / ndim)))
    grid = np.stack(np.meshgrid(*[np.linspace(0.2, 0.8, k)] * ndim,
                                indexing="ij"), -1).reshape(-1, ndim)
    for g in rng.permutation(len(grid))[:n]:
        kk = kinds[rng.integers(len(kinds))]
        r, ln = SHAPES[kk]
        ln0 = ln * rng.uniform(0.6, 0.9)
        cells.append(_Cell(next_id, grid[g] * size + rng.normal(0, 1, ndim),
                           _random_direction(rng, ndim, 0.1), ln0, r, ln0))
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
                    divide = c.radius >= SHAPES["coccus"][0] * 2 ** (1 / 3)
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
        imgs[t] = render(labs[t], noise, seed=seed + t)
    for c in cells:
        lineage[c.track_id] = (c.t1, n_t - 1, c.parent)
    lin = pd.DataFrame([(k_, *v) for k_, v in sorted(lineage.items())],
                       columns=["label", "t1", "t2", "parent"])
    # cells squeezed out of a frame entirely are absent: fix t1 / t2
    present = {}
    for t in range(n_t):
        for i in np.unique(labs[t][labs[t] > 0]).tolist():
            a, _ = present.get(i, (t, t))
            present[i] = (a, t)
    lin = lin[lin.label.isin(present)].copy()
    lin["t1"] = [present[i][0] for i in lin.label]
    lin["t2"] = [present[i][1] for i in lin.label]
    lin.loc[~lin.parent.isin(lin.label), "parent"] = 0
    return imgs, labs, lin.reset_index(drop=True)
