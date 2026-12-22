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
  stack (cell size, shape, crowding, motion, growth, brightness), e.g. as
  labelled examples for `bactothefuture.track.tabulatrack`.
- `draw_capsule`, `render`: building blocks (rasterise a capsule, fake
  a fluorescence image).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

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
           seed: int = 0, gain: np.ndarray | None = None) -> np.ndarray:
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
    gain : np.ndarray or None, optional
        Brightness of every label, indexed by label (entry 0, the
        background, is ignored); None = all cells are equally bright
        (default None).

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
    fg = (labels > 0).astype(np.float32)
    if gain is not None:
        fg *= np.asarray(gain, np.float32)[labels]
    img = ndi.gaussian_filter(fg, blur)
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
    gain: float = 1.0  # brightness


def _cycle_phase(rng) -> float:
    """Draw a position in the cell cycle, 0 = birth, 1 = division.

    In a population that doubles every cycle, newborn cells are twice as
    common as cells about to divide: the density is proportional to
    2 ** -phase.

    Parameters
    ----------
    rng : np.random.Generator
        Random generator.

    Returns
    -------
    float
        Phase in [0, 1).
    """
    return float(-np.log2(1 - rng.uniform() / 2))


def _birth_division(length: float, radius: float) -> tuple[float, float]:
    """Return the mean straight length of a rod at birth and at division.

    Parameters
    ----------
    length, radius : float
        `synthetic_movie` settings, in voxels.

    Returns
    -------
    tuple of float
        Lengths of the straight part, in voxels.
    """
    birth = 0.75 * length  # drawn at 60-90 % of `length`
    return birth, 2 * birth + 2 * radius


def _push_apart(cells: list[_Cell], n_iter: int = 30) -> None:
    """Move and turn overlapping cells apart, in place.

    Every cell is a row of spheres. Overlapping spheres of two cells push
    each other by half the overlap, and each cell takes the rigid motion
    (shift + turn) that best follows its spheres. A few iterations remove
    most overlaps; what is left in very dense packs is cut by the drawing.

    Parameters
    ----------
    cells : list of _Cell
        Cells to separate; `center` and `direction` are updated.
    n_iter : int, optional
        Largest number of iterations (default 30).
    """
    if len(cells) < 2:
        return
    cen = np.stack([c.center for c in cells])
    dirs = np.stack([c.direction / max(np.linalg.norm(c.direction), 1e-9)
                     for c in cells])
    offs = [np.linspace(-c.length / 2, c.length / 2,
                        int(np.ceil(c.length / c.radius)) + 1)
            if c.length > 0 else np.zeros(1) for c in cells]
    owner = np.repeat(np.arange(len(cells)), [len(o) for o in offs])
    off = np.concatenate(offs)
    rad = np.array([c.radius for c in cells])[owner]
    k = len(cells)

    def per_cell(x):
        """Sum the rows of `x` (one per contact) for each cell."""
        return np.stack([np.bincount(who, col, k) for col in x.T], 1)

    for _ in range(n_iter):
        pts = cen[owner] + off[:, None] * dirs[owner]
        pairs = cKDTree(pts).query_pairs(2 * rad.max(), output_type="ndarray")
        i, j = pairs.T
        gap = pts[i] - pts[j]
        dist = np.linalg.norm(gap, axis=1)
        over = rad[i] + rad[j] - dist
        ok = (owner[i] != owner[j]) & (over > 0.05 * rad[i])
        if not ok.any():
            break
        i, j, over = i[ok], j[ok], over[ok]
        step = gap[ok] / np.maximum(dist[ok], 1e-6)[:, None]
        step *= over[:, None] / 2
        who = np.concatenate([owner[i], owner[j]])
        lever = np.concatenate([off[i], off[j]])
        step = np.concatenate([step, -step])
        n_hit = np.maximum(np.bincount(who, minlength=k), 1)[:, None]
        cen += per_cell(step) / n_hit
        turn = per_cell(step * lever[:, None])
        turn -= (turn * dirs).sum(1, keepdims=True) * dirs
        arm = np.bincount(who, lever ** 2, k)[:, None] + rad.mean() ** 2
        dirs += turn / arm
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    for c, x, d in zip(cells, cen, dirs):
        c.center, c.direction = x, d


def _layout(spacing: float, size: np.ndarray, radius: float) -> np.ndarray:
    """Count the cells that fit along each axis at a given spacing.

    Parameters
    ----------
    spacing : float
        Distance between the centres of neighbouring cells, in voxels.
    size : np.ndarray
        Image shape.
    radius : float
        Cell radius, in voxels: centres stay this far from the border.

    Returns
    -------
    np.ndarray
        Number of cells along each axis (1 in z for a single layer).
    """
    room = np.maximum(np.asarray(size) - 2 * radius, 0)
    return 1 + np.floor(room / spacing).astype(int)


def _pack(n: int, spacing: float, size: np.ndarray, radius: float, rng
          ) -> np.ndarray:
    """Place cells in a compact colony in the middle of the image.

    Parameters
    ----------
    n : int
        Number of cells.
    spacing : float
        Median distance between nearest neighbours, in voxels (less if `n`
        cells do not fit).
    size : np.ndarray
        Image shape.
    radius : float
        Cell radius, in voxels.
    rng : np.random.Generator
        Random generator.

    Returns
    -------
    np.ndarray
        Centres, one row per cell.
    """
    pitch = spacing
    while np.prod(_layout(pitch, size, radius)) < n:
        pitch *= 0.95
    axes = [(np.arange(k) - (k - 1) / 2) * pitch
            for k in _layout(pitch, size, radius)]
    pos = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    pos = pos.reshape(-1, len(size))
    pos = pos[np.argsort(np.linalg.norm(pos, axis=1), kind="stable")[:n]]
    pos = rng.permutation(pos) + rng.normal(0, 0.1 * pitch, pos.shape)
    if n > 1:  # the noise brings neighbours closer
        near = cKDTree(pos).query(pos, k=2)[0][:, 1]
        pos *= pitch / np.median(near)
    return size / 2 + pos


def synthetic_movie(n_t: int = 8, shape=(32, 96, 96), n: int = 6,
                    kind: str = "rod", growth: float = 0.15,
                    drift=None, jitter: float = 0.5, seed: int = 0,
                    noise: float = 0.05, radius: float | None = None,
                    length: float | None = None, flat: float = 0.1,
                    blur=(1.5, 1, 1), phase: str = "birth",
                    spacing: float | None = None, push: bool = False,
                    brightness: float = 0.0, flicker: float = 0.0):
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
    phase : str, optional
        Age of the first cells: "birth" (all newborn, so they divide
        together, about 1 / `growth` frames later) or "random" (anywhere
        in the cell cycle, as in a real culture: divisions happen from
        the first frames on) (default "birth").
    spacing : float or None, optional
        Median distance between the centres of neighbouring cells in the
        first frame, in voxels: a compact colony, less spaced if the
        cells do not fit; None = spread the cells over the image (default
        None).
    push : bool, optional
        Cells that overlap push and turn each other, so a growing colony
        expands instead of overlapping (default False).
    brightness : float, optional
        Cell-to-cell brightness variation (sigma of its logarithm);
        daughters inherit the brightness of their mother (default 0 = all
        equal).
    flicker : float, optional
        Brightness variation of a cell from one frame to the next, and
        from mother to daughter (sigma of its logarithm; default 0).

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
    if phase not in ("birth", "random"):
        raise ValueError(f"phase must be 'birth' or 'random', not {phase!r}")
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
    if phase == "random":
        for c in cells:
            u = _cycle_phase(rng)
            if c.birth_length > 0:  # from birth to division length
                c.length *= (2 + 2 * c.radius / c.birth_length) ** u
            else:
                c.radius *= 2 ** (u / 3)
    if brightness > 0:
        for c in cells:
            c.gain = float(np.exp(rng.normal(0, brightness)))
    if spacing is not None:
        r = float(np.median([c.radius for c in cells]))
        for c, x in zip(cells, _pack(len(cells), float(spacing), size, r,
                                     rng)):
            c.center = x - drift * (n_t - 1) / 2  # centred at mid-movie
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
                                     push=s * c.direction, gain=c.gain))
                    if flicker > 0:
                        new[-1].gain *= float(np.exp(rng.normal(0, flicker)))
                    next_id += 1
            cells = new
        if push:
            _push_apart(cells)
        for c in cells:
            c.center = np.clip(c.center, 0, size - 1)
            draw_capsule(labs[t], c.center, c.direction, c.length, c.radius,
                         c.track_id, overwrite=False)
        gain = None
        if brightness > 0 or flicker > 0:
            gain = np.ones(next_id)
            gain[[c.track_id for c in cells]] = [
                c.gain * np.exp(rng.normal(0, flicker)) for c in cells]
        imgs[t] = render(labs[t], noise, blur, seed=seed + t, gain=gain)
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


def _length_for(median: float, radius: float) -> float:
    """Return the `length` setting that gives a median straight length.

    The median cell of a growing culture is at phase log2(4 / 3) = 0.415
    of its cycle (see `_cycle_phase`).

    Parameters
    ----------
    median : float
        Measured median length of the straight part, in voxels.
    radius : float
        Cell radius, in voxels.

    Returns
    -------
    float
        `length` for `synthetic_movie`, at least `radius`.
    """
    lo, hi = 0.0, 2 * max(median, radius)
    for _ in range(40):
        mid = (lo + hi) / 2
        birth, division = _birth_division(mid, radius)
        if birth * (division / max(birth, 1e-9)) ** np.log2(4 / 3) < median:
            lo = mid
        else:
            hi = mid
    return max(hi, radius)


def _crowding(masks: np.ndarray, frames, scale: np.ndarray):
    """Measure how many cells there are and how close they sit.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels.
    frames : iterable of int
        Frames to look at.
    scale : np.ndarray
        Factor per axis from input voxels to synthetic voxels.

    Returns
    -------
    tuple
        `(count, spacing, box)`: median number of cells per frame, median
        distance between nearest neighbours (None without two cells in a
        frame) and largest bounding box of the cells of one frame.
    """
    counts, near, box = [], [], np.ones(len(scale))
    for t in frames:
        ids, cen, _ = _centroids_volumes(masks[t])
        if not len(ids):
            continue
        counts.append(len(ids))
        sl = ndi.find_objects((np.asarray(masks[t]) > 0).astype(np.uint8))[0]
        box = np.maximum(box, [(a.stop - a.start) * f
                               for a, f in zip(sl, scale)])
        if len(ids) > 1:
            cen = cen * scale
            near.append(cKDTree(cen).query(cen, k=2)[0][:, 1])
    spacing = float(np.median(np.concatenate(near))) if near else None
    return float(np.median(counts)), spacing, box


def _appearance(imgs: np.ndarray, masks: np.ndarray, frames):
    """Measure brightness levels, cell-to-cell variation and noise.

    Parameters
    ----------
    imgs, masks : np.ndarray
        T(Z)YX images and labels.
    frames : iterable of int
        Frames to look at.

    Returns
    -------
    tuple or None
        `(background, cells, brightness, noise)`: median intensity of the
        background and of the cells (cells may be the darker ones), robust
        relative spread of the mean intensity of the cells, and noise
        sigma relative to the contrast. None without contrast.
    """
    bg, fg, var, noise = [], [], [], []
    for t in frames:
        img, lab = np.asarray(imgs[t], np.float32), np.asarray(masks[t])
        ids, out = np.unique(lab[lab > 0]), lab == 0
        if not len(ids) or not out.any():
            continue
        b = float(np.median(img[out]))
        cells = np.asarray(ndi.mean(img, lab, ids)) - b
        c = float(np.median(cells))
        if c == 0:
            continue
        bg.append(b)
        fg.append(b + c)
        var.append(cells / c - 1)
        # neighbouring background pixels differ by the noise only
        step = np.diff(img, axis=-1)[out[..., 1:] & out[..., :-1]]
        if step.size:
            noise.append(1.4826 * np.median(np.abs(step)) / 2 ** 0.5
                         / abs(c))
    if not bg:
        return None
    var = np.concatenate([v - np.median(v) for v in var])
    return (float(np.median(bg)), float(np.median(fg)),
            float(1.4826 * np.median(np.abs(var))),
            float(np.median(noise)) if noise else 0.05)


def _flicker(imgs: np.ndarray, tracked: np.ndarray, background: float,
             n_pairs: int = 12) -> float:
    """Measure how much the brightness of a cell changes between frames.

    Parameters
    ----------
    imgs : np.ndarray
        T(Z)YX images.
    tracked : np.ndarray
        T(Z)YX masks labelled by track id.
    background : float
        Background intensity.
    n_pairs : int, optional
        Pairs of consecutive frames to look at (default 12).

    Returns
    -------
    float
        Robust sigma of the logarithm of the mean intensity of a cell,
        without what all cells share (bleaching); 0 if no cell is
        followed.
    """
    steps = []
    last = len(tracked) - 2
    if last < 0:
        return 0.0
    for t in np.unique(np.linspace(0, last, min(last + 1, n_pairs))
                       .astype(int)):
        a, b = np.asarray(tracked[t]), np.asarray(tracked[t + 1])
        ids = np.intersect1d(a[a > 0], b[b > 0])
        if len(ids) < 2:
            continue
        ma, mb = (np.abs(np.asarray(ndi.mean(imgs[u], f, ids)) - background)
                  for u, f in ((t, a), (t + 1, b)))
        d = np.log(np.maximum(mb, 1e-9) / np.maximum(ma, 1e-9))
        # with n cells, removing their median hides 1 / n of the variance
        steps.append((d - np.median(d)) * (len(ids) / (len(ids) - 1)) ** 0.5)
    if not steps:
        return 0.0
    # two noisy frames make one step: / sqrt(2)
    return float(1.4826 * np.median(np.abs(np.concatenate(steps)))
                 / 2 ** 0.5)


def synthetic_params(masks: np.ndarray, voxel_um=1.0,
                     tracked: np.ndarray | None = None,
                     n_t_max: int = 12, max_side: int | None = None,
                     n_measure: int = 6, seed: int = 0,
                     imgs: np.ndarray | None = None) -> dict:
    """Estimate `synthetic_movie` settings that mimic a real stack.

    Cell size, shape, orientation, number and spacing come from a few
    frames of the masks; drift, random motion and growth per frame come
    from the links of `tracked`, a first tracking pass (any method): only
    medians are used, so a few wrong links do not matter. Brightness
    variation and noise come from `imgs`. The cells are of all ages
    (`phase="random"`) and push each other (`push=True`). With `imgs` and
    `tracked`, the brightness of a cell also varies in time as measured:
    examples with a constant brightness would teach a tracker to trust it
    too much.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels of the real stack.
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).
        Anisotropic stacks are mimicked on cubic voxels of the smallest
        size.
    tracked : np.ndarray or None, optional
        The masks labelled by track id; None = motion and growth keep the
        `synthetic_movie` defaults (default None).
    n_t_max : int, optional
        Largest number of frames (default 12).
    max_side : int or None, optional
        Largest side of the synthetic images, in voxels; None = 160 in
        3D, 640 in 2D (default None).
    n_measure : int, optional
        Frames measured for the cell shape (default 6).
    seed : int, optional
        Random seed of the orientation fit (default 0).
    imgs : np.ndarray or None, optional
        T(Z)YX images; None = equally bright cells and default noise
        (default None).

    Returns
    -------
    dict
        Arguments of `synthetic_movie` (without `seed`), plus `voxel_um`,
        the cubic voxel size they refer to, `n_links`, the number of
        links behind the motion estimate (0 = defaults), and `levels`,
        the background and cell intensities of `imgs` (or None).

    Raises
    ------
    ValueError
        If the masks hold no cell.

    See Also
    --------
    synthetic_from_stack : The movies themselves.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> imgs, labs, lin = bttf.synthetic_movie(n_t=6, shape=(64, 64), n=4,
    ...                                        jitter=1.0)
    >>> p = bttf.synthetic_params(labs, 0.1, tracked=labs, imgs=imgs)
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
    radius = max(float(np.median(tab.width_um)) / 2 / vox, 0.5)
    total = float(np.median(tab.length_um)) / vox
    length = None
    if kind != "coccus":
        length = _length_for(total - 2 * radius, radius)
    flat = 0.1
    if nd == 3 and kind != "coccus" and "dir_z" in tab:
        flat = _flat_for(tab.dir_z.to_numpy(), rng)

    p = dict(kind=str(kind), radius=round(radius, 2),
             length=None if length is None else round(length, 2),
             flat=round(flat, 3), growth=0.15, drift=None, jitter=0.5,
             phase="random", push=True, voxel_um=vox, n_links=0,
             levels=None)
    mg = (None if tracked is None
          else _motion_growth(np.asarray(tracked), scale))
    if mg is not None:
        drift, jitter, growth, n_links = mg
        if length is not None:
            # measured: volume growth; simulated: growth of the straight
            # part. V = pi r^2 L + 4/3 pi r^3, so dV/V =
            # dL/L * L / (L + 4/3 r), at the median straight length
            growth *= 1 + 4 * radius / (3 * max(total - 2 * radius, radius))
        p.update(drift=drift, jitter=round(max(jitter, 0.1), 3),
                 growth=round(float(np.clip(growth, 0.02, 0.6)), 3),
                 n_links=int(n_links))

    # frames: as many as the stack, more if too few cells would divide
    # (a quarter of the first cells is enough)
    n_t = int(np.ceil(np.log(1.25) / np.log1p(p["growth"]))) + 1
    n_t = min(max(len(masks), n_t), n_t_max)

    # cells: as many and as close as in the stack (more if fewer than 4
    # divisions are expected), in an image where they still have room at
    # the end
    count, spacing, box = _crowding(masks, frames, scale)
    if max_side is None:
        max_side = 640 if nd == 2 else 160
    side = float(np.clip(8 * (total + 2 * radius), 48, max_side))
    full = np.array(masks.shape[1:]) * scale
    shape = np.minimum(np.minimum(1.25 * box, side), full)
    # z holds the layers of the sample: a single one stays single
    shape = np.maximum(shape, [2 * radius + 2] * (nd - 2)
                       + [4 * radius + 8] * 2)
    fewest = max(8, 4 / ((1 + p["growth"]) ** (n_t - 1) - 1))
    n = float(np.clip(count * min(np.prod(shape / box), 1), fewest, 100))
    cell = (np.pi * radius ** 2 if nd == 3 else 2 * radius) * total
    need = cell * (1 + p["growth"]) ** n_t / 0.4  # voxels per first cell
    wide = (n * need / np.prod(shape)) ** 0.5
    if wide > 1:  # enlarge y and x, z is given by the sample
        shape[-2:] = np.minimum(shape[-2:] * wide, side)
    n = max(min(n, np.prod(shape) / need), 2)
    if spacing is not None:  # sparse cells need more room than dense ones
        layers = _layout(spacing, shape, radius)[:-2].prod()
        wide = 1.1 * spacing * np.ceil((n / layers) ** 0.5) + 2 * radius
        shape[-2:] = np.maximum(shape[-2:], min(wide, side))
        n = max(min(n, _layout(spacing, shape, radius).prod()), 2)
    p.update(n_t=n_t, shape=tuple(int(v) for v in shape), n=int(round(n)),
             spacing=None if spacing is None else round(spacing, 2))
    if p["drift"] is not None:
        # the trackers remove the drift: keep the cells in the image
        far = 0.2 * shape / n_t
        p["drift"] = tuple(round(float(v), 3)
                           for v in np.clip(p["drift"], -far, far))

    look = None if imgs is None else _appearance(imgs, masks, frames)
    if look is not None:
        bg, fg, brightness, noise = look
        p.update(levels=(bg, fg), noise=round(min(noise, 0.3), 4),
                 brightness=round(min(brightness, 0.8), 3))
        if tracked is not None:
            p["flicker"] = round(min(_flicker(imgs, tracked, bg), 0.8), 3)
    return p


def _match_levels(imgs: np.ndarray, labels: np.ndarray, levels
                  ) -> np.ndarray:
    """Rescale images to given background and cell intensities.

    Parameters
    ----------
    imgs, labels : np.ndarray
        T(Z)YX synthetic images and labels.
    levels : tuple of float
        Background and cell intensities to reach (cells may be darker).

    Returns
    -------
    np.ndarray
        Rescaled float32 images.
    """
    look = _appearance(imgs, labels, range(len(imgs)))
    if look is None:
        return imgs
    bg, fg = look[:2]
    slope = (levels[1] - levels[0]) / (fg - bg)
    return ((imgs - bg) * slope + levels[0]).astype(np.float32)


def synthetic_from_stack(masks: np.ndarray, voxel_um=1.0,
                         tracked: np.ndarray | None = None, n: int = 4,
                         spread: float = 0.25, seed: int = 0,
                         params: dict | None = None,
                         imgs: np.ndarray | None = None, **kwargs) -> list:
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
    imgs : np.ndarray or None, optional
        T(Z)YX images of the real stack: the synthetic images get its
        background and cell intensities, brightness variation and noise;
        None = images in [0, 1] (default None).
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
    p = dict(params or synthetic_params(masks, voxel_um, tracked, imgs=imgs,
                                        **kwargs))
    sp = np.atleast_1d(np.asarray(voxel_um, float))
    sp = np.repeat(sp, nd) if sp.size == 1 else sp
    zoom = p.pop("voxel_um", float(sp.min())) / sp
    p.pop("n_links", None)
    levels = p.pop("levels", None)
    jit = (np.linspace(1 - spread, 1 + 2 * spread, n) if n > 1
           else np.ones(1))
    gro = np.resize([1.0, 0.8, 1.25], n)
    out = []
    for i in range(n):
        q = dict(p, jitter=float(p["jitter"] * jit[i]),
                 growth=float(p["growth"] * gro[i]), seed=seed + i)
        sim, labs, lin = synthetic_movie(**q)
        if not np.allclose(zoom, 1):
            sim = np.stack([ndi.zoom(f, zoom, order=1) for f in sim])
            labs = np.stack([ndi.zoom(f, zoom, order=0) for f in labs])
            lin = _present_lineage(labs, lin)
        if levels is not None:
            sim = _match_levels(sim, labs, levels)
        out.append((sim, labs, lin, q))
    return out
