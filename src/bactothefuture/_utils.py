"""Shared helpers for axes, voxel sizes, optional imports and caching.

Small building blocks used by the other modules: the `require` import
guard for optional dependencies, voxel-size helpers (`as_spacing`,
`voxel_volume`, `um_to_voxels`), the results cache (`cache_dir`), a
union-find, a label look-up table and `pmap`, the process-pool map that
runs one task per frame.

Contents:

| Name | Purpose |
| --- | --- |
| `require` | Import an optional dependency or say how to install it. |
| `spatial_axes`, `as_spacing` | Axis names and voxel size per axis. |
| `voxel_volume`, `um_to_voxels` | Voxel volume and um^3 to voxels. |
| `cache_dir` | Folder named after the settings of a step. |
| `UnionFind`, `relabel_lut` | Merge track ids, remap label arrays. |
| `pmap`, `n_cpus` | Run one task per frame on all CPUs. |
| `enable_logging` | Print progress messages. |
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

log = logging.getLogger("bactothefuture")

AXES = ("z", "y", "x")

# optional dependency -> pip extra that installs it
_EXTRAS = {
    "bioio": "io",
    "cellpose_omni": "omnipose",
    "cellpose": "cellpose",
    "stardist": "stardist",
    "csbdeep": "bcm3d-tf",
    "torch": "bcm3d",
    "h5py": "bcm3d",
    "trackastra": "trackastra",
    "delta": "delta",
    "xarray": "delta",
    "ultrack": "ultrack",
    "traccuracy": "eval",
    "napari": "napari",
    "magicgui": "napari",
    "ipywidgets": "notebook",
    "matplotlib": "plot",
}


def require(module: str):
    """Import an optional dependency or explain how to install it.

    The package keeps heavy or optional libraries (Cellpose, Trackastra,
    napari, ...) out of its hard requirements. This returns the imported
    module, or raises an `ImportError` that names the pip extra to install.

    Parameters
    ----------
    module : str
        Module name, e.g. `"trackastra.model"`.

    Returns
    -------
    module
        The imported module.

    Raises
    ------
    ImportError
        With the `pip install bactothefuture[extra]` hint.

    Examples
    --------
    >>> from bactothefuture._utils import require
    >>> require("math").sqrt(4.0)
    2.0
    """
    try:
        return importlib.import_module(module)
    except ImportError as e:
        root = module.split(".")[0]
        extra = _EXTRAS.get(root, root)
        raise ImportError(
            f"'{module}' is needed for this feature: "
            f"pip install 'bactothefuture[{extra}]'") from e


def spatial_axes(ndim: int) -> list[str]:
    """Return the names of the spatial axes, `["y", "x"]` or `["z", "y", "x"]`.

    Parameters
    ----------
    ndim : int
        Number of spatial axes, 2 or 3.

    Returns
    -------
    list of str
        Axis names, in array order.

    Raises
    ------
    ValueError
        If `ndim` is not 2 or 3.

    Examples
    --------
    >>> from bactothefuture._utils import spatial_axes
    >>> spatial_axes(3)
    ['z', 'y', 'x']
    >>> spatial_axes(2)
    ['y', 'x']
    """
    if ndim not in (2, 3):
        raise ValueError(f"expected 2D or 3D frames, got {ndim}D")
    return list(AXES[-ndim:])


def as_spacing(voxel_um, ndim: int) -> np.ndarray:
    """Return the voxel size per spatial axis as a float array.

    Parameters
    ----------
    voxel_um : float or sequence of float
        Voxel size in um: one value (isotropic) or one per axis in (z,) y, x
        order.
    ndim : int
        Number of spatial axes.

    Returns
    -------
    np.ndarray
        Voxel size in um, shape `(ndim,)`.

    Raises
    ------
    ValueError
        If `voxel_um` has neither one value nor `ndim` values.

    Examples
    --------
    >>> from bactothefuture._utils import as_spacing
    >>> as_spacing(0.5, 3).tolist()
    [0.5, 0.5, 0.5]
    >>> as_spacing([2.0, 0.5, 0.5], 3).tolist()
    [2.0, 0.5, 0.5]
    """
    s = np.atleast_1d(np.asarray(voxel_um, float))
    if s.size == 1:
        return np.repeat(s, ndim)
    if s.size != ndim:
        raise ValueError(f"voxel size {voxel_um} does not match {ndim}D")
    return s


def voxel_volume(voxel_um, ndim: int) -> float:
    """Return the volume of one voxel (um^3, or um^2 per pixel in 2D).

    Parameters
    ----------
    voxel_um : float or sequence of float
        Voxel size in um, one value or one per axis.
    ndim : int
        Number of spatial axes.

    Returns
    -------
    float
        Product of the voxel sizes, in um^3 (3D) or um^2 (2D).

    Examples
    --------
    >>> from bactothefuture._utils import voxel_volume
    >>> voxel_volume([2.0, 0.5, 0.5], 3)
    0.5
    """
    return float(np.prod(as_spacing(voxel_um, ndim)))


def um_to_voxels(size_um: float, voxel_um, ndim: int) -> int:
    """Convert a volume (um^3) or an area (um^2 in 2D) to a voxel count.

    Use it to turn a physical size threshold into the voxel count that the
    label filters expect.

    Parameters
    ----------
    size_um : float
        Volume in um^3 (3D) or area in um^2 (2D).
    voxel_um : float or sequence of float
        Voxel size in um, one value or one per axis.
    ndim : int
        Number of spatial axes, 2 or 3.

    Returns
    -------
    int
        Number of voxels, rounded.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> bttf.um_to_voxels(1.0, 0.5, 3)
    8
    >>> bttf.um_to_voxels(1.0, 0.5, 2)
    4
    """
    return int(round(size_um / voxel_volume(voxel_um, ndim)))


def cache_dir(base, step: str, **params) -> Path:
    """Return the folder for one step's results, named after its settings.

    The name holds a hash of `params`, so changing any of them gives a new,
    empty folder instead of reusing stale results. `params.json` inside
    records the settings.

    Parameters
    ----------
    base : str or Path
        Parent folder, e.g. `output/cache`.
    step : str
        Step name, used as the folder prefix.
    **params
        Every setting the results depend on, including the name of the
        upstream step's folder.

    Returns
    -------
    Path
        `base/<step>_<hash>`, created if missing.

    Examples
    --------
    >>> import tempfile
    >>> import bactothefuture as bttf
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     a = bttf.cache_dir(tmp, "seg", model="omni")
    ...     b = bttf.cache_dir(tmp, "seg", model="omni")
    ...     c = bttf.cache_dir(tmp, "seg", model="stardist")
    ...     print(a == b, a == c, a.name.startswith("seg_"))
    True False True
    """
    txt = json.dumps(params, sort_keys=True, indent=1, default=str)
    d = Path(base) / f"{step}_{hashlib.sha1(txt.encode()).hexdigest()[:8]}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "params.json").write_text(txt)
    return d


class UnionFind:
    """Minimal union-find, used to merge track ids.

    Elements are added on first use. `find` returns the root of an element
    and `union` merges two sets, keeping the root of the first.

    Examples
    --------
    >>> from bactothefuture._utils import UnionFind
    >>> uf = UnionFind()
    >>> uf.union(1, 2)
    >>> uf.union(2, 3)
    >>> uf.find(3) == uf.find(1)
    True
    """

    def __init__(self):
        """Create an empty union-find."""
        self.p: dict = {}

    def find(self, a):
        """Return the root of the set holding `a` (path halving).

        Parameters
        ----------
        a : hashable
            Element; added as its own set if unseen.

        Returns
        -------
        hashable
            Root element of the set.
        """
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, keep, merge):
        """Attach the set of `merge` to the set of `keep`.

        Parameters
        ----------
        keep : hashable
            Element of the set whose root survives.
        merge : hashable
            Element of the set that is absorbed.
        """
        self.p[self.find(merge)] = self.find(keep)


def relabel_lut(labels: np.ndarray, mapping: dict) -> np.ndarray:
    """Apply a `{old: new}` mapping to a label array.

    Labels not listed in `mapping` are unchanged. Uses a look-up table, so
    it is fast for large arrays.

    Parameters
    ----------
    labels : np.ndarray
        Integer labels, any shape.
    mapping : dict of int to int
        Old label to new label.

    Returns
    -------
    np.ndarray
        Relabelled copy, same dtype if the values fit, else int64.

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture._utils import relabel_lut
    >>> relabel_lut(np.array([0, 1, 2, 3]), {2: 1, 3: 7}).tolist()
    [0, 1, 1, 7]
    """
    labels = np.asarray(labels)
    top = max(int(labels.max(initial=0)), max(mapping, default=0))
    hi = max(top, max(mapping.values(), default=0))
    dtype = labels.dtype if hi <= np.iinfo(labels.dtype).max else np.int64
    lut = np.arange(top + 1, dtype=dtype)
    for a, b in mapping.items():
        lut[a] = b
    return lut[labels]


def enable_logging(level: int = logging.INFO) -> None:
    """Print bactothefuture progress messages (off by default).

    Parameters
    ----------
    level : int, optional
        Standard `logging` level (default `logging.INFO`).
    """
    logging.basicConfig(format="%(name)s: %(message)s")
    log.setLevel(level)


def n_cpus() -> int:
    """Return the number of CPUs to use.

    Reads the environment variable `BTTF_N_JOBS`, else uses all CPUs. At
    most 61, because Windows refuses more worker processes.

    Returns
    -------
    int
        Number of worker processes, at least 1.

    Examples
    --------
    >>> from bactothefuture._utils import n_cpus
    >>> 1 <= n_cpus() <= 61
    True
    """
    n = int(os.environ.get("BTTF_N_JOBS") or 0) or os.cpu_count() or 1
    return min(n, 61)


def pmap(fn, n: int, args, n_jobs: int | None = None,
         what: str = "frames") -> list:
    """Run `fn` for every task `t` on all CPUs, with progress messages.

    Equivalent to `[fn(*args(t)) for t in range(n)]`. Each task runs in a
    worker process (numpy / scipy loops hold the GIL, so threads would not
    help). `args(t)` is called only when a worker is free: frames are copied
    to the workers a few at a time, not all at once. Progress is logged about
    every 5% (see `enable_logging`).

    Parameters
    ----------
    fn : callable
        Module-level function (workers must import it).
    n : int
        Number of tasks.
    args : callable
        Maps a task index `t` to the tuple of arguments for task `t`.
    n_jobs : int or None, optional
        Worker processes; None = environment variable `BTTF_N_JOBS` or all
        CPUs; 1 = no workers, run in this process (default None).
    what : str, optional
        Step name for the progress messages (default "frames").

    Returns
    -------
    list
        Results, in task order.

    Examples
    --------
    >>> from bactothefuture._utils import pmap
    >>> pmap(pow, 4, lambda t: (t, 2), n_jobs=1)
    [0, 1, 4, 9]
    """
    from concurrent.futures import (FIRST_COMPLETED, ProcessPoolExecutor,
                                    wait)

    n_jobs = max(1, min(n_jobs or n_cpus(), n, 61))
    res, t0 = [None] * n, time.time()
    step = max(1, n // 20)

    def done(t, r, k):
        """Store the result of task `t` and log progress.

        Parameters
        ----------
        t : int
            Task index.
        r : object
            Result of task `t`.
        k : int
            Number of tasks finished so far.
        """
        res[t] = r
        if k % step == 0 or k == n:
            log.info("%s: %d/%d, %.0f s", what, k, n, time.time() - t0)

    if n_jobs == 1:
        for t in range(n):
            done(t, fn(*args(t)), t + 1)
        return res
    with ProcessPoolExecutor(n_jobs) as ex:
        pending, k = {}, 0
        for t in range(n):
            pending[ex.submit(fn, *args(t))] = t
            while pending and (len(pending) >= n_jobs or t == n - 1):
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for f in finished:
                    k += 1
                    done(pending.pop(f), f.result(), k)
    return res
