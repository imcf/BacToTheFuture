"""Shared helpers: axes, voxel sizes, optional imports, caching."""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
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

    Parameters:
        module (str): Module name, e.g. ``"trackastra.model"``.

    Returns:
        module: The imported module.

    Raises:
        ImportError: With the ``pip install bactothefuture[extra]`` hint.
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
    """Column names of the spatial axes: ``["y", "x"]`` or ``["z", "y", "x"]``.

    Parameters:
        ndim (int): 2 or 3.

    Returns:
        list[str]: Axis names.
    """
    if ndim not in (2, 3):
        raise ValueError(f"expected 2D or 3D frames, got {ndim}D")
    return list(AXES[-ndim:])


def as_spacing(voxel_um, ndim: int) -> np.ndarray:
    """Voxel size per spatial axis as a float array.

    Parameters:
        voxel_um (float | sequence): One value (isotropic) or one per axis
            in (z,) y, x order.
        ndim (int): Number of spatial axes.

    Returns:
        np.ndarray: Shape ``(ndim,)``.
    """
    s = np.atleast_1d(np.asarray(voxel_um, float))
    if s.size == 1:
        return np.repeat(s, ndim)
    if s.size != ndim:
        raise ValueError(f"voxel size {voxel_um} does not match {ndim}D")
    return s


def voxel_volume(voxel_um, ndim: int) -> float:
    """Volume (um^3, or um^2 in 2D) of one voxel."""
    return float(np.prod(as_spacing(voxel_um, ndim)))


def um_to_voxels(size_um: float, voxel_um, ndim: int) -> int:
    """Convert a volume (um^3) or area (um^2 in 2D) to a voxel count.

    Parameters:
        size_um (float): Volume in um^3 (3D) or area in um^2 (2D).
        voxel_um (float | sequence): Voxel size.
        ndim (int): 2 or 3.

    Returns:
        int: Number of voxels (rounded).
    """
    return int(round(size_um / voxel_volume(voxel_um, ndim)))


def cache_dir(base, step: str, **params) -> Path:
    """Folder for one step's results, named after the settings they need.

    The name holds a hash of ``params``, so changing any of them gives a
    new, empty folder instead of reusing stale results. ``params.json``
    inside records the settings.

    Parameters:
        base (str | Path): Parent folder, e.g. ``output/cache``.
        step (str): Step name, the folder prefix.
        **params: Every setting the results depend on, including the
            name of the upstream step's folder.

    Returns:
        Path: ``base/<step>_<hash>``, created if missing.
    """
    txt = json.dumps(params, sort_keys=True, indent=1, default=str)
    d = Path(base) / f"{step}_{hashlib.sha1(txt.encode()).hexdigest()[:8]}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "params.json").write_text(txt)
    return d


class UnionFind:
    """Minimal union-find, used to merge track ids."""

    def __init__(self):
        self.p: dict = {}

    def find(self, a):
        """Root of ``a`` (path halving)."""
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, keep, merge):
        """Attach the set of ``merge`` to the set of ``keep``."""
        self.p[self.find(merge)] = self.find(keep)


def relabel_lut(labels: np.ndarray, mapping: dict) -> np.ndarray:
    """Apply ``{old: new}`` to a label array (unlisted labels unchanged).

    Parameters:
        labels (np.ndarray): Integer labels (any shape).
        mapping (dict): Old label -> new label.

    Returns:
        np.ndarray: Relabelled copy (same dtype if the values fit).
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
    """Print bactothefuture progress messages (off by default)."""
    logging.basicConfig(format="%(name)s: %(message)s")
    log.setLevel(level)
