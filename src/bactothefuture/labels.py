"""Clean-up of label images: size filters, borders, holes, relabelling.

Functions take one (Z)YX frame, or a T(Z)YX stack with ``stack=True``
(labels then only need to be unique within a frame).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from ._utils import log


def _per_frame(fn, labels, stack: bool, **kw):
    if not stack:
        return fn(np.asarray(labels), **kw)
    out = np.empty_like(labels)
    for t, m in enumerate(labels):
        out[t] = fn(np.asarray(m), **kw)
    return out


def sizes(labels: np.ndarray) -> np.ndarray:
    """Voxel count per label value (index = label, entry 0 = background)."""
    return np.bincount(np.asarray(labels).ravel())


def _filter_size(m, min_size, max_size):
    n = sizes(m)
    keep = n >= min_size
    if max_size is not None:
        keep &= n <= max_size
    keep[0] = True  # background stays background
    return np.where(keep[m], m, 0).astype(m.dtype)


def filter_by_size(labels: np.ndarray, min_size: int = 0,
                   max_size: int | None = None,
                   stack: bool = False) -> np.ndarray:
    """Remove objects smaller than ``min_size`` / larger than ``max_size``.

    Remaining labels keep their values (no relabelling). Convert physical
    sizes with :func:`bactothefuture.um_to_voxels`.

    Parameters:
        labels (np.ndarray): (Z)YX labels, or T(Z)YX with ``stack=True``.
        min_size (int): Smallest object kept (voxels).
        max_size (int | None): Largest object kept (voxels).
        stack (bool): Treat axis 0 as time.

    Returns:
        np.ndarray: Filtered copy, same dtype.
    """
    out = _per_frame(_filter_size, labels, stack, min_size=min_size,
                     max_size=max_size)
    if log.isEnabledFor(20):  # INFO
        frames = (labels, out) if stack else ([labels], [out])
        a, b = (sum(np.count_nonzero(sizes(m)[1:]) for m in f)
                for f in frames)
        log.info("size filter [%s, %s]: dropped %d / %d objects",
                 min_size, max_size, a - b, a)
    return out


def drop_small_labels(masks: np.ndarray, min_voxels: int) -> np.ndarray:
    """T(Z)YX stack without objects smaller than ``min_voxels``."""
    return filter_by_size(masks, min_voxels, stack=True)


def _clear_border(m, axes):
    from skimage.segmentation import clear_border

    if axes is None:
        return clear_border(m)
    edge = set()
    for ax in axes:
        for idx in (0, -1):
            edge |= set(np.unique(np.take(m, idx, axis=ax)).tolist())
    edge.discard(0)
    return np.where(np.isin(m, list(edge)), 0, m).astype(m.dtype)


def remove_border(labels: np.ndarray, axes=None,
                  stack: bool = False) -> np.ndarray:
    """Remove objects touching the image border.

    Parameters:
        labels (np.ndarray): Labels.
        axes (sequence | None): Spatial axes to check (e.g. ``(1, 2)`` to
            keep cells touching the top / bottom z slice). None = all.
        stack (bool): Treat axis 0 as time.

    Returns:
        np.ndarray: Copy without border objects.
    """
    return _per_frame(_clear_border, labels, stack, axes=axes)


def _fill(m):
    out = m.copy()
    for i, sl in enumerate(ndi.find_objects(m), start=1):
        if sl is None:
            continue
        filled = ndi.binary_fill_holes(m[sl] == i)
        out[sl][filled & (m[sl] == 0)] = i
    return out


def fill_holes(labels: np.ndarray, stack: bool = False) -> np.ndarray:
    """Fill holes inside every object (holes = enclosed background)."""
    return _per_frame(_fill, labels, stack)


def _relabel(m):
    from skimage.segmentation import relabel_sequential

    return relabel_sequential(m)[0]


def relabel(labels: np.ndarray, stack: bool = False) -> np.ndarray:
    """Relabel to 1..N (per frame with ``stack=True``)."""
    return _per_frame(_relabel, labels, stack)


def _split_disconnected(m, connectivity):
    from skimage.measure import label

    out = np.zeros_like(m)
    nxt = 1
    for i, sl in enumerate(ndi.find_objects(m), start=1):
        if sl is None:
            continue
        cc = label(m[sl] == i, connectivity=connectivity)
        for k in range(1, cc.max() + 1):
            out[sl][cc == k] = nxt
            nxt += 1
    return out


def split_disconnected(labels: np.ndarray, connectivity: int = 1,
                       stack: bool = False) -> np.ndarray:
    """Give every connected piece of a label its own label (relabels)."""
    return _per_frame(_split_disconnected, labels, stack,
                      connectivity=connectivity)


def _merge_small(m, min_size):
    n = sizes(m)
    small = [i for i in np.nonzero((n < min_size) & (n > 0))[0] if i]
    out = m.copy()
    for i in small:
        obj = out == i
        if not obj.any():
            continue
        ring = ndi.binary_dilation(obj) & ~obj
        nb = out[ring]
        nb = nb[(nb > 0) & (nb != i)]
        if nb.size:
            out[obj] = np.bincount(nb).argmax()  # most shared border
        else:
            out[obj] = 0
    return out


def merge_small(labels: np.ndarray, min_size: int,
                stack: bool = False) -> np.ndarray:
    """Merge small fragments into the neighbour they touch most.

    Over-segmentation often leaves caps or slivers of a cell as separate
    objects; merging (instead of deleting) keeps the cell volume right.
    Isolated small objects are removed.

    Parameters:
        labels (np.ndarray): Labels.
        min_size (int): Objects below this many voxels are merged.
        stack (bool): Treat axis 0 as time.

    Returns:
        np.ndarray: Copy with fragments merged.
    """
    return _per_frame(_merge_small, labels, stack, min_size=min_size)


def expand(labels: np.ndarray, distance: float,
           stack: bool = False) -> np.ndarray:
    """Grow labels by ``distance`` voxels without overlap (skimage)."""
    from skimage.segmentation import expand_labels

    return _per_frame(lambda m: expand_labels(m, distance), labels, stack)
