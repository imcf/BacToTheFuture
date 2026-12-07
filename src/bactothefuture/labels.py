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


def merge_fragments(labels: np.ndarray, img: np.ndarray, voxel_um=1.0,
                    min_ratio: float = 0.8, max_length_um: float = 5.0,
                    max_width_um: float = 1.6,
                    max_height_um: float | None = None,
                    min_ratio_xy: float | None = None,
                    min_contact: int = 20,
                    stack: bool = False) -> np.ndarray:
    """Merge touching pieces of one cell (fixes over-segmentation).

    Two touching labels are merged when the image is bright where they
    meet (pieces of one cell meet inside it; two cells meet across a dark
    gap) and the merged object is still one rod: not longer than
    ``max_length_um`` nor wider than ``max_width_um``. Pairs are merged
    brightest contact first, so a cell cut in several pieces is rebuilt.

    In 3D, length and width are measured on the object seen from above
    (YX projection) and the height (z extent) separately: z blur makes
    cells look tall, which would otherwise count as length.

    Parameters:
        labels (np.ndarray): (Z)YX labels.
        img (np.ndarray): Matching intensity image.
        voxel_um (float | sequence): Voxel size (um).
        min_ratio (float): Mean intensity on the contact / mean intensity
            of the dimmer object. Lower = more merges.
        max_length_um (float): Longest plausible cell (before division).
        max_width_um (float): Widest plausible cell; rejects side-by-side
            merges.
        max_height_um (float | None): 3D only: tallest plausible object
            (z extent, blur included); rejects cells stacked in z.
        min_ratio_xy (float | None): 3D only: stricter ``min_ratio`` for
            pieces that touch mostly side to side (in y / x) rather than
            along z. In a colony one cell layer thick, top / bottom pieces
            are nearly always one cell blurred in z, while neighbours in
            the layer touch side to side. None = ``min_ratio``.
        min_contact (int): Minimum contact (voxel faces); ignores corners.
        stack (bool): Treat axis 0 as time.

    Returns:
        np.ndarray: Copy with merged labels (ids of merged pieces reused).
    """
    if stack:
        return np.stack([merge_fragments(m, i, voxel_um, min_ratio,
                                         max_length_um, max_width_um,
                                         max_height_um, min_ratio_xy,
                                         min_contact)
                         for m, i in zip(labels, img)])
    import pandas as pd

    from ._utils import UnionFind, as_spacing
    from .measure import measure

    m = np.asarray(labels)
    im = np.asarray(img, np.float32)
    if m.max(initial=0) == 0:
        return m.copy()
    parts = []
    for ax in range(m.ndim):  # every face between two different labels
        lo = tuple(slice(None, -1) if a == ax else slice(None)
                   for a in range(m.ndim))
        hi = tuple(slice(1, None) if a == ax else slice(None)
                   for a in range(m.ndim))
        la, lb = m[lo], m[hi]
        sel = (la > 0) & (lb > 0) & (la != lb)
        parts.append(pd.DataFrame({
            "i": np.minimum(la[sel], lb[sel]),
            "j": np.maximum(la[sel], lb[sel]),
            "v": (im[lo][sel] + im[hi][sel]) / 2,
            "z": ax == 0 and m.ndim == 3}))
    faces = pd.concat(parts)
    if faces.empty:
        return m.copy()
    pairs = faces.groupby(["i", "j"]).agg(
        mean=("v", "mean"), size=("v", "size"), zfrac=("z", "mean"),
    ).reset_index()
    inside = ndi.mean(im, m, np.arange(m.max() + 1))
    pairs["ratio"] = pairs["mean"] / np.minimum(inside[pairs.i],
                                                inside[pairs.j])
    need = np.where(pairs.zfrac >= 0.5, min_ratio,
                    min_ratio if min_ratio_xy is None else min_ratio_xy)
    pairs = pairs[(pairs["size"] >= min_contact)
                  & (pairs.ratio >= need)].sort_values("ratio",
                                                       ascending=False)
    boxes = ndi.find_objects(m)
    spacing = as_spacing(voxel_um, m.ndim)
    uf, members = UnionFind(), {}
    for i, j in zip(pairs.i, pairs.j):
        ri, rj = uf.find(int(i)), uf.find(int(j))
        if ri == rj:
            continue
        grp = members.get(ri, [ri]) + members.get(rj, [rj])
        box = tuple(slice(min(boxes[k - 1][a].start for k in grp),
                          max(boxes[k - 1][a].stop for k in grp))
                    for a in range(m.ndim))
        obj = np.isin(m[box], grp)
        if m.ndim == 3:
            if max_height_um is not None and (
                    obj.any((1, 2)).sum() * spacing[0] > max_height_um):
                continue
            p = measure(obj.any(0).astype(np.uint8), spacing[1:])
        else:
            p = measure(obj.astype(np.uint8), spacing)
        if (p.length_um.iloc[0] > max_length_um
                or p.width_um.iloc[0] > max_width_um):
            continue
        uf.union(ri, rj)
        members[ri] = grp
        members.pop(rj, None)
    lut = np.arange(m.max() + 1, dtype=m.dtype)
    for root, grp in members.items():
        lut[grp] = root
    n = sum(len(g) - 1 for g in members.values())
    log.info("merge_fragments: %d merges", n)
    return lut[m]


def split_by_cores(labels: np.ndarray, cores: np.ndarray,
                   img: np.ndarray) -> np.ndarray:
    """Split objects that hold several cores (fixes under-segmentation).

    ``labels`` is a loose segmentation (full cells, but touching cells
    fused), ``cores`` a strict one of the same image (one small core per
    cell, e.g. Omnipose at a higher ``mask_threshold``). Every object of
    ``labels`` is cut by a watershed on the image from the cores inside
    it; objects without a core are kept whole. Pieces of one cell cut
    apart can be rejoined with :func:`merge_fragments` afterwards.

    Parameters:
        labels (np.ndarray): (Z)YX loose labels.
        cores (np.ndarray): Matching strict labels.
        img (np.ndarray): Matching intensity image.

    Returns:
        np.ndarray: New labels (int32), same foreground as ``labels``.
    """
    from skimage.segmentation import watershed

    m = np.asarray(labels)
    seeds = np.where(m > 0, cores, 0).astype(np.int32)
    has = np.zeros(int(m.max()) + 1, bool)
    has[np.unique(m[seeds > 0])] = True
    lone = (m > 0) & ~has[m]
    seeds[lone] = m[lone] + int(cores.max())
    out = watershed(-np.asarray(img, np.float32), seeds, mask=m > 0)
    log.info("split_by_cores: %d -> %d objects",
             len(np.unique(m)) - 1, len(np.unique(out)) - 1)
    return out.astype(np.int32)


def expand(labels: np.ndarray, distance: float,
           stack: bool = False) -> np.ndarray:
    """Grow labels by ``distance`` voxels without overlap (skimage)."""
    from skimage.segmentation import expand_labels

    return _per_frame(lambda m: expand_labels(m, distance), labels, stack)
