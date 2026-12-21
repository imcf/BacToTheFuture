"""Clean-up of label images: size filters, borders, holes, relabelling.

Functions take one (Z)YX frame, or a T(Z)YX stack with `stack=True`
(labels then only need to be unique within a frame).

Contents:

| Name | Purpose |
| --- | --- |
| `filter_by_size`, `drop_small_labels` | Remove too small / large objects. |
| `remove_border` | Remove objects touching the image border. |
| `fill_holes` | Fill holes inside objects. |
| `relabel`, `split_disconnected` | Consecutive ids, one id per piece. |
| `merge_small`, `merge_fragments` | Fix over-segmentation. |
| `split_by_cores` | Fix under-segmentation. |
| `expand` | Grow labels without overlap. |
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from ._utils import log


def _per_frame(fn, labels, stack: bool, **kw):
    """Apply a function to one frame, or to every frame of a stack.

    Parameters
    ----------
    fn : callable
        `fn(frame, **kw)`, returns an array shaped like `frame`.
    labels : np.ndarray
        (Z)YX labels, or T(Z)YX with `stack=True`.
    stack : bool
        Treat axis 0 as time.
    **kw
        Passed to `fn`.

    Returns
    -------
    np.ndarray
        Result for the frame, or the stack of results.
    """
    if not stack:
        return fn(np.asarray(labels), **kw)
    out = np.empty_like(labels)
    for t, m in enumerate(labels):
        out[t] = fn(np.asarray(m), **kw)
    return out


def sizes(labels: np.ndarray) -> np.ndarray:
    """Return the voxel count of every label value.

    Parameters
    ----------
    labels : np.ndarray
        Non-negative integer labels, any shape.

    Returns
    -------
    np.ndarray
        Voxel count per label; index = label, entry 0 = background.

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.labels import sizes
    >>> sizes(np.array([0, 1, 1, 3])).tolist()
    [1, 2, 0, 1]
    """
    return np.bincount(np.asarray(labels).ravel())


def _filter_size(m, min_size, max_size):
    """Keep the labels of one frame whose voxel count is within the range.

    Parameters
    ----------
    m : np.ndarray
        Labels of one frame.
    min_size : int
        Smallest object kept, in voxels.
    max_size : int or None
        Largest object kept, in voxels; None = no upper limit.

    Returns
    -------
    np.ndarray
        Copy of `m` with the other objects set to 0.
    """
    n = sizes(m)
    keep = n >= min_size
    if max_size is not None:
        keep &= n <= max_size
    keep[0] = True  # background stays background
    return np.where(keep[m], m, 0).astype(m.dtype)


def filter_by_size(labels: np.ndarray, min_size: int = 0,
                   max_size: int | None = None,
                   stack: bool = False) -> np.ndarray:
    """Remove objects smaller than `min_size` or larger than `max_size`.

    Remaining labels keep their values (no relabelling). Convert physical
    sizes with `bactothefuture.um_to_voxels`.

    Parameters
    ----------
    labels : np.ndarray
        (Z)YX labels, or T(Z)YX with `stack=True`.
    min_size : int, optional
        Smallest object kept, in voxels (default 0).
    max_size : int or None, optional
        Largest object kept, in voxels; None = no upper limit (default None).
    stack : bool, optional
        Treat axis 0 as time (default False).

    Returns
    -------
    np.ndarray
        Filtered copy, same dtype.

    See Also
    --------
    drop_small_labels : Shortcut for stacks.
    um_to_voxels : Convert um^3 to voxels.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> m = np.zeros((1, 8), int)
    >>> m[0, :2], m[0, 4:] = 1, 2
    >>> bttf.filter_by_size(m, min_size=3).tolist()
    [[0, 0, 0, 0, 2, 2, 2, 2]]
    """
    out = _per_frame(_filter_size, labels, stack, min_size=min_size,
                     max_size=max_size)
    if log.isEnabledFor(20):  # INFO
        frames = (labels, out) if stack else ([labels], [out])
        a, b = (sum(np.count_nonzero(sizes(m)[1:]) for m in f)
                for f in frames)
        # plain ints: napari's pytest plugin turns other log args (numpy
        # integers) into strings, which breaks %d
        log.info("size filter [%s, %s]: dropped %d / %d objects",
                 min_size, max_size, int(a - b), int(a))
    return out


def drop_small_labels(masks: np.ndarray, min_voxels: int) -> np.ndarray:
    """Remove objects smaller than `min_voxels` from a T(Z)YX stack.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels.
    min_voxels : int
        Smallest object kept, in voxels.

    Returns
    -------
    np.ndarray
        Filtered copy of the stack.

    See Also
    --------
    filter_by_size : Same, with a maximum size and single frames.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> m = np.zeros((2, 1, 6), int)
    >>> m[:, 0, :1], m[:, 0, 2:] = 1, 2
    >>> bttf.drop_small_labels(m, 2)[0].tolist()
    [[0, 0, 2, 2, 2, 2]]
    """
    return filter_by_size(masks, min_voxels, stack=True)


def _clear_border(m, axes):
    """Remove the objects touching the border of one frame.

    Parameters
    ----------
    m : np.ndarray
        Labels of one frame.
    axes : sequence of int or None
        Axes to check; None = all.

    Returns
    -------
    np.ndarray
        Copy without border objects.
    """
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

    Parameters
    ----------
    labels : np.ndarray
        (Z)YX labels, or T(Z)YX with `stack=True`.
    axes : sequence of int or None, optional
        Spatial axes to check (e.g. `(1, 2)` to keep cells touching the top
        and bottom z slice); None = all (default None).
    stack : bool, optional
        Treat axis 0 as time (default False).

    Returns
    -------
    np.ndarray
        Copy without border objects.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> m = np.zeros((5, 5), int)
    >>> m[0, 0], m[2, 2] = 1, 2
    >>> int(bttf.remove_border(m).max())
    2
    >>> int(bttf.remove_border(m)[0, 0])
    0
    """
    return _per_frame(_clear_border, labels, stack, axes=axes)


def _fill(m):
    """Fill the holes of every object of one frame.

    Parameters
    ----------
    m : np.ndarray
        Labels of one frame.

    Returns
    -------
    np.ndarray
        Copy with holes filled.
    """
    out = m.copy()
    for i, sl in enumerate(ndi.find_objects(m), start=1):
        if sl is None:
            continue
        filled = ndi.binary_fill_holes(m[sl] == i)
        out[sl][filled & (m[sl] == 0)] = i
    return out


def fill_holes(labels: np.ndarray, stack: bool = False) -> np.ndarray:
    """Fill holes inside every object.

    Holes are background voxels fully enclosed by one object; background
    between objects is not touched.

    Parameters
    ----------
    labels : np.ndarray
        (Z)YX labels, or T(Z)YX with `stack=True`.
    stack : bool, optional
        Treat axis 0 as time (default False).

    Returns
    -------
    np.ndarray
        Copy with holes filled.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> m = np.ones((3, 3), int)
    >>> m[1, 1] = 0
    >>> bttf.fill_holes(m).tolist()
    [[1, 1, 1], [1, 1, 1], [1, 1, 1]]
    """
    return _per_frame(_fill, labels, stack)


def _relabel(m):
    """Relabel one frame to consecutive ids 1..N.

    Parameters
    ----------
    m : np.ndarray
        Labels of one frame.

    Returns
    -------
    np.ndarray
        Relabelled frame.
    """
    from skimage.segmentation import relabel_sequential

    return relabel_sequential(m)[0]


def relabel(labels: np.ndarray, stack: bool = False) -> np.ndarray:
    """Relabel to consecutive ids 1..N (per frame with `stack=True`).

    Parameters
    ----------
    labels : np.ndarray
        (Z)YX labels, or T(Z)YX with `stack=True`.
    stack : bool, optional
        Treat axis 0 as time (default False).

    Returns
    -------
    np.ndarray
        Relabelled copy.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> bttf.relabel(np.array([0, 5, 5, 9])).tolist()
    [0, 1, 1, 2]
    """
    return _per_frame(_relabel, labels, stack)


def _split_disconnected(m, connectivity):
    """Give every connected piece of every label of one frame its own id.

    Parameters
    ----------
    m : np.ndarray
        Labels of one frame.
    connectivity : int
        Connectivity of a piece, as `skimage.measure.label`.

    Returns
    -------
    np.ndarray
        Relabelled frame.
    """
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
    """Give every connected piece of a label its own label.

    The labels are renumbered 1..N.

    Parameters
    ----------
    labels : np.ndarray
        (Z)YX labels, or T(Z)YX with `stack=True`.
    connectivity : int, optional
        Neighbourhood of a connected piece: 1 = faces only, up to the number
        of dimensions = faces, edges and corners (default 1).
    stack : bool, optional
        Treat axis 0 as time (default False).

    Returns
    -------
    np.ndarray
        Relabelled copy.

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.labels import split_disconnected
    >>> m = np.array([[1, 0, 1]])
    >>> split_disconnected(m).tolist()
    [[1, 0, 2]]
    """
    return _per_frame(_split_disconnected, labels, stack,
                      connectivity=connectivity)


def _merge_small(m, min_size):
    """Merge small objects of one frame into the neighbour they touch most.

    Parameters
    ----------
    m : np.ndarray
        Labels of one frame.
    min_size : int
        Objects below this many voxels are merged.

    Returns
    -------
    np.ndarray
        Copy with fragments merged; isolated ones are removed.
    """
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

    Parameters
    ----------
    labels : np.ndarray
        (Z)YX labels, or T(Z)YX with `stack=True`.
    min_size : int
        Objects below this many voxels are merged.
    stack : bool, optional
        Treat axis 0 as time (default False).

    Returns
    -------
    np.ndarray
        Copy with fragments merged.

    See Also
    --------
    merge_fragments : Merge touching pieces using the image intensity.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> m = np.array([[1, 1, 1, 1, 2]])
    >>> bttf.merge_small(m, min_size=2).tolist()
    [[1, 1, 1, 1, 1]]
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

    Two touching labels are merged when the image is bright where they meet
    (pieces of one cell meet inside it; two cells meet across a dark gap)
    and the merged object is still one rod: not longer than `max_length_um`
    nor wider than `max_width_um`. Pairs are merged brightest contact first,
    so a cell cut in several pieces is rebuilt.

    In 3D, length and width are measured on the object seen from above (YX
    projection) and the height (z extent) separately: z blur makes cells
    look tall, which would otherwise count as length.

    Parameters
    ----------
    labels : np.ndarray
        (Z)YX labels, or T(Z)YX with `stack=True`.
    img : np.ndarray
        Matching intensity image.
    voxel_um : float or sequence of float, optional
        Voxel size in um (default 1.0).
    min_ratio : float, optional
        Mean intensity on the contact divided by the mean intensity of the
        dimmer object; lower = more merges (default 0.8).
    max_length_um : float, optional
        Longest plausible cell before division, in um (default 5.0).
    max_width_um : float, optional
        Widest plausible cell in um; rejects side-by-side merges
        (default 1.6).
    max_height_um : float or None, optional
        3D only: tallest plausible object in um (z extent, blur included);
        rejects cells stacked in z. None = no limit (default None).
    min_ratio_xy : float or None, optional
        3D only: stricter `min_ratio` for pieces that touch mostly side to
        side (in y / x) rather than along z. In a colony one cell layer thick,
        top / bottom pieces are nearly always one cell blurred in z, while
        neighbours in the layer touch side to side. None = `min_ratio`
        (default None).
    min_contact : int, optional
        Minimum contact in voxel faces; ignores corners (default 20).
    stack : bool, optional
        Treat axis 0 as time (default False).

    Returns
    -------
    np.ndarray
        Copy with merged labels (ids of merged pieces reused).

    See Also
    --------
    merge_small : Merge small fragments by size only.
    split_by_cores : Cut fused cells.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> m = np.zeros((5, 12), int)
    >>> m[1:4, 1:6], m[1:4, 6:11] = 1, 2
    >>> img = np.ones(m.shape, np.float32)
    >>> out = bttf.merge_fragments(m, img, voxel_um=0.5,
    ...                            min_contact=2, max_length_um=10,
    ...                            max_width_um=2)
    >>> np.unique(out).tolist()
    [0, 1]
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
    log.debug("merge_fragments: %d merges", n)
    return lut[m]


def split_by_cores(labels: np.ndarray, cores: np.ndarray,
                   img: np.ndarray) -> np.ndarray:
    """Split objects that hold several cores (fixes under-segmentation).

    `labels` is a loose segmentation (full cells, but touching cells fused),
    `cores` a strict one of the same image (one small core per cell, e.g.
    Omnipose at a higher `mask_threshold`). Every object of `labels` is cut
    by a watershed on the image from the cores inside it; objects without a
    core are kept whole. Pieces of one cell cut apart can be rejoined with
    `merge_fragments` afterwards.

    Parameters
    ----------
    labels : np.ndarray
        (Z)YX loose labels.
    cores : np.ndarray
        Matching strict labels.
    img : np.ndarray
        Matching intensity image.

    Returns
    -------
    np.ndarray
        New labels (int32), same foreground as `labels`.

    See Also
    --------
    merge_fragments : Rejoin pieces of one cell.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> loose = np.zeros((5, 12), int)
    >>> loose[1:4, 1:11] = 1
    >>> cores = np.zeros_like(loose)
    >>> cores[2, 2], cores[2, 9] = 1, 2
    >>> img = np.ones(loose.shape, np.float32)
    >>> img[:, 5:7] = 0.2
    >>> out = bttf.split_by_cores(loose, cores, img)
    >>> np.unique(out).tolist()
    [0, 1, 2]
    """
    from skimage.segmentation import watershed

    m = np.asarray(labels)
    seeds = np.where(m > 0, cores, 0).astype(np.int32)
    has = np.zeros(int(m.max()) + 1, bool)
    has[np.unique(m[seeds > 0])] = True
    lone = (m > 0) & ~has[m]
    seeds[lone] = m[lone] + int(cores.max())
    out = watershed(-np.asarray(img, np.float32), seeds, mask=m > 0)
    log.debug("split_by_cores: %d -> %d objects",
             len(np.unique(m)) - 1, len(np.unique(out)) - 1)
    return out.astype(np.int32)


def expand(labels: np.ndarray, distance: float,
           stack: bool = False) -> np.ndarray:
    """Grow labels by `distance` voxels without overlap (scikit-image).

    Parameters
    ----------
    labels : np.ndarray
        (Z)YX labels, or T(Z)YX with `stack=True`.
    distance : float
        Growth distance in voxels.
    stack : bool, optional
        Treat axis 0 as time (default False).

    Returns
    -------
    np.ndarray
        Labels grown by `distance`; touching objects meet halfway.

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.labels import expand
    >>> m = np.zeros((1, 5), int)
    >>> m[0, 2] = 1
    >>> expand(m, 1).tolist()
    [[0, 1, 1, 1, 0]]
    """
    from skimage.segmentation import expand_labels

    return _per_frame(lambda m: expand_labels(m, distance), labels, stack)
