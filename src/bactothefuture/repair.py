"""Repair the masks of a movie with the frames before and after.

A cell does not vanish for one frame, two cells do not become one and then
two again, and one cell does not become two and then one again. When the
masks say so, the segmentation of that frame is wrong and its neighbours in
time tell what it should be. Works on any segmentation, in 2D and 3D,
before tracking.

Contents:

- `repair_masks`: cut merged cells, join pieces, add missed cells.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from ._utils import as_spacing, log
from .track.colony import colony_motion, predict

_EVENTS = ["t", "action", "label", "z", "y", "x"]


def repair_masks(masks: np.ndarray, imgs: np.ndarray | None = None,
                 voxel_um=1.0, max_frames: int = 2, split: bool = True,
                 merge: bool = True, fill: bool = True,
                 min_overlap: float = 0.4, min_signal: float = 0.5):
    """Correct segmentation errors that last a few frames.

    Every frame is compared with a frame before and a frame after it, moved
    along with the colony. Something is changed only if both agree:

    - **split**: an object that is two or more cells before and after is
      cut between them;
    - **merge**: touching pieces that are one cell before and after are
      joined;
    - **fill**: a cell seen before and after, with nothing in between, is
      added where it should be, if the image is bright there (needs
      `imgs`).

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels, unique per frame (not modified).
    imgs : np.ndarray or None, optional
        T(Z)YX images, to check that a missing cell is really there.
        Without them, no cell is added (default None).
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).
    max_frames : int, optional
        Longest error that is repaired, in frames (default 2).
    split, merge, fill : bool, optional
        Which errors to repair (default all).
    min_overlap : float, optional
        Part of a cell that must fall on an object of the other frame to
        say that they are the same (default 0.4).
    min_signal : float, optional
        A missing cell is added if its place is at least this bright,
        compared with the same cell in the frames before and after (0 =
        background, 1 = as bright; default 0.5).

    Returns
    -------
    repaired : np.ndarray
        New masks, int32, labels unique per frame.
    events : pd.DataFrame
        What was changed: `t`, `action` ("split", "merge", "fill"),
        `label` (in `repaired`; one row per cell) and its centre `z`, `y`,
        `x` in um (no z in 2D).

    See Also
    --------
    clean_tracks : Corrects the tracks, not the masks.
    find_suspects : What still looks wrong after tracking.

    Notes
    -----
    Errors that stay for the whole movie cannot be seen this way, nor can
    errors in the first and last frames. Cells must overlap with
    themselves from one frame to the next once the motion of the colony is
    removed. Do not use it on cells that swim or move by more than their
    width on their own: neighbours are then taken for one another, and
    correct cells may be cut or joined.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> m = np.zeros((3, 20, 40), int)
    >>> m[:, 5:12, 4:18], m[:, 5:12, 19:33] = 1, 2
    >>> m[1, 5:12, 4:33] = 1            # one object in the middle frame
    >>> fixed, events = bttf.repair_masks(m)
    >>> [len(np.unique(f)) - 1 for f in fixed]
    [2, 2, 2]
    >>> events.action.tolist()
    ['split', 'split']
    """
    masks = np.array(masks)
    if masks.max(initial=0) > 2 ** 24:  # small numbers: faster, and int32
        for frame in masks:
            frame[...] = np.unique(frame, return_inverse=True)[1].reshape(
                frame.shape) + (frame.min() > 0)
    masks = masks.astype(np.int32)
    nd = masks.ndim - 1
    step = as_spacing(voxel_um, nd)
    names = [c for c in _EVENTS if nd == 3 or c != "z"]
    if len(masks) < 3 or not masks.any():
        return masks, pd.DataFrame(columns=names)
    motion = colony_motion(masks)
    cells = [_cells(m) for m in masks]
    sizes = np.array([len(p) for c in cells for p in c.values()])
    low = np.quantile(sizes, 0.05)
    dark = None if imgs is None else [
        np.median(f[m == 0]) if (m == 0).any() else f.min()
        for f, m in zip(imgs, masks)]
    events = []
    for t in range(1, len(masks) - 1):
        for gap in range(1, max_frames + 1):
            # an error of `gap` frames that starts at t
            after = t + gap
            if after >= len(masks):
                break
            old = _carry(cells[t - 1], motion[t - 1:t], 1)
            new = _carry(cells[after], motion[t:after][::-1], -1)
            frame = masks[t]
            both = [(old, _shares(old, frame), 0.5, 1.15),
                    (new, _shares(new, frame), 0.7, 1.7)]
            on = [_by_object(shares) for _, shares, _, _ in both]
            top = int(frame.max()) + 1
            done = set()
            if split:
                for i, where in cells[t].items():
                    parts = _parts(i, len(where), both, on, min_overlap)
                    # pieces of one cell in both frames are not two cells
                    if not parts or np.median(
                            [len(p) for p in parts]) < 0.6 * low:
                        continue
                    ids = _cut(frame, where, i, parts, top)
                    top += len(parts)
                    done.update(ids)
                    events += [(t, "split", k) for k in ids]
            if merge:
                for group in _pieces(cells[t], both, min_overlap):
                    if done & set(group) or not _touch(
                            frame, [cells[t][i] for i in group]):
                        continue
                    for i in group[1:]:
                        frame[frame == i] = group[0]
                    done.update(group)
                    events.append((t, "merge", group[0]))
            if fill and imgs is not None:
                for where in _missing(old, new, frame):
                    if not _bright(imgs, dark, t, after, where, min_signal,
                                   motion):
                        continue
                    where = where[frame[tuple(where.T)] == 0]
                    if len(where) < 0.5 * low:
                        continue
                    frame[tuple(where.T)] = top
                    events.append((t, "fill", top))
                    top += 1
            cells[t] = _cells(frame)
    rows = []
    for t, action, i in events:
        if i in cells[t]:
            rows.append((t, action, i, *(cells[t][i].mean(0) * step)))
    ev = pd.DataFrame(rows, columns=names)
    ev = ev.drop_duplicates(["t", "label"], ignore_index=True)
    log.info("repair_masks: %s", ev.action.value_counts().to_dict())
    return masks, ev


def _cells(frame: np.ndarray) -> dict:
    """Return the voxels of every cell, `{label: array (n, ndim)}`."""
    out = {}
    for i, box in enumerate(ndi.find_objects(frame), 1):
        if box is not None:
            out[i] = np.argwhere(frame[box] == i) + [b.start for b in box]
    return out


def _carry(cells: dict, motion: list, sign: int) -> dict:
    """Move cells along with the colony, as rigid objects.

    Parameters
    ----------
    cells : dict
        Voxels of every cell.
    motion : list of dict
        Entries of `colony_motion` to go through, in this order.
    sign : int
        1 = forwards in time, -1 = backwards.

    Returns
    -------
    dict
        Moved voxels, same keys.
    """
    if not cells:
        return {}
    nd = next(iter(cells.values())).shape[1]
    start = np.array([v.mean(0) for v in cells.values()])
    at = np.pad(start, ((0, 0), (3 - nd, 0)))
    first = at.copy()
    for m in motion:
        at = at + sign * predict(at, m)
    move = np.round(at - first)[:, 3 - nd:].astype(int)
    return {i: v + d for (i, v), d in zip(cells.items(), move)}


def _values(frame: np.ndarray, where: np.ndarray) -> np.ndarray:
    """Read `frame` at some voxels; 0 outside the image."""
    ok = ((where >= 0) & (where < frame.shape)).all(1)
    out = np.zeros(len(where), frame.dtype)
    out[ok] = frame[tuple(where[ok].T)]
    return out


def _shares(moved: dict, frame: np.ndarray) -> dict:
    """Count the voxels of every moved cell on the objects of `frame`.

    Returns
    -------
    dict
        `{(cell, object): voxels}`; object 0 is the background.
    """
    out = {}
    for k, where in moved.items():
        ids, n = np.unique(_values(frame, where), return_counts=True)
        out.update({(k, int(i)): int(c) for i, c in zip(ids, n)})
    return out


def _by_object(shares: dict) -> dict:
    """Sort shares by object: `{object: {cell: voxels}}`."""
    out: dict[int, dict] = {}
    for (k, i), n in shares.items():
        out.setdefault(i, {})[k] = n
    return out


def _parts(i, size, both, on, least) -> list | None:
    """Tell which cells an object is made of, if it is more than one.

    One frame must show two or more cells that fall on the object and
    have its volume together. In the other frame, the object must cover
    two or more cells too, but these may have divided or moved: they only
    need to take a part of it, if none of them is the whole object.

    Parameters
    ----------
    i : int
        Label of the object.
    size : int
        Its number of voxels.
    both : list of tuple
        For the frames before and after: the moved cells, their `_shares`
        and the smallest and largest volume, relative to the object, of
        what becomes or was this object.
    on : list of dict
        `_by_object` of the same shares.
    least : float
        Part of a cell that must fall on the object.

    Returns
    -------
    list of np.ndarray or None
        Voxels of these cells.
    """
    found, several = [], []
    for (cells, _, lo, hi), shares in zip(both, on):
        part = shares.get(i, {})
        full = [k for k, n in part.items() if n >= least * len(cells[k])]
        total = sum(len(cells[k]) for k in full) / size
        found.append([cells[k] for k in full]
                     if len(full) > 1 and lo < total < hi else None)
        whole = any(n >= 0.5 * min(len(cells[k]), size)
                    and len(cells[k]) > (lo + 0.15) * size
                    for k, n in part.items())
        several.append(not whole
                       and sum(n > 0.12 * size for n in part.values()) > 1)
    if (found[0] and (found[1] or several[1])) or (
            found[1] and several[0]):
        # the frame with fewer cells: the others may have divided
        return min((f for f in found if f), key=len)
    return None


def _pieces(cells, both, least) -> list:
    """List the groups of objects that are one cell before and after.

    Parameters
    ----------
    cells : dict
        Voxels of the objects of the frame.
    both : list of tuple
        As in `_parts`.
    least : float
        Part of a piece that must lie within the cell.

    Returns
    -------
    list of list of int
        Labels to join.
    """
    groups = []
    for moved, shares, lo, hi in both:
        inside: dict[int, list] = {}
        for (k, i), n in shares.items():
            if i and n >= least * len(cells[i]):
                inside.setdefault(k, []).append(i)
        # after: larger than the two together, or these are daughters
        lo = max(lo, 0.85) if hi > 1.5 else lo
        groups.append([
            sorted(g) for k, g in inside.items() if len(g) > 1
            and lo < len(moved[k]) / sum(len(cells[i]) for i in g) < hi])
    return [g for g in groups[0] if g in groups[1]]


def _cut(frame, where, label, parts, top) -> list:
    """Cut an object: every voxel goes to the closest of the moved cells.

    Parameters
    ----------
    frame : np.ndarray
        Labels, modified in place.
    where : np.ndarray
        Voxels of the object.
    label : int
        Its label, kept by the first part.
    parts : list of np.ndarray
        Voxels of the cells it should be made of.
    top : int
        First free label.

    Returns
    -------
    list of int
        Labels of the parts that got voxels.
    """
    # distance to the core of a cell: the moved cells can overlap a bit
    dist = np.stack([cKDTree(p).query(where)[0] for p in parts], 1)
    tie = np.stack([np.linalg.norm(where - p.mean(0), axis=1)
                    for p in parts], 1)
    best = (dist + 1e-3 * tie).argmin(1)
    ids = [label, *range(top, top + len(parts) - 1)]
    frame[tuple(where.T)] = np.array(ids)[best]
    return [ids[k] for k in np.unique(best)]


def _touch(frame, group) -> bool:
    """Tell if some objects form one connected piece."""
    where = np.concatenate(group)
    lo = where.min(0)
    box = np.zeros(where.max(0) - lo + 1, bool)
    box[tuple((where - lo).T)] = True
    return ndi.label(box, np.ones((3,) * frame.ndim))[1] == 1


def _missing(old, new, frame) -> list:
    """Find cells seen before and after, but not in this frame.

    Their place must be free, and the cells before and after must overlap
    there and have the same size, or be a mother and her daughters.

    Parameters
    ----------
    old, new : dict
        Cells before and after, moved to this frame.
    frame : np.ndarray
        Labels of this frame.

    Returns
    -------
    list of np.ndarray
        Voxels of the missing cells, without those already taken.
    """
    left = {}
    for name, cells in (("old", old), ("new", new)):
        left[name] = {}
        for k, where in cells.items():
            inside = ((where >= 0) & (where < frame.shape)).all(1)
            where = where[inside]
            if inside.mean() > 0.9 and (
                    frame[tuple(where.T)] == 0).mean() > 0.7:
                left[name][k] = where
    image = np.zeros(frame.shape, np.int32)
    out = []

    def meet(where, others):
        """List the cells of `others` that overlap with `where` enough."""
        ids, n = np.unique(image[tuple(where.T)], return_counts=True)
        return [int(i) for i, c in zip(ids, n)
                if i and c > 0.35 * min(len(others[i]), len(where))]

    # the cell before, and the same one or its daughters after
    for k, where in left["new"].items():
        image[tuple(where.T)] = k
    used = set()
    for where in left["old"].values():
        ids = [i for i in meet(where, left["new"]) if i not in used]
        n = sum(len(left["new"][i]) for i in ids)
        if ids and 0.6 < n / len(where) < 1.7:
            used.update(ids)
            out.append(where)
    # one daughter missing: her sister covers half of the mother
    image[:] = 0
    for k, where in old.items():
        ok = ((where >= 0) & (where < frame.shape)).all(1)
        image[tuple(where[ok].T)] = k
    for k, where in left["new"].items():
        if k in used:
            continue
        for i in meet(where, old):
            ids, n = np.unique(_values(frame, old[i]), return_counts=True)
            seen = n[ids > 0].sum()
            if (seen > 0.25 * len(old[i])
                    and seen + len(where) < 1.3 * len(old[i])):
                out.append(where)
                break
    return out


def _bright(imgs, dark, t, after, where, least, motion) -> bool:
    """Tell if a missing cell shows up in the image of its frame.

    Compares its place with the same place, moved along, in the frames
    before and after; everything above the background of each frame.
    """
    def signal(frame, at):
        """Return the median brightness above the background."""
        v = _values(np.asarray(imgs[frame], np.float32), at)
        return float(np.median(v)) - float(dark[frame])

    here = {1: where}
    before = _carry(here, motion[t - 1:t], -1)[1]
    later = _carry(here, motion[t:after], 1)[1]
    around = min(signal(t - 1, before), signal(after, later))
    return signal(t, where) >= least * around > 0
