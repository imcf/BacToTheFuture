"""Linear-assignment (LAP) tracker: no GPU, no training, 2D and 3D.

The tracker runs on the CPU in three steps:

1. **Frame-to-frame linking**: cells of t and t+1 are matched one-to-one
   (Hungarian algorithm) by centroid distance, mask overlap, or both.
2. **Divisions**: a cell of t+1 left unmatched next to a matched one is
   a daughter if the two together have roughly the mother's volume (also
   when the mother is unmatched and two new cells sit next to it).
   Following the Cell Tracking Challenge convention, the mother's track
   ends and both daughters start new tracks.
3. **Gap closing**: a track that ends is joined to one that starts up to
   `max_gap` frames later, close enough in space.

Register the frames first (`bactothefuture.registration`) when the
colony or stage drifts.

Examples
--------
>>> import bactothefuture as bttf
>>> imgs, masks, truth = bttf.synthetic_movie(n_t=4, shape=(64, 64),
...                                           n=1, growth=0.4, seed=0)
>>> lineage, tracked = bttf.track_lap(masks, max_step_um=4.0)
>>> lineage.parent.tolist()
[0, 1, 1]
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .._utils import UnionFind, as_spacing, log

_BIG = 1e9


def _frame_props(m: np.ndarray, spacing: np.ndarray):
    """Measure the cells of one frame.

    Parameters
    ----------
    m : np.ndarray
        (Z)YX labels of the frame.
    spacing : np.ndarray
        Voxel size per axis, in um.

    Returns
    -------
    labs : np.ndarray
        Label ids.
    pos : np.ndarray
        (N, ndim) centroids in um.
    vol : np.ndarray
        Volumes in um^3 (um^2 in 2D).
    """
    labs = np.unique(m[m > 0])
    if labs.size == 0:
        return labs, np.zeros((0, m.ndim)), np.zeros(0)
    pos = np.array(ndi.center_of_mass(np.ones_like(m), m, labs)) * spacing
    vol = ndi.sum(np.ones_like(m), m, labs) * float(np.prod(spacing))
    return labs, pos.reshape(len(labs), m.ndim), np.asarray(vol, float)


def _overlap(a: np.ndarray, b: np.ndarray, la, lb):
    """Count the voxels shared by the labels of two frames.

    Parameters
    ----------
    a, b : np.ndarray
        Labels of frame t and t+1.
    la, lb : np.ndarray
        Sorted label ids of `a` and `b`.

    Returns
    -------
    np.ndarray
        (len(la), len(lb)) intersection voxel counts.
    """
    both = (a > 0) & (b > 0)
    inter = np.zeros((len(la), len(lb)))
    if not both.any():
        return inter
    pairs, n = np.unique(np.stack([a[both], b[both]]), axis=1,
                         return_counts=True)
    ia = np.searchsorted(la, pairs[0])
    ib = np.searchsorted(lb, pairs[1])
    inter[ia, ib] = n
    return inter


def _link_cost(pa, pb, va, vb, inter, vox, cost, max_step_um,
               min_overlap, volume_weight):
    """Return the t -> t+1 cost matrix, distances and overlaps.

    Entries where linking is not allowed are set to `_BIG`.

    Parameters
    ----------
    pa, pb : np.ndarray
        Centroids (um) at t and t+1.
    va, vb : np.ndarray
        Volumes (um^3) at t and t+1.
    inter : np.ndarray
        Intersection voxel counts.
    vox : float
        Volume of one voxel, in um^3.
    cost : str
        `"distance"`, `"overlap"` or `"mixed"`.
    max_step_um : float
        Largest displacement, in um.
    min_overlap : float
        Minimum IoU for an overlap link.
    volume_weight : float
        Weight of the volume-change penalty.

    Returns
    -------
    c : np.ndarray
        Cost matrix.
    d : np.ndarray
        Centroid distances (um).
    inter : np.ndarray
        Intersection voxel counts, as given.

    Raises
    ------
    ValueError
        If `cost` is unknown.
    """
    d = cdist(pa, pb)
    na, nb = va / vox, vb / vox  # voxel counts
    iou = inter / (na[:, None] + nb[None, :] - inter + 1e-9)
    if cost == "distance":
        c = d.copy()
        ok = d <= max_step_um
    elif cost == "overlap":
        c = 1 - iou
        ok = iou >= min_overlap
    elif cost == "mixed":  # overlap first, distance breaks ties / no overlap
        c = (1 - iou) + d / max(max_step_um, 1e-9)
        ok = (iou >= min_overlap) | (d <= max_step_um)
    else:
        raise ValueError(f"unknown cost {cost!r}")
    if volume_weight:
        c = c + volume_weight * np.abs(np.log(vb[None, :] / va[:, None]))
    return np.where(ok, c, _BIG), d, inter


def track_lap(masks: np.ndarray, voxel_um=1.0, max_step_um: float = 3.0,
              cost: str = "distance", min_overlap: float = 0.1,
              volume_weight: float = 0.0, divisions: bool = True,
              division_um: float | None = None,
              division_vol_tol: float = 0.5, max_gap: int = 0,
              gap_step_um: float | None = None):
    """Track per-frame masks by linear assignment.

    Cells of consecutive frames are matched one-to-one (Hungarian
    algorithm), then divisions are detected and, optionally, gaps are
    closed. Following the Cell Tracking Challenge convention, a mother's
    track ends at a division and both daughters start new tracks. Runs on
    the CPU; the input masks are not modified.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels, unique per frame.
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).
    max_step_um : float, optional
        Largest displacement between two frames, in um (default 3.0).
    cost : str, optional
        `"distance"` (centroids), `"overlap"` (1 - IoU of the masks; best
        for dense, slow colonies after registration) or `"mixed"`
        (default `"distance"`).
    min_overlap : float, optional
        Minimum IoU for an overlap link (default 0.1).
    volume_weight : float, optional
        Weight of the penalty on volume changes, |log ratio| (default
        0.0, no penalty).
    divisions : bool, optional
        Detect divisions (default True).
    division_um : float or None, optional
        Largest centroid distance mother to daughter, in um (default
        None, which uses `max_step_um`).
    division_vol_tol : float, optional
        The daughters' summed volume must be within this fraction of the
        mother's (default 0.5).
    max_gap : int, optional
        Missing frames that may be bridged; 0 turns gap closing off
        (default 0).
    gap_step_um : float or None, optional
        Largest displacement per frame when closing gaps, in um (default
        None, which uses `max_step_um`).

    Returns
    -------
    lineage : pd.DataFrame
        Columns `label` (track id), `t1`, `t2` (first and last frame)
        and `parent` (mother track id, 0 if none).
    tracked : np.ndarray
        T(Z)YX int32 masks labelled by track id.

    Raises
    ------
    ValueError
        If `cost` is not one of the three allowed values.

    See Also
    --------
    clean_tracks : Remove implausible divisions and close gaps.
    track : Entry point choosing among tracking methods.

    Notes
    -----
    Works on 2D + t and 3D + t, any cell shape.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> imgs, masks, truth = bttf.synthetic_movie(
    ...     n_t=4, shape=(64, 64), n=1, growth=0.4, seed=0)
    >>> lineage, tracked = bttf.track_lap(masks, voxel_um=1.0,
    ...                                   max_step_um=4.0)
    >>> lineage[["label", "t1", "t2", "parent"]].values.tolist()
    [[1, 0, 2, 0], [2, 3, 3, 1], [3, 3, 3, 1]]
    >>> print(tracked.shape, tracked.dtype)
    (4, 64, 64) int32
    """
    masks = np.asarray(masks)
    nd = masks.ndim - 1
    s = as_spacing(voxel_um, nd)
    vox = float(np.prod(s))
    division_um = max_step_um if division_um is None else division_um
    gap_step_um = max_step_um if gap_step_um is None else gap_step_um
    T = len(masks)
    props = [_frame_props(np.asarray(m), s) for m in masks]

    nxt: dict = {}      # (t, lab) -> (t+1, lab)
    mother: dict = {}   # daughter node -> mother node
    n_div = 0
    for t in range(T - 1):
        la, pa, va = props[t]
        lb, pb, vb = props[t + 1]
        if not len(la) or not len(lb):
            continue
        inter = _overlap(np.asarray(masks[t]), np.asarray(masks[t + 1]),
                         la, lb)
        c, d, inter = _link_cost(pa, pb, va, vb, inter, vox, cost,
                                 max_step_um, min_overlap, volume_weight)
        r, k = linear_sum_assignment(c)
        match = {i: j for i, j in zip(r, k) if c[i, j] < _BIG}
        if divisions:
            n_div += _divisions(t, la, lb, va, vb, d, inter, match, nxt,
                                mother, division_um, division_vol_tol)
        for i, j in match.items():
            nxt[(t, int(la[i]))] = (t + 1, int(lb[j]))

    # segments = chains of plain links
    prev = {b: a for a, b in nxt.items()}
    uf = UnionFind()
    seg_of = {}
    for t, (labs, _, _) in enumerate(props):
        for lab in labs.tolist():
            node = (t, lab)
            seg_of[node] = seg_of[prev[node]] if node in prev else node
            uf.find(seg_of[node])

    n_gap = 0
    if max_gap > 0:
        n_gap = _close_gaps(props, seg_of, nxt, mother, uf, max_gap,
                            gap_step_um)

    # track ids: one per union-find root, in order of first appearance
    tid, lut_frames = {}, []
    for t, (labs, _, _) in enumerate(props):
        lut = {}
        for lab in labs.tolist():
            root = uf.find(seg_of[(t, lab)])
            if root not in tid:
                tid[root] = len(tid) + 1
            lut[lab] = tid[root]
        lut_frames.append(lut)
    tracked = np.zeros(masks.shape, np.int32)
    for t, lut in enumerate(lut_frames):
        if lut:  # every label of the frame is in lut
            arr = np.zeros(max(lut) + 1, np.int32)
            arr[list(lut)] = list(lut.values())
            tracked[t] = arr[np.asarray(masks[t])]
    span: dict = {}
    for t, lut in enumerate(lut_frames):
        for v in lut.values():
            a, _ = span.get(v, (t, t))
            span[v] = (a, t)
    par = {}
    for dn, mn in mother.items():
        par[lut_frames[dn[0]][dn[1]]] = lut_frames[mn[0]][mn[1]]
    lin = pd.DataFrame([(k, a, b, par.get(k, 0))
                        for k, (a, b) in sorted(span.items())],
                       columns=["label", "t1", "t2", "parent"])
    log.info("LAP tracking: %d tracks, %d divisions, %d gaps closed",
             len(lin), n_div, n_gap)
    return lin, tracked


def _divisions(t, la, lb, va, vb, d, inter, match, nxt, mother,
               division_um, tol) -> int:
    """Find divisions t -> t+1 and return their number.

    Updates `match` (the mother's plain link is removed) and `mother`
    (daughter node -> mother node) in place.

    Parameters
    ----------
    t : int
        Frame of the mothers.
    la, lb : np.ndarray
        Label ids at t and t+1.
    va, vb : np.ndarray
        Volumes (um^3) at t and t+1.
    d : np.ndarray
        Centroid distances (um).
    inter : np.ndarray
        Intersection voxel counts.
    match : dict
        Row to column links from the assignment; modified in place.
    nxt : dict
        Plain links `(t, label)` to `(t+1, label)`.
    mother : dict
        Daughter node to mother node; modified in place.
    division_um : float
        Largest centroid distance mother to daughter, in um.
    tol : float
        Relative volume mismatch allowed.

    Returns
    -------
    int
        Number of divisions found.
    """
    matched_b = set(match.values())
    free_b = [j for j in range(len(lb)) if j not in matched_b]
    near = (d <= division_um) | (inter > 0)
    n = 0
    used = set()  # mothers already dividing
    cands = []
    # (a) mother matched to one daughter k, j is the sister
    for i, k in match.items():
        for j in free_b:
            if near[i, j] and near[i, k]:
                err = abs(vb[j] + vb[k] - va[i]) / va[i]
                if err <= tol:
                    cands.append((err + d[i, j] / max(division_um, 1e-9),
                                  i, k, j))
    # (b) unmatched mother, two new cells next to it
    free_a = [i for i in range(len(la)) if i not in match]
    for i in free_a:
        js = [j for j in free_b if near[i, j]]
        for x in range(len(js)):
            for y in range(x + 1, len(js)):
                j1, j2 = js[x], js[y]
                err = abs(vb[j1] + vb[j2] - va[i]) / va[i]
                if err <= tol:
                    cands.append((err + 1, i, j1, j2))
    taken = set()  # daughters already assigned in this frame
    for _, i, k, j in sorted(cands):
        if i in used or j in taken or k in taken:
            continue
        if match.get(i) != k and k in matched_b:  # (b): k must be free
            continue
        used.add(i)
        taken.update((j, k))
        mother[(t + 1, int(lb[k]))] = (t, int(la[i]))
        mother[(t + 1, int(lb[j]))] = (t, int(la[i]))
        match.pop(i, None)  # mother track ends: no plain link
        n += 1
    return n


def _close_gaps(props, seg_of, nxt, mother, uf, max_gap, step_um) -> int:
    """Join track ends to starts up to `max_gap` frames later.

    Merges the matched segments in the union-find `uf`.

    Parameters
    ----------
    props : list
        Per-frame `(labels, centroids, volumes)`.
    seg_of : dict
        Node `(t, label)` to the first node of its segment.
    nxt : dict
        Plain links `(t, label)` to `(t+1, label)`.
    mother : dict
        Daughter node to mother node.
    uf : UnionFind
        Segment groups; modified in place.
    max_gap : int
        Missing frames that may be bridged.
    step_um : float
        Largest displacement per frame, in um.

    Returns
    -------
    int
        Number of gaps closed.
    """
    pos = {}
    for t, (labs, p, _) in enumerate(props):
        for lab, q in zip(labs.tolist(), p):
            pos[(t, lab)] = q
    mothers = set(mother.values())
    ends = [n for n in seg_of if n not in nxt and n not in mothers]
    has_prev = set(nxt.values())
    starts = [n for n in seg_of if n not in has_prev and n not in mother
              and n[0] > 0]
    if not ends or not starts:
        return 0
    te = np.array([n[0] for n in ends])
    ts = np.array([n[0] for n in starts])
    dt = ts[None, :] - te[:, None]
    dist = cdist(np.array([pos[n] for n in ends]),
                 np.array([pos[n] for n in starts]))
    ok = (dt >= 2) & (dt <= max_gap + 1) & (dist <= step_um * dt)
    c = np.where(ok, dist + 1e-3 * dt, _BIG)
    r, k = linear_sum_assignment(c)
    n = 0
    for i, j in zip(r, k):
        if c[i, j] < _BIG:
            a, b = uf.find(seg_of[ends[i]]), uf.find(seg_of[starts[j]])
            if a != b:
                uf.union(a, b)
                n += 1
    return n
