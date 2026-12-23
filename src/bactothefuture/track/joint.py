"""Joint tracker: all links and divisions decided together.

`track_lap` links the cells one-to-one first and looks for divisions
afterwards, among the cells left over. In a biofilm where a third of the
cells divide between two frames, many links are wrong by then. Here, "this
cell goes on" and "this cell became these two" compete with each other, and
an integer linear program (ILP) finds the best combination of all of them.
No training, no images, no GPU, no extra package; 2D and 3D. The idea is the
one of `motile` (Funke lab); SciPy solves the program here.

Every hypothesis gets a cost: how surprising it is, compared with the other
cells of the same movie.

1. **Position**: the cell moves with its neighbours. For a division, it is
   the middle of the two daughters that counts.
2. **Volume**: grows by the same factor as the other cells, in a division
   for the sum of the two daughters.
3. **Shape**: length, width and direction stay the same. Two daughters are
   compared as if they were still one cell, so they have to lie end to
   end, along their mother.
4. **Division**: big cells divide, small ones do not, and the daughters
   are about equal.

What is normal is measured on the movie: first with rough values, then
again from the tracks found (`follow` times).

Cells that swim or glide on their own by more than their length between
two frames are the exception: `track_btrack` learns their speed.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .._utils import as_spacing, log
from .colony import colony_motion, local_motion, mask_shifts
from .lineage import lineage_from_masks

_TAILS = 4.0       # Student's t: rare large values are less surprising
_MISSED = 6.0      # cost of every frame where a cell was not seen
_SISTERS = 0.15    # usual log volume ratio of two daughters
# usual errors are never taken smaller than this: position and shape as a
# fraction of the cell length, volume as a log ratio
_LEAST_POS, _LEAST_VOL, _LEAST_SHAPE = 0.08, 0.15, 0.04
_BEST = 10         # links, and divisions, kept per cell
_BATCH = 3000      # hypotheses per ILP
# median of the sum of k squared normal values (chi-square)
_CHI2 = {1: 0.455, 2: 1.386, 3: 2.366, 6: 5.348}


def track_joint(masks: np.ndarray, voxel_um=1.0,
                 max_step_um: float | None = None, follow: int = 2,
                 divisions: bool = True, max_gap: int = 1,
                 end_cost: float = 10.0):
    """Track per-frame masks with an integer linear program.

    Links, divisions and missed frames are chosen together, so that the
    sum of their costs is the lowest possible for the whole movie. The
    costs are measured on the movie itself (see the notes). Runs on the
    CPU; the input masks are not modified.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels, unique per frame.
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0). The
        shapes need the right ratio between z and yx.
    max_step_um : float or None, optional
        Largest displacement between two frames, in um, relative to the
        neighbours (default None: 1.5 times the median cell length).
    follow : int, optional
        How many times the motion of the neighbours and the usual growth
        are measured again from the tracks, before a last run. 0 = only
        remove the drift of the whole colony (default 2).
    divisions : bool, optional
        Look for divisions (default True).
    max_gap : int, optional
        Missing frames that may be bridged (default 1).
    end_cost : float, optional
        Cost of a track that starts or ends without a division. Higher:
        fewer, longer tracks and more risky links. Lower: more tracks,
        with safer links (default 10).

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
        If the masks are not a movie of 2D or 3D labels, or a setting is
        negative.

    See Also
    --------
    track_lap : Simpler and faster.
    track_btrack : For cells that move straight ahead, fast.

    Notes
    -----
    All costs are in natural units (minus the logarithm of a likelihood):
    10 more means e^10 = 22000 times less likely. A link is only made when
    it costs less than one end plus one start (2 x `end_cost`), a division
    when it costs less than one end plus two starts.

    What happens between two frames depends on the other frames only
    through the usual motion and growth, and through missed frames. The ILP
    therefore falls apart into groups of cells, and long movies are solved
    in overlapping time windows. Each of these problems is solved to its
    optimum.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.track.joint import track_joint
    >>> imgs, masks, truth = bttf.synthetic_movie(
    ...     n_t=4, shape=(64, 64), n=1, growth=0.4, seed=0)
    >>> lineage, tracked = track_joint(masks)
    >>> lineage.values.tolist()
    [[1, 0, 2, 0], [2, 3, 3, 1], [3, 3, 3, 1]]
    """
    masks = np.asarray(masks)
    if masks.ndim not in (3, 4) or masks.dtype.kind not in "iu":
        raise ValueError("masks must be TYX or TZYX integer labels, got "
                         f"{masks.dtype} with {masks.ndim} axes")
    if max_step_um is not None and max_step_um <= 0:
        raise ValueError("max_step_um must be positive")
    if follow < 0 or max_gap < 0 or end_cost <= 0:
        raise ValueError("follow and max_gap must be 0 or more, and "
                         "end_cost positive")
    step = as_spacing(voxel_um, masks.ndim - 1)
    cells = _cells(masks, step)
    if not len(cells["t"]):
        return lineage_from_masks(masks), np.zeros(masks.shape, np.int32)
    size = float(np.median(cells["length"]))
    reach = 1.5 * size if max_step_um is None else max_step_um
    shift = _first_motion(masks, cells, step, follow)
    model = _first_model(len(masks), size)
    for k in range(follow + 1):
        # missed frames only matter for the final tracks
        gap = max_gap if k == follow else 0
        links, splits = _hypotheses(cells, shift, model, reach, size,
                                    divisions, gap, end_cost)
        links, splits = _solve(cells, links, splits, gap)
        if k < follow:
            shift, model = _measure(cells, links, splits, model, size)
    lin, tracked = _output(masks, cells, links, splits)
    n_gap = int((cells["t"][links["j"]] - cells["t"][links["i"]] > 1).sum())
    log.info("joint tracking: %d tracks, %d divisions, %d gaps closed",
             len(lin), len(splits["cost"]), n_gap)
    return lin, tracked


def _root(cov: np.ndarray) -> np.ndarray:
    """Return the square root of a stack of covariance matrices.

    Parameters
    ----------
    cov : np.ndarray
        Symmetric matrices, shape (n, nd, nd).

    Returns
    -------
    np.ndarray
        Symmetric matrices of the same shape.
    """
    w, v = np.linalg.eigh(cov)
    w = np.sqrt(np.clip(w, 0, None))
    return np.einsum("nij,nj,nkj->nik", v, w, v)


def _cells(masks: np.ndarray, step: np.ndarray) -> dict:
    """Measure all cells of a movie.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels.
    step : np.ndarray
        Voxel size per axis, in um.

    Returns
    -------
    dict of np.ndarray
        One entry per cell, frame after frame: `t`, `id` (label), `pos`
        (centroid, um), `vol` (um^3), `cov` (spread of its voxels, um^2),
        `root` (square root of `cov`: how large the cell is in every
        direction), `axis` (unit vector along the cell), `spread` (along
        the axis, um) and `length` (um).
    """
    nd = len(step)
    parts = []
    for t, m in enumerate(masks):
        at = np.nonzero(m)
        ids, k = np.unique(m[at], return_inverse=True)
        n = np.bincount(k, minlength=len(ids)).astype(float)
        pos, cov = np.zeros((len(ids), nd)), np.zeros((len(ids), nd, nd))
        d = []
        for i in range(nd):
            x = at[i] * step[i]
            pos[:, i] = np.bincount(k, x, len(ids)) / n
            d.append(x - pos[k, i])
            for j in range(i + 1):
                cov[:, i, j] = np.bincount(k, d[i] * d[j], len(ids)) / n
                cov[:, j, i] = cov[:, i, j]
        parts.append(dict(t=np.full(len(ids), t), id=ids, pos=pos, cov=cov,
                          vol=n * float(np.prod(step))))
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out["cov"] += np.diag(step ** 2 / 12)  # a voxel is not a point
    var, vec = np.linalg.eigh(out["cov"])
    out.update(root=_root(out["cov"]), axis=vec[:, :, -1],
               spread=np.sqrt(var[:, -1]), length=np.sqrt(12 * var[:, -1]))
    return out


def _first_motion(masks, cells, step, follow) -> np.ndarray:
    """Predict the motion of every cell before anything is tracked.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels.
    cells : dict of np.ndarray
        All cells (`_cells`).
    step : np.ndarray
        Voxel size per axis, in um.
    follow : int
        0 = only the drift of the colony, else also the neighbours.

    Returns
    -------
    np.ndarray
        Displacement of every cell to the next frame, in um.
    """
    nd, t = len(step), cells["t"]
    if not follow:
        drift = np.pad(mask_shifts(masks), ((0, 0), (nd - 2, 0)))
        return drift[t] * step
    out = np.zeros_like(cells["pos"])
    for k, motion in enumerate(colony_motion(masks)):
        pos, moved = (np.reshape(motion[x], (-1, 3))[:, 3 - nd:] * step
                      for x in ("pos", "step"))
        drift = np.pad(motion["drift"], (1, 0))[3 - nd:] * step
        out[t == k] = _follow(cells["pos"][t == k], pos, moved) + drift
    return out


def _follow(at: np.ndarray, pos: np.ndarray, step: np.ndarray):
    """Predict the displacement of cells from the cells linked so far.

    Parameters
    ----------
    at : np.ndarray
        Positions of the cells, in um.
    pos, step : np.ndarray
        Positions and displacements of the linked cells, in um.

    Returns
    -------
    np.ndarray
        The displacement of the neighbours (`local_motion`); or, when it
        says no more than the usual displacement (loose cells that move on
        their own), the median of all cells.
    """
    if not len(pos) or not len(at):
        return np.zeros_like(at)
    usual = np.median(step, 0)
    near = np.linalg.norm(step - local_motion(pos, pos, step), axis=1)
    alone = np.linalg.norm(step - usual, axis=1)
    if np.median(near) < 0.9 * np.median(alone):
        return local_motion(at, pos, step)
    return np.tile(usual, (len(at), 1))


def _first_model(n_t: int, size: float) -> dict:
    """Return what is normal for a cell, before it can be measured.

    Parameters
    ----------
    n_t : int
        Number of frames.
    size : float
        Median cell length, in um.

    Returns
    -------
    dict
        `growth` per frame (log volume ratio); for `link` and `split`, the
        usual error of the position (um), of the volume (log ratio) and of
        the shape (um); `divide`, two numbers (a, b): the odds that a cell
        divides are exp(a + b log(volume)).
    """
    return dict(growth=np.full(n_t, 0.1),
                link=np.array([0.15 * size, 0.15, 0.08 * size]),
                split=np.array([0.2 * size, 0.2, 0.12 * size]),
                divide=(-1.5, 0.0))


def _surprise(err2: np.ndarray, usual: float, k: int) -> np.ndarray:
    """Return the cost of a deviation (minus log likelihood, 0 at best).

    Parameters
    ----------
    err2 : np.ndarray
        Squared deviations.
    usual : float
        Usual deviation.
    k : int
        How many independent numbers `err2` is the sum of.

    Returns
    -------
    np.ndarray
        Costs: Student's t distribution with `_TAILS` degrees of freedom.
    """
    return (_TAILS + k) / 2 * np.log1p(err2 / (_TAILS * usual ** 2))


def _cost(err2: np.ndarray, usual: np.ndarray, nd: int) -> np.ndarray:
    """Return the cost of the position, volume and shape errors.

    Parameters
    ----------
    err2 : np.ndarray
        Squared errors, shape (n, 3).
    usual : np.ndarray
        The three usual errors.
    nd : int
        Number of spatial axes.

    Returns
    -------
    np.ndarray
        Costs, shape (n,).
    """
    k = (nd, 1, nd * (nd + 1) // 2)
    return sum(_surprise(err2[:, x], usual[x], k[x]) for x in range(3))


def _join(cells: dict, j: np.ndarray, k: np.ndarray) -> tuple:
    """Take pairs of cells as one cell.

    Parameters
    ----------
    cells : dict of np.ndarray
        All cells (`_cells`).
    j, k : np.ndarray
        The two cells of every pair.

    Returns
    -------
    tuple of np.ndarray
        `pos`, `vol` and `cov` of the pairs.
    """
    vol = cells["vol"][j] + cells["vol"][k]
    p = (cells["vol"][j] / vol)[:, None]
    d = cells["pos"][j] - cells["pos"][k]
    pos = cells["pos"][k] + p * d
    p = p[:, :, None]
    cov = (p * cells["cov"][j] + (1 - p) * cells["cov"][k]
           + p * (1 - p) * d[:, :, None] * d[:, None])
    return pos, vol, cov


def _grown(cells: dict, i: np.ndarray, growth: float) -> np.ndarray:
    """Return the shape that cells should have after growing in length.

    Parameters
    ----------
    cells : dict of np.ndarray
        All cells (`_cells`).
    i : np.ndarray
        Which cells.
    growth : float
        Log volume ratio.

    Returns
    -------
    np.ndarray
        `root` matrices, longer along the axis of the cell.
    """
    more = cells["spread"][i] * np.expm1(growth)
    axis = cells["axis"][i]
    return (cells["root"][i]
            + more[:, None, None] * axis[:, :, None] * axis[:, None])


def _near(points: np.ndarray, at: np.ndarray, reach: float) -> tuple:
    """Find all points within reach of some positions.

    Parameters
    ----------
    points, at : np.ndarray
        Points and positions, shape (n, nd).
    reach : float
        Largest distance.

    Returns
    -------
    tuple of np.ndarray
        Index of the position and of the point, one entry per pair.
    """
    if not len(points) or not len(at):
        return np.zeros(0, int), np.zeros(0, int)
    pairs = cKDTree(at).sparse_distance_matrix(
        cKDTree(points), reach, output_type="ndarray")
    return pairs["i"], pairs["j"]


def _hypotheses(cells, shift, model, reach, size, divisions, max_gap,
                end_cost) -> tuple:
    """List all links and divisions worth considering, with their cost.

    Costs are relative to not linking the cells at all, so only negative
    ones are kept.

    Parameters
    ----------
    cells : dict of np.ndarray
        All cells (`_cells`).
    shift : np.ndarray
        Predicted displacement of every cell, in um.
    model : dict
        What is normal for a cell (`_first_model`).
    reach : float
        Largest distance to the predicted place, in um.
    size : float
        Median cell length, in um.
    divisions : bool
        Look for divisions.
    max_gap : int
        Missing frames that may be bridged.
    end_cost : float
        Cost of a track start or end.

    Returns
    -------
    links, splits : dict of np.ndarray
        `i` (cell, or mother), `j` (the same cell later, or a daughter),
        for divisions `k` (the other daughter), `err2` (squared errors of
        position, volume and shape) and `cost`.
    """
    pos, vol = cells["pos"], cells["vol"]
    nd, n_t = pos.shape[1], len(model["growth"])
    frames = [np.flatnonzero(cells["t"] == t) for t in range(n_t)]
    a, b = model["divide"]
    odds = np.clip(a + b * np.log(vol), -5, 5)
    stay, divide = np.logaddexp(0, odds), np.logaddexp(0, -odds)
    links, splits = [], []
    for t, now in enumerate(frames):
        at, growth = pos[now] + shift[now], model["growth"][t]
        for later in frames[t + 1:t + 2 + max_gap]:
            gap = cells["t"][later[0]] - t - 1 if len(later) else 0
            p, q = _near(pos[later], at, reach * (gap + 1) ** 0.5)
            i, j = now[p], later[q]
            err2 = np.stack([
                ((pos[j] - at[p]) ** 2).sum(1),
                (np.log(vol[j] / vol[i]) - growth) ** 2,
                ((cells["root"][j] - _grown(cells, i, growth)) ** 2
                 ).sum((1, 2))], 1) / (gap + 1)
            cost = (_cost(err2, model["link"], nd) + _MISSED * gap
                    + stay[i] * divisions - 2 * end_cost)
            ok = _best(i, cost)
            links.append(dict(i=i[ok], j=j[ok], err2=err2[ok],
                              cost=cost[ok]))
            if divisions and later is frames[t + 1] and len(later) > 1:
                splits.append(_splits(cells, now, later, at, growth, model,
                                      reach, size, divide, end_cost))
            if len(later) and len(at):  # not seen: went on with the others
                next_to = later[cKDTree(pos[later]).query(at)[1]]
                at = at + shift[next_to]
                growth = growth + model["growth"][t + gap + 1]
    none = np.zeros(0, int)
    none = dict(i=none, j=none, k=none, err2=np.zeros((0, 3)),
                cost=np.zeros(0))
    return ({x: np.concatenate([none[x], *(p[x] for p in links)])
             for x in ("i", "j", "err2", "cost")},
            {x: np.concatenate([none[x], *(p[x] for p in splits)])
             for x in none})


def _best(i: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Return the `_BEST` hypotheses of every cell, with a cost below 0.

    Parameters
    ----------
    i : np.ndarray
        Cell of every hypothesis.
    cost : np.ndarray
        Cost of every hypothesis.

    Returns
    -------
    np.ndarray
        Indices.
    """
    order = np.lexsort((cost, i))
    rank = np.arange(len(i)) - np.searchsorted(i[order], i[order])
    return order[(rank < _BEST) & (cost[order] < 0)]


def _splits(cells, now, later, at, growth, model, reach, size, divide,
            end_cost) -> dict:
    """List the possible divisions between two frames.

    Parameters
    ----------
    cells : dict of np.ndarray
        All cells (`_cells`).
    now, later : np.ndarray
        The cells of the two frames.
    at : np.ndarray
        Predicted positions of the cells `now`, in um.
    growth : float
        Usual log volume ratio between the two frames.
    model : dict
        What is normal for a cell (`_first_model`).
    reach : float
        Largest distance to the predicted place, in um.
    size : float
        Median cell length, in um: the centres of two sisters are not
        further apart than 1.5 times this.
    divide : np.ndarray
        Cost of dividing, for every cell.
    end_cost : float
        Cost of a track start or end.

    Returns
    -------
    dict of np.ndarray
        See `_hypotheses`.
    """
    nd = at.shape[1]
    pair = cKDTree(cells["pos"][later]).query_pairs(1.5 * size,
                                                    output_type="ndarray")
    j, k = later[pair[:, 0]], later[pair[:, 1]]
    unequal = _surprise(np.log(cells["vol"][j] / cells["vol"][k]) ** 2,
                        _SISTERS, 1)
    pos, vol, cov = _join(cells, j, k)
    root = _root(cov)
    q, p = _near(at, pos, reach)
    # the volumes first: most triplets fail there, and shapes take longer
    v2 = (np.log(vol[q] / cells["vol"][now[p]]) - growth) ** 2
    rest = unequal[q] + divide[now[p]] - 3 * end_cost
    ok = _surprise(v2, model["split"][1], 1) + rest < 0
    q, p, v2, rest = q[ok], p[ok], v2[ok], rest[ok]
    i = now[p]
    err2 = np.stack([((pos[q] - at[p]) ** 2).sum(1), v2,
                     ((root[q] - _grown(cells, i, growth)) ** 2
                      ).sum((1, 2))], 1)
    cost = _cost(err2, model["split"], nd) + rest
    ok = _best(i, cost)
    return dict(i=i[ok], j=j[q[ok]], k=k[q[ok]], err2=err2[ok],
                cost=cost[ok])


def _solve(cells: dict, links: dict, splits: dict, max_gap: int) -> tuple:
    """Choose the links and divisions with the lowest total cost.

    Every cell has at most one past (a link or a mother) and one future (a
    link or two daughters). Only gaps connect one pair of frames with the
    next: long movies are solved in overlapping time windows, and of every
    window the last frames, which could change, are solved again.

    Parameters
    ----------
    cells : dict of np.ndarray
        All cells (`_cells`).
    links, splits : dict of np.ndarray
        Hypotheses (`_hypotheses`).
    max_gap : int
        Missing frames that may be bridged.

    Returns
    -------
    links, splits : dict of np.ndarray
        The chosen ones.
    """
    n, n1, n2 = len(cells["t"]), len(links["i"]), len(splits["i"])
    # the future of cell c is slot c, its past is slot n + c; divisions
    # use three slots, links two (the last one twice)
    slots = np.concatenate([
        np.stack([links["i"], n + links["j"], n + links["j"]], 1),
        np.stack([splits["i"], n + splits["j"], n + splits["k"]], 1)])
    cost = np.r_[links["cost"], splits["cost"]]
    t = cells["t"][slots[:, 0]]
    total = np.r_[0, np.cumsum(np.bincount(t, minlength=1))]
    n_t, overlap = len(total) - 1, max_gap + 1 if max_gap else 0
    chosen, used = np.zeros(n1 + n2, bool), np.zeros(2 * n, bool)
    a = 0
    while a < n_t:
        b = np.searchsorted(total, total[a] + _BATCH)
        b = min(max(b, a + 2 * overlap, a + 1), n_t)
        some = np.flatnonzero((t >= a) & (t < b)
                              & ~used[slots].any(axis=1))
        some = some[_window(slots[some], cost[some], 2 * n)]
        a = b if b == n_t else b - overlap
        some = some[t[some] < a]
        chosen[some] = True
        used[slots[some]] = True
    return ({k: v[chosen[:n1]] for k, v in links.items()},
            {k: v[chosen[n1:]] for k, v in splits.items()})


def _window(slots: np.ndarray, cost: np.ndarray, n: int) -> np.ndarray:
    """Choose the best hypotheses of one time window.

    Hypotheses that share no cell do not influence each other: every group
    of them is a problem of its own.

    Parameters
    ----------
    slots : np.ndarray
        The slots (past or future of a cell) every hypothesis uses, shape
        (m, 3).
    cost : np.ndarray
        Cost of every hypothesis.
    n : int
        Number of slots.

    Returns
    -------
    np.ndarray
        Indices of the chosen hypotheses.
    """
    m = len(cost)
    if not m:
        return np.zeros(0, int)
    graph = sparse.coo_array(
        (np.ones(3 * m), (np.repeat(np.arange(m), 3), m + slots.ravel())),
        (m + n, m + n))
    group = connected_components(graph, directed=False)[1][:m]
    chosen = np.ones(m, bool)  # alone in its group: worth it
    rest = np.flatnonzero(np.bincount(group)[group] > 1)
    rest = rest[np.argsort(group[rest], kind="stable")]
    # whole groups, about `_BATCH` hypotheses at a time
    ends = np.flatnonzero(np.diff(group[rest], append=-1)) + 1
    start = 0
    while start < len(rest):
        end = ends[np.searchsorted(ends, min(start + _BATCH, len(rest)))]
        some = rest[start:end]
        chosen[some] = _ilp(slots[some], cost[some])
        start = end
    return np.flatnonzero(chosen)


def _ilp(slots: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Choose hypotheses so that no slot is used twice, at the lowest cost.

    Parameters
    ----------
    slots : np.ndarray
        The slots (past or future of a cell) every hypothesis uses, shape
        (m, 3).
    cost : np.ndarray
        Cost of every hypothesis.

    Returns
    -------
    np.ndarray
        True for the chosen hypotheses.
    """
    m = len(cost)
    rows = np.unique(slots, return_inverse=True)[1].reshape(-1)
    uses = sparse.csr_array(
        (np.ones(3 * m), (rows, np.repeat(np.arange(m), 3))))
    uses.data[:] = 1  # links name their last slot twice
    best = milp(cost, integrality=np.ones(m), bounds=Bounds(0, 1),
                constraints=LinearConstraint(uses, ub=1))
    if best.x is None:
        raise RuntimeError(f"the tracking problem has no solution: "
                           f"{best.message}")
    return best.x > 0.5


def _measure(cells, links, splits, model, size) -> tuple:
    """Measure the motion and what is normal, from the tracks found.

    Parameters
    ----------
    cells : dict of np.ndarray
        All cells (`_cells`).
    links, splits : dict of np.ndarray
        The chosen hypotheses.
    model : dict
        What was taken as normal so far (`_first_model`).
    size : float
        Median cell length, in um.

    Returns
    -------
    shift : np.ndarray
        Displacement of every cell to the next frame, in um.
    model : dict
        See `_first_model`.
    """
    pos, vol, t = cells["pos"], cells["vol"], cells["t"]
    nd = pos.shape[1]
    new = {k: v for k, v in model.items()}
    near = t[links["j"]] == t[links["i"]] + 1
    i, j = links["i"][near], links["j"][near]
    mother = splits["i"]
    who = np.r_[i, mother]
    step = np.r_[pos[j], _join(cells, splits["j"], splits["k"])[0]]
    step = step - pos[who]
    grew = np.log(vol[j] / vol[i])
    shift = np.zeros_like(pos)
    new["growth"] = np.zeros(len(model["growth"]))
    for k in range(len(new["growth"])):
        at = t[who] == k
        shift[t == k] = _follow(pos[t == k], pos[who[at]], step[at])
        at = t[i] == k
        if len(grew):
            new["growth"][k] = np.median(grew[at] if at.sum() >= 10
                                         else grew)
    # usual errors; not below what segmentation alone brings
    least = np.array([_LEAST_POS * size, _LEAST_VOL, _LEAST_SHAPE * size])
    chi2 = np.array([_CHI2[k] for k in (nd, 1, nd * (nd + 1) // 2)])
    if len(i) >= 10:
        new["link"] = np.maximum(
            np.sqrt(np.median(links["err2"][near], 0) / chi2), least)
    new["split"] = 1.3 * new["link"]
    if len(mother) >= 10:
        new["split"] = np.maximum(
            np.sqrt(np.median(splits["err2"], 0) / chi2), new["link"])
    # odds of dividing, from the volumes of cells that did or did not
    if len(mother) >= 5 and len(i) >= 5:
        yes, no = np.log(vol[mother]), np.log(vol[i])
        m1, m0 = np.median(yes), np.median(no)
        both = np.r_[yes - m1, no - m0]
        slope = max(m1 - m0, 0) / max(both.var(), 1e-3)
        new["divide"] = (np.log(len(yes) / len(no))
                         - slope * (m1 + m0) / 2, slope)
    return shift, new


def _output(masks, cells, links, splits) -> tuple:
    """Turn the chosen links and divisions into tracks.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels.
    cells : dict of np.ndarray
        All cells (`_cells`).
    links, splits : dict of np.ndarray
        The chosen hypotheses.

    Returns
    -------
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    tracked : np.ndarray
        T(Z)YX int32 masks labelled by track id.
    """
    first = np.arange(len(cells["t"]))  # first cell of the track
    order = np.argsort(links["j"])  # frame after frame
    for i, j in zip(links["i"][order], links["j"][order]):
        first[j] = first[i]
    track = np.unique(first, return_inverse=True)[1] + 1
    tracked = np.zeros(masks.shape, np.int32)
    for t, m in enumerate(masks):
        at = cells["t"] == t
        ids = np.r_[0, cells["id"][at]]  # sorted; 0 is the background
        tracked[t] = np.r_[0, track[at]][np.searchsorted(ids, m)]
    mothers = {int(track[d]): int(track[m]) for x in "jk"
               for m, d in zip(splits["i"], splits[x])}
    return lineage_from_masks(tracked, mothers), tracked
