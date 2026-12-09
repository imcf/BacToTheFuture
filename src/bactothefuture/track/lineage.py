"""Lineages: family trees, cleaning implausible divisions, gap closing.

A lineage is a DataFrame with one row per track: `label` (track id),
`t1` / `t2` (first / last frame) and `parent` (mother track id, 0 if
none), as in the Cell Tracking Challenge `res_track.txt`.

| function | purpose |
| --- | --- |
| `lineage_from_masks` | Build a lineage from track-labelled masks |
| `children`, `ancestors`, `descendants` | Walk the family tree |
| `add_generations` | Add generation and founder columns |
| `to_networkx` | Lineage as a directed graph |
| `filter_tracks` | Drop short tracks |
| `validate_lineage` | List consistency problems |
| `split_at_divisions` | Convert "mother keeps her id" lineages |
| `clean_tracks` | Remove implausible divisions, close gaps |

Examples
--------
>>> import pandas as pd
>>> import bactothefuture as bttf
>>> lin = pd.DataFrame({"label": [1, 2, 3], "t1": [0, 3, 3],
...                     "t2": [2, 5, 5], "parent": [0, 1, 1]})
>>> bttf.validate_lineage(lin)
[]
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .._utils import UnionFind, relabel_lut


def lineage_from_masks(masks: np.ndarray, parents: dict | None = None):
    """Build a lineage from track-labelled masks.

    The first and last frame in which each label appears give `t1` and
    `t2`. Divisions cannot be read from the masks: pass them as `parents`.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX masks, one id per cell over time.
    parents : dict or None, optional
        Daughter id to mother id for divisions (default None, no
        division).

    Returns
    -------
    pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent` (0 if none).

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.track import lineage_from_masks
    >>> m = np.zeros((3, 4, 4), int)
    >>> m[0:2, 0, 0], m[1:3, 2, 2] = 1, 2
    >>> lineage_from_masks(m, {2: 1}).values.tolist()
    [[1, 0, 1, 0], [2, 1, 2, 1]]
    """
    span = {}
    for t, m in enumerate(masks):
        m = np.asarray(m)
        for lab in np.unique(m[m > 0]).tolist():
            span[lab] = (span.get(lab, (t, t))[0], t)
    parents = parents or {}
    return pd.DataFrame([(k, a, b, parents.get(k, 0))
                         for k, (a, b) in sorted(span.items())],
                        columns=["label", "t1", "t2", "parent"])


def children(lineage: pd.DataFrame) -> dict[int, list[int]]:
    """Map every mother track id to the list of its daughter ids.

    Parameters
    ----------
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.

    Returns
    -------
    dict of int to list of int
        Daughter ids of each track that divides.

    Examples
    --------
    >>> import pandas as pd
    >>> lin = pd.DataFrame({"label": [1, 2, 3], "t1": [0, 3, 3],
    ...                     "t2": [2, 5, 5], "parent": [0, 1, 1]})
    >>> from bactothefuture.track import children
    >>> children(lin)
    {1: [2, 3]}
    """
    out: dict[int, list[int]] = {}
    for r in lineage.itertuples():
        if r.parent > 0:
            out.setdefault(int(r.parent), []).append(int(r.label))
    return out


def ancestors(lineage: pd.DataFrame, track_id: int) -> list[int]:
    """List the mother, grandmother, ... of a track, closest first.

    Parameters
    ----------
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    track_id : int
        Track whose ancestors are listed.

    Returns
    -------
    list of int
        Ancestor ids; empty for a founder.

    Examples
    --------
    >>> import pandas as pd
    >>> lin = pd.DataFrame({"label": [1, 2, 3], "t1": [0, 3, 3],
    ...                     "t2": [2, 5, 5], "parent": [0, 1, 1]})
    >>> from bactothefuture.track import ancestors
    >>> ancestors(lin, 2)
    [1]
    """
    par = dict(zip(lineage.label.astype(int), lineage.parent.astype(int)))
    out, p = [], par.get(track_id, 0)
    while p and p not in out:
        out.append(p)
        p = par.get(p, 0)
    return out


def descendants(lineage: pd.DataFrame, track_id: int) -> list[int]:
    """List all daughters, granddaughters, ... of a track.

    Parameters
    ----------
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    track_id : int
        Track whose descendants are listed.

    Returns
    -------
    list of int
        Descendant ids; empty when the track never divides.

    Examples
    --------
    >>> import pandas as pd
    >>> lin = pd.DataFrame({"label": [1, 2, 3], "t1": [0, 3, 3],
    ...                     "t2": [2, 5, 5], "parent": [0, 1, 1]})
    >>> from bactothefuture.track import descendants
    >>> descendants(lin, 1)
    [2, 3]
    """
    kids = children(lineage)
    out, todo = [], [track_id]
    while todo:
        for c in kids.get(todo.pop(), []):
            if c not in out:
                out.append(c)
                todo.append(c)
    return out


def add_generations(lineage: pd.DataFrame) -> pd.DataFrame:
    """Add `generation` and `root` columns to a lineage.

    `generation` counts the ancestors of a track (0 = no mother) and
    `root` is the id of its founder. The input is not modified.

    Parameters
    ----------
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.

    Returns
    -------
    pd.DataFrame
        Copy of `lineage` with the extra columns `generation` and `root`.

    Examples
    --------
    >>> import pandas as pd
    >>> import bactothefuture as bttf
    >>> lin = pd.DataFrame({"label": [1, 2, 3], "t1": [0, 3, 3],
    ...                     "t2": [2, 5, 5], "parent": [0, 1, 1]})
    >>> bttf.add_generations(lin).generation.tolist()
    [0, 1, 1]
    """
    lin = lineage.copy()
    par = dict(zip(lin.label.astype(int), lin.parent.astype(int)))
    gen, root = [], []
    for lab in lin.label.astype(int):
        chain = [lab] + [a for a in ancestors(lin, lab) if a in par]
        gen.append(len(chain) - 1)
        root.append(chain[-1])
    lin["generation"] = gen
    lin["root"] = root
    return lin


def to_networkx(lineage: pd.DataFrame):
    """Build the directed lineage graph, mother to daughter.

    Requires `networkx`. Track ids are the nodes, with `t1` and `t2` as
    node attributes.

    Parameters
    ----------
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.

    Returns
    -------
    networkx.DiGraph
        One node per track, one edge per mother to daughter link.

    Examples
    --------
    >>> import pandas as pd
    >>> lin = pd.DataFrame({"label": [1, 2, 3], "t1": [0, 3, 3],
    ...                     "t2": [2, 5, 5], "parent": [0, 1, 1]})
    >>> from bactothefuture.track import to_networkx
    >>> sorted(to_networkx(lin).edges)
    [(1, 2), (1, 3)]
    """
    import networkx as nx

    g = nx.DiGraph()
    for r in lineage.itertuples():
        g.add_node(int(r.label), t1=int(r.t1), t2=int(r.t2))
        if r.parent > 0:
            g.add_edge(int(r.parent), int(r.label))
    return g


def filter_tracks(tracked: np.ndarray, lineage: pd.DataFrame,
                  min_length: int = 1, keep_families: bool = True):
    """Remove short tracks (and their pixels) from masks and lineage.

    A dropped track's descendants are reattached to their closest kept
    ancestor. The input masks are not modified.

    Parameters
    ----------
    tracked : np.ndarray
        T(Z)YX track-labelled masks.
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    min_length : int, optional
        Shortest track kept, in frames (default 1).
    keep_families : bool, optional
        Keep short tracks that have a mother or daughters, e.g. a cell
        that divides quickly (default True).

    Returns
    -------
    tracked : np.ndarray
        Filtered copy of the masks.
    lineage : pd.DataFrame
        Filtered lineage with a fresh index.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from bactothefuture.track import filter_tracks
    >>> m = np.zeros((3, 4, 4), int)
    >>> m[:, 0, 0], m[0, 2, 2] = 1, 2
    >>> lin = pd.DataFrame({"label": [1, 2], "t1": [0, 0],
    ...                     "t2": [2, 0], "parent": [0, 0]})
    >>> out, lin2 = filter_tracks(m, lin, min_length=2)
    >>> lin2.label.tolist(), int(out.max())
    ([1], 1)
    """
    n = lineage.t2 - lineage.t1 + 1
    keep = n >= min_length
    if keep_families:
        kids = children(lineage)
        keep |= (lineage.parent > 0) | lineage.label.isin(kids)
    drop = set(lineage.label[~keep].astype(int))
    lin = lineage[keep].copy()
    # a dropped mother: reattach to the closest kept ancestor
    lin["parent"] = [next((a for a in ancestors(lineage, int(i))
                           if a not in drop), 0)
                     for i in lin.label]
    out = relabel_lut(tracked, {d: 0 for d in drop})
    return out, lin.reset_index(drop=True)


def validate_lineage(lineage: pd.DataFrame,
                     tracked: np.ndarray | None = None) -> list[str]:
    """List the consistency problems of a lineage (empty list = valid).

    Checks: unique labels, t1 <= t2, every parent exists and ends before
    its daughter starts, no cell is its own ancestor, and (with
    `tracked`) every track is present in the masks exactly from t1 to
    t2 (gaps allowed inside).

    Parameters
    ----------
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    tracked : np.ndarray or None, optional
        T(Z)YX masks labelled by track id (default None, masks not
        checked).

    Returns
    -------
    list of str
        Human-readable problems; empty when the lineage is valid.

    Examples
    --------
    >>> import pandas as pd
    >>> import bactothefuture as bttf
    >>> lin = pd.DataFrame({"label": [1, 2], "t1": [0, 1],
    ...                     "t2": [2, 3], "parent": [0, 1]})
    >>> bttf.validate_lineage(lin)
    ['track 2: starts at 1 before parent 1 ends (2)']
    """
    out = []
    lin = lineage.set_index("label")
    dup = lin.index.duplicated()
    if dup.any():
        out.append(f"duplicated labels {list(lin.index[dup])}")
        lin = lin[~dup]
    for lab, r in lin.iterrows():
        if r.t1 > r.t2:
            out.append(f"track {lab}: t1 {r.t1} > t2 {r.t2}")
        p = int(r.parent)
        if p == 0:
            continue
        if p not in lin.index:
            out.append(f"track {lab}: parent {p} missing")
        elif lin.at[p, "t2"] >= r.t1:
            out.append(f"track {lab}: starts at {r.t1} before parent {p} "
                       f"ends ({lin.at[p, 't2']})")
        if lab in ancestors(lineage, int(lab)):
            out.append(f"track {lab}: is its own ancestor")
    if tracked is not None:
        span = lineage_from_masks(tracked).set_index("label")
        for lab in set(span.index) - set(lin.index):
            out.append(f"label {lab} in masks but not in lineage")
        for lab in set(lin.index) - set(span.index):
            out.append(f"track {lab} in lineage but not in masks")
        for lab in set(span.index) & set(lin.index):
            if (span.at[lab, "t1"], span.at[lab, "t2"]) != (
                    lin.at[lab, "t1"], lin.at[lab, "t2"]):
                out.append(f"track {lab}: masks span {span.at[lab, 't1']}-"
                           f"{span.at[lab, 't2']}, lineage says "
                           f"{lin.at[lab, 't1']}-{lin.at[lab, 't2']}")
    return out


def split_at_divisions(tracked: np.ndarray, births) -> tuple:
    """Convert "mother keeps her id" lineages to the CTC convention.

    Some trackers (DeLTA, many mother-machine tools) let the mother keep
    her id after a division and give only the new cell a new id. In the
    Cell Tracking Challenge convention used here the mother's track ends
    and *both* daughters start new tracks. This relabels the mother's
    pixels from the division frame on with a fresh id.

    Parameters
    ----------
    tracked : np.ndarray
        T(Z)YX masks labelled by cell id.
    births : iterable of tuple
        `(daughter_id, mother_id, frame)` per division, where `frame` is
        the first frame of the daughter.

    Returns
    -------
    tracked : np.ndarray
        Relabelled copy of the masks (int32).
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.track import split_at_divisions
    >>> m = np.zeros((3, 4, 4), int)
    >>> m[:, 0, 0] = 1                 # mother, keeps id 1
    >>> m[1:, 3, 3] = 2                # new cell from frame 1
    >>> out, lin = split_at_divisions(m, [(2, 1, 1)])
    >>> lin.values.tolist()
    [[1, 0, 0, 0], [2, 1, 2, 1], [3, 1, 2, 1]]
    """
    out = np.asarray(tracked).astype(np.int32, copy=True)
    nxt = int(out.max(initial=0)) + 1
    current: dict[int, int] = {}   # original mother id -> id in use now
    parent: dict[int, int] = {}
    for d, m, f in sorted(births, key=lambda b: b[2]):
        m_now = current.get(m, m)
        cont = nxt  # the mother's continuation becomes a new daughter
        nxt += 1
        later = out[f:]
        later[later == m_now] = cont
        parent[int(d)] = m_now
        parent[cont] = m_now
        current[m] = cont
    return out, lineage_from_masks(out, parent)


def _gap_matches(pe: np.ndarray, te: np.ndarray, ps: np.ndarray,
                 ts: np.ndarray, max_gap: int, max_step_um: float,
                 size_ratio: tuple | None = None,
                 max_exact: int = 4_000_000) -> list:
    """Link track ends one-to-one to later track starts.

    Only feasible pairs are built (1 <= dt <= max_gap + 1, distance
    <= max_step_um * dt, optional size ratio), found with a KD-tree over
    (z, y, x, scaled t); each connected component of candidates is then
    solved exactly (greedily above `max_exact`). Avoids the dense ends x
    starts matrix (116 GiB for ~1e5 tracks).

    Parameters
    ----------
    pe : np.ndarray
        (N, 3) positions of the track ends, in um.
    te : np.ndarray
        Frame index of each end.
    ps : np.ndarray
        (M, 3) positions of the track starts, in um.
    ts : np.ndarray
        Frame index of each start.
    max_gap : int
        Missing frames that may be bridged.
    max_step_um : float
        Largest displacement per frame, in um.
    size_ratio : tuple or None, optional
        `(end sizes, start sizes, max ratio)` (default None, no size
        check).
    max_exact : int, optional
        Largest component (ends x starts) solved exactly; bigger ones are
        linked cheapest first (default 4,000,000).

    Returns
    -------
    list of tuple
        `(end index, start index)` pairs.
    """
    r = max_step_um * (max_gap + 1)
    k = r / (max_gap + 1)  # t scale: the 4D ball holds every feasible pair
    te, ts = np.asarray(te, float), np.asarray(ts, float)
    sm = cKDTree(np.c_[pe, te * k]).sparse_distance_matrix(
        cKDTree(np.c_[ps, ts * k]), r * np.sqrt(2), output_type="ndarray")
    i, j = sm["i"], sm["j"]
    dt = ts[j] - te[i]
    dist = np.linalg.norm(pe[i] - ps[j], axis=1)
    ok = (dt >= 1) & (dt <= max_gap + 1) & (dist <= max_step_um * dt)
    if size_ratio is not None:
        ve, vs, q = size_ratio
        ok &= (np.minimum(ve[i], vs[j]) / np.maximum(ve[i], vs[j])
               >= 1 / q)
    i, j, cost = i[ok], j[ok], dist[ok] + 1e-3 * dt[ok]
    if not len(i):
        return []
    # Exact assignment per connected component of the candidate graph.
    # shortcut: components over max_exact cells (heavily fragmented tracks
    # chain into one giant component) are linked greedily, cheapest
    # first; a sparse LAP solver (min_weight_full_bipartite_matching)
    # would be exact but takes hours at 1e5 fragments.
    ne = len(pe)
    g = coo_matrix((np.ones(len(i)), (i, ne + j)),
                   shape=(ne + len(ps),) * 2)
    comp = connected_components(g, directed=False)[1][i]
    order = np.argsort(comp, kind="stable")
    out = []
    for idx in np.split(order, np.flatnonzero(np.diff(comp[order])) + 1):
        ui, ii = np.unique(i[idx], return_inverse=True)
        uj, jj = np.unique(j[idx], return_inverse=True)
        if len(ui) * len(uj) <= max_exact:
            c = np.full((len(ui), len(uj)), np.inf)
            c[ii, jj] = cost[idx]
            c[np.isinf(c)] = 1e9
            out += [(int(ui[a]), int(uj[b]))
                    for a, b in zip(*linear_sum_assignment(c))
                    if c[a, b] < 1e9]
            continue
        used_e, used_s = set(), set()
        for e in idx[np.argsort(cost[idx], kind="stable")]:
            if i[e] not in used_e and j[e] not in used_s:
                used_e.add(i[e])
                used_s.add(j[e])
                out.append((int(i[e]), int(j[e])))
    return out


def clean_tracks(tracked: np.ndarray, lineage: pd.DataFrame, voxel_um=1.0,
                 vol_tol: float = 0.5, min_ratio: float = 0.4,
                 min_cycle_frames: int = 0, max_gap: int = 2,
                 max_step_um: float = 2.0,
                 gap_size_ratio: float | None = None):
    """Remove implausible divisions and close gaps in tracks.

    1. **Divisions** are kept only if the daughters' summed volume matches
       the mother's (within `vol_tol`), the daughters have similar sizes
       (smaller / larger >= `min_ratio`) and the mother track lasted at
       least `min_cycle_frames`. Otherwise the daughter closest to the
       mother (position and size) continues the mother's track and the
       others start new tracks. One-daughter "divisions" become
       continuations.
    2. **Gaps**: a track that ends is joined to a track that starts
       1..`max_gap`+1 frames later, within `max_step_um` per frame
       and, with `gap_size_ratio`, of similar size (one-to-one, closest
       first).

    Parameters
    ----------
    tracked : np.ndarray
        T(Z)YX masks labelled by track id. Relabelled **in place**.
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).
    vol_tol : float, optional
        Allowed relative volume mismatch at a division (default 0.5).
    min_ratio : float, optional
        Minimum size ratio (smaller / larger) of the two daughters
        (default 0.4).
    min_cycle_frames : int, optional
        Shortest plausible cell cycle, in frames (default 0).
    max_gap : int, optional
        Missing frames that may be bridged (default 2).
    max_step_um : float, optional
        Largest displacement per frame for gap closing, in um (default
        2.0).
    gap_size_ratio : float or None, optional
        Gap closing only joins objects whose sizes differ less than this
        factor (e.g. 1.5: smaller / larger >= 1 / 1.5). Distance alone
        happily joins a track to a neighbour, which makes zig-zag
        tracks. Default None, no size check.

    Returns
    -------
    lineage : pd.DataFrame
        New lineage with columns `label`, `t1`, `t2`, `parent`.
    tracked : np.ndarray
        The same masks array, relabelled in place.
    counts : dict of str to int
        `divisions_in`, `divisions_kept`, `divisions_to_continuation` and
        `gaps_closed`.

    See Also
    --------
    track_lap : Produces the tracks cleaned here.
    validate_lineage : Check the result.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> imgs, masks, truth = bttf.synthetic_movie(
    ...     n_t=4, shape=(64, 64), n=1, growth=0.4, seed=0)
    >>> lin, tracked = bttf.track_lap(masks, max_step_um=4.0)
    >>> lin, tracked, n = bttf.clean_tracks(tracked, lin, voxel_um=1.0)
    >>> n["divisions_in"], n["divisions_kept"]
    (1, 1)
    """
    from ..measure import track_table

    tt = track_table(tracked, voxel_um).sort_values("t")
    pos = [a for a in ("z", "y", "x") if a in tt]
    size = "volume_um3" if "volume_um3" in tt else "area_um2"
    first = tt.groupby("track_id").first()
    last = tt.groupby("track_id").last()
    parent = {int(r.label): int(r.parent) for r in lineage.itertuples()
              if r.parent > 0 and r.parent in last.index
              and r.label in first.index}
    kids: dict[int, list[int]] = {}
    for c, p in parent.items():
        kids.setdefault(p, []).append(c)

    uf = UnionFind()
    keep_parent = {}  # daughter -> mother, for accepted divisions
    n = dict(divisions_in=len(kids), divisions_kept=0,
             divisions_to_continuation=0, gaps_closed=0)
    for m, cs in kids.items():
        vm = last.at[m, size]
        vd = np.array([first.at[c, size] for c in cs])
        d = np.array([np.linalg.norm(first.loc[c, pos].to_numpy(float)
                                     - last.loc[m, pos].to_numpy(float))
                      for c in cs])
        cycle = last.at[m, "t"] - first.at[m, "t"] + 1
        ok = (len(cs) == 2 and abs(vd.sum() - vm) <= vol_tol * vm
              and vd.min() / vd.max() >= min_ratio
              and cycle >= min_cycle_frames)
        if ok:
            for c in cs:
                keep_parent[c] = m
            n["divisions_kept"] += 1
        else:
            score = d / max(d.max(), 1e-6) + np.abs(vd - vm) / vm
            uf.union(m, cs[int(np.argmin(score))])
            n["divisions_to_continuation"] += 1

    # gap closing on the merged groups: group end -> group start
    groups: dict[int, list[int]] = {}
    for i in first.index:
        groups.setdefault(uf.find(i), []).append(i)
    mothers = {uf.find(m) for m in keep_parent.values()}
    ends, starts = [], []
    for r, members in groups.items():
        e = max(members, key=lambda i: last.at[i, "t"])
        s = min(members, key=lambda i: first.at[i, "t"])
        if r not in mothers:
            ends.append(e)
        if s not in keep_parent:
            starts.append(s)
    if ends and starts:
        er, sr = last.loc[ends], first.loc[starts]
        ratio = None if gap_size_ratio is None else (
            er[size].to_numpy(float), sr[size].to_numpy(float),
            gap_size_ratio)
        for i, j in _gap_matches(er[pos].to_numpy(float), er.t.to_numpy(),
                                 sr[pos].to_numpy(float), sr.t.to_numpy(),
                                 max_gap, max_step_um, ratio):
            a, b = er.index[i], sr.index[j]
            if uf.find(a) != uf.find(b):
                uf.union(a, b)
                n["gaps_closed"] += 1

    # relabel masks in place and rebuild the lineage
    lut = np.arange(int(tracked.max()) + 1, dtype=tracked.dtype)
    for i in first.index:
        lut[i] = uf.find(i)
    for t in range(len(tracked)):
        tracked[t] = lut[tracked[t]]
    span = tt.assign(track_id=lut[tt.track_id.to_numpy(int)]).groupby(
        "track_id").t.agg(["min", "max"])
    new_parent = {int(lut[c]): int(lut[m]) for c, m in keep_parent.items()}
    lin = pd.DataFrame({"label": span.index.astype(int),
                        "t1": span["min"].to_numpy(),
                        "t2": span["max"].to_numpy()})
    lin["parent"] = [new_parent.get(int(i), 0) for i in lin.label]
    return lin, tracked, n
