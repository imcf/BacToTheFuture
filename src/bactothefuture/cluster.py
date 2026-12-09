"""Colony and cluster analysis: who is inside, who leaves, how fast.

Cells closer than a link distance form a cluster; the largest cluster is
"the colony". This module tells which cells are inside it, which ones
leave it, and how fast they move.

Contents:

- `cluster_labels`, `cluster_membership`, `cluster_footprint`: cluster
  of every cell of one frame, and the outline of the colony.
- `add_cluster_and_motion`: per tracked cell, inside / exit flags and
  drift-corrected speeds.
- `frame_table` + `escape_tracks`: exits without tracking the whole
  colony (only the few cells outside are linked), much more robust in
  dense biofilms.
- `summary_per_frame`: per-frame counts and median speeds for plotting.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ._utils import as_spacing, pmap
from .measure import measure
from .motion import add_motion


def cluster_labels(masks: np.ndarray, voxel_um=1.0,
                   link_um: float = 1.0) -> dict[int, int]:
    """Assign every cell of one frame to a cluster.

    Cells closer than `link_um` (surface to surface) are connected; the
    connected groups are ranked by cell count, so cluster 1 is always the
    largest colony.

    Parameters
    ----------
    masks : np.ndarray
        (Z)YX labels of one frame.
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).
    link_um : float, optional
        Largest gap between two cells of the same cluster, in um
        (default 1.0).

    Returns
    -------
    dict of int to int
        Cluster id of every label, ranked by cell count (1 = largest).

    See Also
    --------
    cluster_membership : Inside / outside the largest cluster.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> m = np.zeros((1, 5, 12), int)
    >>> m[0, 1:3, 1:3], m[0, 1:3, 4:6], m[0, 1:3, 10:12] = 1, 2, 3
    >>> bttf.cluster_labels(m, voxel_um=1.0, link_um=2.0)
    {1: 1, 2: 1, 3: 2}
    """
    masks = np.asarray(masks)
    fg = masks > 0
    if not fg.any():
        return {}
    s = as_spacing(voxel_um, masks.ndim)
    near = ndi.distance_transform_edt(~fg, sampling=s) <= link_um / 2
    comp, _ = ndi.label(near)
    labs = np.unique(masks[fg])
    # component of each cell = component at any of its voxels
    idx = ndi.labeled_comprehension(comp, masks, labs, lambda v: v[0],
                                    int, 0)
    counts = np.bincount(idx)
    order = np.argsort(-counts, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(1, len(order) + 1)
    return {int(lab): int(rank[c]) for lab, c in zip(labs, idx)}


def cluster_membership(masks: np.ndarray, voxel_um=1.0,
                       link_um: float = 1.0) -> dict[int, bool]:
    """Tell which cells of one frame belong to the largest cluster.

    Parameters
    ----------
    masks : np.ndarray
        (Z)YX labels of one frame.
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).
    link_um : float, optional
        Largest gap between two cells of the same cluster, in um
        (default 1.0).

    Returns
    -------
    dict of int to bool
        For every label, True when the cell is in the largest cluster.

    See Also
    --------
    cluster_labels : Full cluster ranking.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> m = np.zeros((1, 5, 12), int)
    >>> m[0, 1:3, 1:3], m[0, 1:3, 4:6], m[0, 1:3, 10:12] = 1, 2, 3
    >>> bttf.cluster_membership(m, voxel_um=1.0, link_um=2.0)
    {1: True, 2: True, 3: False}
    """
    return {k: v == 1 for k, v in cluster_labels(masks, voxel_um,
                                                 link_um).items()}


def cluster_footprint(masks: np.ndarray, voxel_um=1.0,
                      link_um: float = 1.0) -> np.ndarray:
    """Return the filled footprint of the largest cluster of one frame.

    The cells of the largest cluster, with the gaps between them (up to
    `link_um`) and enclosed holes filled: the outline of the colony,
    whatever happens to single cells inside it. Used to register frames on
    the colony (see `bttf.estimate_drift`).

    Parameters
    ----------
    masks : np.ndarray
        (Z)YX labels of one frame.
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).
    link_um : float, optional
        Largest gap between two cells of the same cluster, in um
        (default 1.0).

    Returns
    -------
    np.ndarray
        Boolean (Z)YX mask, all False when the frame has no cell.

    See Also
    --------
    cluster_membership : Which cells are in the colony.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> m = np.zeros((1, 5, 12), int)
    >>> m[0, 1:3, 1:3], m[0, 1:3, 4:6], m[0, 1:3, 10:12] = 1, 2, 3
    >>> fp = bttf.cluster_footprint(m, voxel_um=1.0, link_um=2.0)
    >>> fp.shape, fp.dtype.name
    ((1, 5, 12), 'bool')
    >>> bool(fp[..., :8].any()), bool(fp[..., 8:].any())
    (True, False)
    """
    masks = np.asarray(masks)
    keep = [k for k, v in cluster_membership(masks, voxel_um,
                                             link_um).items() if v]
    if not keep:
        return np.zeros(masks.shape, bool)
    s = as_spacing(voxel_um, masks.ndim)
    r = link_um / 2
    near = ndi.distance_transform_edt(~np.isin(masks, keep), sampling=s) <= r
    near = ndi.binary_fill_holes(near)
    return ndi.distance_transform_edt(near, sampling=s) > r  # shrink back


def add_cluster(df: pd.DataFrame, masks: np.ndarray, voxel_um=1.0,
                link_um: float = 1.0, id_name: str = "track_id"):
    """Add the cluster rank and inside flag of every cell to a table.

    Frames are processed in parallel worker processes (see `BTTF_N_JOBS`).

    Parameters
    ----------
    df : pd.DataFrame
        Table with a `t` column (frame index into `masks`) and `id_name`.
    masks : np.ndarray
        T(Z)YX labels; the labels must match the `id_name` column.
    voxel_um : float or sequence of float, optional
        Voxel size in um (default 1.0).
    link_um : float, optional
        Largest gap between two cells of the same cluster, in um
        (default 1.0).
    id_name : str, optional
        Column holding the label of each row (default "track_id").

    Returns
    -------
    pd.DataFrame
        Copy of `df` with `cluster` (rank, 1 = largest, 0 = not found) and
        `inside` (`cluster == 1`) columns.

    See Also
    --------
    cluster_labels : Per-frame clustering.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import bactothefuture as bttf
    >>> from bactothefuture.cluster import add_cluster
    >>> m = np.zeros((1, 1, 5, 12), int)
    >>> m[0, 0, 1:3, 1:3], m[0, 0, 1:3, 4:6] = 1, 2
    >>> m[0, 0, 1:3, 10:12] = 3
    >>> df = pd.DataFrame({"t": [0, 0, 0], "track_id": [1, 2, 3]})
    >>> add_cluster(df, m, 1.0, 2.0).inside.tolist()
    [True, True, False]
    """
    per_frame = pmap(cluster_labels, len(masks), lambda t: (
        np.asarray(masks[t]), voxel_um, link_um), what="clusters")
    cl = {(t, lab): c for t, d in enumerate(per_frame)
          for lab, c in d.items()}
    df = df.copy()
    df["cluster"] = [cl.get((t, i), 0) for t, i in zip(df.t, df[id_name])]
    df["inside"] = df.cluster == 1
    return df


def add_cluster_and_motion(df: pd.DataFrame, tracked: np.ndarray,
                           voxel_um, dt_s: float, link_um: float = 1.0):
    """Add inside / exit flags and raw and drift-corrected speeds.

    `speed_um_min` is the raw centroid speed between consecutive frames;
    `speed_rel_um_min` subtracts the mean displacement of cluster cells
    (stage / colony drift), i.e. the motion *within* the cluster. `exit` is
    True on the frame a track goes from inside to outside.

    Parameters
    ----------
    df : pd.DataFrame
        From `bttf.track_table` (`t` must be the frame index into
        `tracked`).
    tracked : np.ndarray
        T(Z)YX track-labelled masks.
    voxel_um : float or sequence of float
        Voxel size in um.
    dt_s : float
        Time between frames, in s.
    link_um : float, optional
        Largest gap between two cells of the same cluster, in um
        (default 1.0). See `cluster_labels`.

    Returns
    -------
    pd.DataFrame
        Copy of `df`, sorted by track and time, with the `cluster`,
        `inside`, `exit`, `speed_um_min` and `speed_rel_um_min` columns
        (plus the per-step displacements).

    See Also
    --------
    bactothefuture.motion.add_motion : Speed columns only.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> imgs, labs, lin = bttf.synthetic_movie(n_t=2, shape=(32, 32), n=1)
    >>> df = bttf.track_table(labs, 1.0)  # doctest: +SKIP
    >>> out = bttf.cluster.add_cluster_and_motion(
    ...     df, labs, 1.0, 60.0)  # doctest: +SKIP
    """
    df = add_cluster(df, tracked, voxel_um, link_um)
    df = add_motion(df, dt_s, reference=df.inside)
    prev = df.groupby("track_id")["inside"].shift()
    df["exit"] = (prev == True) & ~df.inside  # noqa: E712 (NaN-safe)
    return df


def summary_per_frame(df: pd.DataFrame, dt_s: float) -> pd.DataFrame:
    """Summarise the cluster table per frame for plotting.

    Parameters
    ----------
    df : pd.DataFrame
        Output of `add_cluster_and_motion`: `t`, `track_id`, `inside`,
        `exit`, `speed_um_min` and `speed_rel_um_min`.
    dt_s : float
        Time between frames, in s.

    Returns
    -------
    pd.DataFrame
        Indexed by `t` with `n_cells`, `n_inside`, `n_outside`, `exits`,
        `cum_exits`, `speed_inside` (median drift-corrected speed of inside
        cells, um/min), `speed_outside` (median raw speed of outside cells,
        um/min) and `time_min`.

    See Also
    --------
    add_cluster_and_motion : Builds the input table.

    Examples
    --------
    >>> import pandas as pd
    >>> import bactothefuture as bttf
    >>> df = pd.DataFrame({
    ...     "t": [0, 0, 1, 1], "track_id": [1, 2, 1, 2],
    ...     "inside": [True, True, True, False],
    ...     "exit": [False, False, False, True],
    ...     "speed_um_min": [0.0, 0.0, 1.0, 2.0],
    ...     "speed_rel_um_min": [0.0, 0.0, 0.5, 2.0]})
    >>> s = bttf.summary_per_frame(df, dt_s=60.0)
    >>> s.cum_exits.tolist(), s.n_outside.tolist(), s.time_min.tolist()
    ([0, 1], [0, 1], [0.0, 1.0])
    """
    with warnings.catch_warnings():  # frames without outside cells
        warnings.simplefilter("ignore", RuntimeWarning)
        s = df.groupby("t").agg(
            n_cells=("track_id", "size"),
            n_inside=("inside", "sum"),
            exits=("exit", "sum"),
            speed_inside=("speed_rel_um_min",
                          lambda v: v[df.loc[v.index, "inside"]].median()),
            speed_outside=("speed_um_min",
                           lambda v: v[~df.loc[v.index, "inside"]].median()),
        )
    s["n_outside"] = s.n_cells - s.n_inside
    s["cum_exits"] = s.exits.cumsum()
    s["time_min"] = s.index * dt_s / 60
    return s


def frame_table(masks: np.ndarray, voxel_um=1.0, link_um: float = 1.0,
                shifts: np.ndarray | None = None) -> pd.DataFrame:
    """Measure every cell of every frame, with its cluster membership.

    Frames are processed in parallel worker processes (see `BTTF_N_JOBS`).
    The masks need not be tracked: this is the input of `escape_tracks`.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels (need not be tracked).
    voxel_um : float or sequence of float, optional
        Voxel size in um (default 1.0).
    link_um : float, optional
        Largest gap between two cells of the same cluster, in um
        (default 1.0).
    shifts : np.ndarray or None, optional
        Drift per frame in voxels, from `bttf.estimate_drift`; centroids are
        then given in the drift-corrected frame (default None).

    Returns
    -------
    pd.DataFrame
        One row per cell and frame: `t`, `label`, (`z`,) `y`, `x` (um),
        `volume_um3` or `area_um2`, `cluster` and `inside`.

    See Also
    --------
    escape_tracks : Track the cells that are outside the cluster.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> m = np.zeros((1, 5, 12), int)  # one 2D frame: no worker process
    >>> m[0, 1:3, 1:3], m[0, 1:3, 4:6], m[0, 1:3, 10:12] = 1, 2, 3
    >>> cells = bttf.frame_table(m, 1.0, link_um=2.0)
    >>> cells.label.tolist(), cells.inside.tolist()
    ([1, 2, 3], [True, True, False])
    """
    rows = pmap(_frame_cells, len(masks), lambda t: (
        np.asarray(masks[t]), voxel_um, link_um), what="frame table")
    for t, p in enumerate(rows):
        ax = [a for a in ("z", "y", "x") if a in p]
        if shifts is not None and len(p):
            p[ax] += np.asarray(shifts[t]) * as_spacing(voxel_um,
                                                        len(ax))
        p.insert(0, "t", t)
    return pd.concat(rows, ignore_index=True)


def _frame_cells(m: np.ndarray, voxel_um, link_um: float) -> pd.DataFrame:
    """Measure the cells of one frame with their cluster (worker process).

    Parameters
    ----------
    m : np.ndarray
        (Z)YX labels of one frame.
    voxel_um : float or sequence of float
        Voxel size in um.
    link_um : float
        Largest gap between two cells of the same cluster, in um.

    Returns
    -------
    pd.DataFrame
        `bttf.measure` table with `cluster` and `inside` columns.
    """
    p = measure(m, voxel_um)
    cl = cluster_labels(m, voxel_um, link_um)
    p["cluster"] = [cl.get(int(lab), 0) for lab in p.label]
    p["inside"] = p.cluster == 1
    return p


def escape_tracks(cells: pd.DataFrame, dt_s: float,
                  max_step_um: float = 3.0) -> pd.DataFrame:
    """Track only the cells outside the cluster, back to where they left.

    Each outside cell of frame t is linked to the nearest cell of frame t-1
    (inside or outside, one-to-one, within `max_step_um`). A link to an
    inside cell marks an exit; a link to an outside cell continues that
    cell's escape track. These cells are few and well separated, so this is
    far more reliable than tracking the whole colony.

    Parameters
    ----------
    cells : pd.DataFrame
        Output of `frame_table`.
    dt_s : float
        Time between frames, in s.
    max_step_um : float, optional
        Largest allowed displacement between frames, in um (default 3.0).

    Returns
    -------
    pd.DataFrame
        The outside cells with `escape_id`, `exit` (True on the frame the
        cell left the cluster), `from_label` (linked cell in t-1, 0 if
        none), `speed_um_min` (NaN without link) and `n_frames` (length of
        its escape track).

    See Also
    --------
    frame_table : Builds the input table.

    Examples
    --------
    >>> import pandas as pd
    >>> import bactothefuture as bttf
    >>> cells = pd.DataFrame({
    ...     "t": [0, 0, 1, 1], "label": [1, 2, 1, 2],
    ...     "y": [0.0, 5.0, 0.0, 6.0], "x": [0.0, 0.0, 0.0, 0.0],
    ...     "inside": [True, True, True, False]})
    >>> esc = bttf.escape_tracks(cells, dt_s=60.0)
    >>> esc.exit.tolist(), esc.from_label.tolist()
    ([True], [2])
    >>> round(float(esc.speed_um_min.iloc[0]), 2)
    1.0
    """
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    out = cells[~cells.inside].copy()
    out["escape_id"] = 0
    out["exit"] = False
    out["from_label"] = 0
    out["speed_um_min"] = np.nan
    eid = {}  # (t, label) -> escape id
    next_id = 1
    pos = [a for a in ("z", "y", "x") if a in cells]
    for t in sorted(out.t.unique()):
        cur = out[out.t == t]
        prev = cells[cells.t == t - 1]
        match, dist = {}, None
        if len(prev):
            dist = cdist(cur[pos], prev[pos])
            cost = np.where(dist <= max_step_um, dist, 1e9)
            r, c = linear_sum_assignment(cost)
            match = {i: j for i, j in zip(r, c) if cost[i, j] < 1e9}
        for i, (idx, row) in enumerate(cur.iterrows()):
            e = None
            if i in match:
                p = prev.iloc[match[i]]
                out.at[idx, "from_label"] = int(p.label)
                out.at[idx, "speed_um_min"] = dist[i, match[i]] / dt_s * 60
                if p.inside:
                    out.at[idx, "exit"] = True
                else:
                    e = eid.get((t - 1, int(p.label)))
            if e is None:
                e = next_id
                next_id += 1
            eid[(t, int(row.label))] = e
            out.at[idx, "escape_id"] = e
    out["n_frames"] = out.groupby("escape_id").t.transform("size")
    return out
