"""Colony / cluster analysis: who is inside, who leaves, how fast.

* :func:`cluster_membership`: cells closer than ``link_um`` form a
  cluster; the largest one is "the colony".
* :func:`add_cluster_and_motion`: per tracked cell, inside / exit flags
  and drift-corrected speeds.
* :func:`frame_table` + :func:`escape_tracks`: exits without tracking the
  whole colony (only the few cells outside are linked), much more robust
  in dense biofilms.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ._utils import as_spacing
from .measure import measure
from .motion import add_motion


def cluster_labels(masks: np.ndarray, voxel_um=1.0,
                   link_um: float = 1.0) -> dict[int, int]:
    """Cluster id of every cell of one frame (1 = largest cluster).

    Cells closer than ``link_um`` (surface to surface) are connected.

    Parameters:
        masks (np.ndarray): (Z)YX labels of one frame.
        voxel_um (float | sequence): Voxel size (um).
        link_um (float): Max gap between two cells of the same cluster.

    Returns:
        dict: {label: cluster id}, ids ranked by cell count (1 = most).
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
    """Which cells of one frame belong to the largest cluster.

    Returns:
        dict: {label: inside_largest_cluster}.
    """
    return {k: v == 1 for k, v in cluster_labels(masks, voxel_um,
                                                 link_um).items()}


def cluster_footprint(masks: np.ndarray, voxel_um=1.0,
                      link_um: float = 1.0) -> np.ndarray:
    """Filled footprint of the largest cluster of one frame.

    The cells of the largest cluster, with the gaps between them (up to
    ``link_um``) and enclosed holes filled: the outline of the colony,
    whatever happens to single cells inside it. Used to register frames
    on the colony (see :func:`bactothefuture.estimate_drift`).

    Parameters:
        masks (np.ndarray): (Z)YX labels of one frame.
        voxel_um (float | sequence): Voxel size (um).
        link_um (float): Max gap between two cells of the same cluster.

    Returns:
        np.ndarray: Boolean (Z)YX mask.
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
    """Add ``cluster`` (rank, 1 = largest) and ``inside`` columns."""
    cl = {}
    for t, m in enumerate(masks):
        for lab, c in cluster_labels(np.asarray(m), voxel_um,
                                     link_um).items():
            cl[(t, lab)] = c
    df = df.copy()
    df["cluster"] = [cl.get((t, i), 0) for t, i in zip(df.t, df[id_name])]
    df["inside"] = df.cluster == 1
    return df


def add_cluster_and_motion(df: pd.DataFrame, tracked: np.ndarray,
                           voxel_um, dt_s: float, link_um: float = 1.0):
    """Add ``inside``, ``exit``, speed and drift-corrected speed columns.

    ``speed_um_min`` is the raw centroid speed between consecutive frames;
    ``speed_rel_um_min`` subtracts the mean displacement of cluster cells
    (stage / colony drift), i.e. the motion *within* the cluster. ``exit``
    is True on the frame a track goes from inside to outside.

    Parameters:
        df (pd.DataFrame): From :func:`bactothefuture.measure.track_table`
            (``t`` must be the frame index into ``tracked``).
        tracked (np.ndarray): T(Z)YX track-labelled masks.
        voxel_um (float | sequence): Voxel size (um).
        dt_s (float): Time between frames (s).
        link_um (float): See :func:`cluster_labels`.

    Returns:
        pd.DataFrame: Copy of ``df`` with the new columns.
    """
    df = add_cluster(df, tracked, voxel_um, link_um)
    df = add_motion(df, dt_s, reference=df.inside)
    prev = df.groupby("track_id")["inside"].shift()
    df["exit"] = (prev == True) & ~df.inside  # noqa: E712 (NaN-safe)
    return df


def summary_per_frame(df: pd.DataFrame, dt_s: float) -> pd.DataFrame:
    """Per-frame counts and median speeds for plotting.

    Returns:
        pd.DataFrame indexed by t: n_cells, n_inside, n_outside, exits,
        cum_exits, median speeds, time_min.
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
    """Centroid (um), size and cluster membership of every cell, per frame.

    Parameters:
        masks (np.ndarray): T(Z)YX labels (need not be tracked).
        voxel_um (float | sequence): Voxel size (um).
        link_um (float): See :func:`cluster_labels`.
        shifts (np.ndarray | None): Drift from
            :func:`bactothefuture.registration.estimate_drift` (voxels);
            centroids are then given in the drift-corrected frame.

    Returns:
        pd.DataFrame: t, label, (z,) y, x, volume_um3 | area_um2, cluster,
        inside.
    """
    rows = []
    for t, m in enumerate(masks):
        m = np.asarray(m)
        p = measure(m, voxel_um)
        ax = [a for a in ("z", "y", "x") if a in p]
        if shifts is not None and len(p):
            p[ax] += np.asarray(shifts[t]) * as_spacing(voxel_um, m.ndim)
        cl = cluster_labels(m, voxel_um, link_um)
        p["cluster"] = [cl.get(int(lab), 0) for lab in p.label]
        p["inside"] = p.cluster == 1
        p.insert(0, "t", t)
        rows.append(p)
    return pd.concat(rows, ignore_index=True)


def escape_tracks(cells: pd.DataFrame, dt_s: float,
                  max_step_um: float = 3.0) -> pd.DataFrame:
    """Track only the cells outside the cluster, back to where they left.

    Each outside cell of frame t is linked to the nearest cell of frame t-1
    (inside or outside, one-to-one, within ``max_step_um``). A link to an
    inside cell marks an exit; a link to an outside cell continues that
    cell's escape track. These cells are few and well separated, so this
    is far more reliable than tracking the whole colony.

    Parameters:
        cells (pd.DataFrame): Output of :func:`frame_table`.
        dt_s (float): Time between frames (s).
        max_step_um (float): Largest allowed displacement between frames.

    Returns:
        pd.DataFrame: the outside cells with escape_id, exit (True on the
        frame the cell left the cluster), from_label (linked cell in t-1),
        speed_um_min and n_frames (length of its escape track).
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
