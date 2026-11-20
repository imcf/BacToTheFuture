"""Lineages: family trees, cleaning implausible divisions, gap closing.

A lineage is a DataFrame with one row per track: ``label`` (track id),
``t1`` / ``t2`` (first / last frame) and ``parent`` (mother track id, 0 if
none), as in the Cell Tracking Challenge ``res_track.txt``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from .._utils import UnionFind, relabel_lut


def lineage_from_masks(masks: np.ndarray, parents: dict | None = None):
    """Lineage (label, t1, t2, parent) from track-labelled masks.

    Parameters:
        masks (np.ndarray): T(Z)YX masks, one id per cell over time.
        parents (dict | None): daughter id -> mother id for divisions.

    Returns:
        pd.DataFrame: label, t1, t2, parent.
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
    """Mother id -> list of daughter ids."""
    out: dict[int, list[int]] = {}
    for r in lineage.itertuples():
        if r.parent > 0:
            out.setdefault(int(r.parent), []).append(int(r.label))
    return out


def ancestors(lineage: pd.DataFrame, track_id: int) -> list[int]:
    """Mother, grandmother, ... of a track (closest first)."""
    par = dict(zip(lineage.label.astype(int), lineage.parent.astype(int)))
    out, p = [], par.get(track_id, 0)
    while p and p not in out:
        out.append(p)
        p = par.get(p, 0)
    return out


def descendants(lineage: pd.DataFrame, track_id: int) -> list[int]:
    """All daughters, granddaughters, ... of a track."""
    kids = children(lineage)
    out, todo = [], [track_id]
    while todo:
        for c in kids.get(todo.pop(), []):
            if c not in out:
                out.append(c)
                todo.append(c)
    return out


def add_generations(lineage: pd.DataFrame) -> pd.DataFrame:
    """Add ``generation`` (0 = no mother) and ``root`` (founder) columns."""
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
    """Directed lineage graph (mother -> daughter), track ids as nodes."""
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

    Parameters:
        tracked (np.ndarray): T(Z)YX track-labelled masks.
        lineage (pd.DataFrame): Lineage.
        min_length (int): Shortest track kept (frames).
        keep_families (bool): Keep short tracks that have a mother or
            daughters (e.g. a cell that divides quickly).

    Returns:
        tuple: (filtered masks copy, filtered lineage).
    """
    n = lineage.t2 - lineage.t1 + 1
    keep = n >= min_length
    if keep_families:
        kids = children(lineage)
        keep |= (lineage.parent > 0) | lineage.label.isin(kids)
    drop = set(lineage.label[~keep].astype(int))
    lin = lineage[keep].copy()
    lin.loc[lin.parent.isin(drop), "parent"] = 0
    out = relabel_lut(tracked, {d: 0 for d in drop})
    return out, lin.reset_index(drop=True)


def clean_tracks(tracked: np.ndarray, lineage: pd.DataFrame, voxel_um=1.0,
                 vol_tol: float = 0.5, min_ratio: float = 0.4,
                 min_cycle_frames: int = 0, max_gap: int = 2,
                 max_step_um: float = 2.0):
    """Remove implausible divisions and close gaps in tracks.

    1. **Divisions** are kept only if the daughters' summed volume matches
       the mother's (within ``vol_tol``), the daughters have similar sizes
       (smaller / larger >= ``min_ratio``) and the mother track lasted at
       least ``min_cycle_frames``. Otherwise the daughter closest to the
       mother (position and size) continues the mother's track and the
       others start new tracks. One-daughter "divisions" become
       continuations.
    2. **Gaps**: a track that ends is joined to a track that starts
       1..``max_gap``+1 frames later, within ``max_step_um`` per frame
       (one-to-one, closest first).

    Parameters:
        tracked (np.ndarray): T(Z)YX masks labelled by track id. Relabelled
            **in place**.
        lineage (pd.DataFrame): Lineage (label, t1, t2, parent).
        voxel_um (float | sequence): Voxel size (um).
        vol_tol (float): Allowed relative volume mismatch at division.
        min_ratio (float): Minimum daughter size ratio.
        min_cycle_frames (int): Shortest plausible cell cycle (frames).
        max_gap (int): Missing frames that may be bridged.
        max_step_um (float): Max displacement per frame for gap closing.

    Returns:
        tuple: (new lineage DataFrame, tracked, dict of counts).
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
        dt = sr.t.to_numpy()[None, :] - er.t.to_numpy()[:, None]
        dist = cdist(er[pos].to_numpy(float), sr[pos].to_numpy(float))
        ok = (dt >= 1) & (dt <= max_gap + 1) & (dist <= max_step_um * dt)
        cost = np.where(ok, dist + 1e-3 * dt, 1e9)
        r, c = linear_sum_assignment(cost)
        for i, j in zip(r, c):
            if cost[i, j] < 1e9:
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
    span = tt.assign(track_id=lut[tt.track_id.to_numpy()]).groupby(
        "track_id").t.agg(["min", "max"])
    new_parent = {int(lut[c]): int(lut[m]) for c, m in keep_parent.items()}
    lin = pd.DataFrame({"label": span.index.astype(int),
                        "t1": span["min"].to_numpy(),
                        "t2": span["max"].to_numpy()})
    lin["parent"] = [new_parent.get(int(i), 0) for i in lin.label]
    return lin, tracked, n
