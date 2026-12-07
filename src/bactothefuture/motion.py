"""Motility from tracks: velocities, speeds, MSD, persistence."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _pos(df: pd.DataFrame) -> list[str]:
    return [a for a in ("z", "y", "x") if a in df]


def add_motion(df: pd.DataFrame, dt_s: float,
               reference: pd.Series | None = None) -> pd.DataFrame:
    """Add per-step velocity and speed columns to a track table.

    Parameters:
        df (pd.DataFrame): track_id, t, (z,) y, x in um.
        dt_s (float): Frame interval (s).
        reference (pd.Series | None): Boolean per row; the mean motion of
            these cells per frame (e.g. the colony) is subtracted to give
            ``speed_rel_um_min``. None = mean of all cells.

    Returns:
        pd.DataFrame: Copy sorted by track_id, t with d<axis> (um per
        frame), speed_um_min and speed_rel_um_min.
    """
    pos = _pos(df)
    d = [f"d{a}" for a in pos]
    df = df.copy()
    ref_col = "_ref"
    df[ref_col] = True if reference is None else reference.reindex(
        df.index).fillna(False).astype(bool)
    df = df.sort_values(["track_id", "t"]).reset_index(drop=True)
    g = df.groupby("track_id")
    gap = g["t"].diff()  # frames between detections (gaps possible)
    df[d] = g[pos].diff().div(gap, axis=0)
    df["speed_um_min"] = np.linalg.norm(df[d], axis=1) / dt_s * 60
    drift = df[df[ref_col]].groupby("t")[d].mean()
    rel = df[d].to_numpy() - drift.reindex(df.t).to_numpy()
    df["speed_rel_um_min"] = np.linalg.norm(rel, axis=1) / dt_s * 60
    return df.drop(columns=ref_col)


def msd(df: pd.DataFrame, dt_s: float, max_lag: int | None = None,
        by_track: bool = False) -> pd.DataFrame:
    """Mean squared displacement against time lag.

    Fit ``msd = 2 n D t^alpha`` (n = dimensions): alpha ~ 1 diffusive,
    ~ 2 directed (swimming), < 1 confined.

    Parameters:
        df (pd.DataFrame): track_id, t, (z,) y, x in um.
        dt_s (float): Frame interval (s).
        max_lag (int | None): Largest lag (frames); default half the
            longest track.
        by_track (bool): One MSD curve per track instead of the ensemble.

    Returns:
        pd.DataFrame: lag (frames), lag_s, msd_um2, n (pairs) [, track_id].
    """
    pos = _pos(df)
    rows = []
    longest = int(df.groupby("track_id").t.agg(lambda t: t.max() - t.min())
                  .max() or 1)
    max_lag = max_lag or max(1, longest // 2)
    for tid, g in df.sort_values("t").groupby("track_id"):
        p = g.set_index("t")[pos]
        p = p.reindex(range(int(p.index.min()), int(p.index.max()) + 1))
        x = p.to_numpy(float)
        for lag in range(1, min(max_lag, len(x) - 1) + 1):
            sq = ((x[lag:] - x[:-lag]) ** 2).sum(1)
            sq = sq[~np.isnan(sq)]
            if sq.size:
                rows.append((tid, lag, sq.sum(), sq.size))
    r = pd.DataFrame(rows, columns=["track_id", "lag", "sum", "n"])
    keys = ["track_id", "lag"] if by_track else ["lag"]
    out = r.groupby(keys)[["sum", "n"]].sum().reset_index()
    out["msd_um2"] = out["sum"] / out["n"]
    out["lag_s"] = out.lag * dt_s
    return out.drop(columns="sum")


def fit_msd(m: pd.DataFrame, ndim: int = 3,
            max_lag: int | None = None) -> dict:
    """Fit ``msd = 2 ndim D t^alpha`` on log-log axes.

    Parameters:
        m (pd.DataFrame): From :func:`msd` (ensemble).
        ndim (int): Spatial dimensions.
        max_lag (int | None): Only fit lags up to this (frames).

    Returns:
        dict: D_um2_s (diffusion coefficient), alpha.
    """
    m = m if max_lag is None else m[m.lag <= max_lag]
    m = m[m.msd_um2 > 0]
    if len(m) < 2:
        return {"D_um2_s": np.nan, "alpha": np.nan}
    a, c = np.polyfit(np.log(m.lag_s), np.log(m.msd_um2), 1)
    return {"D_um2_s": float(np.exp(c) / (2 * ndim)), "alpha": float(a)}


def track_motility(df: pd.DataFrame, dt_s: float) -> pd.DataFrame:
    """Per-track motility summary.

    Returns:
        pd.DataFrame: per track_id: n_frames, path_um, net_um (start to
        end), straightness (net / path, 1 = straight line), mean and max
        speed (um/min).
    """
    pos = _pos(df)
    rows = []
    for tid, g in df.sort_values("t").groupby("track_id"):
        x = g[pos].to_numpy(float)
        steps = np.linalg.norm(np.diff(x, axis=0), axis=1)
        path = steps.sum()
        net = float(np.linalg.norm(x[-1] - x[0])) if len(x) > 1 else 0.0
        dur = (g.t.iloc[-1] - g.t.iloc[0]) * dt_s / 60
        sp = steps / (np.diff(g.t.to_numpy()) * dt_s / 60)
        rows.append((tid, len(g), path, net,
                     net / path if path > 0 else np.nan,
                     path / dur if dur > 0 else np.nan,
                     sp.max() if sp.size else np.nan))
    return pd.DataFrame(rows, columns=[
        "track_id", "n_frames", "path_um", "net_um", "straightness",
        "mean_speed_um_min", "max_speed_um_min"])
