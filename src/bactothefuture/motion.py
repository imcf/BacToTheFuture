"""Motility from tracks: velocities, speeds, MSD and persistence.

Every function takes a track table in um (`track_id`, `t`, (`z`,) `y`,
`x`), such as the one from `bttf.track_table`.

Contents:

- `add_motion`: per-step velocity and speed columns, optionally
  drift-corrected.
- `msd`, `fit_msd`: mean squared displacement and its power-law fit.
- `track_motility`: path length, net displacement and straightness per
  track.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _pos(df: pd.DataFrame) -> list[str]:
    """Return the position columns present in a table.

    Parameters
    ----------
    df : pd.DataFrame
        Table that may have `z`, `y` and `x` columns.

    Returns
    -------
    list of str
        The present names among `z`, `y`, `x`, in that order.
    """
    return [a for a in ("z", "y", "x") if a in df]


def add_motion(df: pd.DataFrame, dt_s: float,
               reference: pd.Series | None = None) -> pd.DataFrame:
    """Add per-step velocity and speed columns to a track table.

    The velocity of a step is the displacement divided by the number of
    frames since the previous detection of the track (gaps are allowed).

    Parameters
    ----------
    df : pd.DataFrame
        Track table with `track_id`, `t`, (`z`,) `y`, `x` in um.
    dt_s : float
        Frame interval, in s.
    reference : pd.Series or None, optional
        Boolean per row; the mean motion of these cells per frame (e.g. the
        colony) is subtracted to give `speed_rel_um_min`. None means the
        mean of all cells (default None).

    Returns
    -------
    pd.DataFrame
        Copy sorted by `track_id`, `t` with `d<axis>` (um per frame),
        `speed_um_min` and `speed_rel_um_min` (um/min).

    See Also
    --------
    track_motility : Per-track summary.

    Examples
    --------
    >>> import pandas as pd
    >>> import bactothefuture as bttf
    >>> df = pd.DataFrame({"track_id": [1, 1, 1], "t": [0, 1, 2],
    ...                    "y": [0.0, 3.0, 6.0], "x": [0.0, 4.0, 8.0]})
    >>> out = bttf.add_motion(df, dt_s=60.0)
    >>> out.speed_um_min.round(1).tolist()
    [nan, 5.0, 5.0]
    >>> out.speed_rel_um_min.round(1).tolist()  # no other cell: no motion
    [nan, 0.0, 0.0]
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
    """Compute the mean squared displacement against the time lag.

    Fit `msd = 2 n D t^alpha` (n = dimensions): alpha ~ 1 is diffusive,
    ~ 2 directed (swimming), < 1 confined. Pairs of positions across gaps
    in a track are skipped.

    Parameters
    ----------
    df : pd.DataFrame
        Track table with `track_id`, `t`, (`z`,) `y`, `x` in um.
    dt_s : float
        Frame interval, in s.
    max_lag : int or None, optional
        Largest lag in frames; None means half the longest track
        (default None).
    by_track : bool, optional
        One MSD curve per track instead of the ensemble (default False).

    Returns
    -------
    pd.DataFrame
        `lag` (frames), `n` (number of pairs), `msd_um2`, `lag_s`
        (and `track_id` when `by_track`).

    See Also
    --------
    fit_msd : Fit the power law.

    Examples
    --------
    >>> import pandas as pd
    >>> import bactothefuture as bttf
    >>> df = pd.DataFrame({"track_id": [1] * 4, "t": range(4),
    ...                    "y": [0.0, 1.0, 2.0, 3.0], "x": 0.0})
    >>> m = bttf.msd(df, dt_s=2.0)
    >>> m.lag.tolist(), m.msd_um2.tolist(), m.lag_s.tolist()
    ([1], [1.0], [2.0])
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
    """Fit `msd = 2 ndim D t^alpha` on log-log axes.

    Parameters
    ----------
    m : pd.DataFrame
        Ensemble MSD from `msd`.
    ndim : int, optional
        Number of spatial dimensions (default 3).
    max_lag : int or None, optional
        Only fit lags up to this value, in frames (default None, all).

    Returns
    -------
    dict of str to float
        `D_um2_s` (diffusion coefficient, um^2/s) and `alpha` (anomalous
        exponent); both NaN with fewer than two usable points.

    See Also
    --------
    msd : Compute the input curve.

    Examples
    --------
    >>> import pandas as pd
    >>> import bactothefuture as bttf
    >>> m = pd.DataFrame({"lag": [1, 2, 4], "lag_s": [1.0, 2.0, 4.0],
    ...                   "msd_um2": [4.0, 8.0, 16.0]})
    >>> r = bttf.fit_msd(m, ndim=2)
    >>> round(r["alpha"], 2), round(r["D_um2_s"], 2)
    (1.0, 1.0)
    """
    m = m if max_lag is None else m[m.lag <= max_lag]
    m = m[m.msd_um2 > 0]
    if len(m) < 2:
        return {"D_um2_s": np.nan, "alpha": np.nan}
    a, c = np.polyfit(np.log(m.lag_s), np.log(m.msd_um2), 1)
    return {"D_um2_s": float(np.exp(c) / (2 * ndim)), "alpha": float(a)}


def track_motility(df: pd.DataFrame, dt_s: float) -> pd.DataFrame:
    """Summarise the motility of every track.

    Parameters
    ----------
    df : pd.DataFrame
        Track table with `track_id`, `t`, (`z`,) `y`, `x` in um.
    dt_s : float
        Frame interval, in s.

    Returns
    -------
    pd.DataFrame
        One row per `track_id`: `n_frames`, `path_um`, `net_um` (start to
        end), `straightness` (net / path, 1 = straight line),
        `mean_speed_um_min` and `max_speed_um_min`.

    See Also
    --------
    add_motion : Per-step speeds.

    Examples
    --------
    >>> import pandas as pd
    >>> import bactothefuture as bttf
    >>> df = pd.DataFrame({"track_id": [1, 1, 1], "t": [0, 1, 2],
    ...                    "y": [0.0, 3.0, 3.0], "x": [0.0, 4.0, 4.0]})
    >>> r = bttf.track_motility(df, dt_s=60.0).iloc[0]
    >>> float(r.path_um), float(r.net_um), float(r.straightness)
    (5.0, 5.0, 1.0)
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
