"""Growth rates, doubling times and cell-cycle statistics.

Works on the per-cell table of track-labelled masks (`bttf.track_table`)
and the lineage.

Contents:

- `growth_rates`: exponential growth rate and doubling time per track.
- `instantaneous_growth`: rolling growth rate per row.
- `cell_cycles`: interdivision time and birth / division sizes.
- `population_growth`: cell number and biomass per frame.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .track.lineage import add_generations, children


def _size_col(table: pd.DataFrame, value: str | None) -> str:
    """Pick the size column of a table.

    Parameters
    ----------
    table : pd.DataFrame
        Table that may have `volume_um3` or `area_um2`.
    value : str or None
        Column asked for by the caller.

    Returns
    -------
    str
        `value` if given, else `volume_um3` if present, else `area_um2`.
    """
    if value:
        return value
    return "volume_um3" if "volume_um3" in table else "area_um2"


def _fit_log(t_h: np.ndarray, v: np.ndarray):
    """Fit an exponential `v = v0 exp(r t)` by a line on log(v).

    Parameters
    ----------
    t_h : np.ndarray
        Times, in h.
    v : np.ndarray
        Sizes; non-positive values are ignored.

    Returns
    -------
    tuple of float
        Rate per hour and R^2 (both NaN with fewer than two usable points).
    """
    ok = v > 0
    if ok.sum() < 2:
        return np.nan, np.nan
    y = np.log(v[ok])
    x = t_h[ok]
    r, c = np.polyfit(x, y, 1)
    pred = r * x + c
    ss = ((y - y.mean()) ** 2).sum()
    r2 = 1 - ((y - pred) ** 2).sum() / ss if ss > 0 else np.nan
    return r, r2


def growth_rates(table: pd.DataFrame, dt_s: float, value: str | None = None,
                 min_points: int = 3) -> pd.DataFrame:
    """Fit the exponential growth rate of every track.

    A line is fitted to log(size) against time for each track; the
    doubling time is `ln(2) / rate`.

    Parameters
    ----------
    table : pd.DataFrame
        Table with `track_id`, `t` and the size column.
    dt_s : float
        Frame interval, in s.
    value : str or None, optional
        Column to fit (`volume_um3`, `area_um2`, `length_um`, an intensity
        sum, ...); None means volume if present, else area (default None).
    min_points : int, optional
        Tracks with fewer detections give NaN (default 3).

    Returns
    -------
    pd.DataFrame
        One row per `track_id`: `n_points`, `rate_per_h`, `doubling_min`,
        `r2`, `size_first`, `size_last`.

    See Also
    --------
    instantaneous_growth : Rolling rate per row.
    population_growth : Rate of the whole population.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import bactothefuture as bttf
    >>> t = np.arange(5)
    >>> df = pd.DataFrame({"track_id": 1, "t": t,
    ...                    "volume_um3": 2.0 ** t})
    >>> g = bttf.growth_rates(df, dt_s=1800.0).iloc[0]
    >>> round(float(g.doubling_min), 1), round(float(g.r2), 2)
    (30.0, 1.0)
    """
    col = _size_col(table, value)
    rows = []
    for tid, g in table.sort_values("t").groupby("track_id"):
        v = g[col].to_numpy(float)
        th = g.t.to_numpy(float) * dt_s / 3600
        r, r2 = (_fit_log(th, v) if len(g) >= min_points
                 else (np.nan, np.nan))
        rows.append((tid, len(g), r, np.log(2) / r * 60 if r and r > 0
                     else np.nan, r2, v[0], v[-1]))
    return pd.DataFrame(rows, columns=["track_id", "n_points", "rate_per_h",
                                       "doubling_min", "r2", "size_first",
                                       "size_last"])


def instantaneous_growth(table: pd.DataFrame, dt_s: float,
                         value: str | None = None,
                         window: int = 3) -> pd.Series:
    """Estimate the growth rate of every row with a rolling log-linear fit.

    For each row, a line is fitted to log(size) against time over a
    centred window of the same track.

    Parameters
    ----------
    table : pd.DataFrame
        Table with `track_id`, `t` and the size column.
    dt_s : float
        Frame interval, in s.
    value : str or None, optional
        Size column; None means volume if present, else area
        (default None).
    window : int, optional
        Frames per rolling fit, centred (default 3).

    Returns
    -------
    pd.Series
        Growth rate in 1/h named `growth_per_h`, aligned with
        `table.index` (NaN for tracks shorter than two frames).

    See Also
    --------
    growth_rates : One rate per track.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import bactothefuture as bttf
    >>> t = np.arange(4)
    >>> df = pd.DataFrame({"track_id": 1, "t": t, "area_um2": 2.0 ** t})
    >>> r = bttf.instantaneous_growth(df, dt_s=3600.0)
    >>> r.round(2).tolist()
    [0.69, 0.69, 0.69, 0.69]
    """
    col = _size_col(table, value)
    out = pd.Series(np.nan, index=table.index, name="growth_per_h")
    for _, g in table.sort_values("t").groupby("track_id"):
        if len(g) < 2:
            continue
        y = np.log(g[col].clip(lower=1e-12).to_numpy(float))
        th = g.t.to_numpy(float) * dt_s / 3600
        h = window // 2
        for k, idx in enumerate(g.index):
            a, b = max(0, k - h), min(len(g), k + h + 1)
            if b - a >= 2:
                out[idx] = np.polyfit(th[a:b], y[a:b], 1)[0]
    return out


def cell_cycles(lineage: pd.DataFrame, table: pd.DataFrame, dt_s: float,
                value: str | None = None) -> pd.DataFrame:
    """Compute cell-cycle statistics per track.

    A cycle is **complete** when the track starts with a division (has a
    mother) and ends with one (has daughters): only then are the
    interdivision time and birth / division sizes meaningful.

    Parameters
    ----------
    lineage : pd.DataFrame
        Lineage with `label`, `t1`, `t2`, `parent`.
    table : pd.DataFrame
        Table with `track_id`, `t` and the size column.
    dt_s : float
        Frame interval, in s.
    value : str or None, optional
        Size column; None means volume if present, else area
        (default None).

    Returns
    -------
    pd.DataFrame
        One row per track: `generation`, `root`, `parent`, `complete`,
        `n_daughters`, `birth_t`, `division_t`, `cycle_min`, `birth_size`,
        `division_size`, `added_size`, `rate_per_h`, `doubling_min`.

    See Also
    --------
    growth_rates : Growth rate per track.

    Notes
    -----
    Plot `added_size` against `birth_size` to test adder / sizer / timer
    models.

    Examples
    --------
    >>> import pandas as pd
    >>> import bactothefuture as bttf
    >>> lin = pd.DataFrame({
    ...     "label": [1, 2, 3, 4, 5], "t1": [0, 3, 3, 6, 6],
    ...     "t2": [2, 5, 5, 8, 8], "parent": [0, 1, 1, 2, 2]})
    >>> spans = {1: (0, 2), 2: (3, 5), 3: (3, 5), 4: (6, 8), 5: (6, 8)}
    >>> rows = [(i, t, 1.0 + t) for i, (a, b) in spans.items()
    ...         for t in range(a, b + 1)]
    >>> tab = pd.DataFrame(rows, columns=["track_id", "t", "area_um2"])
    >>> c = bttf.cell_cycles(lin, tab, dt_s=60.0)
    >>> c.complete.tolist(), c.n_daughters.tolist()
    ([False, True, False, False, False], [2, 2, 0, 0, 0])
    >>> c.cycle_min.tolist()[1]
    3.0
    """
    col = _size_col(table, value)
    lin = add_generations(lineage)
    kids = children(lineage)
    gr = growth_rates(table, dt_s, col, min_points=2).set_index("track_id")
    first = table.sort_values("t").groupby("track_id")[col].first()
    last = table.sort_values("t").groupby("track_id")[col].last()
    out = pd.DataFrame({
        "track_id": lin.label.astype(int),
        "generation": lin.generation,
        "root": lin.root,
        "parent": lin.parent.astype(int),
        "n_daughters": [len(kids.get(int(i), [])) for i in lin.label],
        "birth_t": lin.t1,
        "division_t": lin.t2,
    })
    out["complete"] = (out.parent > 0) & (out.n_daughters >= 2)
    out["cycle_min"] = (out.division_t - out.birth_t + 1) * dt_s / 60
    out.loc[~out.complete, "cycle_min"] = np.nan
    out["birth_size"] = out.track_id.map(first)
    out["division_size"] = out.track_id.map(last)
    out["added_size"] = out.division_size - out.birth_size
    out["rate_per_h"] = out.track_id.map(gr.rate_per_h)
    out["doubling_min"] = out.track_id.map(gr.doubling_min)
    return out


def population_growth(table: pd.DataFrame, dt_s: float,
                      value: str | None = None) -> pd.DataFrame:
    """Count cells and sum biomass per frame, with exponential fits.

    Parameters
    ----------
    table : pd.DataFrame
        Table with `t` and the size column (tracked or not).
    dt_s : float
        Frame interval, in s.
    value : str or None, optional
        Size column; None means volume if present, else area
        (default None).

    Returns
    -------
    pd.DataFrame
        Indexed by `t` with `n_cells`, `biomass` and `time_min`. The fitted
        rates are stored in `.attrs`: `count_rate_per_h`,
        `biomass_rate_per_h` and `doubling_min`.

    See Also
    --------
    growth_rates : Rate per track.

    Examples
    --------
    >>> import pandas as pd
    >>> import bactothefuture as bttf
    >>> df = pd.DataFrame({"t": [0, 1, 1, 2, 2, 2, 2],
    ...                    "area_um2": [1.0] * 7})
    >>> p = bttf.population_growth(df, dt_s=3600.0)
    >>> p.n_cells.tolist(), round(float(p.attrs["count_rate_per_h"]), 2)
    ([1, 2, 4], 0.69)
    """
    col = _size_col(table, value)
    s = table.groupby("t").agg(n_cells=(col, "size"), biomass=(col, "sum"))
    s["time_min"] = s.index * dt_s / 60
    th = s.time_min.to_numpy() / 60
    rc, _ = _fit_log(th, s.n_cells.to_numpy(float))
    rb, _ = _fit_log(th, s.biomass.to_numpy(float))
    s.attrs = {"count_rate_per_h": rc, "biomass_rate_per_h": rb,
               "doubling_min": np.log(2) / rb * 60 if rb > 0 else np.nan}
    return s
