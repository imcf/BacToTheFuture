"""Growth rates, doubling times and cell-cycle statistics.

Works on the per-cell table of track-labelled masks
(:func:`bactothefuture.measure.track_table`) and the lineage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .track.lineage import add_generations, children


def _size_col(table: pd.DataFrame, value: str | None) -> str:
    if value:
        return value
    return "volume_um3" if "volume_um3" in table else "area_um2"


def _fit_log(t_h: np.ndarray, v: np.ndarray):
    """Exponential fit v = v0 exp(r t): (rate per hour, R^2)."""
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
    """Exponential growth rate of every track.

    Parameters:
        table (pd.DataFrame): track_id, t and the size column.
        dt_s (float): Frame interval (s).
        value (str | None): Column to fit ("volume_um3", "area_um2",
            "length_um", an intensity sum, ...). Default: volume / area.
        min_points (int): Fewer detections give NaN.

    Returns:
        pd.DataFrame: per track_id: n_points, rate_per_h, doubling_min,
        r2, size_first, size_last.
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
    """Per-row growth rate (1/h): rolling slope of log(size) over time.

    Parameters:
        table (pd.DataFrame): track_id, t and the size column.
        dt_s (float): Frame interval (s).
        value (str | None): Size column (default volume / area).
        window (int): Frames per rolling fit (centred).

    Returns:
        pd.Series: Aligned with ``table.index`` (NaN at track ends).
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
    """Cell-cycle statistics per track.

    A cycle is **complete** when the track starts with a division (has a
    mother) and ends with one (has daughters): only then are the
    interdivision time and birth / division sizes meaningful.

    Parameters:
        lineage (pd.DataFrame): label, t1, t2, parent.
        table (pd.DataFrame): track_id, t and the size column.
        dt_s (float): Frame interval (s).
        value (str | None): Size column (default volume / area).

    Returns:
        pd.DataFrame: per track: generation, root, complete, n_daughters,
        birth_t, division_t, cycle_min, birth_size, division_size,
        added_size, rate_per_h, doubling_min. Plot ``added_size`` against
        ``birth_size`` to test adder / sizer / timer models.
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
    """Cell number and total biomass per frame, with exponential fits.

    Parameters:
        table (pd.DataFrame): t and the size column (tracked or not).
        dt_s (float): Frame interval (s).
        value (str | None): Size column (default volume / area).

    Returns:
        pd.DataFrame indexed by t: n_cells, biomass, time_min. The fitted
        rates are in ``.attrs`` (``count_rate_per_h``,
        ``biomass_rate_per_h``, ``doubling_min``).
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
