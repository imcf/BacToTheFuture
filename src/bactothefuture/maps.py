"""Biofilm architecture over time: where each cell sits and how it packs.

Gives every cell of a tracked or segmented movie its height above the
glass, its depth below the surface of the biofilm and a description of
its surroundings, then averages any column of the table against depth,
height or radius to show how it changes over time.

The "body" of the biofilm is the mask of its cells with small gaps closed
and enclosed holes filled. Its surface is where it meets the medium: the
glass and the borders of the image are not surface. The substrate is
assumed to be parallel to the image planes. Works in 2D (colonies) and
3D, with anisotropic voxels.

Contents:

- `add_architecture`: height, depth, density, order per cell and frame.
- `biofilm_map`: median of a column per time and depth, height or radius.
- `biofilm_shape`: thickness, roughness, surface, ... per frame.
- `plot_map`: kymograph of a `biofilm_map` table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from ._utils import as_spacing, pmap, require

_BY = ("depth_um", "height_um", "radius_um")
# voxel size in um of the grid the body of the biofilm is computed on
_BODY_UM = 0.2


def add_architecture(table: pd.DataFrame, masks, voxel_um,
                     radius_um: float = 2.0, substrate: str | None = "auto",
                     closing_um: float = 1.0) -> pd.DataFrame:
    """Add the place of every cell in the biofilm to a per-cell table.

    New columns:

    - `height_um`: distance of the cell centre from the substrate (3D).
    - `depth_um`: shortest distance from the cell centre to the surface of
      the body facing the medium; 0 for a centre outside the body, NaN
      when no surface is in the image.
    - `local_density`: fraction of a ball (disc in 2D) of `radius_um`
      around the centre that is filled by cells. Only the part of the ball
      inside the image and above the substrate counts.
    - `n_neighbours`: other cells with their centre within `radius_um`.
    - `local_order`: nematic order of the long axes of the cell and these
      neighbours, 0 (no common direction) to 1 (parallel); NaN for fewer
      than 3 cells.
    - `verticality`: \\|dir_z\\|, 1 for a cell standing on the substrate
      (3D).

    Parameters
    ----------
    table : pd.DataFrame
        From `track_table` or `measure_stack` of the same masks: `t` (frame
        index in `masks`), the centre `z`, `y`, `x` in um (no z in 2D) and
        `orientation` (2D) or `dir_z`, `dir_y`, `dir_x` (3D).
    masks : np.ndarray
        T(Z)YX labels.
    voxel_um : float or sequence of float
        Voxel size in um, one value or one per spatial axis.
    radius_um : float, optional
        Radius of the neighbourhood in um (default 2.0).
    substrate : {"auto", "low", "high"} or None, optional
        End of z where the glass is (3D). "auto" takes the end where the
        biofilm is widest, comparing the lowest and highest quarter of the
        occupied slices summed over the whole movie. The glass is at the
        first slice from that end holding at least 1% of the area of the
        fullest slice. None = no glass in the image: no `height_um`
        (default "auto").
    closing_um : float, optional
        Gaps between cells narrower than about twice this belong to the
        body (default 1.0).

    Returns
    -------
    pd.DataFrame
        Copy of `table` with the new columns. In 3D, `attrs["substrate"]`
        is the end used.

    See Also
    --------
    biofilm_map : Average a column against depth over time.
    biofilm_shape : Numbers for the biofilm as a whole.

    Notes
    -----
    The body is computed on voxels of about 0.2 um. Near the image border,
    the nearest surface may be out of view (depth too large) and
    neighbours are missed. `local_order` of few cells is above 0 by chance
    and means little for round cells.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> from bactothefuture.maps import add_architecture
    >>> m = np.zeros((1, 40, 40), int)
    >>> m[0, 10:30, 10:30] = 1
    >>> cells = bttf.measure_stack(m, 0.5)
    >>> out = add_architecture(cells, m, 0.5)
    >>> round(float(out.depth_um[0]), 1), float(out.local_density[0])
    (5.0, 1.0)
    """
    nd = np.ndim(masks[0]) if len(masks) else 2
    step = as_spacing(voxel_um, nd)
    names = ["z", "y", "x"][-nd:]
    out = table.copy()
    xyz = (table[names].to_numpy(float) if len(table)
           else np.zeros((0, nd)))
    axes = np.full((len(table), nd), np.nan)
    if nd == 3 and {"dir_z", "dir_y", "dir_x"} <= set(table):
        axes = table[["dir_z", "dir_y", "dir_x"]].to_numpy(float)
    elif nd == 2 and "orientation" in table:
        a = np.radians(table["orientation"].to_numpy(float))
        axes = np.c_[np.cos(a), np.sin(a)]  # (y, x), as scikit-image
    rows = table.groupby("t").indices if len(table) else {}
    frames = sorted(rows)
    if any(t != int(t) or not 0 <= t < len(masks) for t in frames):
        raise ValueError("column t must hold frame indices of the masks")
    end, plane = _substrate(masks, nd, substrate)

    def args(k):
        """Return the `_frame_cells` arguments of the k-th frame."""
        i = rows[frames[k]]
        return (np.asarray(masks[int(frames[k])]), xyz[i], axes[i], step,
                radius_um, end, plane, closing_um)

    cols = ["height_um", "depth_um", "local_density", "n_neighbours",
            "local_order"]
    res = np.full((len(table), len(cols)), np.nan)
    done = pmap(_frame_cells, len(frames), args, what="architecture")
    for t, r in zip(frames, done):
        res[rows[t]] = r
    for k, c in enumerate(cols):
        out[c] = res[:, k].copy()
    if not np.isnan(res[:, 3]).any():
        out["n_neighbours"] = res[:, 3].astype(int)
    out["verticality"] = np.abs(axes[:, 0]) if nd == 3 else np.nan
    if nd == 3:
        out.attrs["substrate"] = end
    return out


def _substrate(masks, nd: int, substrate: str | None) -> tuple:
    """Find at which end of z the glass is, and its first slice.

    Returns `(end, plane)`: "low", "high" or None, and the index of the
    first slice counted from that end.
    """
    if substrate not in ("auto", "low", "high", None):
        raise ValueError(f"unknown substrate {substrate!r}")
    if nd == 2 or substrate is None:
        return None, 0
    area = 0
    for t in range(len(masks)):
        area = area + np.array([np.count_nonzero(p)
                                for p in np.asarray(masks[t])])
    if not np.any(area):
        return ("low" if substrate == "auto" else substrate), 0
    used = np.flatnonzero(area >= 0.01 * area.max())
    if substrate == "auto":
        lo, hi = used[0], used[-1] + 1
        q = max(1, (hi - lo) // 4)
        substrate = ("low" if area[lo:lo + q].sum()
                     >= area[hi - q:hi].sum() else "high")
    plane = used[0] if substrate == "low" else len(area) - 1 - used[-1]
    return substrate, int(plane)


def _above_glass(labels: np.ndarray, end: str | None, plane: int):
    """Return the frame from the glass upwards, as a view."""
    if end == "high":
        labels = labels[::-1]
    return labels[plane:] if end else labels


def _body(labels: np.ndarray, step: np.ndarray, closing_um: float,
          glass: bool) -> tuple:
    """Compute the body of the biofilm on a coarser grid, cropped.

    Parameters
    ----------
    labels : np.ndarray
        (Z)YX labels, starting at the glass if `glass`.
    step : np.ndarray
        Voxel size in um per axis.
    closing_um : float
        Radius of the closing in um.
    glass : bool
        The first z slice lies on the glass.

    Returns
    -------
    tuple
        `(body, start, factor)`: boolean mask, index of its first voxel in
        `labels` and voxels of `labels` per voxel of the mask, per axis.
        `body` is None without cells.
    """
    nd = labels.ndim
    f = np.maximum(1, (_BODY_UM / step + 1e-6).astype(int))
    if labels.ndim == 3:
        used = [np.zeros(n, bool) for n in labels.shape]
        for k, p in enumerate(labels):
            used[0][k] = p.any()
            used[1] |= p.any(1)
            used[2] |= p.any(0)
    else:
        used = [labels.any(1), labels.any(0)]
    if not used[0].any():
        return None, np.zeros(nd, int), f
    margin = np.ceil(closing_um / step).astype(int) + 2 * f
    start, stop = np.zeros(nd, int), np.zeros(nd, int)
    for a in range(nd):
        i = np.flatnonzero(used[a])
        start[a] = max(0, i[0] - margin[a])
        stop[a] = min(labels.shape[a], i[-1] + 1 + margin[a])
    if glass:
        start[0] = 0
    sub = labels[tuple(map(slice, start, stop))]
    shape = -(-np.array(sub.shape) // f)
    body = np.zeros(shape, bool)
    # a slab at a time, to keep the memory low
    for k in range(shape[0]):
        slab = sub[k * f[0]:(k + 1) * f[0]] > 0
        slab = np.pad(slab, [(0, n * g - m) for n, g, m in
                             zip((1, *shape[1:]), f, slab.shape)], "edge")
        parts = slab.reshape([v for n, g in zip((1, *shape[1:]), f)
                              for v in (n, g)])
        body[k] = parts.mean(tuple(range(1, 2 * nd, 2)))[0] >= 0.5
    fine = step * f
    if closing_um > 0 and body.any():
        n = np.ceil(closing_um / fine).astype(int) + 1
        pad = [(v, v) for v in n]
        big = body
        if glass:  # mirrored below the glass
            big = np.pad(big, [(n[0], 0)] + [(0, 0)] * (nd - 1),
                         "symmetric")
            pad[0] = (0, n[0])
        big = np.pad(big, pad, "edge")
        big = _close(big, fine, closing_um)
        body = big[tuple(slice(v, v + m) for v, m in zip(n, shape))]
    if glass:  # holes closed off by the glass are not surface either
        floor = [(1, 0)] + [(0, 0)] * (nd - 1)
        body = ndi.binary_fill_holes(
            np.pad(body, floor, constant_values=True))[1:]
    else:
        body = ndi.binary_fill_holes(body)
    return body, start, f


def _close(mask: np.ndarray, step: np.ndarray, radius: float,
           tile: int = 128) -> np.ndarray:
    """Close gaps of a mask with a ball of `radius` um.

    One strip along y at a time: the distance transform needs much more
    memory than the mask.
    """
    # a closed voxel depends on the mask within twice the radius
    m = 2 * (int(radius / step[-2]) + 1)
    out = np.zeros_like(mask)
    for y in range(0, mask.shape[-2], tile):
        lo = max(0, y - m)
        part = mask[..., lo:y + tile + m, :]
        if not part.any():
            continue
        part = ndi.distance_transform_edt(~part, sampling=step) <= radius
        if not part.all():
            part = ndi.distance_transform_edt(part, sampling=step) > radius
        out[..., y:y + tile, :] = part[..., y - lo:y - lo + tile, :]
    return out


def _surface_points(body: np.ndarray, start, factor, step) -> np.ndarray:
    """Return the middle of every face between body and medium, in um."""
    pts = []
    for a in range(body.ndim):
        low = [slice(None)] * body.ndim
        high = list(low)
        low[a], high[a] = slice(None, -1), slice(1, None)
        i = np.argwhere(body[tuple(low)] != body[tuple(high)])
        p = start + i * factor + (factor - 1) / 2
        p[:, a] += factor[a] / 2
        pts.append(p * step)
    return np.concatenate(pts)


def _density(labels: np.ndarray, center: np.ndarray, step: np.ndarray,
             radius: float) -> float:
    """Return the filled fraction of the ball around one centre."""
    lo = np.maximum(np.ceil((center - radius) / step), 0).astype(int)
    hi = np.minimum(np.floor((center + radius) / step) + 1,
                    labels.shape).astype(int)
    if (hi <= lo).any():
        return np.nan
    d2 = sum(np.ix_(*[(np.arange(a, b) * s - c) ** 2
                      for a, b, s, c in zip(lo, hi, step, center)]))
    ball = d2 <= radius ** 2
    n = np.count_nonzero(ball)
    if not n:
        return np.nan
    cells = labels[tuple(map(slice, lo, hi))] > 0
    return np.count_nonzero(cells & ball) / n


def _frame_cells(labels, xyz, axes, step, radius, end, plane, closing_um):
    """Measure the surroundings of the cells of one frame.

    Returns an array (n_cells, 5): height, depth, density, number of
    neighbours and order.
    """
    nd = labels.ndim
    res = np.full((len(xyz), 5), np.nan)
    xyz = xyz.copy()
    if end == "high":
        xyz[:, 0] = (len(labels) - 1) * step[0] - xyz[:, 0]
    if end:
        xyz[:, 0] -= plane * step[0]
        res[:, 0] = np.maximum(xyz[:, 0] + step[0] / 2, 0)
    labels = _above_glass(labels, end, plane)
    good = np.flatnonzero(np.isfinite(xyz).all(1))
    if not len(good):
        return res
    body, start, f = _body(labels, step, closing_um, end is not None)
    if body is not None:
        pts = _surface_points(body, start, f, step)
        if len(pts):
            depth = cKDTree(pts).query(xyz[good])[0]
            i = np.floor((xyz[good] / step - start + 0.5) / f).astype(int)
            inside = ((i >= 0) & (i < body.shape)).all(1)
            inside[inside] = body[tuple(i[inside].T)]
            res[good, 1] = np.where(inside, depth, 0.0)
    tree = cKDTree(xyz[good])
    for k, near in zip(good, tree.query_ball_point(xyz[good], radius)):
        res[k, 2] = _density(labels, xyz[k], step, radius)
        res[k, 3] = len(near) - 1
        v = axes[good[near]]
        v = v[np.isfinite(v).all(1)]
        if len(v) >= 3 and np.isfinite(axes[k]).all():
            top = np.linalg.eigvalsh(v.T @ v / len(v))[-1]
            res[k, 4] = np.clip((nd * top - 1) / (nd - 1), 0, 1)
    return res


def biofilm_map(table: pd.DataFrame, value: str, dt_s: float | None = None,
                by: str = "depth_um", bin_um: float = 1.0,
                min_cells: int = 3) -> pd.DataFrame:
    """Summarise one column per frame and per depth, height or radius.

    Parameters
    ----------
    table : pd.DataFrame
        Per cell and frame, with `t`, `value` and `by`, e.g. from
        `add_architecture`.
    value : str
        Column to summarise, e.g. "growth_rate_per_h" or "local_order".
    dt_s : float or None, optional
        Frame interval in s, to add `time_h` (default None).
    by : {"depth_um", "height_um", "radius_um"}, optional
        Position to bin (default "depth_um"). "radius_um" is the distance
        in the yx plane from the mean cell centre of the frame, computed
        from `y` and `x` unless the table has this column.
    bin_um : float, optional
        Width of the bins in um, starting at 0 (default 1.0).
    min_cells : int, optional
        Bins with fewer cells with a value are NaN (default 3).

    Returns
    -------
    pd.DataFrame
        One row per frame and bin: `t`, `time_h` (with `dt_s`), the bin
        centre under the name of `by`, `median`, `q25`, `q75`, `n_cells`.
        Every frame of the table has the same bins.

    See Also
    --------
    plot_map : Draw it.

    Examples
    --------
    >>> import pandas as pd
    >>> from bactothefuture.maps import biofilm_map
    >>> cells = pd.DataFrame({"t": 0, "depth_um": [0.2, 0.5, 0.8, 1.5],
    ...                       "speed": [1.0, 2.0, 6.0, 9.0]})
    >>> out = biofilm_map(cells, "speed")
    >>> out[["depth_um", "median", "n_cells"]].values.tolist()
    [[0.5, 2.0, 3.0], [1.5, nan, 1.0]]
    """
    if by not in _BY:
        raise ValueError(f"by must be one of {_BY}, not {by!r}")
    t = table["t"].to_numpy()
    if by == "radius_um" and by not in table:
        mid = table.groupby("t")[["y", "x"]].transform("mean")
        pos = np.hypot(table["y"] - mid["y"], table["x"] - mid["x"])
    else:
        pos = table[by]
    d = pd.DataFrame({"t": t, "pos": np.asarray(pos, float),
                      "v": np.asarray(table[value], float)}).dropna()
    d["bin"] = np.maximum(d.pos // bin_um, 0).astype(int)
    frames = np.unique(t)
    n_bins = int(d["bin"].max()) + 1 if len(d) else 0
    index = pd.MultiIndex.from_product([frames, range(n_bins)],
                                       names=["t", "bin"])
    g = d.groupby(["t", "bin"]).v
    stats = pd.DataFrame({"median": g.median(), "q25": g.quantile(0.25),
                          "q75": g.quantile(0.75)}).reindex(index)
    n = g.size().reindex(index, fill_value=0)
    stats.loc[n < max(min_cells, 1)] = np.nan
    out = stats.astype(float).reset_index()
    out.insert(1, by, (out.pop("bin") + 0.5) * bin_um)
    if dt_s is not None:
        out.insert(1, "time_h", out.t * dt_s / 3600)
    out["n_cells"] = n.to_numpy().astype(int)
    return out


def biofilm_shape(masks, voxel_um, substrate: str | None = "auto",
                  closing_um: float = 1.0,
                  base_um: float = 1.0) -> pd.DataFrame:
    """Measure the biofilm as a whole, one row per frame.

    In 3D:

    - `n_cells`, `biovolume_um3`.
    - `footprint_um2`: area of the cells seen from above.
    - `max_thickness_um`, `mean_thickness_um`: height of the highest cell
      voxel above the substrate (voids below it included), over the
      footprint.
    - `roughness`: mean of \\|thickness - mean\\| / mean over the footprint
      (COMSTAT, Heydorn et al. 2000, which also counts bare pixels).
    - `surface_um2`, `surface_to_volume`: area of the body facing the
      medium, and per biovolume (1/um).
    - `base_coverage`: fraction of the image covered by cells within
      `base_um` of the substrate.

    In 2D: `n_cells`, `area_um2` (cells), `footprint_um2` (body),
    `perimeter_um` (body), `perimeter_to_area` (per um of cell area) and
    `base_coverage` (fraction of the image covered by cells).

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels.
    voxel_um : float or sequence of float
        Voxel size in um, one value or one per spatial axis.
    substrate : {"auto", "low", "high"} or None, optional
        See `add_architecture`. With None, thickness is the extent of the
        cells along z and `base_coverage` is NaN (default "auto").
    closing_um : float, optional
        See `add_architecture` (default 1.0).
    base_um : float, optional
        Height of the base layer in um (default 1.0).

    Returns
    -------
    pd.DataFrame
        One row per frame, `t` first. Empty frames have 0 cells and sizes
        and NaN ratios and thickness.

    Notes
    -----
    The surface is meshed on voxels of about 0.2 um, typically within
    10% of the true area of a smooth surface.

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.maps import biofilm_shape
    >>> m = np.zeros((1, 8, 10, 10), int)
    >>> m[0, :4] = 1
    >>> s = biofilm_shape(m, 0.5).iloc[0]
    >>> float(s.mean_thickness_um), float(s.roughness)
    (2.0, 0.0)
    >>> float(s.surface_um2), float(s.base_coverage)
    (25.0, 1.0)
    """
    nd = np.ndim(masks[0]) if len(masks) else 2
    step = as_spacing(voxel_um, nd)
    end, plane = _substrate(masks, nd, substrate)

    def args(t):
        """Return the `_frame_shape` arguments of frame `t`."""
        return (np.asarray(masks[t]), step, end, plane, closing_um, base_um)

    rows = pmap(_frame_shape, len(masks), args, what="biofilm shape")
    out = pd.DataFrame(rows)
    out.insert(0, "t", np.arange(len(masks)))
    if nd == 3:
        out.attrs["substrate"] = end
    return out


def _frame_shape(labels, step, end, plane, closing_um, base_um) -> dict:
    """Measure the biofilm of one frame, see `biofilm_shape`."""
    nd = labels.ndim
    full = _above_glass(labels, end, 0)
    ids = np.unique(np.concatenate([np.unique(p) for p in full]))
    size = np.count_nonzero(labels) * float(np.prod(step))
    labels = _above_glass(labels, end, plane)
    body, start, f = _body(labels, step, closing_um, end is not None)
    area = _surface_area(body, step * f)
    ratio = area / size if size else np.nan
    n_cells = int(np.count_nonzero(ids))
    if nd == 2:
        inside = 0.0
        if body is not None:
            inside = np.count_nonzero(body) * float(np.prod(step * f))
        return {"n_cells": n_cells, "area_um2": size,
                "footprint_um2": inside, "perimeter_um": area,
                "perimeter_to_area": ratio,
                "base_coverage": np.count_nonzero(labels) / labels.size}
    top = np.zeros(labels.shape[1:], np.int32)
    low = np.full(labels.shape[1:], len(labels), np.int32)
    base = np.zeros(labels.shape[1:], bool)
    n_base = max(1, int(round(base_um / step[0])))
    for k, p in enumerate(labels):
        fg = p > 0
        top[fg] = k + 1
        np.minimum(low, k, out=low, where=fg)
        if k < n_base:
            base |= fg
    cover = top > 0
    h = top[cover] * step[0]
    if not end:
        h = h - low[cover] * step[0]
    mean = h.mean() if h.size else np.nan
    return {"n_cells": n_cells, "biovolume_um3": size,
            "footprint_um2": np.count_nonzero(cover) * step[1] * step[2],
            "max_thickness_um": h.max() if h.size else np.nan,
            "mean_thickness_um": mean,
            "roughness": (np.abs(h - mean).mean() / mean if h.size
                          else np.nan),
            "surface_um2": area, "surface_to_volume": ratio,
            "base_coverage": base.mean() if end else np.nan}


def _surface_area(body: np.ndarray | None, step: np.ndarray) -> float:
    """Return the area (3D) or length (2D) of the surface of the body.

    Meshes and contours stay open at the borders of the array, so these
    and the glass are not counted.
    """
    from skimage.measure import (find_contours, marching_cubes,
                                 mesh_surface_area)

    if body is None or not body.any():
        return 0.0
    if body.all():
        return np.nan
    # repeat the first row and column: n voxels then span n voxel widths
    pad = [(0, 0)] * (body.ndim - 2) + [(1, 0), (1, 0)]
    vol = np.pad(body, pad, "edge").astype(np.float32)
    if min(vol.shape) < 2:
        return np.nan
    if body.ndim == 2:
        return float(sum(np.linalg.norm(np.diff(c * step, axis=0),
                                        axis=1).sum()
                         for c in find_contours(vol, 0.5)))
    v, faces, *_ = marching_cubes(vol, 0.5, spacing=tuple(step))
    return float(mesh_surface_area(v, faces))


def plot_map(map_table: pd.DataFrame, ax=None, column: str = "median",
             label: str | None = None, cmap: str = "viridis",
             vmin: float | None = None, vmax: float | None = None):
    """Draw a `biofilm_map` table as a kymograph.

    Time goes to the right, depth downwards from the surface (height and
    radius upwards), colour shows the value. Bins without a value stay
    blank.

    Parameters
    ----------
    map_table : pd.DataFrame
        From `biofilm_map`.
    ax : matplotlib.axes.Axes or None, optional
        Axes to draw on (default None, a new figure).
    column : str, optional
        Column shown as colour (default "median").
    label : str or None, optional
        Label of the colour bar; None = `column` (default None).
    cmap : str, optional
        Matplotlib colour map (default "viridis").
    vmin, vmax : float or None, optional
        Limits of the colour scale (default None, from the data).

    Returns
    -------
    matplotlib.axes.Axes
        The axes holding the map.

    Examples
    --------
    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import pandas as pd
    >>> from bactothefuture.maps import biofilm_map, plot_map
    >>> cells = pd.DataFrame({"t": [0, 1], "depth_um": 0.5, "v": 1.0})
    >>> ax = plot_map(biofilm_map(cells, "v", min_cells=1))
    >>> ax.get_ylabel()
    'depth (um)'
    """
    plt = require("matplotlib.pyplot")
    by = next(c for c in _BY if c in map_table)
    x = "time_h" if "time_h" in map_table else "t"
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4))
    ax.set_xlabel("time (h)" if x == "time_h" else "frame")
    ax.set_ylabel(by.replace("_um", " (um)"))
    if not len(map_table):
        return ax
    grid = map_table.pivot(index=by, columns="t", values=column)
    # missing frames stay blank instead of being stretched over
    t = np.arange(grid.columns.min(), grid.columns.max() + 1)
    grid = grid.reindex(columns=t)
    unit = 1.0
    if x == "time_h":
        later = map_table[map_table.t != 0]
        unit = float((later.time_h / later.t).iloc[0]) if len(later) else 1.0
    half = (grid.index[1] - grid.index[0] if len(grid) > 1
            else 2 * grid.index[0]) / 2
    edges_x = np.append(t - 0.5, t[-1] + 0.5) * unit
    edges_y = np.append(grid.index - half, grid.index[-1] + half)
    mesh = ax.pcolormesh(edges_x, edges_y, grid.to_numpy(float), cmap=cmap,
                         vmin=vmin, vmax=vmax)
    if by == "depth_um":
        ax.set_ylim(edges_y[-1], edges_y[0])
    ax.figure.colorbar(mesh, ax=ax, label=label or column)
    return ax
