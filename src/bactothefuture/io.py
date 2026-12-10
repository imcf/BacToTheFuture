"""Read microscopy files and write results (TIFF, CTC, TrackMate).

Contents:

- `load_image`: open any microscopy file as a lazy TCZYX array.
- `save_tif`: ImageJ-compatible TIFF with axes and voxel size.
- `write_ctc`, `read_ctc`: Cell Tracking Challenge folders.
- `export_trackmate`: TrackMate XML for Fiji.
- `tracks_to_napari`: data and graph for `viewer.add_tracks`.
"""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
import pandas as pd

from ._utils import as_spacing, require


def load_image(path, scene: int | str | None = None):
    """Open a microscopy file as a lazy TCZYX array.

    Uses `bioio` (czi, nd2, lif, ome-tiff, ...) when installed, otherwise
    `tifffile` for plain TIFF files. OME-TIFF voxel sizes are converted to
    um whatever unit the file uses.

    Parameters
    ----------
    path : str or Path
        Image file.
    scene : int or str or None, optional
        Scene / series to open, `bioio` only (default None).

    Returns
    -------
    array : np.ndarray
        TCZYX array (dask with `bioio`, numpy otherwise).
    voxel_um : tuple
        Voxel size (z, y, x) in um, None for missing entries.
    channels : list of str
        Channel names.

    Raises
    ------
    ImportError
        If the file is not a TIFF and `bioio` is not installed.

    See Also
    --------
    save_tif : Write a TIFF.

    Examples
    --------
    >>> import tempfile, os
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> with tempfile.TemporaryDirectory() as d:
    ...     p = os.path.join(d, "a.tif")
    ...     bttf.save_tif(p, np.zeros((2, 8, 8), np.uint16), "TYX",
    ...                   voxel_um=0.5)
    ...     arr, voxel, names = bttf.load_image(p)
    >>> arr.shape, voxel[1:], names  # doctest: +SKIP
    ((2, 1, 1, 8, 8), (0.5, 0.5), ['C0'])
    """
    path = Path(path)
    try:
        from bioio import BioImage
    except ImportError:
        if path.suffix.lower() not in (".tif", ".tiff"):
            require("bioio")  # raises with the install hint
        return _load_tiff(path)
    img = BioImage(path)
    if scene is not None:
        img.set_scene(scene)
    pps = img.physical_pixel_sizes
    voxel = (pps.Z, pps.Y, pps.X)
    if path.name.lower().endswith((".ome.tif", ".ome.tiff")):
        # bioio returns OME-TIFF sizes in the file's unit (nm, mm, ...)
        px = img.ome_metadata.images[img.current_scene_index].pixels
        units = (px.physical_size_z_unit, px.physical_size_y_unit,
                 px.physical_size_x_unit)
        voxel = tuple(_to_um(v, getattr(u, "value", u))
                      for v, u in zip(voxel, units))
    return img.dask_data, voxel, list(img.channel_names)


_UM_PER = {"pm": 1e-6, "nm": 1e-3, "um": 1.0, "µm": 1.0, "μm": 1.0,
           "micron": 1.0, "microns": 1.0, "mm": 1e3, "cm": 1e4, "m": 1e6}


def _to_um(value, unit):
    """Convert a length to um.

    Parameters
    ----------
    value : float or None
        Length in `unit`; None is passed through.
    unit : str or None
        One of the units in `_UM_PER`, None meaning um.

    Returns
    -------
    float or None
        Length in um.

    Raises
    ------
    ValueError
        If the unit is unknown.
    """
    if value is None:
        return None
    unit = "um" if unit is None else str(unit).strip().replace("\\u00B5", "µ")
    if unit not in _UM_PER:
        raise ValueError(f"unknown length unit {unit!r}: set the voxel size "
                         "by hand")
    return float(value) * _UM_PER[unit]


def _load_tiff(path: Path):
    """Load a TIFF as TCZYX, reading the voxel size from ImageJ / OME metadata.

    Parameters
    ----------
    path : Path
        TIFF file.

    Returns
    -------
    tuple
        TCZYX numpy array, voxel size (z, y, x) in um (None when unknown)
        and channel names.
    """
    import tifffile

    with tifffile.TiffFile(path) as tf:
        s = tf.series[0]
        arr, axes = s.asarray(), s.axes.upper().replace("S", "C")
        res = (None, None, None)
        if tf.imagej_metadata:
            md = tf.imagej_metadata
            tag = tf.pages[0].tags.get("XResolution")
            xy = tag.value[1] / tag.value[0] if tag else None
            unit = md.get("unit")
            res = tuple(_to_um(v, unit) for v in (md.get("spacing"), xy, xy))
        elif tf.is_ome:
            px = tifffile.xml2dict(tf.ome_metadata)["OME"]["Image"]
            px = (px[0] if isinstance(px, list) else px)["Pixels"]
            res = tuple(_to_um(px.get(f"PhysicalSize{a}"),
                               px.get(f"PhysicalSize{a}Unit"))
                        for a in "ZYX")
    for ax in "TCZYX":
        if ax not in axes:
            arr = arr[None]
            axes = ax + axes
    arr = np.moveaxis(arr, [axes.index(a) for a in "TCZYX"], range(5))
    names = [f"C{i}" for i in range(arr.shape[1])]
    return arr, res, names


def list_scenes(path) -> list[str]:
    """Return the scene / series names of a microscopy file.

    Uses `bioio` when installed; falls back to `["0"]` for plain TIFF
    files.

    Parameters
    ----------
    path : str or Path
        Image file.

    Returns
    -------
    list of str
        Scene identifiers in file order.

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> from bactothefuture.io import list_scenes
    >>> with tempfile.TemporaryDirectory() as d:
    ...     p = os.path.join(d, "a.tif")
    ...     bttf.save_tif(p, np.zeros((2, 8, 8), np.uint16), "TYX")
    ...     len(list_scenes(p)) >= 1
    True
    """
    path = Path(path)
    try:
        from bioio import BioImage
    except ImportError:
        if path.suffix.lower() not in (".tif", ".tiff"):
            require("bioio")
        return ["0"]
    return list(BioImage(path).scenes)


def save_tif(path, data: np.ndarray, axes: str = "TZYX",
             voxel_um=None) -> None:
    """Write an ImageJ-compatible TIFF with axes and voxel size.

    Integer and boolean arrays are stored as uint16; other arrays as
    float32. Labels above 65535 are stored as uint32 in an OME-TIFF
    instead, as ImageJ TIFFs cannot hold 32-bit integers; axes and voxel
    size are kept (Fiji opens it with Bio-Formats).

    Parameters
    ----------
    path : str or Path
        Output file.
    data : np.ndarray
        Array to save; labels are stored as uint16 when they fit (uint32
        otherwise), float images as float32.
    axes : str, optional
        Axes of `data` in ImageJ order, e.g. "TZYX" or "TYX"
        (default "TZYX").
    voxel_um : float or sequence of float or None, optional
        Voxel size in um for the metadata (default None).

    See Also
    --------
    load_image : Read it back.

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np
    >>> import tifffile
    >>> import bactothefuture as bttf
    >>> with tempfile.TemporaryDirectory() as d:
    ...     p = os.path.join(d, "a.tif")
    ...     bttf.save_tif(p, np.ones((2, 8, 8), int), "TYX", voxel_um=0.5)
    ...     tifffile.imread(p).dtype.name
    'uint16'

    Labels above 65535 keep their values and the voxel size:

    >>> with tempfile.TemporaryDirectory() as d:
    ...     p = os.path.join(d, "big.tif")
    ...     bttf.save_tif(p, np.full((2, 8, 8), 70000), "TYX", voxel_um=0.5)
    ...     with tifffile.TiffFile(p) as f:
    ...         a = f.asarray()
    ...         ome = f.ome_metadata
    ...     print(a.dtype.name, int(a.max()), 'PhysicalSizeX="0.5"' in ome)
    uint32 70000 True
    """
    import tifffile

    data = np.asarray(data)
    if data.dtype.kind in "iub":
        dtype = np.uint16 if data.max(initial=0) < 2 ** 16 else np.uint32
        data = data.astype(dtype)
    else:
        data = data.astype(np.float32)
    n = sum(a in "ZYX" for a in axes)
    s = None if voxel_um is None else as_spacing(voxel_um, n)
    if data.dtype == np.uint32:
        # ImageJ cannot store 32-bit integers: OME-TIFF keeps the axes and
        # voxel size (Fiji opens it with Bio-Formats)
        md = {"axes": axes}
        if s is not None:
            md.update({f"PhysicalSize{a}": float(v)
                       for a, v in zip("ZYX"[-n:], s)})
            md.update({f"PhysicalSize{a}Unit": "µm" for a in "ZYX"[-n:]})
        tifffile.imwrite(path, data, ome=True, metadata=md)
        return
    kw, md = {}, {"axes": axes}
    if s is not None:
        kw["resolution"] = (1 / s[-1], 1 / s[-2])
        md["unit"] = "um"
        if n == 3:
            md["spacing"] = float(s[0])
    tifffile.imwrite(path, data, imagej=True, metadata=md, **kw)


# --------------------------------------------------------------------------
# Cell Tracking Challenge format
# --------------------------------------------------------------------------
def write_ctc(masks: np.ndarray, lineage: pd.DataFrame, folder,
              txt: str = "res_track.txt") -> Path:
    """Write masks and lineage in Cell Tracking Challenge format.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX masks labelled by track id.
    lineage : pd.DataFrame
        Lineage with `label`, `t1`, `t2`, `parent`.
    folder : str or Path
        Output folder, created if missing; frames are written as
        `mask000.tif`, ...
    txt : str, optional
        Lineage file name: "res_track.txt" for results, "man_track.txt" for
        ground truth (default "res_track.txt").

    Returns
    -------
    Path
        The folder.

    See Also
    --------
    read_ctc : Read a CTC folder back.

    Examples
    --------
    >>> import tempfile
    >>> import bactothefuture as bttf
    >>> imgs, labs, lin = bttf.synthetic_movie(n_t=2, shape=(32, 32), n=1)
    >>> with tempfile.TemporaryDirectory() as d:
    ...     f = bttf.write_ctc(labs, lin, d)
    ...     print(sorted(p.name for p in f.iterdir())[-3:])
    ['mask000.tif', 'mask001.tif', 'res_track.txt']
    """
    import tifffile

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    nd = len(str(max(len(masks) - 1, 999)))
    for t, m in enumerate(masks):
        tifffile.imwrite(folder / f"mask{t:0{nd}d}.tif",
                         np.asarray(m).astype(np.uint16))
    lineage[["label", "t1", "t2", "parent"]].astype(int).to_csv(
        folder / txt, sep=" ", header=False, index=False)
    return folder


def read_ctc(folder, txt: str | None = None):
    """Read a Cell Tracking Challenge result or ground-truth folder.

    Parameters
    ----------
    folder : str or Path
        Folder with `mask*.tif` (or `man_track*.tif`) frames and a
        `*_track.txt` lineage file.
    txt : str or None, optional
        Lineage file name; found automatically when None (default None).

    Returns
    -------
    masks : np.ndarray
        T(Z)YX int32 masks.
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.

    See Also
    --------
    write_ctc : Write a CTC folder.

    Examples
    --------
    >>> import tempfile
    >>> import bactothefuture as bttf
    >>> imgs, labs, lin = bttf.synthetic_movie(n_t=2, shape=(32, 32), n=1)
    >>> with tempfile.TemporaryDirectory() as d:
    ...     _ = bttf.write_ctc(labs, lin, d)
    ...     masks, lin2 = bttf.read_ctc(d)
    >>> masks.shape, lin2.columns.tolist()
    ((2, 32, 32), ['label', 't1', 't2', 'parent'])
    """
    import tifffile

    folder = Path(folder)
    files = sorted(folder.glob("mask*.tif")) or sorted(
        folder.glob("man_track*.tif"))
    masks = np.stack([tifffile.imread(f) for f in files]).astype(np.int32)
    if txt is None:
        txt = next(p.name for p in folder.glob("*_track.txt"))
    lin = pd.read_csv(folder / txt, sep=r"\s+", header=None,
                      names=["label", "t1", "t2", "parent"])
    return masks, lin


# --------------------------------------------------------------------------
# TrackMate
# --------------------------------------------------------------------------
_SPOT_FEATURES = [
    ("QUALITY", "Quality", "QUALITY", "false"),
    ("POSITION_X", "X", "POSITION", "false"),
    ("POSITION_Y", "Y", "POSITION", "false"),
    ("POSITION_Z", "Z", "POSITION", "false"),
    ("POSITION_T", "T", "TIME", "false"),
    ("FRAME", "Frame", "NONE", "true"),
    ("RADIUS", "Radius", "LENGTH", "false"),
    ("VISIBILITY", "Visibility", "NONE", "true"),
]
_EDGE_FEATURES = [
    ("SPOT_SOURCE_ID", "Source spot ID", "NONE", "true"),
    ("SPOT_TARGET_ID", "Target spot ID", "NONE", "true"),
    ("LINK_COST", "Edge cost", "COST", "false"),
]
_TRACK_FEATURES = [
    ("TRACK_ID", "Track ID", "NONE", "true"),
    ("TRACK_INDEX", "Track index", "NONE", "true"),
]


def _features(tag: str, feats) -> list[str]:
    """Return the XML lines declaring the TrackMate features of one tag.

    Parameters
    ----------
    tag : str
        Enclosing tag, e.g. "SpotFeatures".
    feats : iterable of tuple
        (feature, name, dimension, isint) entries.

    Returns
    -------
    list of str
        XML lines.
    """
    out = [f"      <{tag}>"]
    for f, name, dim, isint in feats:
        out.append(f'        <Feature feature="{f}" name="{name}" '
                   f'shortname="{name}" dimension="{dim}" '
                   f'isint="{isint}" />')
    out.append(f"      </{tag}>")
    return out


def export_trackmate(table: pd.DataFrame, lineage: pd.DataFrame | None,
                     path, dt_s: float = 1.0,
                     image_path: str | None = None) -> Path:
    """Write tracks as a TrackMate XML file (open in Fiji > TrackMate).

    One spot per cell and frame, edges between consecutive detections of a
    track and from a mother's last spot to each daughter's first spot.
    TrackMate tracks are lineage trees (a mother and all its descendants).

    Parameters
    ----------
    table : pd.DataFrame
        From `bttf.measure` on track-labelled masks: `track_id`, `t`,
        (`z`,) `y`, `x` in um, and optionally `volume_um3` / `area_um2`
        for the spot radius (else 1.0).
    lineage : pd.DataFrame or None
        Lineage with `label`, `t1`, `t2`, `parent`; None for no divisions.
    path : str or Path
        Output `.xml` file.
    dt_s : float, optional
        Frame interval, in s (default 1.0).
    image_path : str or None, optional
        Image to reference in the settings (default None).

    Returns
    -------
    Path
        The written file.

    See Also
    --------
    tracks_to_napari : Same tracks for napari.

    Examples
    --------
    >>> import os, tempfile
    >>> import bactothefuture as bttf
    >>> imgs, labs, lin = bttf.synthetic_movie(n_t=2, shape=(32, 32), n=1)
    >>> tab = bttf.track_table(labs, 1.0)
    >>> with tempfile.TemporaryDirectory() as d:
    ...     p = bttf.export_trackmate(tab, lin, os.path.join(d, "t.xml"))
    ...     print(p.read_text().splitlines()[1][:10])
    <TrackMate
    """
    from ._utils import UnionFind

    path = Path(path)
    df = table.sort_values(["track_id", "t"]).reset_index(drop=True)
    df["spot_id"] = np.arange(len(df))
    nd = 3 if "z" in df else 2
    if "volume_um3" in df:
        rad = (3 * df.volume_um3 / (4 * np.pi)) ** (1 / 3)
    elif "area_um2" in df:
        rad = np.sqrt(df.area_um2 / np.pi)
    else:
        rad = pd.Series(1.0, index=df.index)
    parent = {}
    if lineage is not None:
        parent = {int(r.label): int(r.parent) for r in lineage.itertuples()
                  if r.parent > 0}
    uf = UnionFind()
    for c, p in parent.items():
        uf.union(p, c)
    first = df.groupby("track_id").spot_id.first()
    last = df.groupby("track_id").spot_id.last()
    edges: dict = {}
    for tid, g in df.groupby("track_id"):
        root = uf.find(int(tid))
        ids = g.spot_id.to_numpy()
        for a, b in zip(ids[:-1], ids[1:]):
            edges.setdefault(root, []).append((a, b))
    for c, p in parent.items():
        if c in first.index and p in last.index:
            edges.setdefault(uf.find(c), []).append((last[p], first[c]))

    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<TrackMate version="7.11.1">',
             "  <Log>Exported by bactothefuture</Log>",
             '  <Model spatialunits="micron" timeunits="sec">',
             "    <FeatureDeclarations>"]
    lines += _features("SpotFeatures", _SPOT_FEATURES)
    lines += _features("EdgeFeatures", _EDGE_FEATURES)
    lines += _features("TrackFeatures", _TRACK_FEATURES)
    lines += ["    </FeatureDeclarations>",
              f'    <AllSpots nspots="{len(df)}">']
    for t, g in df.groupby("t"):
        lines.append(f'      <SpotsInFrame frame="{int(t)}">')
        for r, rr in zip(g.itertuples(), rad[g.index]):
            z = r.z if nd == 3 else 0.0
            lines.append(
                f'        <Spot ID="{r.spot_id}" name="ID{r.spot_id}" '
                f'QUALITY="1.0" POSITION_X="{r.x:.4f}" '
                f'POSITION_Y="{r.y:.4f}" POSITION_Z="{z:.4f}" '
                f'POSITION_T="{t * dt_s:.4f}" FRAME="{int(t)}" '
                f'RADIUS="{rr:.4f}" VISIBILITY="1" />')
        lines.append("      </SpotsInFrame>")
    lines += ["    </AllSpots>", "    <AllTracks>"]
    roots = sorted(edges)
    for i, root in enumerate(roots):
        lines.append(f'      <Track name="Track_{root}" TRACK_ID="{i}" '
                     f'TRACK_INDEX="{i}">')
        for a, b in edges[root]:
            lines.append(f'        <Edge SPOT_SOURCE_ID="{a}" '
                         f'SPOT_TARGET_ID="{b}" LINK_COST="0.0" />')
        lines.append("      </Track>")
    lines += ["    </AllTracks>", "    <FilteredTracks>"]
    lines += [f'      <TrackID TRACK_ID="{i}" />' for i in range(len(roots))]
    lines += ["    </FilteredTracks>", "  </Model>", "  <Settings>"]
    if image_path:
        p = Path(image_path)
        lines.append(f"    <ImageData filename={quoteattr(p.name)} "
                     f"folder={quoteattr(str(p.parent))} />")
    lines += ["  </Settings>", "</TrackMate>"]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def tracks_to_napari(table: pd.DataFrame, lineage=None, voxel_um=None):
    """Convert a track table to the data and graph of `viewer.add_tracks`.

    Parameters
    ----------
    table : pd.DataFrame
        Table with `track_id`, `t`, (`z`,) `y`, `x` in um.
    lineage : pd.DataFrame or None, optional
        Lineage for the division graph (default None).
    voxel_um : float or sequence of float or None, optional
        Divide positions by this to get voxels (use with the layer
        `scale`); None keeps um (default None).

    Returns
    -------
    data : np.ndarray
        Array with columns `track_id`, `t`, (`z`,) `y`, `x`.
    graph : dict of int to list of int
        Daughter to `[mother]`, only for tracks present in `table`.

    See Also
    --------
    export_trackmate : Export for Fiji.

    Examples
    --------
    >>> import pandas as pd
    >>> import bactothefuture as bttf
    >>> tab = pd.DataFrame({"track_id": [1, 2], "t": [0, 1],
    ...                     "y": [2.0, 4.0], "x": [2.0, 4.0]})
    >>> lin = pd.DataFrame({"label": [1, 2], "parent": [0, 1]})
    >>> data, graph = bttf.io.tracks_to_napari(tab, lin, voxel_um=2.0)
    >>> data.tolist(), graph
    ([[1.0, 0.0, 1.0, 1.0], [2.0, 1.0, 2.0, 2.0]], {2: [1]})
    """
    ax = [a for a in ("z", "y", "x") if a in table]
    pos = table[ax].to_numpy(float)
    if voxel_um is not None:
        pos = pos / as_spacing(voxel_um, len(ax))
    data = np.column_stack([table.track_id, table.t, pos])
    present = set(table.track_id.astype(int))
    graph = {}
    if lineage is not None:
        graph = {int(r.label): [int(r.parent)] for r in lineage.itertuples()
                 if r.parent > 0 and r.label in present
                 and r.parent in present}
    return data, graph


__all__ = ["load_image", "save_tif", "write_ctc", "read_ctc",
           "export_trackmate", "tracks_to_napari"]
