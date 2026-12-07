"""Reading microscopy files and writing results (TIFF, CTC, TrackMate)."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
import pandas as pd

from ._utils import as_spacing, require


def load_image(path, scene: int | str | None = None):
    """Open a microscopy file as a lazy TCZYX array.

    Uses ``bioio`` (czi, nd2, lif, ome-tiff, ...) when installed, otherwise
    ``tifffile`` for plain TIFF files.

    Parameters:
        path (str | Path): Image file.
        scene (int | str | None): Scene / series to open (bioio only).

    Returns:
        tuple: (TCZYX array (dask with bioio, numpy otherwise), voxel size
        (z, y, x) in um with None for missing entries, channel names).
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
    """Length in um; ``unit`` None (= um) or one of ``_UM_PER``."""
    if value is None:
        return None
    unit = "um" if unit is None else str(unit).strip().replace("\\u00B5", "µ")
    if unit not in _UM_PER:
        raise ValueError(f"unknown length unit {unit!r}: set the voxel size "
                         "by hand")
    return float(value) * _UM_PER[unit]


def _load_tiff(path: Path):
    """TIFF fallback: axes from ImageJ / OME metadata when present."""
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


def save_tif(path, data: np.ndarray, axes: str = "TZYX",
             voxel_um=None) -> None:
    """Write an ImageJ-compatible TIFF with axes (and voxel size).

    Parameters:
        path (str | Path): Output file.
        data (np.ndarray): Array; labels are stored as uint16 when they fit,
            float images as float32.
        axes (str): Axes of ``data`` (ImageJ order, e.g. "TZYX", "TYX").
        voxel_um (float | sequence | None): Voxel size for the metadata.
    """
    import tifffile

    data = np.asarray(data)
    if data.dtype.kind in "iub":
        dtype = np.uint16 if data.max(initial=0) < 2 ** 16 else np.uint32
        if dtype == np.uint32:  # ImageJ cannot store 32-bit integers
            tifffile.imwrite(path, data.astype(dtype))
            return
        data = data.astype(dtype)
    else:
        data = data.astype(np.float32)
    kw, md = {}, {"axes": axes}
    if voxel_um is not None:
        n = sum(a in "ZYX" for a in axes)
        s = as_spacing(voxel_um, n)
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
    """Write track-labelled masks + lineage in Cell Tracking Challenge format.

    Parameters:
        masks (np.ndarray): T(Z)YX masks labelled by track id.
        lineage (pd.DataFrame): label, t1, t2, parent.
        folder (str | Path): Output folder (``mask000.tif``, ...).
        txt (str): "res_track.txt" for results, "man_track.txt" for GT.

    Returns:
        Path: The folder.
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
    """Read a Cell Tracking Challenge result / ground-truth folder.

    Parameters:
        folder (str | Path): Folder with ``mask*.tif`` / ``man_track*.tif``.
        txt (str | None): Lineage file; found automatically if None.

    Returns:
        tuple: (masks T(Z)YX int32, lineage DataFrame).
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

    Parameters:
        table (pd.DataFrame): From :func:`bactothefuture.measure.measure`
            on track-labelled masks: track_id, t, (z,) y, x in um, and
            optionally volume_um3 / area_um2 for the spot radius.
        lineage (pd.DataFrame | None): label, t1, t2, parent.
        path (str | Path): Output ``.xml`` file.
        dt_s (float): Frame interval (s).
        image_path (str | None): Image to reference in the settings.

    Returns:
        Path: The written file.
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
    """Data and graph for ``viewer.add_tracks``.

    Parameters:
        table (pd.DataFrame): track_id, t, (z,) y, x (um).
        lineage (pd.DataFrame | None): For the division graph.
        voxel_um (float | sequence | None): Divide positions by this to
            get voxels (use with the layer ``scale``); None keeps um.

    Returns:
        tuple: (array [track_id, t, (z,) y, x], graph {daughter: [mother]}).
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
