"""Per-cell measurements: position, size, shape, orientation, intensity.

All lengths are in um (anisotropic voxels are handled), volumes in um^3
(3D) or areas in um^2 (2D).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ._utils import as_spacing, spatial_axes

SHAPE_CLASSES = ("coccus", "rod", "filament")


def _principal_axes(df: pd.DataFrame, nd: int) -> np.ndarray:
    """Unit vector of the longest axis of every cell, from inertia tensor."""
    cols = [[f"inertia_tensor-{i}-{j}" for j in range(nd)]
            for i in range(nd)]
    out = np.zeros((len(df), nd))
    for k, row in enumerate(df[sum(cols, [])].to_numpy()):
        w, v = np.linalg.eigh(row.reshape(nd, nd))
        d = v[:, np.argmin(w)]  # smallest inertia = long axis
        out[k] = d * np.sign(d[np.argmax(np.abs(d))])  # canonical sign
    return out


def _axis_lengths_3d(df: pd.DataFrame) -> tuple:
    """Major / minor axis lengths of 3D objects, as skimage, clipped at 0."""
    cols = [f"inertia_tensor-{i}-{j}" for i in range(3) for j in range(3)]
    ev = np.linalg.eigvalsh(df[cols].to_numpy().reshape(-1, 3, 3))[:, ::-1]
    major = np.sqrt(10 * np.clip(ev[:, 0] + ev[:, 1] - ev[:, 2], 0, None))
    minor = np.sqrt(10 * np.clip(-ev[:, 0] + ev[:, 1] + ev[:, 2], 0, None))
    return major, minor


def _skeleton_length(labels: np.ndarray, spacing: np.ndarray,
                     ids) -> dict:
    """Approximate centre-line length (um) of every object.

    Path length along the skeleton (neighbour distances / 2 per voxel) plus
    the object's width, so straight rods match their tip-to-tip length.
    """
    from skimage.morphology import skeletonize

    out = {}
    offs = np.array(np.meshgrid(*[[-1, 0, 1]] * labels.ndim,
                                indexing="ij")).reshape(labels.ndim, -1).T
    offs = offs[np.any(offs != 0, axis=1)]
    step = np.linalg.norm(offs * spacing, axis=1)
    for i, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None or i not in ids:
            continue
        obj = np.pad(labels[sl] == i, 1)
        sk = skeletonize(obj) > 0
        pts = np.argwhere(sk)
        if len(pts) < 2:
            out[i] = 0.0
            continue
        total = 0.0
        for o, s in zip(offs, step):
            nb = pts + o
            total += s * sk[tuple(nb.T)].sum()
        dist = ndi.distance_transform_edt(obj, sampling=spacing)
        out[i] = total / 2 + 2 * float(dist[sk].mean())
    return out


def measure(labels: np.ndarray, voxel_um=1.0, intensity=None,
            id_name: str = "label", skeleton: bool = False,
            extra_properties=()) -> pd.DataFrame:
    """Measure every object of one (Z)YX label image.

    Parameters:
        labels (np.ndarray): 2D or 3D labels.
        voxel_um (float | sequence): Voxel size (um).
        intensity (np.ndarray | dict | None): Image, or ``{name: image}``,
            for mean / max / integrated intensities.
        id_name (str): Name of the id column ("track_id" for tracks).
        skeleton (bool): Add ``length_skel_um``, the centre-line length
            (better for curved cells and filaments, slower).
        extra_properties (sequence): More ``regionprops`` properties.

    Returns:
        pd.DataFrame: id, (z,) y, x, volume_um3 | area_um2, length_um,
        width_um, aspect_ratio, orientation (2D, degrees) or dir_z, dir_y,
        dir_x (3D unit vector), solidity / perimeter_um (2D) and intensity
        columns.
    """
    from skimage.measure import regionprops_table

    labels = np.asarray(labels)
    nd = labels.ndim
    s = as_spacing(voxel_um, nd)
    ax = spatial_axes(nd)
    props = ["label", "centroid", "area", "inertia_tensor"]
    if nd == 2:
        props += ["axis_major_length", "axis_minor_length", "orientation",
                  "solidity", "perimeter", "eccentricity"]
    props += list(extra_properties)
    if labels.max(initial=0) == 0:
        return pd.DataFrame(columns=[id_name, *ax])
    p = pd.DataFrame(regionprops_table(labels, properties=props,
                                       spacing=tuple(s)))
    out = pd.DataFrame({id_name: p["label"].astype(int)})
    for i, a in enumerate(ax):
        out[a] = p[f"centroid-{i}"]  # already in um (spacing)
    size_col = "volume_um3" if nd == 3 else "area_um2"
    out[size_col] = p["area"]
    if nd == 2:
        out["length_um"] = p["axis_major_length"]
        out["width_um"] = p["axis_minor_length"]
    else:
        # skimage's 3D axis lengths take sqrt of values that rounding makes
        # slightly negative for flat / needle objects (math domain error)
        out["length_um"], out["width_um"] = _axis_lengths_3d(p)
    out["aspect_ratio"] = out.length_um / out.width_um.clip(lower=1e-9)
    if nd == 2:
        out["orientation"] = np.degrees(p["orientation"])
        out["solidity"] = p["solidity"]
        out["perimeter_um"] = p["perimeter"]
        out["eccentricity"] = p["eccentricity"]
    else:
        d = _principal_axes(p, nd)
        out[["dir_z", "dir_y", "dir_x"]] = d
    for extra in extra_properties:
        for c in p.columns:
            if c.startswith(extra):
                out[c] = p[c]
    if skeleton:
        sk = _skeleton_length(labels, s, set(out[id_name]))
        out["length_skel_um"] = out[id_name].map(sk)
    if intensity is not None:
        imgs = intensity if isinstance(intensity, dict) else {"": intensity}
        ids = out[id_name].to_numpy()
        for name, img in imgs.items():
            pre = f"{name}_" if name else ""
            img = np.asarray(img, np.float32)
            out[f"{pre}mean"] = ndi.mean(img, labels, ids)
            out[f"{pre}max"] = ndi.maximum(img, labels, ids)
            out[f"{pre}sum"] = ndi.sum(img, labels, ids)
    return out


def measure_stack(masks, voxel_um=1.0, intensity=None,
                  id_name: str = "label", frames=None,
                  **kwargs) -> pd.DataFrame:
    """:func:`measure` on every frame of a T(Z)YX stack.

    Parameters:
        masks: T(Z)YX labels.
        voxel_um (float | sequence): Voxel size (um).
        intensity (array | dict | None): T(Z)YX image(s), same frames.
        id_name (str): "label" for per-frame masks, "track_id" for tracks.
        frames (sequence | None): Frame numbers to report in ``t``
            (default 0..T-1).
        **kwargs: Passed to :func:`measure`.

    Returns:
        pd.DataFrame: One row per object and frame, with ``t``.
    """
    rows = []
    for t in range(len(masks)):
        it = None
        if intensity is not None:
            it = ({k: v[t] for k, v in intensity.items()}
                  if isinstance(intensity, dict) else intensity[t])
        p = measure(np.asarray(masks[t]), voxel_um, it, id_name, **kwargs)
        p.insert(0, "t", t if frames is None else frames[t])
        rows.append(p)
    return pd.concat(rows, ignore_index=True)


def track_table(tracked: np.ndarray, voxel_um=1.0, **kwargs) -> pd.DataFrame:
    """Per-cell, per-frame table from track-labelled masks (``track_id``)."""
    return measure_stack(tracked, voxel_um, id_name="track_id", **kwargs)


def classify_shape(table: pd.DataFrame, rod_ratio: float = 1.6,
                   filament_um: float | None = 8.0,
                   filament_ratio: float = 6.0) -> pd.Series:
    """Label every cell as coccus, rod or filament from its shape.

    Parameters:
        table (pd.DataFrame): From :func:`measure` (needs aspect_ratio,
            length_um).
        rod_ratio (float): Aspect ratio from which a cell is a rod.
        filament_um (float | None): Length from which a rod is a filament.
        filament_ratio (float): Aspect ratio from which a rod is a
            filament.

    Returns:
        pd.Series: "coccus", "rod" or "filament" per row.
    """
    ar = table.aspect_ratio
    length = table.get("length_skel_um", table.length_um)
    fil = ar >= filament_ratio
    if filament_um is not None:
        fil |= length >= filament_um
    cls = np.where(ar < rod_ratio, "coccus",
                   np.where(fil, "filament", "rod"))
    return pd.Series(cls, index=table.index, name="shape")


def surface_area(labels: np.ndarray, voxel_um=1.0) -> dict:
    """Surface area (um^2) of every 3D object (marching cubes, slower).

    Also gives sphericity = pi^(1/3) (6 V)^(2/3) / A with
    :func:`sphericity`.
    """
    from skimage.measure import marching_cubes, mesh_surface_area

    s = as_spacing(voxel_um, 3)
    out = {}
    for i, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        obj = np.pad(labels[sl] == i, 1).astype(np.float32)
        try:
            v, f, *_ = marching_cubes(obj, 0.5, spacing=tuple(s))
            out[i] = float(mesh_surface_area(v, f))
        except (ValueError, RuntimeError):
            out[i] = np.nan
    return out


def sphericity(volume_um3, area_um2):
    """1 for a sphere, smaller for elongated / irregular cells."""
    v, a = np.asarray(volume_um3, float), np.asarray(area_um2, float)
    return np.pi ** (1 / 3) * (6 * v) ** (2 / 3) / a
