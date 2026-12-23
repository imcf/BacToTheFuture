"""Per-cell measurements: position, size, shape, orientation, intensity.

All lengths are in um (anisotropic voxels are handled), volumes in um^3
(3D) or areas in um^2 (2D).

Contents:

| Name | Purpose |
| --- | --- |
| `measure` | Table of every object of one label image. |
| `measure_stack` | `measure` on every frame of a T(Z)YX stack. |
| `track_table` | Per-cell, per-frame table of tracked masks. |
| `classify_shape` | Coccus, rod or filament from the aspect ratio. |
| `surface_area`, `sphericity` | Surface area and sphericity in 3D. |
"""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ._utils import as_spacing, pmap, spatial_axes

SHAPE_CLASSES = ("coccus", "rod", "filament")


def _principal_axes(df: pd.DataFrame, nd: int) -> np.ndarray:
    """Return the unit vector of the longest axis of every cell.

    Computed from the inertia tensor columns of `df`; the sign is made
    canonical so that the largest component is positive.

    Parameters
    ----------
    df : pd.DataFrame
        `regionprops` table with the `inertia_tensor-i-j` columns.
    nd : int
        Number of spatial axes.

    Returns
    -------
    np.ndarray
        Unit vectors, shape (n_cells, nd).
    """
    cols = [[f"inertia_tensor-{i}-{j}" for j in range(nd)]
            for i in range(nd)]
    out = np.zeros((len(df), nd))
    for k, row in enumerate(df[sum(cols, [])].to_numpy()):
        w, v = np.linalg.eigh(row.reshape(nd, nd))
        d = v[:, np.argmin(w)]  # smallest inertia = long axis
        out[k] = d * np.sign(d[np.argmax(np.abs(d))])  # canonical sign
    return out


def _axis_lengths_3d(df: pd.DataFrame) -> tuple:
    """Return major and minor axis lengths of 3D objects, clipped at 0.

    Same formula as scikit-image, but robust to slightly negative
    eigenvalue combinations caused by rounding.

    Parameters
    ----------
    df : pd.DataFrame
        `regionprops` table with the 3D `inertia_tensor-i-j` columns.

    Returns
    -------
    tuple of np.ndarray
        Major and minor axis lengths, one value per object.
    """
    cols = [f"inertia_tensor-{i}-{j}" for i in range(3) for j in range(3)]
    ev = np.linalg.eigvalsh(df[cols].to_numpy().reshape(-1, 3, 3))[:, ::-1]
    major = np.sqrt(10 * np.clip(ev[:, 0] + ev[:, 1] - ev[:, 2], 0, None))
    minor = np.sqrt(10 * np.clip(-ev[:, 0] + ev[:, 1] + ev[:, 2], 0, None))
    return major, minor


def _skeleton_length(labels: np.ndarray, spacing: np.ndarray,
                     ids) -> dict:
    """Return the approximate centre-line length (um) of every object.

    Path length along the skeleton (neighbour distances / 2 per voxel) plus
    the object's width, so straight rods match their tip-to-tip length.

    Parameters
    ----------
    labels : np.ndarray
        2D or 3D labels.
    spacing : np.ndarray
        Voxel size per axis in um.
    ids : set of int
        Labels to measure.

    Returns
    -------
    dict of int to float
        Label to length in um (0 for objects with fewer than 2 skeleton
        voxels).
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

    Positions, sizes and lengths are in um, using `voxel_um`. Length and
    width are the major and minor axis lengths of the ellipse (ellipsoid)
    with the same second moments.

    Parameters
    ----------
    labels : np.ndarray
        2D or 3D labels.
    voxel_um : float or sequence of float, optional
        Voxel size in um (default 1.0).
    intensity : np.ndarray or dict or None, optional
        Image, or `{name: image}`, for mean / max / integrated intensities
        (default None).
    id_name : str, optional
        Name of the id column, "track_id" for tracks (default "label").
    skeleton : bool, optional
        Add `length_skel_um`, the centre-line length; better for curved cells
        and filaments, slower (default False).
    extra_properties : sequence of str, optional
        More `regionprops` properties to add (default none).

    Returns
    -------
    pd.DataFrame
        One row per object: id, (z,) y, x, `volume_um3` (3D) or `area_um2`
        (2D), `length_um`, `width_um`, `aspect_ratio`, `orientation` (2D,
        degrees) or `dir_z`, `dir_y`, `dir_x` (3D unit vector), `solidity`,
        `perimeter_um` and `eccentricity` (2D) and the intensity columns. An
        empty table (id and axes only) if there are no objects.

    See Also
    --------
    measure_stack : Every frame of a stack.
    classify_shape : Coccus / rod / filament from the table.

    Notes
    -----
    Works on 2D (YX) and 3D (ZYX).

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> m = np.zeros((10, 10), int)
    >>> m[2:6, 2:8] = 1
    >>> df = bttf.measure(m, voxel_um=0.5)
    >>> df.label.tolist(), float(df.area_um2[0])
    ([1], 6.0)
    >>> round(float(df.aspect_ratio[0]), 2)
    1.53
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
    """Measure every frame of a T(Z)YX stack with `measure`.

    Frames are measured in parallel worker processes, see
    `bactothefuture._utils.pmap`.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels.
    voxel_um : float or sequence of float, optional
        Voxel size in um (default 1.0).
    intensity : np.ndarray or dict or None, optional
        T(Z)YX image(s), same frames; a dict maps names to stacks
        (default None).
    id_name : str, optional
        "label" for per-frame masks, "track_id" for tracks (default "label").
    frames : sequence of int or None, optional
        Frame numbers to report in `t`; None = 0..T-1 (default None).
    **kwargs
        Passed to `measure`.

    Returns
    -------
    pd.DataFrame
        One row per object and frame, with the frame number in `t`.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> m = np.zeros((2, 8, 8), int)
    >>> m[:, 2:4, 2:4] = 1
    >>> df = bttf.measure_stack(m, 1.0)  # doctest: +SKIP
    >>> df[["t", "label"]].values.tolist()  # doctest: +SKIP
    [[0, 1], [1, 1]]
    """
    def args(t):
        """Return the `measure` arguments for frame `t`.

        Parameters
        ----------
        t : int
            Frame index.

        Returns
        -------
        tuple
            Labels, voxel size, intensity image(s) and id column name.
        """
        it = None
        if intensity is not None:
            it = ({k: v[t] for k, v in intensity.items()}
                  if isinstance(intensity, dict) else intensity[t])
        return np.asarray(masks[t]), voxel_um, it, id_name

    rows = pmap(partial(measure, **kwargs), len(masks), args,
                what="measure")
    for t, p in enumerate(rows):
        p.insert(0, "t", t if frames is None else frames[t])
    # empty tables have no types and would change those of the others
    rows = [p for p in rows if len(p)] or rows[:1]
    return pd.concat(rows, ignore_index=True)


def track_table(tracked: np.ndarray, voxel_um=1.0, **kwargs) -> pd.DataFrame:
    """Build the per-cell, per-frame table from track-labelled masks.

    Same as `measure_stack` with `id_name="track_id"`: every row is one cell
    at one frame, identified by its track id.

    Parameters
    ----------
    tracked : np.ndarray
        T(Z)YX masks labelled by track id.
    voxel_um : float or sequence of float, optional
        Voxel size in um (default 1.0).
    **kwargs
        Passed to `measure_stack`.

    Returns
    -------
    pd.DataFrame
        One row per cell and frame, with `t` and `track_id`.

    See Also
    --------
    measure_stack : The underlying function.
    """
    return measure_stack(tracked, voxel_um, id_name="track_id", **kwargs)


def classify_shape(table: pd.DataFrame, rod_ratio: float = 1.6,
                   filament_um: float | None = 8.0,
                   filament_ratio: float = 6.0) -> pd.Series:
    """Label every cell as coccus, rod or filament from its shape.

    Parameters
    ----------
    table : pd.DataFrame
        From `measure`; needs `aspect_ratio` and `length_um` (and uses
        `length_skel_um` if present).
    rod_ratio : float, optional
        Aspect ratio from which a cell is a rod (default 1.6).
    filament_um : float or None, optional
        Length in um from which a rod is a filament; None = ignore the length
        (default 8.0).
    filament_ratio : float, optional
        Aspect ratio from which a rod is a filament (default 6.0).

    Returns
    -------
    pd.Series
        "coccus", "rod" or "filament" per row, named `shape`.

    Examples
    --------
    >>> import pandas as pd
    >>> import bactothefuture as bttf
    >>> t = pd.DataFrame({"aspect_ratio": [1.1, 3.0, 9.0],
    ...                   "length_um": [1.0, 3.0, 9.0]})
    >>> bttf.classify_shape(t).tolist()
    ['coccus', 'rod', 'filament']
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
    """Return the surface area (um^2) of every 3D object.

    Uses marching cubes, so it is slower than `measure`. Together with the
    volume it gives the sphericity, see `sphericity`.

    Parameters
    ----------
    labels : np.ndarray
        3D labels.
    voxel_um : float or sequence of float, optional
        Voxel size in um (default 1.0).

    Returns
    -------
    dict of int to float
        Label to surface area in um^2; NaN if the surface cannot be meshed.

    See Also
    --------
    sphericity : Compactness from volume and area.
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
    """Return the sphericity: 1 for a sphere, smaller for elongated cells.

    Computed as pi^(1/3) (6 V)^(2/3) / A.

    Parameters
    ----------
    volume_um3 : float or array_like
        Volume in um^3.
    area_um2 : float or array_like
        Surface area in um^2, e.g. from `surface_area`.

    Returns
    -------
    float or np.ndarray
        Sphericity, between 0 and 1.

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.measure import sphericity
    >>> v = 4 / 3 * np.pi
    >>> round(float(sphericity(v, 4 * np.pi)), 3)
    1.0
    """
    v, a = np.asarray(volume_um3, float), np.asarray(area_um2, float)
    return np.pi ** (1 / 3) * (6 * v) ** (2 / 3) / a
