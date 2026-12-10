"""End-to-end pipeline driven by a YAML (or JSON / dict) configuration.

load -> resample / preprocess -> segment -> clean labels -> register ->
track -> clean tracks -> measure -> growth, cluster, motility -> export.

Each step's results are cached in `<output>/cache/<step>_<hash>`; the
hash covers every setting the step depends on, so rerunning after a change
only recomputes what is affected. See `bttf init-config` for a
commented template.

| name | purpose |
| --- | --- |
| `DEFAULTS` | Default configuration, section by section |
| `load_config` | Merge a file or dict into the defaults |
| `config_template` | Commented YAML template |
| `Pipeline` | The steps, one by one or all at once |
| `run` | Run the whole pipeline |

Examples
--------
>>> import bactothefuture as bttf
>>> cfg = bttf.load_config({"track": {"method": "lap"}})
>>> cfg["input"]["dt_s"]
60.0
"""

from __future__ import annotations

import copy
import difflib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ._utils import Progress, Steps, cache_dir, log, um_to_voxels

DEFAULTS: dict = {
    "input": {
        "path": None,              # None = synthetic demo movie
        "channel": 0,              # index or name for segmentation
        "measure_channels": None,  # extra channels to quantify (list/dict)
        "scene": None,
        "voxel_um": None,          # (z, y, x) override of file metadata
        "frames": None,            # [start, stop] (python slice), None=all
        "crop": None,              # [[z0, z1], [y0, y1], [x0, x1]] or null
        "dt_s": 60.0,              # frame interval (s)
    },
    "preprocess": {
        "iso_um": None,            # resample to cubic voxels (None = keep)
        "denoise_um": 0.0,
        "background_um": None,
        "depth_max_gain": None,
        "clahe_um": None,
        "deconv_sigma_um": None,
        "normalize": [1, 99.8],    # percentiles of the first frame
    },
    "segment": {
        "method": "watershed",
        "params": {},              # options of segment_<method>/load_<method>
        "min_cell_um3": 0.3,       # drop smaller objects (um^2 in 2D)
        "max_cell_um3": None,
        "merge_small": False,      # merge fragments into neighbours instead
        "remove_border": False,
        "fill_holes": True,
    },
    "register": {"enabled": False, "downsample": 2},
    "track": {
        "method": "lap",
        "params": {"max_step_um": 3.0, "max_gap": 1},
    },
    "clean": None,                 # options of clean_tracks, or null
    "analysis": {
        "link_um": 1.0,            # cluster definition (null = skip)
        "growth": True,
        "motility": True,
        "skeleton": False,         # centre-line length (curved cells)
    },
    "output": {
        "dir": "bttf_output",
        "cache": True,
        "trackmate": True,
        "ctc": True,
        "tif": True,
        "report": True,
    },
}


def _validate_config(cfg: dict, schema: dict = DEFAULTS,
                     prefix: str = "") -> None:
    """Raise `ValueError` on unknown configuration keys.

    Checks top-level and section keys against `DEFAULTS`. Free-form
    `params` dictionaries and the `clean` section are not restricted.

    Parameters
    ----------
    cfg : dict
        User-supplied partial or full configuration.
    schema : dict, optional
        Reference schema (default `DEFAULTS`).
    prefix : str, optional
        Dotted section prefix for error messages.

    Raises
    ------
    ValueError
        If an unknown key is present, with a close-match hint when one
        exists.
    """
    if not isinstance(cfg, dict):
        raise ValueError(f"config{f'.{prefix}' if prefix else ''} "
                         f"must be a mapping, got {type(cfg).__name__}")
    for k, v in cfg.items():
        if k not in schema:
            hint = difflib.get_close_matches(str(k), list(schema), n=1)
            loc = f"{prefix}.{k}" if prefix else str(k)
            did = f" (did you mean {hint[0]!r}?)" if hint else ""
            raise ValueError(f"unknown config key {loc!r}{did}; "
                             f"valid keys: {sorted(schema)}")
        if (isinstance(schema[k], dict) and k != "params"
                and v is not None):
            sub = f"{prefix}.{k}" if prefix else str(k)
            _validate_config(v, schema[k], sub)


def _merge(base: dict, new: dict) -> dict:
    """Return a deep copy of `base` updated recursively with `new`.

    `params` dictionaries are replaced, not merged.

    Parameters
    ----------
    base : dict
        Defaults.
    new : dict
        Values that override the defaults.

    Returns
    -------
    dict
        Merged configuration.
    """
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) \
                and k != "params":
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _file_stamp(path) -> dict | None:
    """Return size and modification time of `path`, or None if absent."""
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    st = p.stat()
    return {"mtime_ns": st.st_mtime_ns, "size": st.st_size}


def _resolve_channel(spec, names: list[str], n_channels: int) -> int:
    """Resolve a channel index or name against `names`."""
    if isinstance(spec, int):
        if not (-n_channels <= spec < n_channels):
            raise ValueError(
                f"channel index {spec} out of range for {n_channels} channels")
        return spec % n_channels
    if isinstance(spec, str):
        if spec in names:
            return names.index(spec)
        raise ValueError(f"unknown channel {spec!r}; available: {names}")
    raise ValueError(f"channel must be int or str, got {type(spec).__name__}")


def _sanitize_name(name: str) -> str:
    """Turn a channel name into a safe column/file identifier."""
    s = re.sub(r"[^0-9A-Za-z_]+", "_", str(name).strip()).strip("_")
    return s or "ch"


def _resolve_measure_channels(spec, names: list[str],
                              n_channels: int) -> list[tuple[str, int]]:
    """Resolve `input.measure_channels` into `(col_name, index)` pairs."""
    if not spec:
        return []
    out: list[tuple[str, int]] = []
    if isinstance(spec, dict):
        items = list(spec.items())
    elif isinstance(spec, (list, tuple)):
        items = [(None, ch) for ch in spec]
    else:
        raise ValueError(
            "input.measure_channels must be a list or dict, "
            f"got {type(spec).__name__}")
    seen: set[str] = set()
    for label, ch in items:
        idx = _resolve_channel(ch, names, n_channels)
        raw = label if label is not None else (
            names[idx] if idx < len(names) else f"ch{idx}")
        col = _sanitize_name(raw)
        if col in seen or col == "intensity":
            col = f"{col}_{idx}"
        seen.add(col)
        out.append((col, idx))
    return out


def load_config(config) -> dict:
    """Build the full configuration from a file or a (partial) dict.

    Missing keys are filled from `DEFAULTS`. Sections are merged key by
    key, except `params` dictionaries, which are replaced as a whole.
    Unknown section or option keys raise `ValueError`.

    Parameters
    ----------
    config : str or Path or dict
        Path to a YAML file, or to a JSON file (name ending in `.json`),
        or a dict with any subset of the keys of `DEFAULTS`.

    Returns
    -------
    dict
        Complete configuration (a new object; `DEFAULTS` is untouched).

    Raises
    ------
    ValueError
        If an unknown configuration key is encountered.

    See Also
    --------
    Pipeline : Run a configuration.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> cfg = bttf.load_config({"segment": {"method": "threshold"}})
    >>> cfg["segment"]["method"], cfg["segment"]["fill_holes"]
    ('threshold', True)
    """
    if isinstance(config, (str, Path)):
        txt = Path(config).read_text(encoding="utf-8")
        if str(config).endswith(".json"):
            config = json.loads(txt)
        else:
            import yaml

            config = yaml.safe_load(txt) or {}
    _validate_config(config or {})
    return _merge(DEFAULTS, config)


def config_template() -> str:
    """Return the commented YAML template.

    This is the text written by `bttf init-config`.

    Returns
    -------
    str
        Contents of the packaged `config_template.yaml`.

    Examples
    --------
    >>> from bactothefuture.pipeline import config_template
    >>> isinstance(config_template(), str)
    True
    """
    return (Path(__file__).with_name("config_template.yaml")
            .read_text(encoding="utf-8"))


class Pipeline:
    """Run the steps of a configuration one by one or all at once.

    Each step runs the steps before it when their results are missing, and
    returns `self` so that calls can be chained. Without `input.path`,
    the pipeline works on a synthetic demo movie with ground truth (see
    `Pipeline.score`). The output folder is created on construction.

    Parameters
    ----------
    config : str or Path or dict or None, optional
        Configuration file (YAML or JSON) or a partial dict, merged into
        `DEFAULTS` by `load_config` (default None, all defaults).

    Attributes
    ----------
    cfg : dict
        Full configuration.
    out : Path
        Output folder.
    imgs : np.ndarray or None
        T(Z)YX images, after `load`.
    extra_imgs : dict of str to np.ndarray
        Additional fluorescence channels requested via
        `input.measure_channels`, after `load`.
    masks : np.ndarray or None
        T(Z)YX labels, after `segment`.
    lineage : pd.DataFrame or None
        Track lineage, after `track`.
    tracked : np.ndarray or None
        T(Z)YX masks labelled by track id, after `track`.
    cells : pd.DataFrame or None
        One row per cell and frame, after `analyse`.
    tracks : pd.DataFrame or None
        One row per track, after `analyse`.
    summary : pd.DataFrame or None
        One row per frame, after `analyse` (needs `analysis.link_um`).
    voxel : tuple of float or None
        Voxel size in um, after `load`.

    See Also
    --------
    run : Run the whole pipeline in one call.
    load_config : Build the configuration.

    Examples
    --------
    >>> import tempfile
    >>> import bactothefuture as bttf
    >>> with tempfile.TemporaryDirectory() as out:
    ...     p = bttf.Pipeline({"output": {"dir": out}})
    ...     print(p.cfg["track"]["method"])
    lap
    >>> p = bttf.Pipeline({"output": {"dir": "demo"}})  # doctest: +SKIP
    >>> p.run()  # doctest: +SKIP
    >>> p.segment().track()  # doctest: +SKIP
    """

    def __init__(self, config=None):
        """Load the configuration and create the output folder.

        Parameters
        ----------
        config : str or Path or dict or None, optional
            See the class docstring.
        """
        self.cfg = load_config(config or {})
        self.out = Path(self.cfg["output"]["dir"])
        self.out.mkdir(parents=True, exist_ok=True)
        self.cache = self.out / "cache"
        self.imgs = self.masks = self.tracked = self.lineage = None
        self.extra_imgs: dict[str, np.ndarray] = {}
        self.cells = self.tracks = self.summary = None
        self.voxel = None
        self._keys: dict = {}
        self._truth = None
        self._registered = False

    # -- helpers -----------------------------------------------------------
    def _dir(self, step: str, **params) -> Path | None:
        """Return the cache folder of a step, or None if caching is off.

        Parameters
        ----------
        step : str
            Step name.
        **params
            Settings the step depends on; they are hashed in the name.

        Returns
        -------
        Path or None
            Folder `<step>_<hash>` under the cache, or None.
        """
        if not self.cfg["output"]["cache"]:
            return None
        d = cache_dir(self.cache, step, **params)
        self._keys[step] = d.name
        return d

    @staticmethod
    def _load(d: Path | None, *names):
        """Read cached files from `d`; None if one is missing.

        Parameters
        ----------
        d : Path or None
            Cache folder.
        *names
            File names (`.csv`, `.npy` or TIFF).

        Returns
        -------
        list or None
            One DataFrame or array per name, or None.
        """
        if d is None or not all((d / n).exists() for n in names):
            return None
        import tifffile

        out = []
        for n in names:
            p = d / n
            if n.endswith(".csv"):
                out.append(pd.read_csv(p))
            elif n.endswith(".npy"):
                out.append(np.load(p))
            else:
                out.append(tifffile.imread(p))
        return out

    # -- steps -------------------------------------------------------------
    def load(self):
        """Read (or synthesise), crop, resample, preprocess, normalise.

        Reads the file in `input.path`, or builds a synthetic movie when
        it is None. Sets `imgs`, `extra_imgs` and `voxel` (um).

        Returns
        -------
        Pipeline
            `self`.

        Raises
        ------
        ValueError
            If the voxel size is neither in the file nor in
            `input.voxel_um`.
        """
        from .preprocess import (apply_norm, norm_limits, preprocess,
                                 to_isotropic)

        ci, cp = self.cfg["input"], self.cfg["preprocess"]
        self._registered = False
        self.extra_imgs = {}
        d = self._dir("load", input=ci, preprocess=cp,
                      file=_file_stamp(ci["path"]))
        hit = self._load(d, "imgs.tif", "voxel.npy")
        if hit is not None:
            meta_p = d / "extra_channels.json"
            extra_ok = True
            extras: dict[str, np.ndarray] = {}
            if meta_p.exists():
                names = json.loads(meta_p.read_text(encoding="utf-8"))
                loaded = self._load(d, *(f"extra_{n}.tif" for n in names))
                if loaded is None:
                    extra_ok = False
                else:
                    extras = dict(zip(names, loaded))
            if extra_ok:
                self.imgs, v = hit
                self.extra_imgs = extras
                self.voxel = tuple(v.tolist())
                if ci["path"] is None:  # demo: ground truth for scoring
                    self._truth = self._synthetic()[1:]
                return self
        extra_raw: list[tuple[str, np.ndarray]] = []
        if ci["path"] is None:
            data, voxel, truth = self._synthetic()
            self._truth = truth
        else:
            from .io import load_image

            raw, voxel, ch_names = load_image(ci["path"], ci["scene"])
            voxel = tuple(ci["voxel_um"] or voxel)
            seg_idx = _resolve_channel(ci["channel"], ch_names, raw.shape[1])
            data = raw[:, seg_idx]
            squeeze_z = data.shape[1] == 1
            if squeeze_z:  # single z plane: 2D + t
                data, voxel = data[:, 0], voxel[-2:]
            if None in voxel:
                raise ValueError("voxel size missing: set input.voxel_um")
            for col, idx in _resolve_measure_channels(
                    ci.get("measure_channels"), ch_names, raw.shape[1]):
                ch_arr = raw[:, idx]
                if squeeze_z:
                    ch_arr = ch_arr[:, 0]
                extra_raw.append((col, ch_arr))
        frames = slice(*ci["frames"]) if ci["frames"] else slice(None)
        crop = tuple(slice(*c) if c else slice(None)
                     for c in (ci["crop"] or []))
        idx = range(len(data))[frames]
        # preprocess() defaults are "on": pass every step, None / 0 = off
        steps = {k: cp[k] or None for k in (
            "background_um", "depth_max_gain", "clahe_um",
            "deconv_sigma_um")}
        steps["denoise_um"] = cp["denoise_um"] or 0
        imgs, lim = [], None
        extra_stacks: dict[str, list[np.ndarray]] = {
            name: [] for name, _ in extra_raw}
        progress = Progress("load", len(idx))
        for t in idx:
            v = np.asarray(data[t][crop], np.float32)
            if cp["iso_um"]:
                v = to_isotropic(v, voxel, cp["iso_um"])
            vs = (cp["iso_um"],) * v.ndim if cp["iso_um"] else tuple(voxel)
            if any(steps.values()):
                v = preprocess(v, vs, **steps)
            if cp["normalize"]:
                lim = lim or norm_limits(v, *cp["normalize"])
                v = apply_norm(v, *lim)
            imgs.append(v)
            for name, ch_arr in extra_raw:
                ev = np.asarray(ch_arr[t][crop], np.float32)
                if cp["iso_um"]:
                    ev = to_isotropic(ev, voxel, cp["iso_um"])
                extra_stacks[name].append(ev)
            progress(f"{v.shape}")
        self.imgs = np.stack(imgs)
        self.extra_imgs = {k: np.stack(v) for k, v in extra_stacks.items()}
        self.voxel = tuple(float(x) for x in vs)
        if d is not None:
            import tifffile

            tifffile.imwrite(d / "imgs.tif", self.imgs,
                             photometric="minisblack")
            np.save(d / "voxel.npy", np.asarray(self.voxel))
            if self.extra_imgs:
                (d / "extra_channels.json").write_text(
                    json.dumps(list(self.extra_imgs)), encoding="utf-8")
                for name, arr in self.extra_imgs.items():
                    tifffile.imwrite(d / f"extra_{name}.tif", arr,
                                     photometric="minisblack")
        return self

    def _synthetic(self):
        """Return the demo movie, its voxel size and its ground truth.

        Returns
        -------
        tuple
            `(imgs, voxel_um, (labels, lineage))`.
        """
        from .synthetic import synthetic_movie

        # 0.1 um voxels: the default rods are ~0.9 um wide, 2-4 um long
        imgs, labs, lin = synthetic_movie(n_t=10, shape=(24, 96, 96), n=8,
                                          growth=0.2, drift=(0, 0.5, 0.5),
                                          seed=1)
        return imgs, (0.1, 0.1, 0.1), (labs, lin)

    def segment(self):
        """Segment every frame and clean the labels.

        Runs `load` first if needed, segments with `segment.method` and
        applies the hole filling, border, merge and size settings. Sets
        `masks`. Skipped when `track.method == "delta"` (DeLTA segments
        and tracks jointly).

        Returns
        -------
        Pipeline
            `self`.
        """
        from .labels import fill_holes, filter_by_size, merge_small
        from .labels import remove_border
        from .segment import get_segmenter, segment_stack

        if self.imgs is None:
            self.load()
        self._registered = False
        if self.cfg["track"]["method"] == "delta":
            log.info("track.method='delta' segments jointly; skipping segment")
            return self
        cs = self.cfg["segment"]
        d = self._dir("segment", load=self._keys.get("load"), segment=cs)
        hit = self._load(d, "masks.tif")
        if hit is not None:
            self.masks = hit[0].astype(np.int32)
            return self
        nd = self.imgs.ndim - 1
        params = dict(cs["params"])
        if cs["method"] in ("watershed", "threshold", "spots"):
            params.setdefault("voxel_um", self.voxel)
        if cs["method"] == "bcm3d":
            params.setdefault("voxel_um", float(np.mean(self.voxel)))
        seg = get_segmenter(cs["method"], **params)
        mn = um_to_voxels(cs["min_cell_um3"] or 0, self.voxel, nd)
        mx = (um_to_voxels(cs["max_cell_um3"], self.voxel, nd)
              if cs["max_cell_um3"] else None)

        def post(m):
            """Clean the labels of one frame.

            Parameters
            ----------
            m : np.ndarray
                (Z)YX labels.

            Returns
            -------
            np.ndarray
                Cleaned labels.
            """
            if cs["fill_holes"]:
                m = fill_holes(m)
            if cs["remove_border"]:
                m = remove_border(m)
            if cs["merge_small"] and mn:
                m = merge_small(m, mn)
            return filter_by_size(m, mn, mx)

        n_jobs = 1
        if cs["method"] == "omnipose":  # several frames share the GPU
            from .segment.omnipose import omnipose_jobs

            n_jobs = omnipose_jobs(self.imgs.shape[1:])
        self.masks = segment_stack(self.imgs, seg, post, n_jobs=n_jobs)
        if d is not None:
            import tifffile

            tifffile.imwrite(d / "masks.tif", self.masks,
                             photometric="minisblack")
        return self

    def register(self):
        """Estimate drift and shift images and masks (if enabled).

        Does nothing but set `shifts` to zeros unless `register.enabled`.
        Otherwise `imgs`, `extra_imgs` and `masks` are shifted in place
        at most once per load/segment cycle.

        Returns
        -------
        Pipeline
            `self`.
        """
        from .registration import apply_drift, estimate_drift

        if self.imgs is None:
            self.load()
        if self.masks is None and self.cfg["track"]["method"] != "delta":
            self.segment()
        if self._registered:
            return self
        cr = self.cfg["register"]
        if not cr["enabled"]:
            self.shifts = np.zeros((len(self.imgs), self.imgs.ndim - 1))
            self._registered = True
            return self
        d = self._dir("register", load=self._keys.get("load"),
                      segment=self._keys.get("segment"), register=cr)
        hit = self._load(d, "shifts.npy")
        self.shifts = hit[0] if hit else estimate_drift(
            self.imgs, cr["downsample"])
        if d is not None and not hit:
            np.save(d / "shifts.npy", self.shifts)
        apply_drift(self.imgs, self.shifts)
        for arr in self.extra_imgs.values():
            apply_drift(arr, self.shifts)
        if self.masks is not None:
            apply_drift(self.masks, self.shifts, labels=True)
        self._registered = True
        return self

    def track(self):
        """Track, then optionally clean divisions and gaps.

        Tracks with `track.method`, then applies `clean_tracks` when the
        `clean` section is set. A warning lists lineage problems found by
        `validate_lineage`. Sets `lineage` and `tracked`.

        Returns
        -------
        Pipeline
            `self`.
        """
        from .track import clean_tracks, track, validate_lineage

        ct, cc = self.cfg["track"], self.cfg["clean"]
        if self.imgs is None:
            self.load()
        if self.masks is None and ct["method"] != "delta":
            self.segment()
        if not self._registered:
            self.register()
        d = self._dir("track", load=self._keys.get("load"),
                      segment=self._keys.get("segment"),
                      register=self.cfg["register"], track=ct, clean=cc)
        hit = self._load(d, "lineage.csv", "tracked.tif")
        if hit is not None:
            self.lineage, self.tracked = hit
            self.tracked = self.tracked.astype(np.int32)
            if self.masks is None:
                self.masks = self.tracked.copy()
            return self
        self.lineage, self.tracked = track(
            None if ct["method"] == "delta" else self.masks,
            self.imgs, ct["method"], self.voxel, **ct.get("params", {}))
        if self.masks is None:
            self.masks = self.tracked.copy()
        if cc:
            self.lineage, self.tracked, n = clean_tracks(
                self.tracked, self.lineage, self.voxel, **cc)
            log.info("clean_tracks: %s", n)
        problems = validate_lineage(self.lineage, self.tracked)
        if problems:
            import warnings

            warnings.warn(f"{len(problems)} lineage problem(s), e.g. "
                          f"{problems[:3]}")
        if d is not None:
            import tifffile

            self.lineage.to_csv(d / "lineage.csv", index=False)
            tifffile.imwrite(d / "tracked.tif", self.tracked,
                             photometric="minisblack")
        return self

    def analyse(self):
        """Measure cells and tracks: growth, cluster membership, motility.

        Quantifies `imgs` plus any extra channels from
        `input.measure_channels`. Sets `cells`, `tracks` and (when
        `analysis.link_um` is set) `summary`.

        Returns
        -------
        Pipeline
            `self`.
        """
        from .cluster import add_cluster_and_motion, summary_per_frame
        from .growth import cell_cycles, instantaneous_growth
        from .measure import classify_shape, track_table
        from .motion import add_motion, track_motility
        from .track import add_generations

        if self.tracked is None:
            self.track()
        ca = self.cfg["analysis"]
        dt = self.cfg["input"]["dt_s"]
        intensity = {"intensity": self.imgs, **self.extra_imgs}
        df = track_table(self.tracked, self.voxel, intensity=intensity,
                         skeleton=ca["skeleton"])
        if len(df) == 0:
            self.cells = df
            self.tracks = self.lineage.rename(columns={"label": "track_id"})
            self.summary = None
            return self
        df["shape"] = classify_shape(df)
        # family of every cell: mother track, generation, founder
        fam = add_generations(self.lineage).set_index("label")
        for col in ("parent", "generation", "root"):
            df[col] = df.track_id.map(fam[col]).fillna(0).astype(int)
        if ca["link_um"]:
            df = add_cluster_and_motion(df, self.tracked, self.voxel, dt,
                                        ca["link_um"])
            self.summary = summary_per_frame(df, dt)
        else:
            df = add_motion(df, dt)
        if ca["growth"]:
            df["growth_per_h"] = instantaneous_growth(df, dt)
        self.cells = df
        tr = cell_cycles(self.lineage, df, dt) if ca["growth"] else \
            self.lineage.rename(columns={"label": "track_id"})
        if ca["motility"]:
            tr = tr.merge(track_motility(df, dt), on="track_id", how="left")
        self.tracks = tr
        return self

    def export(self):
        """Write tables, TIFFs, CTC folder, TrackMate XML and QC report.

        Files go to the output folder, according to the `output`
        section. The configuration used is saved as `config_used.json`.

        Returns
        -------
        Pipeline
            `self`.
        """
        from .io import export_trackmate, save_tif, write_ctc

        co = self.cfg["output"]
        o = self.out
        axes = "TZYX" if self.imgs.ndim == 4 else "TYX"
        self.cells.to_csv(o / "cells.csv", index=False)
        self.tracks.to_csv(o / "tracks.csv", index=False)
        self.lineage.to_csv(o / "lineage.csv", index=False)
        if self.summary is not None:
            self.summary.to_csv(o / "per_frame.csv")
        if co["tif"]:
            save_tif(o / "masks.tif", self.masks, axes, self.voxel)
            save_tif(o / "tracked.tif", self.tracked, axes, self.voxel)
        if co["ctc"]:
            write_ctc(self.tracked, self.lineage, o / "ctc")
        if co["trackmate"] and len(self.cells):
            export_trackmate(self.cells, self.lineage, o / "tracks.xml",
                             self.cfg["input"]["dt_s"],
                             self.cfg["input"]["path"])
        if co.get("report"):
            try:
                import matplotlib
                matplotlib.use("Agg")
                from .viz.plots import plot_qc_summary

                plot_qc_summary(
                    self.imgs, self.tracked, self.lineage, self.cells,
                    dt_s=self.cfg["input"]["dt_s"], summary=self.summary,
                    out_path=o / "qc_summary.png")
            except ImportError:
                log.info("matplotlib not installed; skipping qc_summary.png")
        (o / "config_used.json").write_text(
            json.dumps(self.cfg, indent=1, default=str))
        return self

    def score(self) -> dict | None:
        """Score segmentation and tracking against the synthetic truth.

        Only available for the demo movie (no `input.path`).

        Returns
        -------
        dict or None
            `seg_f1`, `seg_mean_iou`, `division_f1`, `n_tracks` and
            `n_true_tracks`; None when there is no ground truth.
        """
        if self._truth is None:
            return None
        from .evaluate import division_scores, seg_scores_stack

        labs, lin = self._truth
        seg = seg_scores_stack(labs, self.masks).mean(numeric_only=True)
        div = division_scores(lin, self.lineage, labs, self.tracked)
        return {"seg_f1": float(seg.f1), "seg_mean_iou": float(seg.mean_iou),
                "division_f1": div["f1"], "n_tracks": len(self.lineage),
                "n_true_tracks": len(lin)}

    def run(self):
        """Run all steps: load, segment, register, track, analyse, export.

        Returns
        -------
        Pipeline
            `self`.
        """
        names = ["Load", "Segment", "Register", "Track", "Analyse", "Export"]
        steps = Steps(names)
        for name in names:
            steps(name)
            getattr(self, name.lower())()
        return self


def run(config=None) -> Pipeline:
    """Run the full pipeline.

    Shortcut for `Pipeline(config).run()`.

    Parameters
    ----------
    config : str or Path or dict or None, optional
        Configuration file or partial dict (default None, all defaults).

    Returns
    -------
    Pipeline
        The pipeline, holding the results as attributes.

    See Also
    --------
    Pipeline : Run the steps one by one.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> p = bttf.run({"output": {"dir": "demo"}})  # doctest: +SKIP
    >>> len(p.lineage)  # doctest: +SKIP
    31
    """
    return Pipeline(config).run()
