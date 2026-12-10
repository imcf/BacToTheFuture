"""Command line interface: `bttf` (or `bactothefuture`).

Subcommands:

```text
bttf run config.yaml                 run a pipeline (-i / --scene / -o)
bttf batch config.yaml *.tif -o out  run on many files or scenes
bttf init-config config.yaml         write a commented template
bttf demo out_dir                    synthetic movie through the pipeline
bttf info movie.czi                  shape, voxel size, channels
bttf view out_dir                    open results in napari
bttf score gt pred                   score masks / lineages against GT
bttf export-crops imgs masks out ... export crops to hand-correct
bttf download-bcm3d models           fetch BCM3D 2.0 trained models
```

Add `-q` before the subcommand to silence progress messages and
`--version` to print the version.

Examples
--------
>>> from bactothefuture.cli import main
>>> try:  # doctest: +ELLIPSIS
...     main(["--version"])
... except SystemExit as e:
...     print(e.code)
BacToTheFuture ... - Where we're going, we don't need ground truth.
0
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path

from . import __version__
from ._utils import enable_logging

TAGLINE = "Where we're going, we don't need ground truth."


def _safe_name(text: str) -> str:
    """Return a filesystem-safe folder name for a scene or file stem."""
    s = re.sub(r"[^0-9A-Za-z._-]+", "_", str(text)).strip("_")
    return s or "run"


def _parse_scene(scene: str | None):
    """Parse `--scene`: digits become int, `'all'` stays `'all'`."""
    if scene is None:
        return None
    if scene.lower() == "all":
        return "all"
    return int(scene) if scene.isdigit() else scene


def _run_batch_items(base_cfg: dict, items: list[tuple[str, object, Path]],
                     summary_dir: Path) -> int:
    """Run `Pipeline` on each `(input_path, scene, out_dir)` item."""
    import copy

    import pandas as pd

    from .pipeline import Pipeline

    rows = []
    for path, scene, out_dir in items:
        cfg = copy.deepcopy(base_cfg)
        cfg["input"]["path"] = str(path)
        cfg["input"]["scene"] = scene
        cfg["output"]["dir"] = str(out_dir)
        p = Pipeline(cfg).run()
        n_div = int((p.lineage.parent > 0).sum()) if len(p.lineage) else 0
        rows.append({
            "run": out_dir.name,
            "input": str(path),
            "scene": "" if scene is None else str(scene),
            "n_tracks": int(len(p.lineage)),
            "n_cells": int(len(p.cells)),
            "n_divisions": n_div,
            "output_dir": str(out_dir.resolve()),
        })
        print(f"{out_dir.name}: {len(p.lineage)} tracks -> "
              f"{out_dir.resolve()}")
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summary_dir / "batch_summary.csv"
    pd.DataFrame(rows).to_csv(summary_path, index=False)
    print(f"batch summary ({len(rows)} runs) -> {summary_path.resolve()}")
    return 0


def _run(a) -> int:
    """Run a pipeline from a config file (`bttf run`).

    Parameters
    ----------
    a : argparse.Namespace
        Parsed arguments: `config` and optional `output`, `input` and
        `scene` (pass `all` to run every scene in the file).

    Returns
    -------
    int
        Exit code (0).
    """
    from .io import list_scenes
    from .pipeline import Pipeline, load_config

    cfg = load_config(a.config)
    if a.output:
        cfg["output"]["dir"] = a.output
    if a.input:
        cfg["input"]["path"] = a.input
    scene = _parse_scene(a.scene)
    if scene == "all":
        src = cfg["input"]["path"]
        if not src:
            print("--scene all requires input.path or --input",
                  file=sys.stderr)
            return 2
        base_out = Path(cfg["output"]["dir"])
        scenes = list_scenes(src)
        items = [(src, sc, base_out / f"scene_{_safe_name(sc)}")
                 for sc in scenes]
        return _run_batch_items(cfg, items, base_out)
    if scene is not None:
        cfg["input"]["scene"] = scene
    p = Pipeline(cfg).run()
    print(f"{len(p.lineage)} tracks -> {p.out.resolve()}")
    return 0


def _batch(a) -> int:
    """Run a config over multiple input files or scenes (`bttf batch`).

    Parameters
    ----------
    a : argparse.Namespace
        Parsed arguments: `config`, `inputs`, optional `output` and
        `all_scenes`.

    Returns
    -------
    int
        Exit code (0).
    """
    from .io import list_scenes
    from .pipeline import load_config

    cfg = load_config(a.config)
    base_out = Path(a.output or cfg["output"]["dir"])
    items: list[tuple[str, object, Path]] = []
    for raw in a.inputs:
        p = Path(raw)
        if a.all_scenes:
            for sc in list_scenes(p):
                sub = base_out / f"{_safe_name(p.stem)}__{_safe_name(sc)}"
                items.append((str(p), sc, sub))
        else:
            items.append((str(p), cfg["input"]["scene"],
                          base_out / _safe_name(p.stem)))
    return _run_batch_items(cfg, items, base_out)


def _init(a) -> int:
    """Write the config template (`bttf init-config`).

    Parameters
    ----------
    a : argparse.Namespace
        Parsed arguments: `path` and `force`.

    Returns
    -------
    int
        Exit code: 0 on success, 1 if the file exists and `force` is not
        set.
    """
    from .pipeline import config_template

    out = Path(a.path)
    if out.exists() and not a.force:
        print(f"{out} exists (use --force to overwrite)", file=sys.stderr)
        return 1
    out.write_text(config_template(), encoding="utf-8")
    print(f"wrote {out}")
    return 0


def _demo(a) -> int:
    """Run the pipeline on a synthetic movie and print scores (`bttf demo`).

    Parameters
    ----------
    a : argparse.Namespace
        Parsed arguments: `output` folder.

    Returns
    -------
    int
        Exit code (0).
    """
    from .pipeline import Pipeline

    p = Pipeline({"output": {"dir": a.output},
                  "input": {"dt_s": 300.0}}).run()
    s = p.score()
    print("Great Scott! Demo finished.")
    for k, v in s.items():
        print(f"  {k}: {v:.3f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"results in {p.out.resolve()}")
    return 0


def _info(a) -> int:
    """Print shape, voxel size and channels of an image (`bttf info`).

    Parameters
    ----------
    a : argparse.Namespace
        Parsed arguments: `path` of the image file.

    Returns
    -------
    int
        Exit code (0).
    """
    from .io import list_scenes, load_image

    data, voxel, names = load_image(a.path)
    print(f"TCZYX shape: {tuple(data.shape)}")
    print(f"voxel (z, y, x) um: {voxel}")
    print(f"channels: {names}")
    scenes = list_scenes(a.path)
    if len(scenes) > 1:
        print(f"scenes ({len(scenes)}): {scenes}")
    return 0


def _view(a) -> int:
    """Open a finished pipeline output folder in napari (`bttf view`).

    Parameters
    ----------
    a : argparse.Namespace
        Parsed arguments: `output_dir`, `min_track_len` and `no_browser`.

    Returns
    -------
    int
        Exit code (0).
    """
    import numpy as np
    import pandas as pd
    import tifffile

    from ._utils import require
    from .viz.napari import show

    napari = require("napari")
    out = Path(a.output_dir)
    tracked_p = out / "tracked.tif"
    masks_p = out / "masks.tif"
    tracked = tifffile.imread(tracked_p) if tracked_p.exists() else None
    masks = tifffile.imread(masks_p) if masks_p.exists() else None
    imgs = None
    voxel = 1.0
    cache_loads = sorted((out / "cache").glob("load_*")) \
        if (out / "cache").exists() else []
    if cache_loads:
        im_p = cache_loads[-1] / "imgs.tif"
        vox_p = cache_loads[-1] / "voxel.npy"
        if im_p.exists():
            imgs = tifffile.imread(im_p)
        if vox_p.exists():
            voxel = tuple(np.load(vox_p).tolist())
    if imgs is None and tracked is None and masks is None:
        print(f"no masks.tif or tracked.tif found in {out}", file=sys.stderr)
        return 1
    cells = pd.read_csv(out / "cells.csv") \
        if (out / "cells.csv").exists() else None
    lineage = pd.read_csv(out / "lineage.csv") \
        if (out / "lineage.csv").exists() else None
    show(imgs=imgs, masks=masks, tracked=tracked, table=cells,
         lineage=lineage, voxel_um=voxel, browser=not a.no_browser,
         min_track_len=a.min_track_len)
    napari.run()
    return 0


def _load_labels_and_lineage(path: Path):
    """Load `(labels, lineage_or_None)` from a TIFF, pipeline dir or CTC."""
    import pandas as pd
    import tifffile

    from .io import read_ctc

    if path.is_file():
        return tifffile.imread(path), None
    if (path / "res_track.txt").exists() or (path / "man_track.txt").exists():
        return read_ctc(path)
    if (path / "ctc").is_dir():
        return read_ctc(path / "ctc")
    lab_p = path / "tracked.tif"
    if not lab_p.exists():
        lab_p = path / "masks.tif"
    if not lab_p.exists():
        raise FileNotFoundError(f"no labels found in {path}")
    lin = pd.read_csv(path / "lineage.csv") \
        if (path / "lineage.csv").exists() else None
    return tifffile.imread(lab_p), lin


def _score(a) -> int:
    """Score predicted masks / lineages against ground truth (`bttf score`).

    Parameters
    ----------
    a : argparse.Namespace
        Parsed arguments: `gt`, `pred`, `iou_thr` and `as_json`.

    Returns
    -------
    int
        Exit code (0).
    """
    from .evaluate import division_scores, seg_scores_stack

    gt_labs, gt_lin = _load_labels_and_lineage(Path(a.gt))
    pr_labs, pr_lin = _load_labels_and_lineage(Path(a.pred))
    seg = seg_scores_stack(gt_labs, pr_labs, iou_thr=a.iou_thr)
    mean = seg.mean(numeric_only=True)
    result = {
        "precision": float(mean.precision),
        "recall": float(mean.recall),
        "f1": float(mean.f1),
        "mean_iou": float(mean.mean_iou),
        "splits": int(seg.splits.sum()),
        "merges": int(seg.merges.sum()),
    }
    if gt_lin is not None and pr_lin is not None:
        div = division_scores(gt_lin, pr_lin, gt_labs, pr_labs)
        result["division_f1"] = float(div["f1"])
        result["division_precision"] = float(div["precision"])
        result["division_recall"] = float(div["recall"])
    if a.as_json:
        print(json.dumps(result, indent=2))
    else:
        for k, v in result.items():
            print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")
    return 0


def _parse_crop_spec(spec: str) -> tuple[str, tuple[slice, ...]]:
    """Parse `name=a:b,c:d,...` into `(name, tuple_of_slices)`."""
    if "=" not in spec:
        raise ValueError(f"crop must be NAME=SLICE (got {spec!r})")
    name, raw = spec.split("=", 1)
    slices = []
    for part in raw.split(","):
        if ":" not in part:
            i = int(part)
            slices.append(slice(i, i + 1))
        else:
            bounds = [int(x) if x.strip() else None for x in part.split(":")]
            slices.append(slice(*bounds))
    return name.strip(), tuple(slices)


def _export_crops(a) -> int:
    """Export image and mask crops for manual correction (`export-crops`).

    Parameters
    ----------
    a : argparse.Namespace
        Parsed arguments: `imgs`, `masks`, `out_dir` and `crop` specs.

    Returns
    -------
    int
        Exit code (0).
    """
    import tifffile

    from .evaluate import export_crops

    imgs = tifffile.imread(a.imgs)
    masks = tifffile.imread(a.masks)
    crops = dict(_parse_crop_spec(s) for s in a.crop)
    out = export_crops(imgs, masks, crops, a.out_dir)
    print(f"wrote {len(crops)} crop(s) -> {out.resolve()}")
    return 0


def _bcm3d(a) -> int:
    """Download the BCM3D 2.0 models (`bttf download-bcm3d`).

    Parameters
    ----------
    a : argparse.Namespace
        Parsed arguments: destination `path`.

    Returns
    -------
    int
        Exit code (0).
    """
    from .segment.bcm3d import download_bcm3d

    print(f"models in {download_bcm3d(a.path).resolve()}")
    return 0


def main(argv=None) -> int:
    """Run the `bttf` command line.

    Parses the arguments, enables progress logging unless `-q` is given
    and calls the chosen subcommand (`run`, `batch`, `init-config`,
    `demo`, `info`, `view`, `score`, `export-crops` or
    `download-bcm3d`).

    Parameters
    ----------
    argv : sequence of str or None, optional
        Arguments without the program name (default None, which reads
        `sys.argv`).

    Returns
    -------
    int
        Exit code of the subcommand.

    Examples
    --------
    >>> from bactothefuture.cli import main
    >>> import tempfile, os
    >>> with tempfile.TemporaryDirectory() as d:
    ...     p = os.path.join(d, "config.yaml")
    ...     main(["-q", "init-config", p])  # doctest: +ELLIPSIS
    wrote ...config.yaml
    0
    """
    ap = argparse.ArgumentParser(
        prog="bttf", description=f"BacToTheFuture: bacteria segmentation "
        f"and tracking. {TAGLINE}")
    ap.add_argument("--version", action="version",
                    version=f"BacToTheFuture {__version__} - {TAGLINE}")
    ap.add_argument("-q", "--quiet", action="store_true",
                    help="no progress messages")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a pipeline from a config file")
    r.add_argument("config", help="YAML / JSON configuration")
    r.add_argument("-o", "--output", help="override output.dir")
    r.add_argument("-i", "--input", help="override input.path")
    r.add_argument("--scene",
                   help="override input.scene (or 'all' for every scene)")
    r.set_defaults(fn=_run)

    ba = sub.add_parser("batch",
                        help="run a config on multiple files or scenes")
    ba.add_argument("config", help="YAML / JSON configuration")
    ba.add_argument("inputs", nargs="+", help="input movie files")
    ba.add_argument("-o", "--output", help="parent output folder")
    ba.add_argument("--all-scenes", action="store_true",
                    help="run every scene in each input file")
    ba.set_defaults(fn=_batch)

    i = sub.add_parser("init-config", help="write a config template")
    i.add_argument("path", nargs="?", default="config.yaml")
    i.add_argument("--force", action="store_true")
    i.set_defaults(fn=_init)

    d = sub.add_parser("demo", help="run on a synthetic movie")
    d.add_argument("output", nargs="?", default="bttf_demo")
    d.set_defaults(fn=_demo)

    f = sub.add_parser("info", help="describe an image file")
    f.add_argument("path")
    f.set_defaults(fn=_info)

    v = sub.add_parser("view", help="open a pipeline output folder in napari")
    v.add_argument("output_dir", help="pipeline output folder")
    v.add_argument("--min-track-len", type=int, default=1,
                   help="hide tracks shorter than N frames")
    v.add_argument("--no-browser", action="store_true",
                   help="do not dock the track browser widget")
    v.set_defaults(fn=_view)

    sc = sub.add_parser("score",
                        help="score masks / lineages against ground truth")
    sc.add_argument("gt", help="ground-truth TIFF, CTC or pipeline folder")
    sc.add_argument("pred", help="predicted TIFF, CTC or pipeline folder")
    sc.add_argument("--iou-thr", type=float, default=0.5,
                    help="IoU threshold for a match (default 0.5)")
    sc.add_argument("--json", dest="as_json", action="store_true",
                    help="print scores as JSON")
    sc.set_defaults(fn=_score)

    ec = sub.add_parser("export-crops",
                        help="export image and mask crops to hand-correct")
    ec.add_argument("imgs", help="T(Z)YX image TIFF")
    ec.add_argument("masks", help="T(Z)YX label TIFF")
    ec.add_argument("out_dir", help="output folder")
    ec.add_argument("--crop", action="append", required=True,
                    help="crop spec NAME=t0:t1,y0:y1,x0:x1 (repeatable)")
    ec.set_defaults(fn=_export_crops)

    b = sub.add_parser("download-bcm3d", help="fetch BCM3D 2.0 models")
    b.add_argument("path", nargs="?", default="models")
    b.set_defaults(fn=_bcm3d)

    a = ap.parse_args(argv)
    if not a.quiet:
        enable_logging(logging.INFO)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
