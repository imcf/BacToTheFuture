"""Command line interface: ``bttf`` (or ``bactothefuture``).

    bttf run config.yaml          run a pipeline
    bttf init-config config.yaml  write a commented template
    bttf demo out_dir             synthetic movie through the pipeline
    bttf info movie.czi           shape, voxel size, channels
    bttf download-bcm3d models    fetch BCM3D 2.0 trained models
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__
from ._utils import enable_logging

TAGLINE = "Where we're going, we don't need ground truth."


def _run(a) -> int:
    from .pipeline import Pipeline

    p = Pipeline(a.config)
    if a.output:
        p.cfg["output"]["dir"] = a.output
        p.out = Path(a.output)
        p.out.mkdir(parents=True, exist_ok=True)
        p.cache = p.out / "cache"
    p.run()
    print(f"{len(p.lineage)} tracks -> {p.out.resolve()}")
    return 0


def _init(a) -> int:
    from .pipeline import config_template

    out = Path(a.path)
    if out.exists() and not a.force:
        print(f"{out} exists (use --force to overwrite)", file=sys.stderr)
        return 1
    out.write_text(config_template(), encoding="utf-8")
    print(f"wrote {out}")
    return 0


def _demo(a) -> int:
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
    from .io import load_image

    data, voxel, names = load_image(a.path)
    print(f"TCZYX shape: {tuple(data.shape)}")
    print(f"voxel (z, y, x) um: {voxel}")
    print(f"channels: {names}")
    return 0


def _bcm3d(a) -> int:
    from .segment.bcm3d import download_bcm3d

    print(f"models in {download_bcm3d(a.path).resolve()}")
    return 0


def main(argv=None) -> int:
    """Entry point of the ``bttf`` command."""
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
    r.set_defaults(fn=_run)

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

    b = sub.add_parser("download-bcm3d", help="fetch BCM3D 2.0 models")
    b.add_argument("path", nargs="?", default="models")
    b.set_defaults(fn=_bcm3d)

    a = ap.parse_args(argv)
    if not a.quiet:
        enable_logging(logging.INFO)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
