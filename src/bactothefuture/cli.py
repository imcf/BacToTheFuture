"""Command line interface: `bttf` (or `bactothefuture`).

Subcommands:

```text
bttf run config.yaml          run a pipeline
bttf view config.yaml         check and correct the tracks in napari
bttf init-config config.yaml  write a commented template
bttf demo out_dir             synthetic movie through the pipeline
bttf info movie.czi           shape, voxel size, channels
bttf download-bcm3d models    fetch BCM3D 2.0 trained models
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
import logging
import sys
from pathlib import Path

from . import __version__
from ._utils import enable_logging

TAGLINE = "Where we're going, we don't need ground truth."


def _run(a) -> int:
    """Run a pipeline from a config file (`bttf run`).

    Parameters
    ----------
    a : argparse.Namespace
        Parsed arguments: `config` and optional `output` (replaces
        `output.dir`).

    Returns
    -------
    int
        Exit code (0).
    """
    p = _pipeline(a).run()
    print(f"{len(p.lineage)} tracks -> {p.out.resolve()}")
    return 0


def _pipeline(a):
    """Build the pipeline of `bttf run` and `bttf view`.

    Parameters
    ----------
    a : argparse.Namespace
        Parsed arguments: `config` and optional `output`.

    Returns
    -------
    Pipeline
        Not run yet.
    """
    from .pipeline import Pipeline, load_config

    cfg = load_config(a.config)
    if a.output:
        cfg["output"]["dir"] = a.output
    return Pipeline(cfg)


def _view(a) -> int:
    """Open the results of a config file in napari (`bttf view`).

    Steps that were not run yet are run first.

    Parameters
    ----------
    a : argparse.Namespace
        Parsed arguments: `config` and optional `output`.

    Returns
    -------
    int
        Exit code (0).
    """
    from ._utils import require

    require("napari")  # before a long computation, not after
    _pipeline(a).view()
    return 0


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
    from .io import load_image

    data, voxel, names = load_image(a.path)
    print(f"TCZYX shape: {tuple(data.shape)}")
    print(f"voxel (z, y, x) um: {voxel}")
    print(f"channels: {names}")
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
    and calls the chosen subcommand (`run`, `view`, `init-config`, `demo`,
    `info` or `download-bcm3d`).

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
    r.set_defaults(fn=_run)

    v = sub.add_parser("view", help="check and correct tracks in napari")
    v.add_argument("config", help="YAML / JSON configuration")
    v.add_argument("-o", "--output", help="override output.dir")
    v.set_defaults(fn=_view)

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
