"""Trackastra: pretrained transformer that links masks over time.

Wraps the Trackastra model: given images and per-frame masks, it predicts
links between cells (with divisions) on the GPU, falling back to the CPU
if needed. Objects the model leaves out are added back as one-frame
tracks.

Install with `pip install 'bactothefuture[trackastra]'`.
"""

from __future__ import annotations

import gc
import warnings
from pathlib import Path

import numpy as np

from .._utils import Progress, log, n_cpus, quiet_others, require
from ..labels import filter_by_size


def track_trackastra(imgs: np.ndarray, masks: np.ndarray,
                     mode: str = "greedy", model_name=None,
                     device: str = "cuda", batch_size: int = 1,
                     min_voxels: int = 0, max_distance: float = 256,
                     fallback_cpu: bool = True, voxel_um=1.0,
                     rescale: bool = True):
    """Link masks over time with a pretrained Trackastra model.

    Needs the optional `trackastra` and `torch` packages and, for
    reasonable speed, a GPU. Before running on CUDA, cached GPU memory is
    released. If the GPU run fails with a `RuntimeError` and
    `fallback_cpu` is set, a warning is issued and tracking is rerun on
    the CPU with batch size 1. Objects without any candidate link are
    kept as one-frame tracks instead of vanishing from the output.

    Parameters
    ----------
    imgs : np.ndarray
        T(Z)YX images.
    masks : np.ndarray
        T(Z)YX labels, unique per frame. Not modified; filtered on a
        copy when `min_voxels` is set.
    mode : str, optional
        `"greedy"` (allows divisions), `"greedy_nodiv"` or `"ilp"`
        (default `"greedy"`).
    model_name : str, Path or None, optional
        `"ctc"` (2D and 3D), `"general_2d"`, or the path of a model
        folder, e.g. "models/mine" of `finetune_on_stack`; None =
        `"general_2d"` for 2D movies, `"ctc"` for 3D (default None).
    device : str, optional
        `"cuda"`, `"mps"` or `"cpu"` (default `"cuda"`).
    batch_size : int, optional
        Time windows per GPU call (default 1). Larger batches can exceed
        the ~2 s Windows display watchdog (TDR) on dense frames: "CUDA
        error: the launch timed out".
    min_voxels : int, optional
        Drop objects smaller than this many voxels first (default 0,
        keep all). Fragments add tokens to the transformer at quadratic
        cost and break tracks.
    max_distance : float, optional
        Largest centroid displacement between two frames that may be
        linked, in **voxels** (default 256, which is 25 um at 0.1 um
        voxels: set it from the real motion).
    fallback_cpu : bool, optional
        Rerun on the CPU if the GPU fails (default True).
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis. Only the ratio of
        the axes matters: give it if the planes are thicker than the
        pixels (default 1.0).
    rescale : bool, optional
        Let a published model see cubic voxels, and cells less than 16
        voxels wide enlarged to that size; without it, most links are
        lost on small cells in 3D. The masks do not change, and the
        models of a folder are used as they are (default True).

    Returns
    -------
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    tracked : np.ndarray
        T(Z)YX int32 masks labelled by track id.

    See Also
    --------
    track_lap : CPU tracker without extra dependencies.
    bactothefuture.track.finetune.finetune_on_stack : Train the model
        further on movies that look like yours.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> imgs, masks, truth = bttf.synthetic_movie(
    ...     n_t=4, shape=(64, 64), n=1, growth=0.4)  # doctest: +SKIP
    >>> from bactothefuture.track.trackastra import track_trackastra
    >>> lineage, tracked = track_trackastra(
    ...     imgs, masks, device="cpu")  # doctest: +SKIP
    """
    imgs, masks = np.asarray(imgs), np.asarray(masks)
    torch = require("torch")
    model_mod = require("trackastra.model")
    from trackastra.tracking import graph_to_ctc

    if device.startswith("cuda") and torch.cuda.is_available():
        # Return memory cached by earlier GPU work (e.g. a segmentation
        # model) to the driver. On Windows a full GPU silently spills into
        # system RAM, kernels slow down and the watchdog kills them.
        gc.collect()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        log.info("GPU memory free before tracking: %.1f / %.1f GiB",
                 free / 2 ** 30, total / 2 ** 30)

    if min_voxels:
        masks = filter_by_size(masks, min_voxels, stack=True)

    from .finetune import _cell_sizes, _model_zoom, _rescale

    if model_name is None:
        model_name = "general_2d" if np.ndim(masks) == 3 else "ctc"
    folder = ("/" in str(model_name) or "\\" in str(model_name)
              or Path(model_name).is_dir())
    zoom = None
    if rescale and not folder and np.any(masks):
        zoom = _model_zoom(_cell_sizes(masks), voxel_um, masks.ndim - 1)

    def run(dev, bs):
        """Track on device `dev` with batch size `bs`.

        Parameters
        ----------
        dev : str
            Torch device.
        bs : int
            Batch size.

        Returns
        -------
        tuple
            Trackastra `(graph, tracked)`.
        """
        p = str(model_name)
        # Trackastra logs and prints at every step: keep its errors only,
        # and turn its progress bars into bactothefuture progress lines
        with quiet_others():
            model = (model_mod.Trackastra.from_folder(Path(p), device=dev)
                     if folder
                     else model_mod.Trackastra.from_pretrained(p, device=dev))
            if zoom is not None and model.train_args["features"] == "wrfeat":
                _rescale(model.transformer, zoom)
            # n_workers: feature extraction (regionprops per frame), all CPUs
            return model.track(imgs, masks, mode=mode, batch_size=bs,
                               max_distance=max_distance, n_workers=n_cpus(),
                               progbar_class=_progress_bar)

    try:
        graph, tracked = run(device, batch_size)
    except RuntimeError as e:  # AcceleratorError, CUDA OOM, ...
        if device == "cpu" or not fallback_cpu:
            raise
        warnings.warn(f"Trackastra failed on {device} ({e}); rerunning on "
                      "CPU. Restart the kernel before using the GPU again.")
        graph, tracked = run("cpu", 1)
    with quiet_others():  # its tqdm bar
        lin, tracked = graph_to_ctc(graph, tracked)
    return _keep_unlinked(lin, np.asarray(tracked, np.int32), masks)


def _progress_bar(iterable, total=None, desc="", **kwargs):
    """Stand-in for Trackastra's tqdm bars: bactothefuture progress lines.

    Parameters
    ----------
    iterable : iterable
        What Trackastra loops over.
    total : int or None, optional
        Number of items; None = `len(iterable)` (default None).
    desc : str, optional
        Trackastra's description, e.g. "Computing associations"
        (default "").
    **kwargs
        Other tqdm options, ignored.

    Yields
    ------
    object
        The items of `iterable`.
    """
    n = len(iterable) if total is None else total
    unit = "frame" if "feature" in desc.lower() else "window"
    progress = Progress(f"Trackastra, {desc.lower() or 'tracking'}", n, unit)
    for x in iterable:
        yield x
        progress()


def _keep_unlinked(lin, tracked: np.ndarray, masks: np.ndarray):
    """Add objects Trackastra dropped back as one-frame tracks.

    Trackastra leaves out every object without a candidate link (e.g. one
    that moved more than `max_distance`), so it would vanish from the
    output instead of starting / ending a track.

    Parameters
    ----------
    lin : pd.DataFrame
        Lineage returned by Trackastra.
    tracked : np.ndarray
        Track-labelled masks; relabelled in place.
    masks : np.ndarray
        Input per-frame labels, used to find the dropped objects.

    Returns
    -------
    tuple
        `(lineage, tracked)` including the one-frame tracks.
    """
    import pandas as pd

    nxt = int(lin.label.max()) + 1 if len(lin) else 1
    rows = []
    for t in range(len(masks)):
        m = np.asarray(masks[t])
        lost = np.unique(m[(m > 0) & (tracked[t] == 0)])
        if lost.size == 0:
            continue
        lut = np.zeros(int(m.max()) + 1, np.int32)
        lut[lost] = np.arange(nxt, nxt + lost.size)
        sel = np.isin(m, lost)
        tracked[t][sel] = lut[m[sel]]
        rows += [(i, t, t, 0) for i in range(nxt, nxt + lost.size)]
        nxt += lost.size
    if rows:
        add = pd.DataFrame(rows, columns=["label", "t1", "t2", "parent"])
        lin = pd.concat([lin, add], ignore_index=True)
    return lin, tracked
