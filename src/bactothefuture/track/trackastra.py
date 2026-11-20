"""Trackastra: pretrained transformer that links masks over time.

Install with ``pip install 'bactothefuture[trackastra]'``.
"""

from __future__ import annotations

import gc
import warnings

import numpy as np

from .._utils import log, require
from ..labels import filter_by_size


def track_trackastra(imgs: np.ndarray, masks: np.ndarray,
                     mode: str = "greedy", model_name: str = "ctc",
                     device: str = "cuda", batch_size: int = 1,
                     min_voxels: int = 0, fallback_cpu: bool = True):
    """Link masks over time with a pretrained Trackastra model.

    Parameters:
        imgs (np.ndarray): T(Z)YX images.
        masks (np.ndarray): T(Z)YX labels (unique per frame). Not modified;
            filtered on a copy when ``min_voxels`` is set.
        mode (str): "greedy" (allows divisions), "greedy_nodiv" or "ilp".
        model_name (str): "ctc" (2D and 3D) or "general_2d", or a path.
        device (str): "cuda", "mps" or "cpu".
        batch_size (int): Time windows per GPU call. Larger batches can
            exceed the ~2 s Windows display watchdog (TDR) on dense frames:
            "CUDA error: the launch timed out".
        min_voxels (int): Drop objects smaller than this first (0 = keep
            all). Fragments add tokens to the transformer at quadratic
            cost and break tracks.
        fallback_cpu (bool): Rerun on the CPU if the GPU fails.

    Returns:
        tuple: (lineage DataFrame [label, t1, t2, parent], T(Z)YX masks
        labelled by track id).
    """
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

    def run(dev, bs):
        p = model_name
        model = (model_mod.Trackastra.from_folder(p, device=dev)
                 if "/" in p or "\\" in p
                 else model_mod.Trackastra.from_pretrained(p, device=dev))
        return model.track(imgs, masks, mode=mode, batch_size=bs)

    try:
        graph, tracked = run(device, batch_size)
    except RuntimeError as e:  # AcceleratorError, CUDA OOM, ...
        if device == "cpu" or not fallback_cpu:
            raise
        warnings.warn(f"Trackastra failed on {device} ({e}); rerunning on "
                      "CPU. Restart the kernel before using the GPU again.")
        graph, tracked = run("cpu", 1)
    lin, tracked = graph_to_ctc(graph, tracked)
    return lin, np.asarray(tracked, np.int32)
