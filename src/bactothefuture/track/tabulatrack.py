"""TabulaTrack: link masks with a tabular foundation model and an ILP.

Wraps TabulaTrack (Royer lab): every candidate link between two cells of
nearby frames becomes a table row, a pretrained tabular model scores the
links of the movie from a few hundred labelled links (the *context*,
no training) and an integer linear program picks a valid lineage. A
second classifier flags divisions; cells missed for one or two frames
are filled in.

The context decides the quality. With `context="auto"` it is made for
each stack: a first tracking pass (LAP by default) and `measure` give
cell size, shape, density, motion and growth, `synthetic_from_stack`
simulates a few movies that look like the stack, with ground truth, and
those become the labelled links. Proofread tracks of real data
(`tabulatrack.io.from_tracks`) can be added to the pool.

TabulaTrack measures in voxels: context and movie must share the voxel
size, which the auto context does by construction. Prefer isotropic
voxels (`preprocess.iso_um`).

Install with `pip install 'bactothefuture[tabulatrack]'` (Python 3.11 or
3.12), or use the pixi environment: `pixi run -e tabulatrack ...`. The
default scorer, Causilo, downloads its weights from Hugging Face on
first use (no account; non-commercial research licence for the
weights).
"""

from __future__ import annotations

import tempfile
import warnings
from dataclasses import replace
from pathlib import Path
from collections.abc import Callable

import numpy as np

from .._utils import cache_dir as _cache_dir
from .._utils import log, require


def track_tabulatrack(imgs: np.ndarray, masks: np.ndarray, voxel_um=1.0,
                      context="auto", n_synthetic: int = 4,
                      segmenter: Callable | None = None,
                      first_pass: str | None = "lap",
                      first_pass_params: dict | None = None,
                      model: str = "causilo", device: str = "cuda",
                      seed: int = 0, cache=None, cache_key=None,
                      work_dir=None, **config):
    """Link masks over time with TabulaTrack.

    Parameters
    ----------
    imgs : np.ndarray
        T(Z)YX images (written to disk: TabulaTrack reads them back to
        fill gaps).
    masks : np.ndarray
        T(Z)YX labels, unique per frame.
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).
    context : str or Path or list, optional
        Labelled links: `"auto"` (synthetic movies that mimic this
        stack), `"bank"` (the CTC context bank of the paper: generic,
        ignores the voxel size), the path of a context GEFF
        (`tabulatrack.io.from_tracks` or `from_ctc`), or a list of these,
        pooled (default "auto").
    n_synthetic : int, optional
        Synthetic movies of the auto context (default 4).
    segmenter : callable or None, optional
        `fn(imgs) -> masks` applied to the synthetic images, so the
        context has the segmentation errors of the real masks; None =
        use their perfect labels (default None). The pipeline builds it
        from its `segment` section with `segment_synthetic: true`.
    first_pass : str or None, optional
        Tracking method (see `track`) for the motion and growth estimate
        of the auto context; None = keep the `synthetic_movie` defaults
        (default "lap").
    first_pass_params : dict or None, optional
        Options of the first pass. For LAP, `max_step_um` defaults to
        1.5 times the median cell length (default None).
    model : str, optional
        Link scorer: `"causilo"` (bacteria preset of the paper),
        `"tabpfn-v3.5"` (needs a Prior Labs licence key), `"catboost"`
        (no download, weaker), ... (default "causilo").
    device : str, optional
        `"cuda"`, `"mps"` or `"cpu"`; CUDA falls back to the CPU with a
        warning when unavailable (default "cuda").
    seed : int, optional
        Seed of the synthetic movies and of TabulaTrack (default 0).
    cache : str or Path or None, optional
        Folder where auto contexts are kept and reused (keyed on their
        settings); None = rebuild every call (default None).
    cache_key : object, optional
        Extra value in the cache key, e.g. the segmentation settings
        behind `segmenter` (default None).
    work_dir : str or Path or None, optional
        Folder for the intermediate files (images, candidate graph,
        result); None = a temporary folder (default None).
    **config
        Fields of `tabulatrack.TrackerConfig` (bacteria preset), e.g.
        `n_draws=3`, `fill_gaps_max_gap=0`.

    Returns
    -------
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    tracked : np.ndarray
        T(Z)YX int32 masks labelled by track id (with any gap-filled
        cells).

    See Also
    --------
    auto_context : The synthetic context alone.
    bactothefuture.synthetic_from_stack : The simulator behind it.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> imgs, masks, truth = bttf.synthetic_movie(
    ...     n_t=6, shape=(24, 64, 64), n=4)  # doctest: +SKIP
    >>> lineage, tracked = bttf.track(
    ...     masks, imgs, method="tabulatrack", voxel_um=0.1,
    ...     device="cpu")  # doctest: +SKIP
    """
    require("tabulatrack")
    import tifffile
    from tabulatrack import TrackerConfig
    from tabulatrack import track as tt_track
    from tabulatrack.io import candidate_graph, save_tracks

    from ..io import read_ctc

    device = _device(device)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(work_dir or tmp)
        work.mkdir(parents=True, exist_ok=True)
        items = context if isinstance(context, (list, tuple)) else [context]
        contexts, bank_only = [], all(c == "bank" for c in items)
        for c in items:
            if c == "auto":
                contexts += auto_context(
                    masks, voxel_um, n_synthetic, segmenter, first_pass,
                    first_pass_params, seed, cache or work / "context",
                    cache_key, imgs=imgs)
            elif c == "bank":
                from tabulatrack.bank import load_bank

                contexts.append(load_bank("ctc"))
            else:
                contexts.append(Path(c))
        if not contexts:
            raise ValueError("no context: give 'auto', 'bank' or paths")
        cfg = replace(TrackerConfig.bacteria(), model=model, device=device,
                      seed=seed, context_sampling=not bank_only,
                      **config)
        img_path = work / "images.tif"
        tifffile.imwrite(img_path, np.asarray(imgs, np.float32))
        cand = candidate_graph(np.asarray(masks, np.int32), img_path,
                               work / "movie.geff", overwrite=True)
        log.info("TabulaTrack: %s scorer on %s, %d context(s)", model,
                 device, len(contexts))
        sol = tt_track(cand, contexts if len(contexts) > 1 else contexts[0],
                       config=cfg)
        res = save_tracks(sol, work / "result", ctc=True, overwrite=True)
        tracked, lineage = read_ctc(res)
    return lineage, np.asarray(tracked, np.int32)


def auto_context(masks: np.ndarray, voxel_um=1.0, n: int = 4,
                 segmenter: Callable | None = None,
                 first_pass: str | None = "lap",
                 first_pass_params: dict | None = None, seed: int = 0,
                 cache=None, cache_key=None,
                 imgs: np.ndarray | None = None) -> list[Path]:
    """Build TabulaTrack contexts from synthetic movies that mimic a stack.

    Runs `first_pass` on `masks`, estimates the synthetic settings with
    `synthetic_params`, simulates `n` movies with `synthetic_from_stack`
    and writes one context GEFF per movie (candidates from `segmenter`
    or the perfect labels, true links from the simulation). With
    `cache`, a folder named after the settings keeps the contexts for the
    next stack that gives the same settings.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels of the real stack.
    voxel_um : float or sequence of float, optional
        Voxel size in um (default 1.0).
    n : int, optional
        Number of synthetic movies (default 4).
    segmenter : callable or None, optional
        `fn(imgs) -> masks` for the synthetic images (default None:
        perfect labels).
    first_pass : str or None, optional
        Tracking method of the motion / growth estimate (default "lap").
    first_pass_params : dict or None, optional
        Its options (default None).
    seed : int, optional
        Seed of the first synthetic movie (default 0).
    cache : str or Path or None, optional
        Parent folder of the context folders (default None: a new
        temporary folder, left for the caller to delete).
    cache_key : object, optional
        Extra value in the cache key (default None).
    imgs : np.ndarray or None, optional
        Real images, needed if `first_pass` is "trackastra"
        (default None).

    Returns
    -------
    list of Path
        One context GEFF per synthetic movie.

    See Also
    --------
    track_tabulatrack : Uses them.
    """
    require("tabulatrack")
    import tifffile
    import tracksdata as td
    from tabulatrack.io import candidate_graph

    from ..io import write_ctc
    from ..synthetic import synthetic_from_stack, synthetic_params
    from . import track

    tracked = None
    if first_pass:
        fp = dict(first_pass_params or {})
        if first_pass == "lap" and "max_step_um" not in fp:
            fp["max_step_um"] = _cell_length_um(masks, voxel_um) * 1.5
        log.info("TabulaTrack auto context: first pass %s %s", first_pass,
                 fp)
        tracked = track(masks, imgs, first_pass, voxel_um, **fp)[1]
    params = synthetic_params(masks, voxel_um, tracked, seed=seed)
    # a lone dict argument would be read as a %(key)s mapping
    log.info("TabulaTrack auto context: synthetic settings %s", str(params))
    if params["n_links"] == 0 and first_pass:
        warnings.warn("first pass gave too few links: synthetic motion "
                      "and growth keep their defaults")
    if cache is None:
        cache = Path(tempfile.mkdtemp(prefix="bttf_tt_context_"))
    import tabulatrack

    d = _cache_dir(cache, "tabulatrack_context", params=params, n=n,
                   seed=seed, segmented=segmenter is not None,
                   key=cache_key, version=tabulatrack.__version__)
    paths = [d / f"ctx_{i}.geff" for i in range(n)]
    if all(p.exists() for p in paths):
        log.info("TabulaTrack auto context: reusing %s", d)
        return paths
    movies = synthetic_from_stack(masks, voxel_um, n=n, seed=seed,
                                  params=params)
    for i, (simg, labs, lin, _) in enumerate(movies):
        img_path = d / f"ctx_{i}_images.tif"
        tifffile.imwrite(img_path, simg.astype(np.float32))
        gt_dir = write_ctc(labs, lin, d / f"ctx_{i}_gt", "man_track.txt")
        gt = td.graph.IndexedRXGraph.from_ctc(gt_dir)
        seg = segmenter(simg) if segmenter is not None else labs
        candidate_graph(np.asarray(seg, np.int32), img_path, paths[i],
                        gt_graph=gt, overwrite=True)
    return paths


def _cell_length_um(masks: np.ndarray, voxel_um) -> float:
    """Return the median cell length (um) of the first non-empty frame.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels.
    voxel_um : float or sequence of float
        Voxel size in um.

    Returns
    -------
    float
        Median `length_um` from `measure`.
    """
    from ..measure import measure

    for frame in masks:
        if np.any(frame):
            return float(np.median(measure(np.asarray(frame),
                                           voxel_um).length_um))
    raise ValueError("no cells in the masks")


def _device(device: str) -> str:
    """Return `device`, or "cpu" with a warning if CUDA is unavailable.

    Parameters
    ----------
    device : str
        Requested torch device.

    Returns
    -------
    str
        Device to use.
    """
    if not device.startswith("cuda"):
        return device
    torch = require("torch")
    if torch.cuda.is_available():
        return device
    warnings.warn("CUDA is not available: TabulaTrack runs on the CPU "
                  "(slow)")
    return "cpu"
