"""TabulaTrack: link masks with a tabular foundation model and an ILP.

Wraps TabulaTrack (Royer lab): every candidate link between two cells of
nearby frames becomes a table row, a pretrained tabular model scores the
links of the movie from a few hundred labelled links (the *context*,
no training) and an integer linear program picks a valid lineage. A
second classifier flags divisions. The bacteria preset does not bridge
missing frames (`clean_tracks` does; or pass `gap_bridge=4.0`).

Two things differ from plain TabulaTrack: the drift between frames comes
from the area covered by the cells (`_mask_shifts`) and, with a synthetic
context, the scorer does not see brightness (`use_intensity`).

The context decides the quality. With `context="auto"` it is made for
each stack: a first tracking pass (LAP by default) and `measure` give
cell size, shape, crowding, motion, growth and brightness,
`synthetic_from_stack` simulates a few movies that look like the stack,
with ground truth, and those become the labelled links. Proofread tracks
of real data (`tabulatrack.io.from_tracks`) can be added to the pool.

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

import json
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
                      work_dir=None, use_intensity: bool | None = None,
                      **config):
    """Link masks over time with TabulaTrack.

    Parameters
    ----------
    imgs : np.ndarray
        T(Z)YX images (written to disk: TabulaTrack reads them back if
        it fills gaps).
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
        Folder where auto contexts are kept and reused when the same
        stack is run again (keyed on their settings); None = rebuild every
        call (default None).
    cache_key : object, optional
        Extra value in the cache key, e.g. the segmentation settings
        behind `segmenter` (default None).
    work_dir : str or Path or None, optional
        Folder for the intermediate files (images, candidate graph,
        result); None = a temporary folder (default None).
    use_intensity : bool or None, optional
        Let the scorer see the brightness of the cells, next to position,
        size and shape; None = only if `context` holds other examples
        than `"auto"`: simulated brightness is too regular and misleads
        the scorer (default None).
    **config
        Fields of `tabulatrack.TrackerConfig` (bacteria preset), e.g.
        `n_draws=3`, `fill_gaps_max_gap=0`.

    Returns
    -------
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    tracked : np.ndarray
        T(Z)YX int32 masks labelled by track id (with any gap-filled
        cells, if `gap_bridge` is on).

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
    from tabulatrack import TrackerConfig, tracker
    from tabulatrack.io import save_tracks

    from ..io import read_ctc

    masks, imgs = np.asarray(masks), np.asarray(imgs)
    if len(masks) < 2:
        raise ValueError("TabulaTrack needs at least 2 frames")
    if masks.ndim == 4 and masks.shape[1] == 1:  # a single plane: 2D
        lineage, tracked = track_tabulatrack(
            imgs.reshape(len(imgs), *imgs.shape[-2:]), masks[:, 0],
            np.broadcast_to(voxel_um, 3)[1:], context, n_synthetic,
            segmenter, first_pass, first_pass_params, model, device, seed,
            cache, cache_key, work_dir, use_intensity, **config)
        return lineage, tracked[:, None]
    device = _device(device)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(work_dir or tmp)
        work.mkdir(parents=True, exist_ok=True)
        items = context if isinstance(context, (list, tuple)) else [context]
        contexts, bank_only = [], all(c == "bank" for c in items)
        if use_intensity is None:
            use_intensity = any(c != "auto" for c in items)
        for c in items:
            if c == "auto":
                paths = auto_context(
                    masks, voxel_um, n_synthetic, segmenter, first_pass,
                    first_pass_params, seed, cache or work / "context",
                    cache_key, imgs=imgs)
            elif c == "bank":
                from tabulatrack.bank import load_bank

                contexts.append(_edge_data(None, use_intensity,
                                           load_bank("ctc")))
                continue
            else:
                paths = [Path(c)]
            contexts += [_edge_data(p, use_intensity) for p in paths]
        if not contexts:
            raise ValueError("no context: give 'auto', 'bank' or paths")
        cfg = replace(TrackerConfig.bacteria(), model=model, device=device,
                      seed=seed, context_sampling=not bank_only,
                      **config)
        img_path = _write_images(work / "images.tif", imgs)
        cand = _candidates(masks, img_path, work / "movie.geff")
        log.info("TabulaTrack: %s scorer on %s, %d context(s)", model,
                 device, len(contexts))
        # the steps of tabulatrack.track, with our drift correction
        inputs = tracker.load_inputs(cand, contexts, images=img_path)
        _edge_data(cand, use_intensity, inputs.d_infer)
        sol = tracker.solve_from_proba(inputs, cfg,
                                       tracker.score_edges(inputs, cfg))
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
    next run on the same stack.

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
        Real images: the synthetic ones get their brightness and noise,
        so that `segmenter` works on them as on the real ones. Needed if
        `first_pass` is "trackastra" (default None).

    Returns
    -------
    list of Path
        One context GEFF per synthetic movie.

    See Also
    --------
    track_tabulatrack : Uses them.
    """
    require("tabulatrack")
    import tracksdata as td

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
    params = synthetic_params(masks, voxel_um, tracked, seed=seed, imgs=imgs)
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
                   n_frames=len(masks),
                   key=cache_key, version=tabulatrack.__version__)
    paths = [d / f"ctx_{i}.geff" for i in range(n)]
    if all(p.exists() for p in paths):
        log.info("TabulaTrack auto context: reusing %s", d)
        return paths
    movies = synthetic_from_stack(masks, voxel_um, n=n, seed=seed,
                                  params=params)
    # the frame number is one of the features: spread the short synthetic
    # movies over the duration of the stack
    starts = np.linspace(0, max(len(masks) - params["n_t"], 0), n)
    for i, (simg, labs, lin, _) in enumerate(movies):
        img_path = _write_images(d / f"ctx_{i}_images.tif", simg)
        gt_dir = write_ctc(labs, lin, d / f"ctx_{i}_gt", "man_track.txt")
        gt = td.graph.IndexedRXGraph.from_ctc(gt_dir)
        seg = segmenter(simg) if segmenter is not None else labs
        _candidates(seg, img_path, paths[i], gt, int(starts[i]))
    return paths


def _write_images(path: Path, imgs: np.ndarray) -> Path:
    """Write a T(Z)YX stack as a TIFF that TabulaTrack reads back as is.

    Parameters
    ----------
    path : Path
        TIFF to write.
    imgs : np.ndarray
        T(Z)YX images.

    Returns
    -------
    Path
        `path`.
    """
    import tifffile

    # explicit: 3 or 4 frames (or planes) would be taken for colours
    tifffile.imwrite(path, np.asarray(imgs, np.float32),
                     photometric="minisblack")
    return path


def _candidates(masks: np.ndarray, img_path: Path, out: Path, gt=None,
                start: int = 0) -> Path:
    """Write the candidate links of a movie, and its drift next to them.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels.
    img_path : Path
        TIFF with the images.
    out : Path
        GEFF to write.
    gt : tracksdata graph or None, optional
        True tracks, for a context (default None).
    start : int, optional
        Frame number of the first frame, for `_edge_data` (default 0).

    Returns
    -------
    Path
        `out`.
    """
    from tabulatrack.io import candidate_graph

    masks = np.asarray(masks, np.int32)
    _side_file(out).write_text(json.dumps(
        {"start": start, "drift": _mask_shifts(masks).tolist()}))
    return candidate_graph(masks, img_path, out, gt_graph=gt, overwrite=True)


def _side_file(geff: Path) -> Path:
    """Return the path of the file with the drift of a candidate GEFF."""
    return geff.with_name(geff.stem + "_drift.json")


def _mask_shifts(masks: np.ndarray) -> np.ndarray:
    """Measure the y / x drift from each frame to the next.

    Finds the shift that best overlays the areas covered by cells (seen
    from above). A division leaves the covered area in place, whereas it
    moves every centroid by a quarter of a cell: matching centroids, as
    TabulaTrack does, fails when many cells divide at once. Every cell
    has the same weight, so one large object (a clump, a missed cell)
    does not decide for the others.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels.

    Returns
    -------
    np.ndarray
        Displacement (y, x) from frame t to t + 1 in voxels, shape (T, 2);
        0 next to an empty frame and for the last frame.
    """
    from scipy import fft
    from scipy import ndimage as ndi

    out = np.zeros((len(masks), 2))
    size = [fft.next_fast_len(2 * n, real=True) for n in masks.shape[-2:]]
    prev = None
    for t, frame in enumerate(masks):
        ids, where, count = np.unique(frame, return_inverse=True,
                                      return_counts=True)
        weight = np.where(ids > 0, count ** -0.5, 0).astype(np.float32)
        area = weight[where].reshape(frame.shape)
        if area.ndim == 3:
            area = area.sum(0)
        cur = None
        if area.any():
            cur = fft.rfft2(ndi.gaussian_filter(area, 1), size)
        if prev is not None and cur is not None:
            score = fft.irfft2(cur * np.conj(prev), size)
            best = np.unravel_index(score.argmax(), score.shape)
            out[t - 1] = [b - n if b > n // 2 else b
                          for b, n in zip(best, size)]
        prev = cur
    return out


def _edge_data(geff: Path | None, use_intensity: bool, data=None):
    """Load the candidate links of a movie, as the scorer will see them.

    Applies what `_candidates` wrote next to the GEFF (our drift and the
    number of the first frame) and hides the brightness if asked to.

    Parameters
    ----------
    geff : Path or None
        Candidate GEFF. If it was made elsewhere (no file next to it, or
        None), TabulaTrack's own drift correction is kept.
    use_intensity : bool
        False = give all cells the same brightness.
    data : tabulatrack.features.EdgeData or None, optional
        The links, if already loaded (default None).

    Returns
    -------
    tabulatrack.features.EdgeData
        The links as table rows.
    """
    from tabulatrack.features import GEOM, F, load_edge_data

    if data is None:
        data = load_edge_data(geff, max_delta_t=1)
    if geff is not None and _side_file(geff).exists():
        side = json.loads(_side_file(geff).read_text())
        _set_drift(data, np.array(side["drift"]),
                   load_edge_data(geff, max_delta_t=1, raw=True).X)
        data.X[:, [0, F]] += side["start"]
    if not use_intensity:
        for block in (0, F, 2 * F):  # source, target, difference
            data.X[:, block + 5:block + 9] = 0  # min, max, mean, std
        data.X[:, GEOM + 3] = 0  # log ratio of the means
    return data


def _set_drift(data, shifts: np.ndarray, raw: np.ndarray) -> None:
    """Replace the drift correction in the rows of `data`, in place.

    Parameters
    ----------
    data : tabulatrack.features.EdgeData
        Links with TabulaTrack's drift correction.
    shifts : np.ndarray
        Drift from `_mask_shifts`.
    raw : np.ndarray
        The same rows without correction (source and target features).
    """
    from tabulatrack.features import GEOM, F, X, Y, geometry

    if not len(raw):
        return
    src, tgt = data.X[:, :F], data.X[:, F:2 * F]
    drift = shifts[raw[:, 0].astype(int)]
    # the source columns hold the position minus the centre of the movie
    tgt[:, [Y, X]] = (raw[:, [F + Y, F + X]] - drift
                      - (raw[:, [Y, X]] - src[:, [Y, X]]))
    data.X[:, 2 * F:GEOM] = src - tgt
    data.X[:, GEOM:] = geometry(src, tgt)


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
