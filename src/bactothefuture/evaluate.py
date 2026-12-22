"""Scores against hand-corrected ground truth.

Workflow: `export_crops` -> correct the labels by hand (napari / Fiji)
-> `seg_scores` / `track_scores` after every change.

Contents:

- `export_crops`: save image and label crops to correct.
- `match_labels`, `seg_scores`, `seg_scores_stack`, `average_precision`:
  instance segmentation metrics.
- `track_scores`: CTC tracking metrics with `traccuracy` (optional).
- `division_scores`: division detection without `traccuracy`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ._utils import require
from .io import write_ctc


def export_crops(imgs: np.ndarray, masks: np.ndarray, crops: dict,
                 out_dir) -> Path:
    """Save image and label crops to correct by hand.

    Writes `<name>_img.tif` and `<name>_labels.tif` per crop. Correct the
    labels (each cell keeps one id over time, daughters get new ids) and
    save them as `<name>_gt.tif` in the same folder.

    Parameters
    ----------
    imgs : np.ndarray
        T(Z)YX image stack.
    masks : np.ndarray
        T(Z)YX label stack.
    crops : dict
        Crop name to tuple of slices `(t, (z,) y, x)`.
    out_dir : str or Path
        Output folder, created if missing.

    Returns
    -------
    Path
        The output folder.

    See Also
    --------
    seg_scores : Score the corrected labels.

    Examples
    --------
    >>> import tempfile
    >>> import bactothefuture as bttf
    >>> imgs, labs, _ = bttf.synthetic_movie(n_t=2, shape=(32, 32), n=1)
    >>> crops = {"a": (slice(0, 2), slice(0, 16), slice(0, 16))}
    >>> with tempfile.TemporaryDirectory() as d:
    ...     out = bttf.export_crops(imgs, labs, crops, d)
    ...     print(sorted(p.name for p in out.iterdir()))
    ['a_img.tif', 'a_labels.tif']
    """
    from .io import save_tif

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    axes = "TZYX" if np.asarray(imgs[0]).ndim == 3 else "TYX"
    for name, sl in crops.items():
        save_tif(out / f"{name}_img.tif", np.asarray(imgs[sl]), axes)
        save_tif(out / f"{name}_labels.tif", np.asarray(masks[sl]), axes)
    return out


def match_labels(gt: np.ndarray, pred: np.ndarray):
    """Compute the IoU of every overlapping (gt, pred) label pair.

    Parameters
    ----------
    gt : np.ndarray
        Ground-truth labels (0 = background).
    pred : np.ndarray
        Predicted labels of the same shape (0 = background).

    Returns
    -------
    pd.DataFrame
        One row per overlapping pair: `gt`, `pred`, `intersection`, `iou`,
        `frac_gt` (fraction of the gt object covered) and `frac_pred`.

    See Also
    --------
    seg_scores : Scores built on these matches.

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.evaluate import match_labels
    >>> gt = np.zeros((4, 4), int)
    >>> gt[:2, :2] = 1
    >>> pred = np.zeros((4, 4), int)
    >>> pred[:2, :3] = 7
    >>> m = match_labels(gt, pred)
    >>> m["gt"].tolist(), m["pred"].tolist(), m.iou.round(2).tolist()
    ([1], [7], [0.67])
    """
    g, p = np.asarray(gt).ravel(), np.asarray(pred).ravel()
    gid, gsz = np.unique(g[g > 0], return_counts=True)
    pid, psz = np.unique(p[p > 0], return_counts=True)
    both = (g > 0) & (p > 0)
    if not both.any():
        return pd.DataFrame(columns=["gt", "pred", "intersection", "iou",
                                     "frac_gt", "frac_pred"])
    pairs, inter = np.unique(np.stack([g[both], p[both]]), axis=1,
                             return_counts=True)
    a_g = gsz[np.searchsorted(gid, pairs[0])].astype(float)
    a_p = psz[np.searchsorted(pid, pairs[1])].astype(float)
    return pd.DataFrame({"gt": pairs[0], "pred": pairs[1],
                         "intersection": inter,
                         "iou": inter / (a_g + a_p - inter),
                         "frac_gt": inter / a_g, "frac_pred": inter / a_p})


def seg_scores(gt: np.ndarray, pred: np.ndarray,
               iou_thr: float = 0.5) -> dict:
    """Score an instance segmentation against ground truth.

    A predicted cell matches a true one when their IoU is above `iou_thr`.

    Parameters
    ----------
    gt : np.ndarray
        Ground-truth labels (0 = background).
    pred : np.ndarray
        Predicted labels of the same shape (0 = background).
    iou_thr : float, optional
        IoU needed for a match; values >= 0.5 make matches unique
        (default 0.5).

    Returns
    -------
    dict
        `n_gt`, `n_pred`, `tp`, `fp`, `fn`, `precision`, `recall`, `f1`,
        `mean_iou` (of the matches), `splits` (gt cells covered >= 20 % by
        2+ predicted cells) and `merges` (predicted cells covering >= 20 %
        of 2+ gt cells).

    See Also
    --------
    average_precision : AP over several IoU thresholds.
    seg_scores_stack : One row per frame.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> gt = np.zeros((4, 8), int)
    >>> gt[:2, :2], gt[:2, 4:6] = 1, 2
    >>> pred = np.zeros((4, 8), int)
    >>> pred[:2, :2] = 1
    >>> s = bttf.seg_scores(gt, pred)
    >>> s["tp"], s["fp"], s["fn"], s["precision"], s["recall"]
    (1, 0, 1, 1.0, 0.5)
    """
    gt, pred = np.asarray(gt), np.asarray(pred)
    n_gt = len(np.unique(gt[gt > 0]))
    n_pred = len(np.unique(pred[pred > 0]))
    m = match_labels(gt, pred)
    ok = m.iou > iou_thr
    tp = int(ok.sum())
    splits = int((m[m.frac_gt >= 0.2].groupby("gt").size() >= 2).sum())
    merges = int((m[m.frac_pred >= 0.2].groupby("pred").size() >= 2).sum())
    prec = tp / n_pred if n_pred else 0.0
    rec = tp / n_gt if n_gt else 0.0
    return dict(n_gt=n_gt, n_pred=n_pred, tp=tp, fp=n_pred - tp,
                fn=n_gt - tp, precision=prec, recall=rec,
                f1=2 * prec * rec / (prec + rec) if tp else 0.0,
                mean_iou=float(m.iou[ok].mean()) if tp else 0.0,
                splits=splits, merges=merges)


def seg_scores_stack(gt: np.ndarray, pred: np.ndarray,
                     iou_thr: float = 0.5) -> pd.DataFrame:
    """Score every frame of a T(Z)YX stack with `seg_scores`.

    Parameters
    ----------
    gt : np.ndarray
        Ground-truth T(Z)YX labels.
    pred : np.ndarray
        Predicted T(Z)YX labels.
    iou_thr : float, optional
        IoU needed for a match (default 0.5).

    Returns
    -------
    pd.DataFrame
        One row per frame: `t` and the `seg_scores` entries.

    See Also
    --------
    seg_scores : Score of one frame.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> gt = np.zeros((2, 4, 4), int)
    >>> gt[:, :2, :2] = 1
    >>> bttf.evaluate.seg_scores_stack(gt, gt).f1.tolist()
    [1.0, 1.0]
    """
    return pd.DataFrame([dict(t=t, **seg_scores(np.asarray(g),
                                                np.asarray(p), iou_thr))
                         for t, (g, p) in enumerate(zip(gt, pred))])


def average_precision(gt: np.ndarray, pred: np.ndarray,
                      thresholds=(0.5, 0.6, 0.7, 0.8, 0.9)) -> dict:
    """Compute TP / (TP + FP + FN) at several IoU thresholds.

    The metric used by the Cellpose / StarDist / Omnipose papers.

    Parameters
    ----------
    gt : np.ndarray
        Ground-truth labels (0 = background).
    pred : np.ndarray
        Predicted labels of the same shape (0 = background).
    thresholds : sequence of float, optional
        IoU thresholds (default 0.5 to 0.9 in steps of 0.1).

    Returns
    -------
    dict
        Threshold to AP, plus `"mean"` (mean over the thresholds). A
        threshold with no cell at all scores 1.0.

    See Also
    --------
    seg_scores : Detailed scores at one threshold.

    Examples
    --------
    >>> import numpy as np
    >>> import bactothefuture as bttf
    >>> gt = np.zeros((4, 4), int)
    >>> gt[:2, :2] = 1
    >>> bttf.average_precision(gt, gt, thresholds=(0.5, 0.9))
    {0.5: 1.0, 0.9: 1.0, 'mean': 1.0}
    """
    out = {}
    for th in thresholds:
        s = seg_scores(gt, pred, th)
        den = s["tp"] + s["fp"] + s["fn"]
        out[th] = s["tp"] / den if den else 1.0
    out["mean"] = float(np.mean([out[th] for th in thresholds]))
    return out


def _split_gaps(masks: np.ndarray, lineage: pd.DataFrame):
    """Cut the tracks that miss a frame, as the CTC format requires.

    The part after the gap gets a new id and the part before it as parent;
    daughters stay attached to the last part.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX track-labelled masks (not modified).
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.

    Returns
    -------
    tuple
        `(masks, lineage)` without gaps: the inputs if there was none.
    """
    seen: dict[int, list[int]] = {}
    for t, frame in enumerate(masks):
        for i in np.unique(frame).tolist():
            seen.setdefault(i, []).append(t)
    parts = {}
    for i in lineage.label:
        t = np.array(seen.get(int(i), []))
        cuts = np.flatnonzero(np.diff(t) > 1) + 1
        if len(cuts):
            parts[int(i)] = np.split(t, cuts)
    if not parts:
        return masks, lineage
    new = int(max(max(seen), lineage.label.max())) + 1
    # room for the new ids, whatever the integer type of the masks
    masks = np.array(masks, dtype=np.int64)
    rows, last = [], {}
    for r in lineage.itertuples():
        runs = parts.get(int(r.label))
        if runs is None:
            rows.append((r.label, r.t1, r.t2, r.parent, True))
            continue
        label, parent = int(r.label), r.parent
        for k, run in enumerate(runs):
            if k:
                label, parent, new = new, label, new + 1
                for t in run:
                    masks[t][masks[t] == r.label] = label
            rows.append((label, run[0], run[-1], parent, k == 0))
        last[int(r.label)] = label
    out = [(i, t1, t2, last.get(int(p), p) if first else p)
           for i, t1, t2, p, first in rows]
    return masks, pd.DataFrame(out, columns=["label", "t1", "t2", "parent"])


def track_scores(gt_masks, gt_lineage, pred_masks, pred_lineage,
                 work_dir="ctc_eval") -> dict:
    """Compute tracking metrics (CTC TRA / DET, division F1) with traccuracy.

    Both results are written as Cell Tracking Challenge folders in
    `work_dir` and compared by `traccuracy`. Tracks may miss frames (gaps
    closed by `clean_tracks`): the link across the gap is scored too.

    Parameters
    ----------
    gt_masks : np.ndarray
        T(Z)YX track-labelled ground-truth masks.
    gt_lineage : pd.DataFrame
        Ground-truth lineage (see `bttf.lineage_from_masks`).
    pred_masks : np.ndarray
        T(Z)YX track-labelled predicted masks of the same crop.
    pred_lineage : pd.DataFrame
        Predicted lineage.
    work_dir : str or Path, optional
        Folder for the temporary CTC files (default "ctc_eval").

    Returns
    -------
    dict
        `TRA`, `DET`, `LNK` (1 = perfect), false positive / negative edges
        and division precision / recall / F1. The division scores are
        left out, with a warning, when the matching of the two
        segmentations is not one-to-one (traccuracy cannot compute them).

    Raises
    ------
    ImportError
        If the optional `traccuracy` package is missing.

    See Also
    --------
    division_scores : Division scores without `traccuracy`.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> imgs, labs, lin = bttf.synthetic_movie(n_t=3, shape=(32, 32), n=1)
    >>> s = bttf.track_scores(labs, lin, labs, lin)  # doctest: +SKIP
    """
    require("traccuracy")
    from traccuracy import run_metrics
    from traccuracy.loaders import load_ctc_data
    from traccuracy.matchers import CTCMatcher
    from traccuracy.metrics import CTCMetrics, DivisionMetrics

    w = Path(work_dir)
    for old in (*w.glob("gt/mask*.tif"), *w.glob("pred/mask*.tif")):
        old.unlink()  # a longer movie scored here before
    write_ctc(*_split_gaps(gt_masks, gt_lineage), w / "gt", "man_track.txt")
    write_ctc(*_split_gaps(pred_masks, pred_lineage), w / "pred",
              "res_track.txt")
    gt = load_ctc_data(str(w / "gt"), str(w / "gt" / "man_track.txt"))
    pr = load_ctc_data(str(w / "pred"), str(w / "pred" / "res_track.txt"))
    try:
        res = run_metrics(gt_data=gt, pred_data=pr, matcher=CTCMatcher(),
                          metrics=[CTCMetrics(), DivisionMetrics()])
    except TypeError as e:
        # division metrics need a one-to-one matching, which a tracker
        # that re-segments (e.g. Ultrack merging cells) can break: keep
        # the CTC metrics, leave the division scores out
        import warnings

        warnings.warn(f"division metrics skipped: {e}")
        res = run_metrics(gt_data=gt, pred_data=pr, matcher=CTCMatcher(),
                          metrics=[CTCMetrics()])
    if isinstance(res, tuple):  # traccuracy >= 0.4: (results, matched)
        res = res[0]
    out = {}
    for r in res:
        vals = r["results"]
        if "Frame Buffer 0" in vals:  # division metrics
            vals = vals["Frame Buffer 0"]
        out.update(vals)
    keep = ["TRA", "DET", "LNK", "fp_edges", "fn_edges", "ns_nodes",
            "Division Precision", "Division Recall", "Division F1",
            "Total GT Divisions", "Total Predicted Divisions"]
    return {k: out[k] for k in keep if k in out}


def division_scores(gt_lineage: pd.DataFrame, pred_lineage: pd.DataFrame,
                    gt_masks: np.ndarray, pred_masks: np.ndarray,
                    frame_tol: int = 1, iou_thr: float = 0.3) -> dict:
    """Score division detection without `traccuracy`.

    A predicted division matches a true one if it happens within
    `frame_tol` frames and the predicted mother overlaps the true mother
    (IoU >= `iou_thr`) on its last frame.

    Parameters
    ----------
    gt_lineage : pd.DataFrame
        Ground-truth lineage with `label`, `t1`, `t2`, `parent`.
    pred_lineage : pd.DataFrame
        Predicted lineage.
    gt_masks : np.ndarray
        T(Z)YX ground-truth track-labelled masks.
    pred_masks : np.ndarray
        T(Z)YX predicted track-labelled masks.
    frame_tol : int, optional
        Largest frame difference between matched divisions (default 1).
    iou_thr : float, optional
        Minimum IoU of the two mothers (default 0.3).

    Returns
    -------
    dict
        `n_gt`, `n_pred`, `tp`, `precision`, `recall`, `f1`.

    See Also
    --------
    track_scores : Full CTC metrics.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> imgs, labs, lin = bttf.synthetic_movie(n_t=2, shape=(32, 32), n=1)
    >>> s = bttf.division_scores(lin, lin, labs, labs)
    >>> s["n_gt"] == s["n_pred"] == s["tp"]
    True
    """
    def divs(lin):
        """Return (mother label, last frame) of every division of a lineage.

        Parameters
        ----------
        lin : pd.DataFrame
            Lineage with `label`, `t2`, `parent`.

        Returns
        -------
        list of tuple of int
            One (mother label, mother last frame) per mother with 2+ daughters.
        """
        k = lin[lin.parent > 0].groupby("parent").size()
        return [(int(p), int(lin.set_index("label").at[p, "t2"]))
                for p in k[k >= 2].index if p in set(lin.label)]

    gd, pd_ = divs(gt_lineage), divs(pred_lineage)
    used, tp = set(), 0
    for gm, gt_t in gd:
        for i, (pm, pt) in enumerate(pd_):
            if i in used or abs(pt - gt_t) > frame_tol:
                continue
            g = np.asarray(gt_masks[gt_t]) == gm
            p = np.asarray(pred_masks[pt]) == pm
            inter = (g & p).sum()
            if inter / max((g | p).sum(), 1) >= iou_thr:
                used.add(i)
                tp += 1
                break
    prec = tp / len(pd_) if pd_ else 0.0
    rec = tp / len(gd) if gd else 0.0
    return dict(n_gt=len(gd), n_pred=len(pd_), tp=tp, precision=prec,
                recall=rec,
                f1=2 * prec * rec / (prec + rec) if tp else 0.0)
