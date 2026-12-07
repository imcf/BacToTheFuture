"""Scores against hand-corrected ground truth.

Workflow: :func:`export_crops` -> correct the labels by hand (napari /
Fiji) -> :func:`seg_scores` / :func:`track_scores` after every change.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ._utils import require
from .io import write_ctc


def export_crops(imgs: np.ndarray, masks: np.ndarray, crops: dict,
                 out_dir) -> Path:
    """Save image + label crops to correct by hand.

    Writes ``<name>_img.tif`` and ``<name>_labels.tif`` per crop. Correct
    the labels (each cell keeps one id over time, daughters get new ids)
    and save them as ``<name>_gt.tif`` in the same folder.

    Parameters:
        imgs, masks (np.ndarray): T(Z)YX image and label stacks.
        crops (dict): name -> tuple of slices (t, (z,) y, x).
        out_dir: Output folder.

    Returns:
        Path: The folder.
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
    """IoU of every overlapping (gt, pred) label pair.

    Returns:
        pd.DataFrame: gt, pred, intersection, iou, frac_gt (of the gt
        object covered), frac_pred.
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
    """Instance segmentation scores of a label image vs ground truth.

    Parameters:
        gt, pred (np.ndarray): Label arrays of the same shape (0 = bg).
        iou_thr (float): IoU needed for a match (>= 0.5 makes it unique).

    Returns:
        dict: n_gt, n_pred, tp, fp, fn, precision, recall, f1, mean_iou
        (of matches), splits (gt cells covered >= 20 % by 2+ predicted
        cells) and merges (predicted cells covering >= 20 % of 2+ gt cells).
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
    """:func:`seg_scores` for every frame of a T(Z)YX stack."""
    return pd.DataFrame([dict(t=t, **seg_scores(np.asarray(g),
                                                np.asarray(p), iou_thr))
                         for t, (g, p) in enumerate(zip(gt, pred))])


def average_precision(gt: np.ndarray, pred: np.ndarray,
                      thresholds=(0.5, 0.6, 0.7, 0.8, 0.9)) -> dict:
    """Average precision TP / (TP + FP + FN) at several IoU thresholds.

    The metric used by Cellpose / StarDist / Omnipose papers.

    Returns:
        dict: {threshold: AP}, plus "mean".
    """
    out = {}
    for th in thresholds:
        s = seg_scores(gt, pred, th)
        den = s["tp"] + s["fp"] + s["fn"]
        out[th] = s["tp"] / den if den else 1.0
    out["mean"] = float(np.mean([out[th] for th in thresholds]))
    return out


def track_scores(gt_masks, gt_lineage, pred_masks, pred_lineage,
                 work_dir="ctc_eval") -> dict:
    """Tracking metrics (CTC TRA / DET, division F1) with ``traccuracy``.

    Parameters:
        gt_masks, pred_masks (np.ndarray): T(Z)YX track-labelled masks of
            the same crop.
        gt_lineage, pred_lineage (pd.DataFrame): Lineages (see
            :func:`bactothefuture.track.lineage_from_masks`).
        work_dir: Folder for the temporary CTC files.

    Returns:
        dict: TRA, DET, LNK (1 = perfect), false positive / negative edges
        and division precision / recall / F1.
    """
    require("traccuracy")
    from traccuracy import run_metrics
    from traccuracy.loaders import load_ctc_data
    from traccuracy.matchers import CTCMatcher
    from traccuracy.metrics import CTCMetrics, DivisionMetrics

    w = Path(work_dir)
    write_ctc(gt_masks, gt_lineage, w / "gt", "man_track.txt")
    write_ctc(pred_masks, pred_lineage, w / "pred", "res_track.txt")
    gt = load_ctc_data(str(w / "gt"), str(w / "gt" / "man_track.txt"))
    pr = load_ctc_data(str(w / "pred"), str(w / "pred" / "res_track.txt"))
    res = run_metrics(gt_data=gt, pred_data=pr, matcher=CTCMatcher(),
                      metrics=[CTCMetrics(), DivisionMetrics()])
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
    """Division detection scores without ``traccuracy``.

    A predicted division matches a true one if it happens within
    ``frame_tol`` frames and the predicted mother overlaps the true mother
    (IoU >= ``iou_thr``) on its last frame.

    Returns:
        dict: n_gt, n_pred, tp, precision, recall, f1.
    """
    def divs(lin):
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
