"""btrack backend: for cells that swim or glide straight ahead.

Wraps btrack (Ulicna et al. 2021, Lowe lab). It learns the speed of every
cell and predicts where it goes next (a Kalman filter); the pieces of track
are then joined, and divisions found, by an integer linear program. Only
positions are compared, and volumes to tell mothers from daughters.

Use it for loose cells that keep their speed and direction and move by more
than their own length between two frames. For everything else, and above all
for biofilms and dividing cells, `track_lap` and `track_joint` are better.

btrack normally downloads its settings; here they are built in the code, so
it works without internet.

Install with `pip install 'bactothefuture[btrack]'`.
"""

from __future__ import annotations

import warnings

import numpy as np

from .._utils import as_spacing, log, require
from .colony import frame_props
from .lineage import lineage_from_masks

# btrack's example settings for cells are in pixels, for steps of up to 40:
# positions are scaled to match
_REACH = 40.0


def track_btrack(masks: np.ndarray, voxel_um=1.0, max_step_um: float = 3.0,
                 divisions: bool = True, max_gap: int = 1):
    """Track fast cells that move straight ahead, with btrack.

    Every cell has its own speed, measured over the last frames. Runs on
    the CPU; the input masks are not modified.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels, unique per frame.
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).
    max_step_um : float, optional
        Largest distance between the predicted and the real place of a
        cell, in um (default 3.0).
    divisions : bool, optional
        Look for divisions (default True).
    max_gap : int, optional
        Missing frames that may be bridged (default 1).

    Returns
    -------
    lineage : pd.DataFrame
        Columns `label` (track id), `t1`, `t2` (first and last frame)
        and `parent` (mother track id, 0 if none).
    tracked : np.ndarray
        T(Z)YX int32 masks labelled by track id.

    Raises
    ------
    ImportError
        If the optional `btrack` package is missing.
    ValueError
        If the masks are not a movie of 2D or 3D labels, or a setting is
        out of range.

    See Also
    --------
    track_lap, track_joint : Better for biofilms and dividing cells.

    Notes
    -----
    Register the frames first (`bactothefuture.registration`) when the
    stage drifts: btrack follows every cell on its own.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.track.btrack import track_btrack
    >>> imgs, masks, truth = bttf.synthetic_movie(
    ...     n_t=8, shape=(200, 200), n=6)
    >>> lineage, tracked = track_btrack(
    ...     masks, voxel_um=0.1, max_step_um=2.0)  # doctest: +SKIP
    """
    masks = np.asarray(masks)
    if masks.ndim not in (3, 4) or masks.dtype.kind not in "iu":
        raise ValueError("masks must be TYX or TZYX integer labels, got "
                         f"{masks.dtype} with {masks.ndim} axes")
    if max_step_um <= 0 or max_gap < 0:
        raise ValueError("max_step_um must be positive, max_gap 0 or more")
    btrack = require("btrack")
    nd = masks.ndim - 1
    step = as_spacing(voxel_um, nd)
    props = [frame_props(np.asarray(m), step) for m in masks]
    scale = _REACH / max_step_um
    objects, cells = _objects(btrack, props, scale, divisions)
    tracks = []
    if objects:
        size = np.array(masks.shape[1:]) * step * scale
        n_max = max(len(p[0]) for p in props)
        with btrack.BayesianTracker(verbose=False) as tracker:
            tracker.configure(_config(btrack, size, n_max, divisions,
                                      max_gap))
            tracker.append(objects)
            tracker.track()
            if tracker.n_tracks and not tracker.optimise():
                warnings.warn("btrack found no solution in one minute: the "
                              "tracks have no divisions. Lower max_step_um")
            # negative numbers are frames where the cell was not seen
            tracks = [(tracker[k].ID, tracker[k].parent,
                       [r for r in refs if r >= 0])
                      for k, refs in enumerate(tracker.refs)]
    lin, tracked = _output(masks, cells, tracks, max_gap)
    log.info("btrack: %d tracks, %d divisions", len(lin),
             lin.parent[lin.parent > 0].nunique())
    return lin, tracked


def _objects(btrack, props: list, scale: float, divisions: bool) -> tuple:
    """Turn the cells into btrack objects.

    Parameters
    ----------
    btrack : module
        The btrack package.
    props : list of tuple
        Labels, centroids (um) and volumes per frame (`frame_props`).
    scale : float
        btrack units per um.
    divisions : bool
        Tell btrack which cells may be mothers or daughters. It expects
        the stages of human cells: large ones (above the median) are given
        as "prometaphase" and small ones as "anaphase", as btrack never links
        the first to the second. It would link a mother to a daughter and
        miss the division otherwise.

    Returns
    -------
    objects : list of btrack.btypes.PyTrackObject
        One per cell.
    cells : list of tuple
        `(frame, label)` of every object.
    """
    states = btrack.constants.States
    objects, cells = [], []
    size = np.median(np.concatenate([p[2] for p in props]) if any(
        len(p[0]) for p in props) else [1.0])
    for t, (labs, pos, vol) in enumerate(props):
        xyz = np.pad(pos, ((0, 0), (3 - pos.shape[1], 0)))[:, ::-1] * scale
        for lab, (x, y, z), v in zip(labs.tolist(), xyz.tolist(), vol):
            obj = btrack.btypes.PyTrackObject.from_dict(
                dict(ID=len(objects), t=t, x=x, y=y, z=z))
            if divisions:
                obj.label = int(states.PROMETAPHASE if v > size
                                else states.ANAPHASE)
            objects.append(obj)
            cells.append((t, lab))
    return objects, cells


def _config(btrack, size, n_max, divisions, max_gap):
    """Return the settings of btrack.

    The example settings of btrack for cells (`cell_config.json`), except
    for four values that made tracks break or divide too often:
    `prob_not_assign` (0.1 there), the first uncertainty of the speed
    (`P`, 150), `lambda_branch` (50) and `dist_thresh` (40).

    Parameters
    ----------
    btrack : module
        The btrack package.
    size : np.ndarray
        Size of the image per axis, in btrack units.
    n_max : int
        Largest number of cells in a frame.
    divisions : bool
        Look for divisions.
    max_gap : int
        Missing frames that may be bridged.

    Returns
    -------
    btrack.config.TrackerConfig
        Settings.
    """
    from btrack import config, models

    one, none = np.eye(3), np.zeros((3, 3))
    motion = models.MotionModel(
        name="cell_motion", measurements=3, states=6, dt=1.0, accuracy=7.5,
        prob_not_assign=1e-15,
        max_lost=max(1, max_gap),  # with 0 btrack tracks nothing
        A=np.block([[one, one], [none, one]]),  # position += speed
        H=np.hstack([one, none]),
        P=np.diag([15.0] * 3 + [600.0] * 3),
        G=15.0 * np.array([0.5, 0.5, 0.5, 1, 1, 1]),
        R=5.0 * one)
    hypotheses = ["P_FP", "P_init", "P_term", "P_link"]
    hypothesis = models.HypothesisModel(
        name="cell_hypothesis",
        hypotheses=hypotheses + ["P_branch"] * divisions,
        lambda_time=5.0, lambda_dist=3.0, lambda_link=10.0,
        lambda_branch=0.5, eta=1e-10, theta_dist=20.0, theta_time=5.0,
        dist_thresh=_REACH / 2, time_thresh=max_gap + 1, apop_thresh=5,
        segmentation_miss_rate=0.1, apoptosis_rate=0.001, relax=True)
    box = [(0.0, float(n)) for n in size[::-1]]  # x, y(, z)
    if len(box) == 2:
        box.append((-1e5, 1e5))
    return config.TrackerConfig(
        name="bactothefuture", verbose=False, motion_model=motion,
        hypothesis_model=hypothesis, max_search_radius=_REACH,
        volume=tuple(box),
        optimizer_options=dict(tm_lim=60_000, msg_lev="GLP_MSG_OFF"),
        # the exact method compares every cell with all others
        update_method=(btrack.constants.BayesianUpdates.EXACT
                       if n_max <= 500 else
                       btrack.constants.BayesianUpdates.APPROXIMATE))


def _output(masks: np.ndarray, cells: list, tracks: list,
            max_gap: int) -> tuple:
    """Turn the tracks of btrack into a lineage and masks.

    Parameters
    ----------
    masks : np.ndarray
        T(Z)YX labels.
    cells : list of tuple
        `(frame, label)` of every object.
    tracks : list of tuple
        `(id, id of the mother, objects)` of every track.
    max_gap : int
        Missing frames that may be bridged. btrack sometimes bridges more:
        such tracks are cut there.

    Returns
    -------
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    tracked : np.ndarray
        T(Z)YX int32 masks labelled by track id. Cells that btrack took
        for segmentation errors are kept, as tracks of one frame.
    """
    first, last = {}, {}  # btrack id -> track id, of its first, last part
    n = 0
    luts = [np.zeros(int(m.max(initial=0)) + 1, np.int32) for m in masks]
    for k, _, refs in tracks:
        before = None
        for t, lab in sorted(cells[r] for r in refs):
            if before is None or t - before > max_gap + 1:
                n += 1
                first.setdefault(k, n)
            luts[t][lab] = last[k] = n
            before = t
    for t, lab in cells:
        if not luts[t][lab]:
            n += 1
            luts[t][lab] = n
    parents = {first[k]: last[m] for k, m, _ in tracks
               if k in first and m in last and m != k}
    tracked = np.zeros(masks.shape, np.int32)
    for t, m in enumerate(masks):
        tracked[t] = luts[t][m]
    return lineage_from_masks(tracked, parents), tracked
