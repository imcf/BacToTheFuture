"""Correct tracks by hand and reuse the corrections as examples.

The three edits cover the usual tracking errors: a wrong link, a wrong
division, a track that should stop. They are also the buttons of the
napari panel (`bactothefuture.viz.napari.show`). A part of the movie that
is right can be saved with `save_examples`; TabulaTrack then learns from it
(`context=["auto", folder]`).

Contents:

- `join_tracks`, `set_division`, `cut_track`: one correction.
- `refresh_lineage`: update the lineage after painting on the masks.
- `save_examples`, `load_examples`: corrected tracks as a folder.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .._utils import as_spacing, log

_COLUMNS = ["label", "t1", "t2", "parent"]


def refresh_lineage(tracked: np.ndarray,
                    lineage: pd.DataFrame) -> pd.DataFrame:
    """Update a lineage to the masks, e.g. after painting in napari.

    Parameters
    ----------
    tracked : np.ndarray
        T(Z)YX masks labelled by track id.
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`, before the change.

    Returns
    -------
    pd.DataFrame
        First and last frames as in the masks. New labels have no mother,
        labels that are gone are removed, and so are mothers that do not
        end before their daughters start.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from bactothefuture.track import refresh_lineage
    >>> old = pd.DataFrame(dict(label=[1], t1=[0], t2=[2], parent=[0]))
    >>> new = refresh_lineage(np.array([[1, 0], [1, 2], [0, 2]]), old)
    >>> new.to_numpy().tolist()
    [[1, 0, 1, 0], [2, 1, 2, 0]]
    """
    first: dict[int, int] = {}
    last: dict[int, int] = {}
    for t, frame in enumerate(tracked):
        for i in _labels(frame):
            first.setdefault(int(i), t)
            last[int(i)] = t
    mother = dict(zip(lineage.label.astype(int), lineage.parent.astype(int)))
    rows = []
    for i in sorted(first):
        p = mother.get(i, 0)
        if p and last.get(p, len(tracked)) >= first[i]:
            p = 0
        rows.append((i, first[i], last[i], p))
    return pd.DataFrame(rows, columns=_COLUMNS)


def _labels(frame: np.ndarray) -> np.ndarray:
    """List the labels of a frame, without 0, faster than `np.unique`."""
    top = frame.max(initial=0)
    if top > 10 * frame.size or frame.min(initial=0) < 0:
        ids = np.unique(frame)
        return ids[ids != 0]
    return np.flatnonzero(np.bincount(frame.ravel())[1:]) + 1


def _rename(tracked, old: int, new: int, start: int) -> None:
    """Rename a cell from frame `start` on, in place."""
    for frame in tracked[start:]:
        frame[frame == old] = new


def _check(tracked, t: int, *ids) -> None:
    """Raise if a cell is not in frame `t`."""
    if not 0 <= t < len(tracked):
        raise ValueError(f"no frame {t}")
    for i in ids:
        if not i or not (tracked[t] == i).any():
            raise ValueError(f"cell {i} is not in frame {t}")


def _split_off(tracked, lineage, track: int, t: int):
    """Give a new id to a track from frame `t` on, in place.

    Its daughters follow the new part. The last frames in the lineage are
    not updated: call `refresh_lineage` at the end.

    Returns
    -------
    lineage : pd.DataFrame
        Updated lineage.
    new : int
        The new id (`track` itself if it starts at `t`).
    """
    lineage = lineage[_COLUMNS].astype(int)
    r = lineage[lineage.label == track].iloc[0]
    if r.t1 >= t:
        lineage.loc[lineage.label == track, "parent"] = 0
        return lineage, track
    new = int(max(lineage.label.max(), tracked.max())) + 1
    _rename(tracked, track, new, t)
    lineage.loc[lineage.parent == track, "parent"] = new
    lineage.loc[lineage.index.max() + 1] = [new, t, r.t2, 0]
    return lineage, new


def cut_track(tracked: np.ndarray, lineage: pd.DataFrame, track: int,
              t: int):
    """End a track before frame `t`; the rest gets a new id.

    Parameters
    ----------
    tracked : np.ndarray
        T(Z)YX masks labelled by track id (not modified).
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    track : int
        Track id.
    t : int
        First frame of the new track. If the track starts there, it only
        loses its mother.

    Returns
    -------
    lineage : pd.DataFrame
        Corrected lineage.
    tracked : np.ndarray
        Corrected masks.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from bactothefuture.track import cut_track
    >>> lin = pd.DataFrame(dict(label=[1], t1=[0], t2=[2], parent=[0]))
    >>> lin, tracked = cut_track(np.ones((3, 2), int), lin, 1, t=2)
    >>> tracked[:, 0].tolist()
    [1, 1, 2]
    """
    tracked = np.array(tracked)
    _check(tracked, t, track)
    lineage, _ = _split_off(tracked, lineage, track, t)
    return refresh_lineage(tracked, lineage), tracked


def join_tracks(tracked: np.ndarray, lineage: pd.DataFrame, before: int,
                after: int, t: int):
    """Say that cell `after` in frame `t` is the cell `before` it was.

    If `before` went on to another cell, that one becomes a new track, or
    takes the place that `after` had: two swapped cells are corrected by
    one call. If `before` was only missing where `after` is, both become
    one track.

    Parameters
    ----------
    tracked : np.ndarray
        T(Z)YX masks labelled by track id (not modified).
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    before : int
        Track id of the cell before frame `t`.
    after : int
        Track id of the same cell in frame `t`.
    t : int
        First frame where the link was wrong.

    Returns
    -------
    lineage : pd.DataFrame
        Corrected lineage.
    tracked : np.ndarray
        Corrected masks.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from bactothefuture.track import join_tracks
    >>> lin = pd.DataFrame(dict(label=[1, 2], t1=[0, 0], t2=[2, 2],
    ...                         parent=[0, 0]))
    >>> swapped = np.array([[1, 2], [2, 1], [2, 1]])
    >>> join_tracks(swapped, lin, before=1, after=2, t=1)[1].tolist()
    [[1, 2], [1, 2], [1, 2]]
    """
    tracked = np.array(tracked)
    if before == after:
        raise ValueError("this is already the same track")
    _check(tracked, t, after)
    start = lineage.set_index("label").t1
    if before not in start.index or start[before] >= t:
        raise ValueError(f"cell {before} does not exist before frame {t}")
    went_on = any((f == before).any() and (f == after).any()
                  for f in tracked[t:])
    had_past = start[after] < t
    lineage = lineage[_COLUMNS].astype(int)
    other = None
    if went_on:
        lineage, other = _split_off(tracked, lineage, before, t)
    lineage, moved = _split_off(tracked, lineage, after, t)
    lineage = _attach(tracked, lineage, before, moved, t)
    if other is not None and had_past:
        lineage = _attach(tracked, lineage, after, other, t)
    return refresh_lineage(tracked, lineage), tracked


def _attach(tracked, lineage, before: int, new: int, t: int):
    """Continue the track `before` with the whole track `new`."""
    _rename(tracked, new, before, t)
    lineage = lineage[lineage.label != new].copy()
    lineage.loc[lineage.parent == new, "parent"] = before
    return lineage


def set_division(tracked: np.ndarray, lineage: pd.DataFrame, mother: int,
                 daughters, t: int):
    """Say that a cell has divided into these cells in frame `t`.

    Parameters
    ----------
    tracked : np.ndarray
        T(Z)YX masks labelled by track id (not modified).
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    mother : int
        Track id of the mother, before frame `t`.
    daughters : sequence of int
        The two track ids in frame `t`; one of them can have the id of the
        mother.
    t : int
        First frame of the daughters.

    Returns
    -------
    lineage : pd.DataFrame
        Corrected lineage.
    tracked : np.ndarray
        Corrected masks.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from bactothefuture.track import set_division
    >>> lin = pd.DataFrame(dict(label=[1, 2], t1=[0, 1], t2=[1, 1],
    ...                         parent=[0, 0]))
    >>> lin, tracked = set_division(np.array([[1, 1], [1, 2]]), lin,
    ...                             mother=1, daughters=(1, 2), t=1)
    >>> tracked.tolist(), lin.parent.tolist()
    ([[1, 1], [3, 2]], [0, 1, 1])
    """
    tracked = np.array(tracked)
    ids = [int(d) for d in daughters]
    if len(ids) != 2 or ids[0] == ids[1]:
        raise ValueError("give two different daughters")
    _check(tracked, t, *ids)
    start = lineage.set_index("label").t1
    if mother not in start.index or start[mother] >= t:
        raise ValueError(f"cell {mother} does not exist before frame {t}")
    lineage = lineage[_COLUMNS].astype(int)
    if mother not in ids:
        if (tracked[t:] == mother).any():
            lineage, _ = _split_off(tracked, lineage, mother, t)
        lineage.loc[lineage.parent == mother, "parent"] = 0
    new = []
    for i in ids:
        lineage, k = _split_off(tracked, lineage, i, t)
        new.append(k)
    lineage.loc[lineage.label.isin(new), "parent"] = mother
    return refresh_lineage(tracked, lineage), tracked


def save_examples(folder, imgs: np.ndarray, tracked: np.ndarray,
                  lineage: pd.DataFrame, voxel_um=1.0, frames=None,
                  crop=None) -> Path:
    """Save corrected tracks as examples for TabulaTrack.

    Everything that is saved must be right, also the cells that were not
    changed. If only a part was checked, give it with `frames` and `crop`.

    Parameters
    ----------
    folder : str or Path
        New or existing folder; examples already in it are replaced.
    imgs : np.ndarray
        T(Z)YX images.
    tracked : np.ndarray
        T(Z)YX corrected masks, labelled by track id.
    lineage : pd.DataFrame
        Corrected lineage.
    voxel_um : float or sequence of float, optional
        Voxel size in um (default 1.0).
    frames : tuple of int or None, optional
        First frame and frame after the last one that were checked
        (default None: all).
    crop : sequence or None, optional
        Checked region: `(start, stop)` in voxels for each axis, None for
        the whole axis. Cells with their centre in it are saved, whole
        (default None).

    Returns
    -------
    Path
        The folder: CTC tracks, `images.tif` and `info.json`.

    See Also
    --------
    track_tabulatrack : Use it with `context=["auto", folder]`.
    bactothefuture.viz.napari.show : Correct tracks by hand.

    Examples
    --------
    >>> import tempfile
    >>> import bactothefuture as bttf
    >>> imgs, masks, lin = bttf.synthetic_movie(n_t=4, shape=(64, 64), n=2)
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     folder = bttf.save_examples(tmp, imgs, masks, lin, 0.1,
    ...                                 frames=(0, 3))
    ...     len(bttf.load_examples(folder)[1])
    3
    """
    import tifffile

    from ..io import write_ctc

    tracked, imgs = np.asarray(tracked), np.asarray(imgs)
    if tracked.shape != imgs.shape:
        raise ValueError("images and masks do not have the same shape")
    start, stop, _ = slice(*(frames or (None,))).indices(len(tracked))
    if stop - start < 2:
        raise ValueError("examples need at least 2 frames")
    part = np.array(tracked[start:stop], np.int32)
    imgs = imgs[start:stop]
    if crop is not None:
        nd = part.ndim - 1
        if len(crop) != nd:
            raise ValueError(f"crop needs {nd} ranges, one per axis")
        box = [slice(*(c or (None,))).indices(n)[:2]
               for c, n in zip(crop, part.shape[1:])]
        for frame in part:
            where = np.argwhere(frame)
            ids = frame[tuple(where.T)]
            n = np.maximum(np.bincount(ids), 1)
            mid = np.stack([np.bincount(ids, w) / n for w in where.T], 1)
            inside = np.all([(lo <= m) & (m < hi) for m, (lo, hi)
                             in zip(mid.T, box)], axis=0)
            frame[~inside[frame]] = 0
        # a cell can leave the region and come back: that is no gap
        part = _split_gaps(part)
    lin = _cut_lineage(part, lineage)
    if not len(lin):
        raise ValueError("no cell in the examples")
    # small numbers: the files hold 16-bit labels
    new = np.zeros(int(part.max()) + 1, np.int32)
    new[lin.label] = np.arange(1, len(lin) + 1)
    part = new[part]
    lin["label"], lin["parent"] = new[lin.label], new[lin.parent]
    folder = Path(folder)
    if folder.exists():  # only the files of an earlier call
        for f in [*folder.glob("tracks/mask*.tif"),
                  *folder.glob("tracks/man_track.txt")]:
            f.unlink()
    folder.mkdir(parents=True, exist_ok=True)
    write_ctc(part, lin, folder / "tracks", "man_track.txt")
    tifffile.imwrite(folder / "images.tif", imgs, photometric="minisblack")
    digest = hashlib.sha1(part.tobytes() + lin.to_csv().encode()
                          + np.ascontiguousarray(imgs).tobytes())
    (folder / "info.json").write_text(json.dumps(dict(
        voxel_um=as_spacing(voxel_um, part.ndim - 1).tolist(),
        first_frame=start, digest=digest.hexdigest())))
    log.info("save_examples: %d frames, %d tracks in %s", len(part),
             len(lin), folder)
    return folder


def _split_gaps(part: np.ndarray) -> np.ndarray:
    """Give a new id to a cell that comes back after a gap."""
    seen: dict[int, tuple[int, int]] = {}
    top = int(part.max()) + 1
    for t, frame in enumerate(part):
        ids = np.arange(top)
        for i in np.unique(frame):
            if not i:
                continue
            now, last = seen.get(int(i), (int(i), t - 1))
            if last < t - 1:
                now, top = top, top + 1
            seen[int(i)] = now, t
            ids[i] = now
        frame[...] = ids[frame]
    return part


def _cut_lineage(part, lineage) -> pd.DataFrame:
    """Make the lineage of a part of a movie."""
    lin = refresh_lineage(part, lineage)
    # a mother must be there in the frame before
    known = dict(zip(lin.label, lin.t2))
    ok = [p == 0 or known.get(p, -9) == t - 1
          for p, t in zip(lin.parent, lin.t1)]
    lin.loc[~np.array(ok, bool), "parent"] = 0
    return lin


def load_examples(folder):
    """Read the examples written by `save_examples`.

    Parameters
    ----------
    folder : str or Path
        The folder.

    Returns
    -------
    imgs : np.ndarray
        T(Z)YX images.
    tracked : np.ndarray
        T(Z)YX masks labelled by track id.
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    info : dict
        `voxel_um`, `first_frame`, `digest`.
    """
    import tifffile

    from ..io import read_ctc

    folder = Path(folder)
    tracked, lineage = read_ctc(folder / "tracks", "man_track.txt")
    return (tifffile.imread(folder / "images.tif"), np.asarray(tracked),
            lineage, json.loads((folder / "info.json").read_text()))
