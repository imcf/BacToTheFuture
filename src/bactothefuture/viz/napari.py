"""Helpers for napari: open results, browse one cell's track and family.

`show` opens images, masks and tracks in a viewer; `add_track_browser`
docks a widget that follows one cell and its lineage; `add_checker` docks
one that goes through the suspects and corrects the tracks. Needs the
optional `napari` and `magicgui` packages and a display.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .._utils import as_spacing, require


def show(imgs=None, masks=None, tracked=None, table=None, lineage=None,
         voxel_um=1.0, viewer=None, browser: bool = True,
         min_track_len: int = 1, suspects=None, folder="corrected",
         made_from: dict | None = None):
    """Open images, masks and tracks in napari (3D view for volumes).

    Adds an image layer, a (hidden) masks layer, a track-labelled layer
    and a tracks layer, all scaled by the voxel size. At least one of
    `imgs`, `tracked` or `masks` is required. Without `tracked`, only the
    image and masks layers are added.

    Parameters
    ----------
    imgs : np.ndarray or None, optional
        T(Z)YX images.
    masks : np.ndarray or None, optional
        T(Z)YX per-frame labels.
    tracked : np.ndarray or None, optional
        T(Z)YX track-labelled masks.
    table : pd.DataFrame or None, optional
        Track table (`track_id`, `t`, (`z`,) `y`, `x` in um); computed
        from `tracked` when None.
    lineage : pd.DataFrame or None, optional
        Lineage, used for the division links of the tracks layer and for
        the track browser.
    voxel_um : float or sequence of float, optional
        Voxel size in um, sets the layer scale (default 1.0).
    viewer : napari.Viewer or None, optional
        Add to an existing viewer (default None, a new viewer).
    browser : bool, optional
        Dock the track browser; needs `tracked` and `lineage` (default
        True).
    min_track_len : int, optional
        Hide tracks shorter than this many frames in the tracks layer
        (default 1).
    suspects : pd.DataFrame or None, optional
        Output of `find_suspects`: also dock the panel that goes through
        them and corrects the tracks (`add_checker`); needs `browser`
        (default None).
    folder : str or Path, optional
        Where that panel saves the corrections (default "corrected").
    made_from : dict or None, optional
        Settings to save next to the corrected tracks (default None).

    Returns
    -------
    napari.Viewer
        The viewer holding the layers.

    See Also
    --------
    add_track_browser : The docked browser widget.
    add_checker : The docked widget for the corrections.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.viz.napari import show
    >>> imgs, masks, lin = bttf.synthetic_movie(
    ...     n_t=4, shape=(64, 64), n=1)  # doctest: +SKIP
    >>> lin, tracked = bttf.track_lap(masks)  # doctest: +SKIP
    >>> viewer = show(imgs, masks, tracked, lineage=lin,
    ...               voxel_um=0.1)  # doctest: +SKIP
    """
    napari = require("napari")
    from ..io import tracks_to_napari

    ref = next(a for a in (imgs, tracked, masks) if a is not None)
    nd = np.asarray(ref[0]).ndim
    s = tuple(as_spacing(voxel_um, nd))
    s4 = (1,) + s
    if viewer is None:
        viewer = napari.Viewer(ndisplay=3 if nd == 3 else 2)
    if imgs is not None:
        viewer.add_image(imgs, name="image", scale=s4, colormap="gray",
                         rendering="mip" if nd == 3 else "translucent")
    if masks is not None:
        viewer.add_labels(masks, name="masks", scale=s4, visible=False)
    if tracked is None:
        return viewer
    if browser and lineage is not None and suspects is not None:
        tracked = np.array(tracked)  # corrected in place by the panel
    lab_layer = viewer.add_labels(tracked, name="tracked", scale=s4,
                                  opacity=0.5)
    if table is None:
        from ..measure import track_table

        table = track_table(tracked, voxel_um)
    data, graph = tracks_to_napari(table, lineage, voxel_um)
    n = table.groupby("track_id").size()
    long_ids = set(n.index[n >= min_track_len])
    keep = np.isin(data[:, 0], list(long_ids))
    trk = viewer.add_tracks(
        data[keep], graph={k: v for k, v in graph.items()
                           if k in long_ids and v[0] in long_ids},
        name="tracks", scale=s4, tail_length=len(tracked), tail_width=3,
        color_by="track_id")
    viewer.scale_bar.visible = True
    if browser and lineage is not None:
        panel = add_track_browser(viewer, lab_layer, trk, lineage, table,
                                  track_data=data)
        if suspects is not None:
            add_checker(viewer, lab_layer, trk, lineage, suspects, imgs,
                        voxel_um, panel, folder, made_from)
    return viewer


def add_track_browser(viewer, labels_layer, tracks_layer, lineage, df=None,
                      track_data=None):
    """Dock a track browser in napari to follow one cell at a time.

    - Double-click a cell (any layer active) or type a track id to select.
    - Only the selected cell is drawn in `labels_layer` and its full
      trajectory + lineage (ancestors and descendants) is drawn in a thick
      "selected track" layer; the other tracks are dimmed.
    - "follow" keeps the camera centred on the cell when moving in time.
    - With `df` holding an `exit` column (from
      `bactothefuture.cluster.add_cluster_and_motion`), a drop-down
      lists the tracks that leave the cluster.

    Parameters
    ----------
    viewer : napari.Viewer
        Viewer holding the layers.
    labels_layer : napari.layers.Labels
        Labels layer of the track-relabelled masks.
    tracks_layer : napari.layers.Tracks
        Tracks layer, data `[track_id, t, (z,) y, x]`.
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    df : pd.DataFrame or None, optional
        Per-cell table (speeds, `exit`) shown in the info label (default
        None).
    track_data : np.ndarray or None, optional
        All tracks `[id, t, ...]`, if `tracks_layer` only shows a
        filtered subset (default None, use the layer data).

    Returns
    -------
    magicgui.widgets.Container
        The docked widget.

    See Also
    --------
    show : Open a viewer and dock this browser.

    Examples
    --------
    >>> from bactothefuture.viz.napari import add_track_browser
    >>> panel = add_track_browser(
    ...     viewer, labels_layer, tracks_layer, lineage)  # doctest: +SKIP
    """
    widgets = require("magicgui.widgets")

    scale = np.asarray(tracks_layer.scale)
    rows: dict[int, np.ndarray] = {}
    parent: dict[int, int] = {}
    kids: dict[int, list[int]] = {}

    def fill(data, lineage):
        """Set the tracks and the lineage that are browsed.

        Parameters
        ----------
        data : np.ndarray
            All tracks `[id, t, (z,) y, x]`.
        lineage : pd.DataFrame
            Columns `label`, `parent`.
        """
        data = np.asarray(data)
        data = data[np.lexsort((data[:, 1], data[:, 0]))]
        ids, starts = np.unique(data[:, 0].astype(int), return_index=True)
        for known in (rows, parent, kids):
            known.clear()
        rows.update(zip(ids.tolist(), np.split(data, starts[1:])))
        for r in lineage.itertuples():
            if r.parent > 0:
                parent[int(r.label)] = int(r.parent)
                kids.setdefault(int(r.parent), []).append(int(r.label))

    fill(tracks_layer.data if track_data is None else track_data, lineage)
    n_t = max(int(r[-1, 1]) for r in rows.values()) + 1

    def family(tid):
        """List a track with its ancestors and descendants.

        Parameters
        ----------
        tid : int
            Track id.

        Returns
        -------
        list of int
            Sorted ids of the family that have track data.
        """
        fam, p = {tid}, parent.get(tid)
        while p and p not in fam:
            fam.add(p)
            p = parent.get(p)
        todo = [tid]
        while todo:
            for c in kids.get(todo.pop(), []):
                if c not in fam:
                    fam.add(c)
                    todo.append(c)
        return sorted(i for i in fam if i in rows)

    exiting = []
    if df is not None and "exit" in df:
        exiting = sorted(int(i) for i in df.loc[df.exit, "track_id"].unique())

    track_id = widgets.SpinBox(label="track id", min=0,
                               max=2 ** 31 - 1, value=0)
    jump = widgets.ComboBox(label="exiting tracks",
                            choices=[None] + exiting, value=None)
    follow = widgets.CheckBox(text="follow (centre camera)", value=True)
    show_family = widgets.CheckBox(text="show lineage", value=True)
    only_cell = widgets.CheckBox(text="hide other cells", value=True)
    info = widgets.Label(value="double-click a cell or type a track id")
    clear = widgets.PushButton(text="clear selection")
    panel = widgets.Container(widgets=[track_id, jump, follow, show_family,
                                       only_cell, info, clear])

    def centre():
        """Centre the camera on the selected cell (if "follow" is on)."""
        tid = track_id.value
        if not follow.value or tid not in rows:
            return
        r = rows[tid]
        t = viewer.dims.current_step[0]
        k = np.argmin(np.abs(r[:, 1] - t))  # nearest frame of this track
        centre_w = tuple(r[k, 2:] * scale[1:])
        if viewer.dims.ndisplay == 2 and len(centre_w) == 3:
            centre_w = centre_w[1:]
        viewer.camera.center = centre_w

    def select(tid):
        """Show only track `tid` and its family; update the info label.

        Parameters
        ----------
        tid : int
            Track id (0 or unknown clears the selection).
        """
        if "selected track" in viewer.layers:
            viewer.layers.remove("selected track")
        if tid not in rows:
            labels_layer.show_selected_label = False
            tracks_layer.opacity = 1.0
            info.value = f"track {tid} not found" if tid else "no selection"
            return
        fam = family(tid) if show_family.value else [tid]
        sub = np.concatenate([rows[i] for i in fam])
        graph = {i: [parent[i]] for i in fam if parent.get(i) in fam}
        viewer.add_tracks(sub, graph=graph, name="selected track",
                          scale=scale, tail_width=8, tail_length=n_t,
                          head_length=n_t, color_by="track_id",
                          blending="opaque")
        tracks_layer.opacity = 0.25
        labels_layer.selected_label = tid
        labels_layer.show_selected_label = only_cell.value
        r = rows[tid]
        t0, t1 = int(r[0, 1]), int(r[-1, 1])
        if not t0 <= viewer.dims.current_step[0] <= t1:
            viewer.dims.set_current_step(0, t0)
        txt = f"track {tid}: frames {t0}-{t1}"
        if parent.get(tid):
            txt += f", parent {parent[tid]}"
        if kids.get(tid):
            txt += f", daughters {kids[tid]}"
        if df is not None:
            d = df[df.track_id == tid]
            if "speed_um_min" in d:
                txt += f"\nmedian speed {d.speed_um_min.median():.2f} um/min"
            if "exit" in d and d.exit.any():
                txt += f", exits at t={list(d.loc[d.exit, 't'])}"
        info.value = txt
        centre()

    track_id.changed.connect(select)
    jump.changed.connect(lambda v: v is not None and
                         setattr(track_id, "value", v))
    show_family.changed.connect(lambda _: select(track_id.value))
    only_cell.changed.connect(
        lambda v: setattr(labels_layer, "show_selected_label", v))
    clear.changed.connect(lambda _: setattr(track_id, "value", 0))
    viewer.dims.events.current_step.connect(lambda _: centre())

    @viewer.mouse_double_click_callbacks.append
    def _pick(viewer_, event):
        """Select the track of the cell double-clicked in the viewer.

        Parameters
        ----------
        viewer_ : napari.Viewer
            The viewer.
        event : napari.utils.events.Event
            Mouse event (position and view direction).
        """
        # label under the cursor (hidden cells too); in 3D the first cell
        # hit along the viewing ray
        val = labels_layer.get_value(
            event.position, view_direction=event.view_direction,
            dims_displayed=event.dims_displayed, world=True)
        if isinstance(val, tuple):  # multiscale returns (level, value)
            val = val[-1]
        if val:
            track_id.value = int(val)

    def refresh(data, lineage):
        """Browse other tracks, after a correction.

        Parameters
        ----------
        data : np.ndarray
            All tracks `[id, t, (z,) y, x]`.
        lineage : pd.DataFrame
            Columns `label`, `parent`.
        """
        fill(data, lineage)
        select(track_id.value)

    panel.refresh = refresh
    viewer.window.add_dock_widget(panel, name="Track browser", area="right")
    return panel


def _centres(tracked, frames=None) -> np.ndarray:
    """Return the centres of all cells as napari tracks data.

    Parameters
    ----------
    tracked : np.ndarray
        T(Z)YX track-labelled masks.
    frames : iterable of int or None, optional
        Only these frames (default None: all).

    Returns
    -------
    np.ndarray
        Rows `[id, t, (z,) y, x]` in voxels.
    """
    out = [np.zeros((0, tracked.ndim + 1))]
    for t in range(len(tracked)) if frames is None else frames:
        where = np.nonzero(tracked[t])
        ids, k = np.unique(np.asarray(tracked[t])[where],
                           return_inverse=True)
        n = np.maximum(np.bincount(k, minlength=len(ids)), 1)
        mid = [np.bincount(k, w, len(ids)) / n for w in where]
        out.append(np.stack([ids, np.full(len(ids), t), *mid], 1))
    return np.concatenate(out)


def add_checker(viewer, labels_layer, tracks_layer, lineage, suspects=None,
                imgs=None, voxel_um=1.0, browser=None, folder="corrected",
                made_from: dict | None = None):
    """Dock a panel that goes through the suspects and corrects tracks.

    - "next" and "previous" jump to the suspects, worst first; "looks
      right" takes one off the list.
    - To correct a link, go to the first frame where it is wrong, enter the
      id the cell had ("before") and has now ("now"), and press "same
      cell". Double-click a cell and press "pick" to fill in its id. For a
      division, enter the mother as "before" and the daughters as "now" and
      "daughter 2". "cut" ends the track "now" before this frame.
    - Cells painted with napari's own tools are taken over by the next
      button.
    - "save tracks" writes `tracked.tif` and `lineage.csv`; "save examples"
      writes the frames that were checked as examples for TabulaTrack
      (`save_examples`).

    Parameters
    ----------
    viewer : napari.Viewer
        Viewer holding the layers.
    labels_layer : napari.layers.Labels
        Labels layer of the track-labelled masks. Its data are changed in
        place by the corrections.
    tracks_layer : napari.layers.Tracks
        Tracks layer.
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    suspects : pd.DataFrame or None, optional
        Output of `find_suspects` (default None: only correct).
    imgs : np.ndarray or None, optional
        T(Z)YX images, needed to save examples (default None).
    voxel_um : float or sequence of float, optional
        Voxel size in um (default 1.0).
    browser : magicgui.widgets.Container or None, optional
        Output of `add_track_browser`, kept up to date (default None).
    folder : str or Path, optional
        Where to save, can be changed in the panel (default "corrected").
    made_from : dict or None, optional
        Settings to save next to the tracks as `made_from.json`; the
        pipeline checks them before it uses the tracks (default None).

    Returns
    -------
    magicgui.widgets.Container
        The docked widget. `result()` gives the corrected
        `(lineage, tracked)`.

    See Also
    --------
    show : Open a viewer and dock this panel.
    bactothefuture.find_suspects : The list to go through.

    Examples
    --------
    >>> from bactothefuture.viz.napari import add_checker
    >>> panel = add_checker(viewer, labels_layer, tracks_layer, lineage,
    ...                     suspects)  # doctest: +SKIP
    >>> lineage, tracked = panel.result()  # doctest: +SKIP
    """
    widgets = require("magicgui.widgets")
    from ..io import save_tif
    from ..track.edit import (cut_track, join_tracks, refresh_lineage,
                              save_examples, set_division)

    nd = labels_layer.data.ndim - 1
    if not labels_layer.data.flags.writeable:
        labels_layer.data = np.array(labels_layer.data)
    todo = [] if suspects is None else suspects.to_dict("records")
    # the last corrections, to undo them: (lineage, {frame: labels})
    state = dict(k=-1, lineage=lineage, undo=[])
    last = len(labels_layer.data) - 1

    def spin(label, value=0, top=2 ** 31 - 1):
        """Make a number field."""
        return widgets.SpinBox(label=label, min=0, max=top, value=value)

    def row(*items):
        """Put widgets side by side."""
        return widgets.Container(widgets=list(items), layout="horizontal",
                                 labels=False)

    def button(text):
        """Make a button."""
        return widgets.PushButton(text=text)

    where = widgets.Label(value="")
    back, ahead, fine = map(button, ("previous", "next", "looks right"))
    before, now, second = map(spin, ("before", "now", "daughter 2"))
    pick = [button(f"pick {n}") for n in ("before", "now", "daughter 2")]
    same, split, cut, undo = map(
        button, ("same cell", "division", "cut", "undo"))
    start = spin("checked from frame", 0, last)
    stop = spin("to frame", last, last)
    folder = widgets.FileEdit(label="folder", mode="d", value=Path(folder))
    keep, learn = button("save tracks"), button("save examples")
    note = widgets.Label(value="")
    panel = widgets.Container(widgets=[
        where, row(back, ahead, fine), before, now, second, row(*pick),
        row(same, split), row(cut, undo), start, stop, folder,
        row(keep, learn), note])

    def go(k):
        """Show suspect number `k`."""
        if not todo:
            where.value = "nothing left to check"
            return
        state["k"] = k = k % len(todo)
        s = todo[k]
        where.value = (f"{k + 1} of {len(todo)}: frame {s['t']}, "
                       f"track {s['track_id']}\n{s['reason']}")
        viewer.dims.set_current_step(0, int(s["t"]))
        at = [s[c] for c in "zyx"[-nd:]]
        viewer.camera.center = tuple(at)[-viewer.dims.ndisplay:]
        if nd == 3 and viewer.dims.ndisplay == 2:
            viewer.dims.set_point(1, at[0])
        before.value = now.value = int(s["track_id"])

    def drop():
        """Take the suspect off the list and show the next one."""
        if todo and state["k"] >= 0:
            todo.pop(state["k"])
            go(state["k"])

    def tracks(lin, frames=None):
        """Show the tracks again, after a change in some frames."""
        data = _centres(np.asarray(labels_layer.data), frames)
        if frames is not None:
            keep = state["data"]
            data = np.concatenate([
                keep[~np.isin(keep[:, 1], list(frames))], data])
        data = data[np.lexsort((data[:, 1], data[:, 0]))]
        state["data"] = data
        names = set(data[:, 0].astype(int))
        tracks_layer.graph = {}
        tracks_layer.data = data
        tracks_layer.graph = {
            int(r.label): [int(r.parent)] for r in lin.itertuples()
            if r.parent > 0 and r.label in names and r.parent in names}
        if browser is not None:
            browser.refresh(data, lin)

    def rename(frames, new):
        """Give the suspects the ids that their cells have now."""
        for s in todo:
            if s["t"] in frames:
                now_ = new[s["t"]][frames[s["t"]] == s["track_id"]]
                if len(now_):
                    s["track_id"] = int(np.bincount(now_).argmax())

    def update(lin, new, painted):
        """Take over corrected tracks; remember the old ones."""
        old = np.asarray(labels_layer.data)
        frames = [t for t in range(len(old))
                  if not np.array_equal(old[t], new[t])]
        before_ = {t: old[t].copy() for t in frames}
        rename(before_, new)
        state["undo"].append((state["lineage"], before_))
        del state["undo"][:-20]
        state["lineage"] = lin
        for t in frames:
            old[t] = new[t]
        labels_layer.refresh()
        tracks(lin, None if painted else frames)

    def edit(fn, done):
        """Return the action of a correction button."""
        def act():
            """Correct the tracks, or say why not."""
            data = np.asarray(labels_layer.data)
            t = int(viewer.dims.current_step[0])
            lin = refresh_lineage(data, state["lineage"])
            painted = "data" not in state or not lin.equals(
                state["lineage"][list(lin)].astype(int).sort_values(
                    "label", ignore_index=True))
            try:
                lin, new = fn(data, lin, t)
            except ValueError as e:
                note.value = f"not possible: {e}"
                return
            update(lin, new, painted)
            note.value = f"frame {t}: {done}"
        return act

    def revert():
        """Undo the last correction."""
        if not state["undo"]:
            note.value = "nothing to undo"
            return
        state["lineage"], frames = state["undo"].pop()
        rename({t: np.array(labels_layer.data[t]) for t in frames}, frames)
        for t, m in frames.items():
            labels_layer.data[t] = m
        labels_layer.refresh()
        tracks(state["lineage"])
        note.value = "undone"

    def result():
        """Return the corrected `(lineage, tracked)`."""
        data = np.asarray(labels_layer.data)
        return refresh_lineage(data, state["lineage"]), data

    def save():
        """Write the corrected tracks."""
        out = Path(folder.value)
        out.mkdir(parents=True, exist_ok=True)
        lin, data = result()
        save_tif(out / "tracked.tif", data, "TZYX" if nd == 3 else "TYX",
                 tuple(as_spacing(voxel_um, nd)))
        lin.to_csv(out / "lineage.csv", index=False)
        if made_from is not None:
            (out / "made_from.json").write_text(json.dumps(made_from))
        note.value = f"saved in {out}"

    def save_learn():
        """Write the checked frames as examples."""
        if imgs is None:
            note.value = "not possible: open the images too"
            return
        lin, data = result()
        try:
            out = save_examples(
                Path(folder.value) / "examples", np.asarray(imgs), data,
                lin, voxel_um, (start.value, stop.value + 1))
        except ValueError as e:
            note.value = f"not possible: {e}"
            return
        note.value = f"saved in {out}"

    ahead.changed.connect(lambda _: go(state["k"] + 1))
    back.changed.connect(lambda _: go(state["k"] - 1))
    fine.changed.connect(lambda _: drop())
    for b, field in zip(pick, (before, now, second)):
        b.changed.connect(lambda _, f=field: setattr(
            f, "value", int(labels_layer.selected_label)))
    actions = [
        (same, edit(lambda m, lin, t: join_tracks(
            m, lin, before.value, now.value, t), "joined")),
        (split, edit(lambda m, lin, t: set_division(
            m, lin, before.value, (now.value, second.value), t),
            "division set")),
        (cut, edit(lambda m, lin, t: cut_track(m, lin, now.value, t),
                   "track cut")),
        (undo, revert), (keep, save), (learn, save_learn)]
    for b, act in actions:
        b.changed.connect(lambda _, a=act: a())
    panel.result = result
    go(0)
    viewer.window.add_dock_widget(panel, name="Check and correct",
                                  area="right")
    return panel
