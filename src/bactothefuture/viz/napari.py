"""Helpers for napari: open results, browse one cell's track and family.

`show` opens images, masks and tracks in a viewer; `add_track_browser`
docks a widget that follows one cell and its lineage. Needs the optional
`napari` and `magicgui` packages and a display.
"""

from __future__ import annotations

import numpy as np

from .._utils import as_spacing, require


def show(imgs=None, masks=None, tracked=None, table=None, lineage=None,
         voxel_um=1.0, viewer=None, browser: bool = True,
         min_track_len: int = 1):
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

    Returns
    -------
    napari.Viewer
        The viewer holding the layers.

    See Also
    --------
    add_track_browser : The docked browser widget.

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
        add_track_browser(viewer, lab_layer, trk, lineage, table,
                          track_data=data)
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

    data = np.asarray(tracks_layer.data if track_data is None else track_data)
    order = np.argsort(data[:, 0], kind="stable")
    data = data[order]
    ids, starts = np.unique(data[:, 0].astype(int), return_index=True)
    rows = dict(zip(ids.tolist(), np.split(data, starts[1:])))
    scale = np.asarray(tracks_layer.scale)
    n_t = int(data[:, 1].max()) + 1

    parent = {int(r.label): int(r.parent) for r in lineage.itertuples()
              if r.parent > 0}
    kids: dict[int, list[int]] = {}
    for c, p in parent.items():
        kids.setdefault(p, []).append(c)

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
                               max=int(ids.max()), value=0)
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

    viewer.window.add_dock_widget(panel, name="Track browser", area="right")
    return panel
