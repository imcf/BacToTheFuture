# Visualisation

## napari

```python
from bactothefuture.viz.napari import show

viewer = show(imgs, masks, tracked, cells, lineage, voxel_um=0.1)
```

Opens images, masks and tracks (3D view for volumes, scaled in um) and
docks a **track browser**: pick a track to centre on it, follow it through
time and highlight its family (mother, daughters, siblings). Needs the
`napari` extra. `add_track_browser` adds the browser to a viewer you built
yourself; with `suspects`, `show` also docks the panel to
[check and correct](tracking.md#checking-and-correcting-by-hand) the tracks
(`bttf view config.yaml` does all this). `bttf.tracks_to_napari` converts a track table to napari's
tracks layer format.

## Jupyter

```python
from bactothefuture.viz.notebook import ortho_viewer

ortho_viewer([(volume, None), (volume, labels)])
```

XY / XZ / ZY slices with sliders, labels drawn over the image: checks
merges along z that maximum projections hide. Needs the `notebook` extra.

## Plots

`bactothefuture.viz.plots` (matplotlib, `plot` extra):

| Function | Draws |
| --- | --- |
| `plot_lineage` | a lineage tree, one line per track |
| `plot_growth` | size over time per track, log scale |
| `plot_summary` | colony summary per frame: cells inside / outside, exits, speeds |

## Fiji / TrackMate and CTC

`export_trackmate` writes `tracks.xml` for Fiji > Plugins > TrackMate;
`write_ctc` / `read_ctc` write and read Cell Tracking Challenge folders.
