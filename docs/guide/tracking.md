# Tracking and lineages

`track` links per-frame masks into tracks, with divisions, whatever the
method:

```python
import bactothefuture as bttf

lineage, tracked = bttf.track(masks, method="lap", voxel_um=0.1,
                              max_step_um=2.0, max_gap=1)
lineage, tracked = bttf.track(masks, imgs, method="trackastra",
                              voxel_um=0.1, min_voxels=500)
```

`tracked` holds the masks relabelled by track id; `lineage` is a table
`label, t1, t2, parent`.

## Methods

| Method | How | Needs |
| --- | --- | --- |
| `lap` | Hungarian assignment between consecutive frames, volume-conserving divisions, gap closing | core |
| `trackastra` | pretrained transformer on masks and images | `trackastra`, GPU advised |
| `ultrack` | picks the most consistent cells among candidate segmentations | `ultrack` |
| `delta` | DeLTA segmentation + tracking U-Nets, 2D phase contrast | `delta` |

- **lap** (no GPU): consecutive frames are matched one-to-one with the
  Hungarian algorithm on centroid distance (`cost="distance"`), mask
  overlap (`"overlap"`, best for dense, slow colonies) or both
  (`"mixed"`). An unmatched cell next to a matched one is a daughter when
  the two add up to the mother's volume (`division_vol_tol`); an unmatched
  mother with two new neighbours is detected the same way. Track ends are
  then joined to later starts across up to `max_gap` missing frames.
- **trackastra**: `min_voxels` removes debris first (the attention cost
  grows with the square of the number of objects); `max_distance` (voxels)
  bounds the links. A GPU failure, for example the Windows display
  watchdog, falls back to the CPU.
- **ultrack**: label stacks from one or several segmenters are turned into
  foreground / contour maps automatically.
- **delta**: segments by itself (`masks` is ignored). Cell ids are made
  unique across mother-machine channels.

## Cleaning tracks

`clean_tracks(tracked, lineage, voxel_um, ...)` rejects implausible
divisions and closes gaps:

| Argument | Rejects / does |
| --- | --- |
| `vol_tol` | daughters whose summed volume is not within this fraction of the mother's |
| `min_ratio` | daughters of very different sizes (smaller / larger) |
| `min_cycle_frames` | a division too soon after the last one |
| `max_gap`, `max_step_um` | joins track ends to later starts across missing frames |
| `gap_size_ratio` | ... only when both ends have similar volumes |

`filter_tracks` removes short tracks and reattaches their daughters to the
closest kept ancestor.

## Lineages

Every tracking route gives the same lineage table, with the mother of each
track in `parent`:

| Tracker | Where the mother comes from |
| --- | --- |
| lap | volume-conserving division detection |
| trackastra | its division edges (`graph_to_ctc`) |
| ultrack | `parent_track_id` of the ILP solution |
| delta | its lineage, converted to the CTC convention |

DeLTA and many mother-machine tools let the mother keep her id after a
division; `split_at_divisions` converts such lineages so both daughters
start new tracks. `validate_lineage` checks a lineage against its masks
(the pipeline warns on problems).

Navigate the trees with these functions, all available as `bttf.<name>`
(`bttf.track` is the tracking function, so import from
`bactothefuture.track` rather than writing `bttf.track.<name>`):

| Function | Gives |
| --- | --- |
| `add_generations` | generation and founder (`root`) of every track |
| `children`, `ancestors`, `descendants` | family relations of a track |
| `to_networkx` | the lineage as a `networkx.DiGraph` |
| `viz.plots.plot_lineage` | a lineage tree plot |
| `lineage_from_masks` | a lineage from track-labelled masks and known parents |
