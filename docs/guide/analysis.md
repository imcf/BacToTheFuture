# Measurements and analysis

## Measuring cells

```python
import bactothefuture as bttf

cells = bttf.track_table(tracked, voxel_um=0.1)      # per cell and frame
cells["shape"] = bttf.classify_shape(cells)          # coccus / rod / filament
```

`measure` (one frame), `measure_stack` (per-frame labels) and
`track_table` (track-labelled masks, column `track_id`) give positions
(um), volume (um^3, or area in 2D), length, width, aspect ratio,
orientation and, with `intensity=`, mean intensities. `skeleton=True`
adds the centre-line length, for curved cells and filaments.

## Growth

| Function | Gives |
| --- | --- |
| `growth_rates` | exponential fit of size over time per track: rate (1/h), doubling time |
| `instantaneous_growth` | rolling growth rate along each track |
| `population_growth` | total biomass and cell number over time |
| `cell_cycles` | one row per complete cycle: birth / division size and time, added size, doubling time (adder / sizer tests) |

```python
rates = bttf.growth_rates(cells, dt_s=600)
cycles = bttf.cell_cycles(lineage, cells, dt_s=600)
```

## Motility

| Function | Gives |
| --- | --- |
| `add_motion` | per-step displacement and speed (um/min), optionally relative to a reference (e.g. the colony) |
| `msd`, `fit_msd` | mean squared displacement and its anomalous exponent (1 = random walk, 2 = ballistic) |
| `track_motility` | path length, net displacement, straightness, mean / max speed per track |

## Colonies and escape

Cells closer than `link_um` (surface to surface) form clusters; the
largest is the colony.

- `cluster_labels`, `cluster_membership`: cluster of every cell of one
  frame, inside / outside the colony.
- `add_cluster_and_motion`: adds `cluster`, `inside`, speeds relative to
  the colony and `exit` (a cell leaving the colony) to a track table.
- `summary_per_frame`: cells inside / outside, exits, median speeds per
  frame.
- `frame_table` + `escape_tracks`: exits found by tracking only the few
  cells **outside** the colony, frame to frame. Robust where whole-colony
  tracking struggles: dense colonies, fast escapers.
- `cluster_footprint`: the filled outline of the colony, used by
  `cluster_drift` to register frames on it.

## Speeds without tracking: optical flow

`flow_cell_speeds(imgs, masks, voxel_um, dt_s)` averages the optical flow
between frames t and t+1 inside every cell of frame t, so each cell gets a
velocity without being tracked. Tracking errors cannot affect it: if both
methods agree, the tracking-based speeds can be trusted.

Optical flow underestimates displacements larger than its window
(`radius` × `downsample` voxels), so it suits slow motion inside a colony;
use escape tracks for fast cells. It runs on all CPU cores (see
[Performance](performance.md)).
