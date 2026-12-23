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

## Poles

When a rod divides, each daughter gets a **new pole**, where the mother was
cut, and an **old pole**, one of the mother's tips. `track_poles` follows
the tips through the divisions, in 2D and 3D, on the output of any tracker:

```python
positions, poles = bttf.track_poles(tracked, lineage, voxel_um=0.1)
```

| Table | Gives |
| --- | --- |
| `positions` | per cell and frame: old and new pole (um), `poles_known` |
| `poles` | per track: `old_pole_age`, `old_pole_min_age`, `new_pole_age` (in divisions), `daughter`, confidences |

`daughter` tells which pole of the mother the cell inherited, `"old_pole"`
or `"new_pole"`. To compare the growth of the two:

```python
sure = poles[poles.age_confidence > 0.5]
cycles = bttf.cell_cycles(lineage, cells, dt_s=600)
cycles.merge(sure, on="track_id").groupby("daughter").rate_per_h.describe()
```

The pipeline adds these columns to `cells.csv` and `tracks.csv`
(`analysis.poles`).

What to keep in mind:

- **First cells.** The poles of a cell whose birth was not seen are unknown:
  `daughter` is known from the second division seen in a family, and
  `old_pole_age` is empty for a pole older than the movie
  (`old_pole_min_age` then gives the smallest possible age).
- **Turning cells.** A cell that turns by more than 90 degrees between two
  frames gets its poles swapped. `pole_confidence` (0 to 1) drops when cells
  turn towards 90 degrees, fold at division or are missing in some frames;
  leave out what is below 0.5. It cannot see a half turn, because both tips
  look alike: image fast enough that cells never turn that much.
- **Tracking errors.** A wrong division gives wrong ages to all the
  descendants. Clean the tracks first (`clean_tracks`), and use
  `age_confidence`, the lowest confidence among the ancestors. It drops for
  many wrong divisions, but not for all.
- **Round cells.** Cocci have no poles; `min_elongation` sets the limit.
- **Blur in z.** Masks stretched in z make lying rods look round, or give them
  poles along z. A warning says when many divisions are left out.

To check the result by eye in napari:

```python
viewer = bttf.viz.napari.show(imgs, tracked=tracked, voxel_um=0.1)
known = positions[positions.poles_known]
for pole, color in (("old", "red"), ("new", "cyan")):
    cols = ["t", *(f"{pole}_pole_{a}" for a in "zyx")]  # "yx" in 2D
    viewer.add_points(known[cols], name=f"{pole} pole", size=0.3,
                      face_color=color)
```

## Biofilm maps

Where a cell sits in a biofilm matters: near the medium or deep inside,
crowded or not, lying or standing.

```python
cells = bttf.track_table(tracked, 0.1)
cells = bttf.add_architecture(cells, tracked, voxel_um=0.1)
cells["growth_per_h"] = bttf.instantaneous_growth(cells, dt_s=600)
by_depth = bttf.biofilm_map(cells, "growth_per_h", dt_s=600, by="depth_um")
bttf.plot_map(by_depth)                        # depth against time
shape = bttf.biofilm_shape(tracked, 0.1)       # one row per frame
```

| Function | Gives |
| --- | --- |
| `add_architecture` | per cell: `height_um` above the glass, `depth_um` below the surface, `local_density`, `n_neighbours`, `local_order` (1 = parallel to the neighbours), `verticality` |
| `biofilm_map` | any column of the table by depth, height or radius, and time |
| `biofilm_shape` | per frame: biovolume, thickness, roughness, surface, coverage of the glass |
| `plot_map` | the map as a figure |

In the pipeline, `analysis.biofilm: true` adds these columns to `cells.csv`
and `per_frame.csv`.

- The glass is taken to be flat and parallel to the image; it is found at the
  end of z where the biofilm is widest. If this is wrong, give `substrate`
  ("low" or "high").
- Depths near the border of the image can be too large: the surface may be
  just outside. Cells there also miss neighbours.
- `local_order` is 0.25, not 0, for cells lying in random directions in a
  plane, and above 0 by chance for few neighbours. Compare it between
  conditions rather than reading it alone.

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
