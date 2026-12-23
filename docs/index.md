# BacToTheFuture

<p align="center">
  <img src="logo.svg" alt="BacToTheFuture logo: a flux-capacitor bacterial
  lineage tree with dividing cells and lightning bolt" width="460">
</p>

***1.21 gigawatts of segmentation power.***

**Segment, track and analyse bacteria in 2D and 3D time-lapse microscopy.**

```text
 movie (T(Z)YX)        masks               tracks + lineage        tables
┌───────────────┐   ┌──────────────┐    ┌──────────────────┐   ┌───────────┐
│ ░▒▓  ▒▓░  ▓▒  │   │ 1   2   3    │    │ 1 ──► 1 ─┬─► 4   │   │ cells.csv │
│  ▓▒░   ░▓▒    │ ─►│   4   5      │ ─► │ 2 ──► 2  └─► 5   │ ─►│ tracks.csv│
│ ▒░  ▓▓   ░▒▓  │   │ 6    7    8  │    │ 3 ──► 3 ──► 3    │   │ lineage…  │
└───────────────┘   └──────────────┘    └──────────────────┘   └───────────┘
   load, clean        segment            track, divisions       measure, grow,
                                                                move, escape
```

BacToTheFuture works for rods, cocci, filaments and curved cells, from
sparse agar-pad movies to dense 3D biofilms, and turns raw images into
per-cell tables: positions, sizes, shapes, lineages, growth rates, cell
cycles, motility and colony escape events.

Every step offers several methods behind one interface. Classical
segmentation and a linear-assignment tracker run anywhere on the CPU;
deep-learning backends (Omnipose, Cellpose, StarDist, BCM3D 2.0, DeLTA,
Trackastra, Ultrack) plug in as optional extras. A YAML pipeline with step
caching runs the whole chain from the command line (`bttf`), and results
export to Fiji / TrackMate and the Cell Tracking Challenge format.

## Where to start

| You want to | Read |
| --- | --- |
| Install it and see it work on a synthetic movie | [Getting started](getting_started.md) |
| Run the whole chain on your movie from a config file | [Pipeline and configuration](guide/pipeline.md) |
| Build your own analysis in Python, step by step | [Python walk-through](examples/quickstart.md) |
| Pick a segmentation method | [Segmentation](guide/segmentation.md) |
| Pick a tracker, understand lineages | [Tracking and lineages](guide/tracking.md) |
| Growth, cell cycles, speeds, colony escape | [Measurements and analysis](guide/analysis.md) |
| Know how good the results are | [Evaluation](guide/evaluation.md) |
| Make a long movie run fast | [Performance, GPUs, Windows](guide/performance.md) |

## Building blocks

Each step is a function you can use on its own (`import bactothefuture as
bttf`):

| Step | Functions |
| --- | --- |
| Load any microscopy movie, with its voxel size | `load_image` |
| Resample, normalise, denoise, remove background | `to_isotropic`, `normalize`, `preprocess` |
| Remove stage or colony drift | `estimate_drift`, `cluster_drift`, `apply_drift` |
| Segment every frame | `get_segmenter`, `segment_stack` |
| Clean the masks | `filter_by_size`, `merge_fragments`, `split_by_cores` |
| Repair the masks with the frames before and after | `repair_masks` |
| Track, with divisions and gap closing | `track`, `clean_tracks` |
| Find and correct errors | `find_suspects`, `join_tracks`, `set_division`, `save_examples` |
| Measure every cell in every frame | `measure_stack`, `track_table`, `classify_shape` |
| Growth rates and cell cycles | `growth_rates`, `cell_cycles` |
| Old and new poles, and their age | `track_poles`, `cell_poles` |
| Depth, density and order in a biofilm | `add_architecture`, `biofilm_map`, `biofilm_shape` |
| Speeds, MSD, persistence | `add_motion`, `msd`, `track_motility` |
| Colony membership and escape events | `cluster_labels`, `escape_tracks`, `flow_cell_speeds` |
| Score against hand-corrected crops | `seg_scores`, `division_scores`, `track_scores` |
| Export to Fiji / TrackMate and CTC | `export_trackmate`, `write_ctc` |

Conventions used everywhere:

- Arrays are `T(Z)YX`; 2D and 3D share the same functions.
- Positions and lengths are in um, volumes in um^3 (areas in um^2 for 2D),
  times come from `dt_s`. `voxel_um` is one value or one per axis, so
  anisotropic stacks work without resampling.
- A lineage is a table `label, t1, t2, parent`, as in the Cell Tracking
  Challenge: a dividing mother's track ends and both daughters start new
  tracks. Every tracker returns one.
- Heavy dependencies are imported only when used; a missing one raises an
  error naming the extra to install.
