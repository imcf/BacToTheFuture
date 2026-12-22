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
| `tabulatrack` | tabular foundation model scores candidate links from labelled examples, an ILP picks the lineage | `tabulatrack` (Python 3.11-3.12), GPU advised |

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
- **tabulatrack**: see [TabulaTrack](#tabulatrack-with-an-automatic-synthetic-context)
  below.

## TabulaTrack with an automatic synthetic context

[TabulaTrack](https://github.com/royerlab/tabulatrack) turns every
candidate link between two cells of nearby frames into a table row. A
pretrained tabular model scores the links from a few hundred *labelled*
links (the context), with no training, and an integer linear program
picks a valid lineage; a second classifier flags divisions. The default
scorer is Causilo, the one of TabulaTrack's bacteria preset. That preset
does not bridge missing frames: `clean.max_gap` does, after the tracking.

The labelled links decide the quality, and they must have the movie's
voxel size. With `context: auto` (the default), bactothefuture builds
them for every stack from the stack itself:

1. a first pass (`first_pass`, LAP by default) and `measure` give the
   cell radius, length, shape, orientation and spacing, the drift, random
   motion and growth per frame, and the brightness levels, cell-to-cell
   variation and noise of the images (`synthetic_params`);
2. `synthetic_from_stack` simulates `n_synthetic` small movies with these
   settings, spread around them (more motion rather than less), with
   ground truth. The first cells are of all ages, so there are divisions
   to learn from even in a short movie, cells push each other as the
   colony grows, and the movies are spread over the duration of the stack;
3. with `segment_synthetic: true`, the pipeline segments the synthetic
   images with its own `segment` settings, so the examples hold the same
   kind of segmentation errors as the real masks (otherwise their perfect
   labels are used);
4. the examples are kept in the cache (`output.cache`) for the next run
   on the same stack. Another stack never measures exactly the same, so it
   gets its own.

```yaml
track:
  method: tabulatrack
  params:
    context: auto            # auto | bank | path to a context GEFF, or a list
    n_synthetic: 4
    segment_synthetic: true  # pipeline only: segment them like the stack
    device: cuda
    model: causilo           # causilo | tabpfn-v3.5 | catboost | ...
```

From Python:

```python
lineage, tracked = bttf.track(masks, imgs, method="tabulatrack",
                              voxel_um=0.1, device="cuda")
# or pool the auto context with proofread tracks of real data
lineage, tracked = bttf.track(masks, imgs, method="tabulatrack",
                              voxel_um=0.1,
                              context=["auto", "my_proofread.geff"])
```

Proofread tracks become a context with
`tabulatrack.io.from_tracks(labels, images, tracks, out)`. `"bank"` is
the CTC context bank of the paper: generic (mostly eukaryotic cells) and
blind to the voxel size, a fallback rather than a choice for bacteria.

Notes:

- Install: `pip install "bactothefuture[tabulatrack]"` (Python 3.11 or
  3.12) or `pixi run -e tabulatrack ...`; the pixi environment uses
  PyTorch built for CUDA 13.0 (NVIDIA driver 580 or newer).
- Causilo downloads its weights (about 140 MB) from Hugging Face on first
  use, without an account. The weights are licensed for non-commercial
  research; `model: tabpfn-v3.5` needs a Prior Labs licence key,
  `model: catboost` downloads nothing but scores less well.
- A GPU runs the scorer; the ILP solver runs on the CPU (SCIP, or Gurobi
  if licensed: much faster on large colonies).
- The drift between two frames is measured on the area covered by the
  cells, not on their centroids as in TabulaTrack itself, which a wave of
  divisions misleads. It does not help with a colony that expands. Set
  `register.enabled: true` when the stage moves by more than a few cells
  between frames.
- Prefer isotropic voxels (`preprocess.iso_um`): TabulaTrack measures in
  voxels. Anisotropic stacks work: the synthetic movies are simulated on
  cubic voxels and resampled.
- With `context: auto` the scorer sees position, size and shape, not
  brightness: simulated cells keep a steadier brightness than real ones,
  and the scorer then trusts it too much. `use_intensity: true` turns it
  back on; with other examples (`bank` or your own) it is on.
- Examples are only as good as the simulator (straight capsules, no
  twitching, no cells leaving or joining). Check the result on one
  annotated crop (`examples/benchmark_tracking.py`, which checks every
  tracker) before trusting it.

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
| tabulatrack | division links of the ILP solution |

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
