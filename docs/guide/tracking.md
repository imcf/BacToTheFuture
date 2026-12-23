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
| `joint` | links and divisions chosen together (integer linear program), costs measured on the movie; best in biofilms | core |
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
  In a growing biofilm, cells are pushed outwards together: `follow=2`
  predicts where each cell goes from its neighbours, and links again. It
  helped in most of our simulated biofilms (up to 0.05 more links right,
  at worst 0.006 fewer), not with cells that move on their own.
- **joint** (no GPU, no extra package): "this cell goes on" and "this cell
  became these two" compete in one optimisation. A choice is good when
  the cell moves with its neighbours, grows like the others and keeps its
  shape, and when two daughters together look like their mother. What is
  usual is measured on the movie itself. On simulated biofilms:

  | right links / divisions | `lap`, `follow=2` | `joint` |
  | --- | --- | --- |
  | 25 min doubling, perfect masks | 0.76 to 0.80 / 0.49 to 0.53 | 1.00 / 1.00 |
  | 45 min doubling, perfect masks | 0.94 to 0.96 / 0.81 to 0.88 | 1.00 / 1.00 |
  | masks of a trained network | 0.78 and 0.90 / – | 0.95 and 0.95 / – |
  | masks with many errors | 0.54 to 0.68 / – | 0.76 to 0.79 / – |

  (one image every 10 min). With wrong masks, `repair_masks` before the
  tracking helps further (0.76 to 0.82, 0.79 to 0.91 and 0.93 to 0.96 in
  three movies). Simulated cells grow very regularly, so
  expect less on real movies. It takes 2 to 20 times longer than `lap`,
  still seconds for a small movie. Not for cells that glide by more than
  their length between two frames.
- **btrack**: learns the speed of every cell, for loose cells that glide
  fast and straight. In simulated gliders 0.68 to 0.88 of the links were
  right, against 0.55 to 0.80 with `lap`. In biofilms it is much worse
  than the others, and it misses most divisions.
- **trackastra**: uses its `general_2d` model for 2D movies and `ctc` for
  3D, or [your own](#train-trackastra-on-your-own-movie); bacteria only a
  few voxels wide are enlarged for the network. `min_voxels` removes debris first (the attention cost
  grows with the square of the number of objects); `max_distance` (voxels)
  bounds the links. A GPU failure, for example the Windows display
  watchdog, falls back to the CPU.
- **ultrack**: label stacks from one or several segmenters are turned into
  foreground / contour maps automatically.
- **delta**: segments by itself (`masks` is ignored). Cell ids are made
  unique across mother-machine channels.
- **tabulatrack**: see [TabulaTrack](#tabulatrack-with-an-automatic-synthetic-context)
  below.

## Train Trackastra on your own movie

`finetune_on_stack` simulates movies that look like yours and trains
Trackastra further on them; corrected tracks (`save_examples`) can be added.

```python
r = bttf.finetune_on_stack(imgs, masks, voxel, "models", "mine")
lineage, tracked = bttf.track(masks, imgs, "trackastra", voxel_um=voxel,
                              mode="ilp", model_name=r["model"])
```

On five simulated biofilms, 0.89 to 0.99 of the links were right after the
training, 0.72 to 0.92 before. It took 10 to 14 minutes on one CPU core. For
these biofilms, `joint` was still better, without any training.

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
    context: auto            # auto | bank | folder of examples | GEFF | list
    n_synthetic: 4
    segment_synthetic: true  # pipeline only: segment them like the stack
    device: cuda
    model: causilo           # causilo | tabpfn-v3.5 | catboost | ...
```

From Python:

```python
lineage, tracked = bttf.track(masks, imgs, method="tabulatrack",
                              voxel_um=0.1, device="cuda")
```

It can also learn from tracks that you corrected, see
[below](#checking-and-correcting-by-hand). `"bank"` is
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

## Checking and correcting by hand

`find_suspects` lists the places where segmentation or tracking looks wrong,
worst first: a volume that jumps, a cell that moves against its neighbours,
appears from nowhere or divides too early, daughters that do not add up to
their mother. The pipeline writes them to `suspects.csv`.

```bash
bttf view config.yaml
```

opens the results in napari with the panel *Check and correct*:

- **next** and **previous** jump to the suspects; **looks right** takes one
  off the list;
- in the first wrong frame, enter the id the cell had (*before*) and has now
  (*now*), then **same cell** repairs the link, also when two cells were
  swapped. **division** links a mother (*before*) to two daughters (*now* and
  *daughter 2*); **cut** ends a track. **undo** takes back the last 20
  corrections;
- **save tracks** writes the corrected tracks to `corrected/` in the output
  folder. With `track.corrected: bttf_output/corrected`, the pipeline
  measures these instead of tracking again. Keep the frames, the crop, the
  voxel size and the registration as they were;
- **save examples** writes the frames that you checked, from *checked from
  frame* to *to frame*, as examples for TabulaTrack. All the cells of these
  frames must be right.

```yaml
track:
  method: tabulatrack
  params:
    context: [auto, bttf_output/corrected/examples]
```

A few corrected frames help a lot: with five true frames of another movie of
the same kind, the right links of two simulated biofilms went from 0.94 to
0.98 and from 0.97 to 0.985, and the divisions (F1) from 0.90 to 0.98 and from
0.91 to 0.96, on perfect masks. Keep the examples in a folder and use them for
all the movies with the same strain, voxel size and frame interval.

How far to trust the list: on simulated biofilms with 6 % of wrong masks,
about 80 % of the suspects were at a real error, and 55 to 83 % of the errors
were on the list. With perfect masks, only about 20 % of the tracking errors
were: two similar neighbours that are swapped look normal. An empty list does
not mean that everything is right.

From Python, the corrections are `join_tracks`, `set_division` and
`cut_track`; `save_examples` can also save only a region (`crop`).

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
