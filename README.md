<!-- markdownlint-disable MD033 MD041 -->
<p align="center">
  <img src="docs/logo.svg" alt="BacToTheFuture logo: a flux-capacitor
  bacterial lineage tree with dividing cells and lightning bolt" width="520">
</p>
<!-- markdownlint-enable MD033 MD041 -->

# BacToTheFuture

*1.21 gigawatts of segmentation power.*

Documentation: <https://imcf.one/BacToTheFuture/>

BacToTheFuture segments, tracks and analyses bacteria in 2D and 3D
time-lapse microscopy. It works for rods, cocci, filaments and curved
cells, from sparse agar-pad movies to dense 3D biofilms, and turns raw
images into per-cell tables: positions, sizes, shapes, lineages, growth
rates, cell cycles, motility and colony escape events.

Every step offers several methods behind one interface. Classical
segmentation and a linear-assignment tracker run anywhere on the CPU;
deep-learning backends (Omnipose, Cellpose, StarDist, BCM3D 2.0, DeLTA,
Trackastra, Ultrack) plug in as optional extras. A YAML pipeline with
step caching runs the whole chain from the command line (`bttf`), and
results export to Fiji / TrackMate and the Cell Tracking Challenge format.

## Requirements

- Python 3.10 or newer, Windows / Linux / macOS.
- Core (always installed): numpy, scipy, scikit-image, pandas, tifffile,
  pyyaml. Enough for classical segmentation, LAP tracking and all
  analyses.
- Optional extras, installed on demand:

| Extra        | Adds                                          |
|--------------|-----------------------------------------------|
| `io`         | czi, nd2, lif, ome-tiff readers (bioio)       |
| `omnipose`   | Omnipose segmentation                         |
| `cellpose`   | Cellpose / Cellpose-SAM segmentation          |
| `stardist`   | StarDist 2D / 3D segmentation                 |
| `bcm3d`      | BCM3D 2.0 network (PyTorch port, GPU)         |
| `bcm3d-tf`   | BCM3D 2.0 original CSBDeep / TensorFlow model |
| `nnunet`     | nnU-Net, trained on your images (Py >= 3.11, GPU) |
| `microsam`   | micro-SAM, corrections with clicks (Py >= 3.11) |
| `trackastra` | Trackastra transformer tracking               |
| `delta`      | DeLTA 2D segmentation + tracking (Py >= 3.12) |
| `ultrack`    | Ultrack joint segmentation + tracking         |
| `btrack`     | btrack, for fast gliding cells                |
| `tabulatrack`| TabulaTrack + Causilo tracking (Py 3.11-3.12) |
| `eval`       | CTC tracking metrics (traccuracy)             |
| `napari`     | napari viewer and track browser               |
| `notebook`   | Jupyter orthogonal slice viewer               |
| `all`        | everything above, except `cellpose`, `stardist`, `bcm3d-tf`, `nnunet`, `microsam`, `delta`, `btrack` and `tabulatrack` |

- A CUDA GPU speeds up the deep-learning backends but is never required.

```bash
pip install bactothefuture                 # core
pip install "bactothefuture[io,omnipose,trackastra,napari]"
```

With [pixi](https://pixi.sh) from a clone:

```bash
pixi run test          # core environment + tests
pixi run demo          # synthetic movie through the whole pipeline
pixi run -e gpu lab    # CUDA 12.8 torch, all backends, JupyterLab
```

## Input and expected output

**Input**: a time-lapse movie (czi, nd2, lif, ome-tiff or tiff), 2D + t
or 3D + t, one or more channels, with the voxel size in the metadata or
the configuration. Synthetic movies with ground truth are built in for
testing (`bttf demo`).

**Output** (`bttf run config.yaml`, folder `output.dir`):

| File              | Content                                          |
|-------------------|--------------------------------------------------|
| `cells.csv`       | one row per cell and frame: position (um), size, |
|                   | length, width, orientation, shape class,         |
|                   | intensity, speed, growth rate, cluster, exit,    |
|                   | old and new pole                                 |
| `tracks.csv`      | one row per track: generation, cell cycle,       |
|                   | birth / division size, doubling time, motility,  |
|                   | age of the poles, daughter type (old / new pole) |
| `lineage.csv`     | track id, first / last frame, mother             |
| `per_frame.csv`   | cells inside / outside the colony, exits, speeds |
| `suspects.csv`    | places to check by eye, worst first              |
| `repairs.csv`     | what `repair` changed in the masks (if set)      |
| `masks.tif`       | per-frame segmentation (ImageJ hyperstack)       |
| `tracked.tif`     | masks relabelled by track id                     |
| `tracks.xml`      | TrackMate file (Fiji > Plugins > TrackMate)      |
| `ctc/`            | Cell Tracking Challenge result folder            |

Visualise with napari (`bttf view config.yaml`), with a track browser to
follow one cell and its family and a panel to check and correct the
suspects, or with the matplotlib
helpers in `bactothefuture.viz.plots` (lineage trees, growth curves,
colony summaries).

## Usage

### Command line

```bash
bttf init-config config.yaml    # commented template
bttf run config.yaml            # full pipeline
bttf demo                       # synthetic movie, prints scores
bttf info movie.czi             # shape, voxel size, channels
bttf download-bcm3d models      # BCM3D 2.0 trained models
```

See [examples/](examples/) for a dense 3D *E. coli* biofilm and a 2D
cocci configuration.

### Python

```python
import bactothefuture as bttf
from bactothefuture.segment import segment_watershed

imgs, voxel, channels = bttf.load_image("movie.czi")   # TCZYX
frames = [bttf.normalize(f) for f in imgs[:, 0]]

min_vox = bttf.um_to_voxels(0.5, voxel, 3)            # 0.5 um^3
masks = bttf.segment_stack(
    frames, lambda v: segment_watershed(v, voxel),
    postprocess=lambda m: bttf.filter_by_size(m, min_vox))

lineage, tracked = bttf.track(masks, method="lap", voxel_um=voxel,
                              max_step_um=2.0, max_gap=1)
cells = bttf.track_table(tracked, voxel)
cycles = bttf.cell_cycles(lineage, cells, dt_s=600)
```

Swap any step: `bttf.get_segmenter("omnipose")`,
`bttf.track(masks, imgs, method="trackastra", min_voxels=500)`, ... A
complete walk-through is in
[examples/quickstart.py](examples/quickstart.py).

## Detailed explanation

### Architecture

```text
bactothefuture/
├── io.py            load_image, save_tif, CTC read/write, TrackMate XML
├── synthetic.py     rods, cocci, filaments; growing, dividing movies
├── preprocess.py    isotropic resampling, normalisation, denoise,
│                    deconvolution, background, depth correction
├── registration.py  drift estimation / correction (phase correlation)
├── segment/         one interface (get_segmenter / segment_stack)
│   ├── classical.py threshold, distance watershed, LoG spots
│   ├── omnipose.py, cellpose.py, stardist.py, bcm3d.py
│   ├── nnunet.py, microsam.py
│   └── training.py  train BCM3D on simulated copies of a stack
├── repair.py        fix masks with the frames before and after
├── labels.py        size filters, fragment merging, borders, holes
├── delta.py         DeLTA segmentation + tracking (2D phase contrast)
├── track/           one interface (track)
│   ├── lap.py       Hungarian linking, divisions, gap closing
│   ├── joint.py, btrack.py, trackastra.py, ultrack.py
│   ├── finetune.py  train Trackastra on simulated copies of a movie
│   ├── colony.py    drift and motion shared by neighbours
│   ├── edit.py      corrections by hand, examples to learn from
│   └── lineage.py   family trees, track cleaning, filtering
├── measure.py       size, length, width, orientation, skeleton length,
│                    intensities, shape classes
├── growth.py        growth rates, doubling times, cell cycles
├── poles.py         old and new poles of rods, and their age
├── suspects.py      places to check by eye, worst first
├── maps.py          biofilm depth, density, order, over time
├── motion.py        speeds, MSD, persistence, straightness
├── cluster.py       colony membership, exits, sparse escape tracking
├── flow.py          speeds from optical flow (no tracking needed)
├── evaluate.py      segmentation / division / CTC scores
├── datasets.py      real annotated biofilms, trained StarDist networks
├── pipeline.py      YAML-driven pipeline with step caching
├── cli.py           the `bttf` command
└── viz/             napari, Jupyter and matplotlib helpers
```

Conventions used everywhere:

- Arrays are `T(Z)YX`; 2D and 3D share the same functions.
- Physical units: positions and lengths in um, volumes in um^3 (areas in
  um^2 for 2D), times from `dt_s`. `voxel_um` may be a single value or
  one per axis, so anisotropic stacks are handled without resampling.
- A lineage is a table `label, t1, t2, parent`, as in the Cell Tracking
  Challenge: a dividing mother's track ends and both daughters start new
  tracks. Every tracker returns one, so the mother of every cell is known
  whatever the method (see *Lineages* below).
- Heavy dependencies are imported only when used; a missing one raises an
  error naming the extra to install.

### Segmentation

- **watershed**: the distance to the background (in um) peaks along the
  middle of every cell. Seeds are its *h*-dome caps: a rod's ridge stays
  one seed however long, while two touching cells split when the neck
  between them is `seed_h_um` thinner than their centres. Works for any
  shape in 2D and 3D, no training.
- **spots**: Laplacian-of-Gaussian peaks sized for round cells seed a
  watershed on intensity; suited to packed cocci.
- **omnipose / cellpose / stardist**: pretrained or custom models; 2D
  models run on 3D stacks through Omnipose / Cellpose 3D modes.
- **bcm3d**: BCM3D 2.0 CNN plus its two-round seeded watershed, for dense
  3D biofilms at 100 nm voxels. A PyTorch port of the network reads the
  original Keras weights, so it runs on the GPU on Windows too.
- **delta**: DeLTA U-Net for 2D **phase contrast** (agar pads, or mother
  machines with the `mothermachine` preset); DeLTA's own resizing /
  windowing is reused.

Clean-up (`labels.py`) removes debris below a physical size, merges
over-segmented fragments into the neighbour they touch most, fills holes
and drops border cells. `repair_masks` compares every frame with the ones
before and after it to cut merged cells, join pieces and add missed cells.

### Tracking

- **lap** (no GPU): consecutive frames are matched one-to-one with the
  Hungarian algorithm on centroid distance, mask overlap (best for dense,
  slow colonies) or both. An unmatched cell next to a matched one is a
  daughter when the two add up to the mother's volume; an unmatched
  mother with two new neighbours is detected the same way. Track ends are
  then joined to later starts across up to `max_gap` missing frames.
- **joint**: links and divisions compete in one optimisation, with costs
  measured on the movie itself: the best choice for growing biofilms.
- **btrack**: learns the speed of every cell; for loose cells that glide
  fast and straight.
- **trackastra**: pretrained transformer; `min_voxels` removes debris
  first (the attention cost grows with the square of the number of
  objects) and a GPU failure (for example the Windows display watchdog)
  falls back to the CPU.
- **ultrack**: picks the most consistent cells among many candidate
  segmentations; label stacks from one or several segmenters are turned
  into foreground / contour maps automatically.
- **delta**: DeLTA's segmentation + tracking U-Nets on 2D phase-contrast
  movies (it segments by itself; `masks` is ignored). Cell ids are made
  unique across mother-machine channels.
- **tabulatrack**: a tabular foundation model scores candidate links
  from labelled examples and an ILP picks the lineage. With
  `context: auto`, the examples are synthetic movies simulated to look
  like each stack (cell size, density, motion, growth), optionally
  segmented like the real data (`segment_synthetic: true`).
- **find_suspects** lists the places where the result looks wrong, worst
  first; `bttf view config.yaml` opens them in napari one by one, with
  buttons to correct the tracks. TabulaTrack can learn from the corrected
  part (`save_examples`).
- **clean_tracks** rejects implausible divisions (volume not conserved,
  unequal daughters, too soon after the last division) and closes gaps.

### Lineages

Every tracking route gives the same lineage table, with the mother of
each track in `parent`:

| Tracker    | Where the mother comes from                          |
|------------|------------------------------------------------------|
| lap        | volume-conserving division detection                 |
| joint      | divisions chosen together with the links             |
| btrack     | its division hypotheses                              |
| trackastra | its division edges (`graph_to_ctc`)                  |
| ultrack    | `parent_track_id` of the ILP solution                |
| delta      | its lineage, converted to the CTC convention         |
| tabulatrack| division links of the ILP solution                   |

DeLTA (and many mother-machine tools) let the mother keep her id after a
division; `split_at_divisions` converts such lineages so both daughters
start new tracks. `clean_tracks` keeps the mother of accepted divisions,
and `filter_tracks` reattaches daughters of a removed short track to
the closest kept ancestor. `validate_lineage` checks a lineage against
its masks (the pipeline warns on problems). `add_generations` adds
generation and founder; `cells.csv` carries `parent`, `generation` and
`root` for every cell and frame, and `ancestors` / `descendants` /
`to_networkx` / `viz.plots.plot_lineage` navigate the trees.

### Analysis

- **Growth**: exponential fits of size over time per track
  (`growth_rates`), rolling instantaneous rates, population growth, and
  cell-cycle tables with birth / division sizes for adder / sizer tests.
- **Biofilm maps**: depth, density and alignment of every cell, thickness
  and roughness of the biofilm, any measure by depth and time
  (`add_architecture`, `biofilm_shape`, `biofilm_map`).
- **Poles**: old and new pole of every rod, followed through the divisions,
  with their age and a confidence (`track_poles`).
- **Motility**: per-step speeds (optionally relative to the colony),
  mean squared displacement with anomalous exponent, path length and
  straightness.
- **Colony**: cells closer than `link_um` form clusters; the largest is
  the colony. Exits are found on the full tracks and, more robustly, by
  tracking only the few cells outside the colony (`escape_tracks`).
  Optical flow gives speeds that do not depend on tracking at all.

### Evaluation

Export crops (`evaluate.export_crops`), correct them by hand, then score
segmentation (precision, recall, F1, IoU, splits, merges, average
precision), divisions and CTC tracking metrics after each change. The
synthetic movies give ground truth for quick regression tests
(`pixi run test`).

## Releasing

1. Set `__version__` in `src/bactothefuture/__init__.py` and merge to
   `main` of `imcf/BacToTheFuture`.
2. Tag and push: `git tag v0.2.0 && git push upstream v0.2.0`.

`.github/workflows/publish.yml` then builds the package, writes the
release notes from the conventional commits (git-cliff, `cliff.toml`),
creates the GitHub release and publishes to PyPI. A tag that does not
match `__version__` fails the run. An existing tag can be released by
hand: Actions > Publish > Run workflow.

## Acknowledgements

The BCM3D post-processing is adapted from
[BCM3D 2.0](https://github.com/GahlmannLab/BCM3D-2.0) (MIT). Please cite
the tools you use: Omnipose, Cellpose, StarDist, BCM3D 2.0, DeLTA,
Trackastra, Ultrack and traccuracy.
