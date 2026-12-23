# Getting started

## Install

```bash
pip install bactothefuture
```

Python 3.10 or later, on Windows, Linux or macOS. The core install
(numpy, scipy, scikit-image, pandas, tifffile, pyyaml) is enough for
classical segmentation, LAP tracking and every analysis. Add what you
need:

| Extra | For |
| --- | --- |
| `io` | czi, nd2, lif, ome-tiff readers (bioio) |
| `omnipose` | Omnipose segmentation |
| `cellpose` | Cellpose / Cellpose-SAM segmentation |
| `stardist` | StarDist 2D / 3D segmentation |
| `bcm3d` | BCM3D 2.0 network (PyTorch port, GPU) |
| `bcm3d-tf` | BCM3D 2.0 original CSBDeep / TensorFlow model |
| `btrack` | btrack, for fast gliding cells |
| `nnunet` | nnU-Net, trained on your own images (Python ≥ 3.11, GPU) |
| `microsam` | micro-SAM, corrections with clicks (Python ≥ 3.11) |
| `trackastra` | Trackastra transformer tracking |
| `delta` | DeLTA 2D segmentation and tracking (Python 3.12 or later) |
| `ultrack` | Ultrack joint segmentation and tracking |
| `eval` | Cell Tracking Challenge metrics (traccuracy) |
| `napari` | napari viewer and track browser |
| `notebook` | Jupyter orthogonal slice viewer |
| `all` | everything above, except `cellpose`, `stardist`, `bcm3d-tf`, `btrack`, `nnunet`, `microsam` and `delta` |

```bash
pip install "bactothefuture[io,omnipose,trackastra,napari]"
```

A CUDA GPU speeds up the deep-learning backends but is never required.

### From a clone, with pixi

```bash
pixi run test          # core environment + tests
pixi run demo          # synthetic movie through the whole pipeline
pixi run -e gpu lab    # CUDA 12.8 torch, all backends, JupyterLab
pixi run -e docs docs  # this documentation, live at http://127.0.0.1:8000
```

## Your first run

A synthetic movie of growing, dividing rods, with ground truth, through the
whole pipeline:

```bash
bttf demo
```

It prints segmentation and tracking scores and writes the results to
`bttf_demo/`. On your own movie:

```bash
bttf info movie.czi             # shape, voxel size, channels
bttf init-config config.yaml    # commented template; set input.path
bttf run config.yaml
```

The same from Python, one step at a time:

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
`bttf.track(masks, imgs, method="trackastra", min_voxels=500)`, ...

## What you get

`bttf run` writes to `output.dir`:

| File | Content |
| --- | --- |
| `cells.csv` | one row per cell and frame: position (um), size, length, width, orientation, shape class, intensity, speed, growth rate, cluster, exit |
| `tracks.csv` | one row per track: generation, cell cycle, birth / division size, doubling time, motility |
| `lineage.csv` | track id, first / last frame, mother |
| `per_frame.csv` | cells inside / outside the colony, exits, speeds |
| `suspects.csv` | places to check by eye, worst first |
| `repairs.csv` | what `repair` changed in the masks (if set) |
| `masks.tif` | per-frame segmentation (ImageJ hyperstack) |
| `tracked.tif` | masks relabelled by track id |
| `tracks.xml` | TrackMate file (Fiji > Plugins > TrackMate) |
| `ctc/` | Cell Tracking Challenge result folder |
| `config_used.json` | the full configuration, defaults included |

Open them in napari with `bttf view config.yaml`, or plot them
with `bactothefuture.viz.plots` (see [Visualisation](guide/visualisation.md)).
