# Command line

Installing the package adds the `bttf` command (also available as
`bactothefuture`).

```bash
bttf init-config config.yaml               # commented template (--force)
bttf run config.yaml                       # full pipeline
bttf run config.yaml -i movie.czi -o out/  # override input / output
bttf run config.yaml --scene all -o out/   # every scene in a file
bttf batch config.yaml *.tif -o out/       # many movies + batch_summary.csv
bttf demo [folder]                         # synthetic movie, prints scores
bttf info movie.czi                        # shape, voxel size, channels
bttf view out/                             # open results in napari
bttf score gt/ pred/                       # score masks / lineages vs GT
bttf export-crops img.tif m.tif crops/ --crop a=0:5,0:64,0:64
bttf download-bcm3d [models]               # BCM3D 2.0 trained models
bttf --version
```

| Command | Does |
| --- | --- |
| `run CONFIG [-o DIR] [-i PATH] [--scene SCENE]` | run the [pipeline](pipeline.md) from a YAML / JSON file (`--scene all` runs every scene and writes `batch_summary.csv`) |
| `batch CONFIG INPUTS... [-o DIR] [--all-scenes]` | run a config over multiple files (and optionally all scenes), writing one subfolder per run plus `batch_summary.csv` |
| `init-config [PATH] [--force]` | write the commented configuration template (default `config.yaml`) |
| `demo [OUTPUT]` | run the pipeline on a synthetic movie with ground truth and print segmentation / tracking scores (default `bttf_demo/`) |
| `info PATH` | print the TCZYX shape, voxel size (um), channel names and scenes of an image file |
| `view DIR [--min-track-len N] [--no-browser]` | open a pipeline output folder in napari with the track browser |
| `score GT PRED [--iou-thr 0.5] [--json]` | score predicted TIFFs, CTC folders or pipeline outputs against ground truth |
| `export-crops IMGS MASKS OUT --crop NAME=SLICE` | save image and label crops to correct by hand |
| `download-bcm3d [PATH]` | download the BCM3D 2.0 models (default `models/`) |

Progress messages are printed unless `-q` / `--quiet` is given before the
command: `bttf -q run config.yaml`.

With pixi, from a clone:

```bash
pixi run demo
pixi run -e gpu bcm3d-models
```
