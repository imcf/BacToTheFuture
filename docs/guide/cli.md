# Command line

Installing the package adds the `bttf` command (also available as
`bactothefuture`).

```bash
bttf init-config config.yaml    # commented template (--force overwrites)
bttf run config.yaml            # full pipeline
bttf run config.yaml -o out/    # ... with another output folder
bttf demo [folder]              # synthetic movie, prints scores
bttf info movie.czi             # shape, voxel size, channels
bttf download-bcm3d [models]    # BCM3D 2.0 trained models
bttf --version
```

| Command | Does |
| --- | --- |
| `run CONFIG [-o DIR]` | run the [pipeline](pipeline.md) from a YAML / JSON file |
| `init-config [PATH] [--force]` | write the commented configuration template (default `config.yaml`) |
| `demo [OUTPUT]` | run the pipeline on a synthetic movie with ground truth and print segmentation / tracking scores (default `bttf_demo/`) |
| `info PATH` | print the TCZYX shape, voxel size (um) and channel names of an image file |
| `download-bcm3d [PATH]` | download the BCM3D 2.0 models (default `models/`) |

Progress messages are printed unless `-q` / `--quiet` is given before the
command: `bttf -q run config.yaml`.

With pixi, from a clone:

```bash
pixi run demo
pixi run -e gpu bcm3d-models
```
