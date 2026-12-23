# Pipeline and configuration

One YAML (or JSON) file describes the whole chain: load, preprocess,
segment, register, track, clean, analyse, export. Run it with

```bash
bttf run config.yaml
bttf run config.yaml -o results/   # override output.dir
```

or from Python:

```python
import bactothefuture as bttf

p = bttf.run("config.yaml")        # everything
p.cells.head()                     # results are attributes

p = bttf.Pipeline("config.yaml")   # or step by step
p.load(); p.segment(); p.register(); p.track(); p.analyse(); p.export()
```

A configuration may also be a Python `dict` with the same keys.

## The configuration

Every key is optional; a missing key uses the default shown below. Write
this commented template next to your data with
`bttf init-config config.yaml`:

```yaml
--8<-- "src/bactothefuture/config_template.yaml"
```

`segment.params` and `track.params` go to the chosen method: see
[Segmentation](segmentation.md), [Tracking](tracking.md) and the
[API reference](../api/segment.md) for what each method accepts.

## Steps and caching

| Step | Does | Cached as |
| --- | --- | --- |
| `load` | read the movie, crop, select frames, preprocess, normalise | `imgs.tif`, `voxel.npy` |
| `segment` | segment every frame, size filter, clean-up | `masks.tif` |
| `register` | remove stage drift by whole-image phase correlation (if `register.enabled`) | `shifts.npy` |
| `repair` | fix masks with the frames before and after (if `repair` is set) | `masks.tif`, `repairs.csv` |
| `track` | link cells, divisions, gap closing, `clean` | `lineage.csv`, `tracked.tif` |
| `analyse` | measurements, growth, motility, poles, clusters, exits, suspects, biofilm | — |
| `export` | CSV tables, TIFFs, TrackMate XML, CTC folder | — |

With `output.cache: true` (the default) each step's results go to
`<output.dir>/cache/<step>_<hash>`, where the hash covers every setting the
step depends on, including the steps before it. Running again with the
same settings loads the results instead of recomputing them; change one
setting and only that step and the ones after it run again. Each cache
folder holds a `params.json` naming its settings. Delete `cache/` to start
from scratch.

!!! tip "Start small"
    Set `input.frames: [0, 5]` and a `crop` to tune settings in seconds,
    then remove them for the full run: the cache of the steps you did not
    change is reused.

## Outputs

See [What you get](../getting_started.md#what-you-get) for the files, and
`config_used.json` in the output folder for the exact settings of a run.
