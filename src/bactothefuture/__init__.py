"""BacToTheFuture: segment, track and analyse bacteria over time.

Load a movie, segment the cells, track and link them through divisions,
then measure shape, growth, motion and colony structure. Every step is
a plain function on numpy arrays and pandas tables, and the whole
pipeline can be run from a YAML file.

Quick start:

```python
import bactothefuture as bttf

imgs, voxel, _ = bttf.load_image("movie.czi")          # TCZYX
masks = bttf.segment_stack(imgs[:, 0], "watershed", voxel_um=voxel)
lineage, tracked = bttf.track(masks, method="lap", voxel_um=voxel)
cells = bttf.track_table(tracked, voxel)
cycles = bttf.cell_cycles(lineage, cells, dt_s=300)
```

Or the whole pipeline from a YAML file: `bttf run config.yaml`.

Where we're going, we don't need ground truth (but
`bactothefuture.evaluate` helps if you have some).

Contents:

| Module | Purpose |
| --- | --- |
| `io` | Read and write images, CTC and TrackMate files. |
| `preprocess` | Denoise, normalise, background and depth correction. |
| `registration` | Drift estimation and correction. |
| `segment` | Segmentation methods and the stack driver. |
| `repair` | Correct masks with the frames before and after. |
| `suspects` | List the places to check by eye. |
| `labels` | Size filters, borders, holes, merge and split. |
| `track` | Tracking, lineages and division handling. |
| `measure` | Per-cell shape and intensity tables. |
| `growth` | Growth rates and cell cycles. |
| `poles` | Old and new poles of rods, and their age. |
| `maps` | Biofilm architecture: depth, density, order, over time. |
| `motion` | Mean squared displacement and motility. |
| `cluster` | Colony (cluster) membership and escape tracks. |
| `flow` | Cell speeds from optical flow, without tracking. |
| `evaluate` | Scores against ground truth. |
| `synthetic` | Synthetic cells and movies with ground truth. |
| `pipeline` | `Pipeline`, `run` and `load_config` for YAML runs. |
"""

__version__ = "0.3.0"

from ._utils import (Progress, Steps, cache_dir,  # noqa: E402
                     enable_logging, quiet_others, um_to_voxels,
                     voxel_volume)
from .cluster import (add_cluster_and_motion, cluster_labels,  # noqa: E402
                      cluster_footprint, cluster_membership,
                      escape_tracks, frame_table,
                      summary_per_frame)
from .evaluate import (average_precision, division_scores,  # noqa: E402
                       export_crops, seg_scores, seg_scores_stack,
                       track_scores)
from .flow import flow_cell_speeds  # noqa: E402
from .growth import (cell_cycles, growth_rates,  # noqa: E402
                     instantaneous_growth, population_growth)
from .io import (export_trackmate, load_image, read_ctc,  # noqa: E402
                 save_tif, tracks_to_napari, write_ctc)
from .labels import (drop_small_labels, fill_holes,  # noqa: E402
                     filter_by_size, merge_fragments, merge_small,
                     relabel, remove_border, split_by_cores)
from .measure import (classify_shape, measure, measure_stack,  # noqa: E402
                      track_table)
from .motion import add_motion, fit_msd, msd, track_motility  # noqa: E402
from .maps import (add_architecture, biofilm_map,  # noqa: E402
                   biofilm_shape, plot_map)
from .poles import cell_poles, track_poles  # noqa: E402
from .pipeline import Pipeline, load_config, run  # noqa: E402
from .preprocess import (apply_norm, norm_limits, normalize,  # noqa: E402
                         preprocess, to_isotropic)
from .registration import (apply_drift, cluster_drift,  # noqa: E402
                           estimate_drift)
from .repair import repair_masks  # noqa: E402
from .segment import get_segmenter, segment, segment_stack  # noqa: E402
from .track.finetune import (  # noqa: E402
    finetune_on_stack, finetune_trackastra)
from .segment.training import (  # noqa: E402
    estimate_blur, train_bcm3d, train_on_masks, train_on_stack)
from .suspects import find_suspects  # noqa: E402
from .synthetic import (synthetic_cells, synthetic_from_stack,  # noqa: E402
                        synthetic_movie, synthetic_params, synthetic_rods)
# `bttf.track` is the tracking function, which hides the `track`
# subpackage: its helpers are all exported here as `bttf.<name>`
from .track import (add_generations, ancestors, children,  # noqa: E402
                    clean_tracks, cut_track, descendants, filter_tracks,
                    join_tracks, lineage_from_masks, load_examples,
                    refresh_lineage, save_examples, set_division,
                    split_at_divisions, to_networkx, track, track_lap,
                    validate_lineage)

__all__ = [
    "__version__", "Pipeline", "run", "load_config",
    "load_image", "save_tif", "write_ctc", "read_ctc", "export_trackmate",
    "tracks_to_napari",
    "to_isotropic", "normalize", "norm_limits", "apply_norm", "preprocess",
    "estimate_drift", "cluster_drift", "apply_drift",
    "segment", "segment_stack", "get_segmenter",
    "train_on_stack", "train_on_masks", "train_bcm3d", "estimate_blur",
    "finetune_on_stack", "finetune_trackastra",
    "filter_by_size", "drop_small_labels", "merge_fragments", "merge_small",
    "split_by_cores",
    "fill_holes",
    "remove_border", "relabel", "um_to_voxels", "voxel_volume",
    "track", "track_lap", "clean_tracks", "lineage_from_masks",
    "validate_lineage", "split_at_divisions", "add_generations",
    "children", "ancestors", "descendants", "to_networkx", "filter_tracks",
    "join_tracks", "set_division", "cut_track", "refresh_lineage",
    "save_examples", "load_examples",
    "measure", "measure_stack", "track_table", "classify_shape",
    "growth_rates", "instantaneous_growth", "cell_cycles",
    "population_growth",
    "add_motion", "msd", "fit_msd", "track_motility",
    "repair_masks", "find_suspects",
    "cell_poles", "track_poles",
    "add_architecture", "biofilm_map", "biofilm_shape", "plot_map",
    "cluster_labels", "cluster_membership", "cluster_footprint",
    "add_cluster_and_motion",
    "summary_per_frame", "frame_table", "escape_tracks",
    "flow_cell_speeds",
    "seg_scores", "seg_scores_stack", "average_precision",
    "division_scores", "track_scores",
    "export_crops",
    "synthetic_cells", "synthetic_rods", "synthetic_movie",
    "synthetic_params", "synthetic_from_stack",
    "cache_dir", "enable_logging", "Progress", "Steps", "quiet_others",
]
