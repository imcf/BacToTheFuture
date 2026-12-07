"""BacToTheFuture: segment, track and analyse bacteria over time.

Quick start::

    import bactothefuture as bttf

    imgs, voxel, _ = bttf.load_image("movie.czi")          # TCZYX
    masks = bttf.segment_stack(imgs[:, 0], "watershed", voxel_um=voxel)
    lineage, tracked = bttf.track(masks, method="lap", voxel_um=voxel)
    cells = bttf.track_table(tracked, voxel)
    cycles = bttf.cell_cycles(lineage, cells, dt_s=300)

Or the whole pipeline from a YAML file: ``bttf run config.yaml``.

Where we're going, we don't need ground truth (but :mod:`.evaluate`
helps if you have some).
"""

__version__ = "0.1.0"

from ._utils import (cache_dir, enable_logging, um_to_voxels,  # noqa: E402
                     voxel_volume)
from .cluster import (add_cluster_and_motion, cluster_labels,  # noqa: E402
                      cluster_footprint, cluster_membership,
                      escape_tracks, frame_table,
                      summary_per_frame)
from .evaluate import (average_precision, division_scores,  # noqa: E402
                       export_crops, seg_scores, track_scores)
from .flow import flow_cell_speeds  # noqa: E402
from .growth import (cell_cycles, growth_rates,  # noqa: E402
                     instantaneous_growth, population_growth)
from .io import (export_trackmate, load_image, read_ctc,  # noqa: E402
                 save_tif, write_ctc)
from .labels import (drop_small_labels, fill_holes,  # noqa: E402
                     filter_by_size, merge_fragments, merge_small,
                     relabel, remove_border, split_by_cores)
from .measure import (classify_shape, measure, measure_stack,  # noqa: E402
                      track_table)
from .motion import add_motion, fit_msd, msd, track_motility  # noqa: E402
from .pipeline import Pipeline, load_config, run  # noqa: E402
from .preprocess import (apply_norm, norm_limits, normalize,  # noqa: E402
                         preprocess, to_isotropic)
from .registration import (apply_drift, cluster_drift,  # noqa: E402
                           estimate_drift)
from .segment import get_segmenter, segment, segment_stack  # noqa: E402
from .synthetic import (synthetic_cells, synthetic_movie,  # noqa: E402
                        synthetic_rods)
from .track import (add_generations, clean_tracks,  # noqa: E402
                    lineage_from_masks, split_at_divisions, track,
                    track_lap, validate_lineage)

__all__ = [
    "__version__", "Pipeline", "run", "load_config",
    "load_image", "save_tif", "write_ctc", "read_ctc", "export_trackmate",
    "to_isotropic", "normalize", "norm_limits", "apply_norm", "preprocess",
    "estimate_drift", "cluster_drift", "apply_drift",
    "segment", "segment_stack", "get_segmenter",
    "filter_by_size", "drop_small_labels", "merge_fragments", "merge_small",
    "split_by_cores",
    "fill_holes",
    "remove_border", "relabel", "um_to_voxels", "voxel_volume",
    "track", "track_lap", "clean_tracks", "lineage_from_masks",
    "validate_lineage", "split_at_divisions", "add_generations",
    "measure", "measure_stack", "track_table", "classify_shape",
    "growth_rates", "instantaneous_growth", "cell_cycles",
    "population_growth",
    "add_motion", "msd", "fit_msd", "track_motility",
    "cluster_labels", "cluster_membership", "cluster_footprint",
    "add_cluster_and_motion",
    "summary_per_frame", "frame_table", "escape_tracks",
    "flow_cell_speeds",
    "seg_scores", "average_precision", "division_scores", "track_scores",
    "export_crops",
    "synthetic_cells", "synthetic_rods", "synthetic_movie",
    "cache_dir", "enable_logging",
]
