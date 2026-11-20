"""Quick start: the whole workflow on a synthetic 3D movie, step by step.

Run: python examples/quickstart.py  (core install, ~10 s)
"""

import bactothefuture as bttf
from bactothefuture.segment import segment_watershed

VOXEL = 0.1   # um, isotropic
DT = 300.0    # s between frames

# 1. data: growing, dividing rods (ground truth included)
imgs, truth, true_lineage = bttf.synthetic_movie(
    n_t=10, shape=(24, 96, 96), n=8, growth=0.2, drift=(0, 0.5, 0.5))

# 2. segment every frame, drop debris below 0.3 um^3
min_vox = bttf.um_to_voxels(0.3, VOXEL, 3)
masks = bttf.segment_stack(
    [bttf.normalize(v) for v in imgs],
    lambda v: segment_watershed(v, VOXEL, seed_h_um=0.1),
    postprocess=lambda m: bttf.filter_by_size(m, min_vox))

# 3. track with divisions and gap closing (no GPU needed)
lineage, tracked = bttf.track(masks, method="lap", voxel_um=VOXEL,
                              max_step_um=2.0, max_gap=1)

# 4. measure, grow, move
cells = bttf.track_table(tracked, VOXEL)
cells["shape"] = bttf.classify_shape(cells)
cycles = bttf.cell_cycles(lineage, cells, DT)
motility = bttf.track_motility(cells, DT)

# 5. how good is it?
seg = bttf.evaluate.seg_scores_stack(truth, masks).mean(numeric_only=True)
div = bttf.division_scores(true_lineage, lineage, truth, tracked)
print(f"segmentation F1 {seg.f1:.2f}, division F1 {div['f1']:.2f}")
# complete cycles need a birth and a division inside the movie; here we
# only see one division per founder, so look at growth per track instead
print(cycles[["track_id", "generation", "n_daughters", "birth_size",
              "division_size", "doubling_min"]].round(2).to_string())

# 6. export for Fiji / TrackMate and the Cell Tracking Challenge tools
bttf.export_trackmate(cells, lineage, "quickstart_tracks.xml", DT)
bttf.write_ctc(tracked, lineage, "quickstart_ctc")

# 7. look at it (needs the napari extra)
# from bactothefuture.viz.napari import show
# show(imgs, masks, tracked, cells, lineage, VOXEL)
