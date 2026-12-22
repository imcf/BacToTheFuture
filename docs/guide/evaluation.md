# Evaluation

Know how good a segmentation or tracking is before trusting its numbers,
and check every change of settings against the same reference.

## Hand-corrected crops

1. Export small crops of images and predicted masks:

    ```python
    import bactothefuture as bttf

    crops = {"early": (slice(0, 6), slice(10, 74), slice(100, 164),
                       slice(100, 164))}                    # (t, z, y, x)
    bttf.export_crops(imgs, tracked, crops, "gt/")
    ```

2. Correct `gt/early_labels.tif` by hand (napari, Fiji) and save it as
   `gt/early_gt.tif`.
3. Score any prediction against it after each change:

    ```python
    scores = bttf.seg_scores_stack(gt, masks[crops["early"]])
    ```

## Scores

| Function | Measures |
| --- | --- |
| `seg_scores`, `seg_scores_stack` | precision, recall, F1, mean IoU of matched cells, splits, merges |
| `average_precision` | AP over IoU thresholds (as in StarDist / Cellpose papers) |
| `match_labels` | the matched pairs and their IoU |
| `division_scores` | precision, recall, F1 of divisions (time and position tolerant) |
| `track_scores` | Cell Tracking Challenge TRA, DET, LNK and division F1 (needs the `eval` extra) |

## Synthetic ground truth

`synthetic_movie` builds growing, dividing, drifting cells with their true
masks and lineage, for quick regression tests:

```python
imgs, truth, true_lineage = bttf.synthetic_movie(n_t=10, n=8, growth=0.2)

# closer to a real colony: cells of all ages that touch, push each other
# and differ in brightness
imgs, truth, true_lineage = bttf.synthetic_movie(
    n_t=10, shape=(48, 160, 160), n=30, phase="random", spacing=11,
    push=True, brightness=0.3)
```

To compare trackers, `examples/benchmark_tracking.py` links the same masks
with each of them and scores the results. Its `biofilm` scenarios come
from `examples/simulate_biofilm.py`: a 3D *E. coli* biofilm imaged every
10 minutes, with cells that push each other, leave and land. That
simulator is separate from `synthetic_movie`, from which the TabulaTrack
examples are made, so it does not favour TabulaTrack:

```bash
python examples/benchmark_tracking.py --scenarios biofilm biofilm_fast
```

`bttf demo` runs the whole pipeline on such a movie and prints the scores.
