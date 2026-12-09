# Python walk-through

The whole workflow on a synthetic 3D movie, step by step, with the core
install only (about 10 s). The movie comes with its true masks and lineage,
so the script ends by scoring itself.

```bash
python examples/quickstart.py
```

```python
--8<-- "examples/quickstart.py"
```

## What each step does

1. `synthetic_movie` draws growing, dividing rods that drift by half a
   voxel per frame, and returns the ground truth with them.
2. `segment_stack` applies the distance watershed to every normalised
   frame; `filter_by_size` drops debris below 0.3 um^3.
3. `track(method="lap")` links cells frame to frame on the CPU, detects
   divisions by volume conservation and bridges one missing frame.
4. `track_table` measures every cell in every frame; `classify_shape`,
   `cell_cycles` and `track_motility` turn the table into biology.
5. `seg_scores_stack` and `division_scores` compare with the truth.
6. `export_trackmate` and `write_ctc` write files for Fiji / TrackMate and
   the Cell Tracking Challenge tools.

Replace step 1 with `bttf.load_image("movie.czi")` and the voxel size from
its metadata to run it on your data.
