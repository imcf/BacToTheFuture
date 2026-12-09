# Performance, GPUs, Windows

## Where the time goes

| Step | Runs on |
| --- | --- |
| Omnipose, Cellpose, StarDist, BCM3D, Trackastra networks | GPU (CPU fallback) |
| Measurements, clusters, colony outlines, escape table, optical flow | all CPU cores, one frame per process |
| Shifting frames (`apply_drift`) | all CPU cores, threads |
| Trackastra feature extraction | all CPU cores |
| LAP tracking, growth, motility tables | one core (fast) |

Per-frame steps start one worker process per CPU core and log their
progress (`bttf.enable_logging()`, on by default in the `bttf` command).
`Pipeline.run` also numbers its steps. The per-frame log lines of
Omnipose and Trackastra are hidden (`bttf.quiet_others`), so the
output stays short:

```text
bttf: [step 2/6] Segment (3 s so far)
bttf: omnipose: frame 3/40 (69 objects), 5.3 s each, ~3.3 min left
bttf: optical flow: frame pair 40/99, 0.4 s each, ~24 s left
```

The same helpers work in your own scripts and notebooks:

```python
import bactothefuture as bttf

bttf.enable_logging()
step = bttf.Steps(["Segment", "Track"])
step("Segment")
progress = bttf.Progress("my segmentation", len(frames))
for frame in frames:
    ...
    progress(f"{n} cells")
```

## Limiting CPUs and memory

Each worker holds about one frame. On a large machine with big frames,
limit the number of workers with the `BTTF_N_JOBS` environment variable:

=== "Windows (PowerShell)"

    ```powershell
    $env:BTTF_N_JOBS = 16
    ```

=== "Linux / macOS"

    ```bash
    export BTTF_N_JOBS=16
    ```

`BTTF_N_JOBS=1` runs everything in the calling process (easiest to
debug). `flow_cell_speeds(..., n_jobs=4)` sets it for one call.

## GPUs

- Free GPU memory between steps: the pipeline and `track_trackastra` call
  `torch.cuda.empty_cache()` before tracking.
- **Windows watchdog**: a GPU that also drives a display is reset when one
  CUDA kernel runs longer than about 2 s ("CUDA error: the launch timed
  out"). Keep Trackastra's `batch_size` at 1; run Omnipose's mask
  reconstruction on the CPU (`masks_device="cpu"`) for large volumes, the
  network stays on the GPU. Trackastra falls back to the CPU by itself.
- Optical flow is CPU-only; it uses a closed-form solver about 2.5× faster
  than scikit-image's and gives the same result.

## Windows

- Worker processes start fresh on Windows (no `fork`): each loads numpy,
  scipy and pandas, about 150 MB, and the first step takes a second or two
  longer. Windows allows at most 61 worker processes; more CPUs are
  capped.
- NumPy (MKL) and PyTorch each ship an OpenMP runtime. In a notebook that
  uses both, set `os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"` before
  importing either.

## Caching

Long runs are interrupted. The [pipeline](pipeline.md) caches every step
under a folder named after its settings, so a rerun only computes what is
missing or changed. `bttf.cache_dir` gives the same in your own scripts.
