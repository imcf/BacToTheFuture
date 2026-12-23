"""Check every tracker on the same masks and score it against ground truth.

All trackers link the same masks, so only the linking is compared;
traccuracy scores each result against Cell Tracking Challenge ground
truth: TRA, link accuracy (LNK), wrong / missed links, division F1.

| tracker | what runs |
| --- | --- |
| `lap` | LAP with the pipeline defaults (3 um steps, 1-frame gaps) |
| `lap_auto` | LAP, steps up to 1.5 median cell lengths |
| `joint` | links and divisions chosen together |
| `btrack` | btrack, for fast gliding cells |
| `trackastra` | Trackastra, pretrained model |
| `ultrack` | Ultrack on maps made from the masks |
| `tabulatrack` | TabulaTrack, synthetic context made from the stack |
| `tabulatrack_bank` | TabulaTrack, generic CTC context bank |

DeLTA is left out: it segments 2D phase contrast by itself, so it cannot
link the same masks. Backends that are not installed are skipped; no
single environment has them all (`pixi run -e gpu` has Trackastra and
Ultrack, `pixi run -e tabulatrack` has Trackastra and TabulaTrack).

Your annotated crop::

    pixi run -e tabulatrack python examples/benchmark_tracking.py \
        --images crop_imgs.tif --masks crop_masks.tif --gt crop_GT/TRA \
        --voxel 0.1 0.1 0.1

`--gt` is a CTC folder (`man_trackNNN.tif` or `maskNNN.tif` frames and
`man_track.txt`), e.g. tracks corrected in napari and saved with
`bttf.write_ctc(tracked, lineage, folder, "man_track.txt")`; `--masks`
are the masks to link (e.g. your BCM3D segmentation of the crop).

Without `--images`, synthetic 3D movies with ground truth are used
(`--scenarios easy hard colony biofilm biofilm_fast`; the masks are the
true labels with shuffled ids). The biofilms come from
`simulate_biofilm.py`, next to this file. They check that every tracker
runs and give a first comparison, not a verdict on real data.
"""

from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

import bactothefuture as bttf
from bactothefuture.evaluate import track_scores

from simulate_biofilm import biofilm

TRACKERS = ("lap", "lap_auto", "joint", "trackastra", "ultrack",
            "tabulatrack", "tabulatrack_bank", "btrack")

# synthetic movies: 0.1 um voxels, rods ~0.9 um wide
SCENARIOS = {
    "easy": dict(jitter=2.0),  # random motion ~0.2 um per frame
    "hard": dict(jitter=4.0),  # ~ a cell radius per frame
    # touching cells of all ages that push each other and vary in brightness
    "colony": dict(jitter=1.5, phase="random", push=True, spacing=11.0,
                   brightness=0.3),
}
# E. coli biofilms, one frame every 10 min, from another simulator than the
# one behind TabulaTrack's examples; `n_t` is the most frames that fit
BIOFILMS = {
    "biofilm": dict(doubling_min=45.0, n=36, n_t=10),
    "biofilm_fast": dict(doubling_min=25.0, n=26, n_t=8),
}
VOXEL_SYNTH = 0.1


def shuffled(labs: np.ndarray, seed: int = 0) -> np.ndarray:
    """Give every frame random ids, as a segmentation would.

    Parameters
    ----------
    labs : np.ndarray
        T(Z)YX labels by track id.
    seed : int, optional
        Random seed (default 0).

    Returns
    -------
    np.ndarray
        Same objects, ids shuffled per frame.
    """
    rng = np.random.default_rng(seed)
    out = np.zeros_like(labs)
    for t, f in enumerate(labs):
        ids = np.unique(f[f > 0])
        lut = np.zeros(int(f.max()) + 1, labs.dtype)
        lut[ids] = rng.permutation(len(ids)) + 1
        out[t] = lut[f]
    return out


def tracker_args(name: str, masks: np.ndarray, voxel, device: str):
    """Return `(method, params)` of a tracker for `bttf.track`.

    Parameters
    ----------
    name : str
        One of `TRACKERS`.
    masks : np.ndarray
        Masks to link (for the LAP step estimate).
    voxel : float or tuple
        Voxel size in um.
    device : str
        Torch device of the GPU trackers.

    Returns
    -------
    tuple
        Method name and its options.
    """
    if name == "lap":
        return "lap", dict(max_step_um=3.0, max_gap=1)
    if name == "lap_auto":
        first = next(f for f in masks if f.any())
        length = float(np.median(bttf.measure(first, voxel).length_um))
        return "lap", dict(max_step_um=1.5 * length, max_gap=1)
    if name == "trackastra":
        return "trackastra", dict(device=device)
    if name in ("joint", "ultrack", "btrack"):
        return name, {}
    if name == "tabulatrack":
        return "tabulatrack", dict(device=device)
    if name == "tabulatrack_bank":
        return "tabulatrack", dict(device=device, context="bank")
    raise ValueError(f"unknown tracker {name!r}")


def datasets(a):
    """Yield `(name, imgs, masks, gt_masks, gt_lineage, voxel)`.

    Parameters
    ----------
    a : argparse.Namespace
        Command-line arguments.

    Yields
    ------
    tuple
        One dataset at a time.
    """
    if a.images:
        voxel = a.voxel[0] if len(a.voxel) == 1 else tuple(a.voxel)
        gt_masks, gt_lin = bttf.read_ctc(a.gt)
        yield (Path(a.images).stem, tifffile.imread(a.images),
               tifffile.imread(a.masks).astype(np.int32), gt_masks, gt_lin,
               voxel)
        return
    for sc in a.scenarios:
        for seed in range(a.n_movies):
            if sc in BIOFILMS:
                p = dict(BIOFILMS[sc])
                p["n_t"] = min(p["n_t"], a.frames)
                imgs, labs, lin = biofilm(seed=100 + seed, **p)
            else:
                imgs, labs, lin = bttf.synthetic_movie(
                    n_t=a.frames, shape=(32, 96, 96), n=12, growth=0.12,
                    drift=(0.0, 1.0, 0.5), seed=100 + seed,
                    **SCENARIOS[sc])
            yield (f"{sc}_{seed}", imgs, shuffled(labs, seed), labs, lin,
                   VOXEL_SYNTH)


def main():
    ap = argparse.ArgumentParser(
        description="Check every tracker against ground truth.")
    ap.add_argument("--images", help="T(Z)YX images (TIFF)")
    ap.add_argument("--masks", help="T(Z)YX labels to link (TIFF)")
    ap.add_argument("--gt", help="CTC ground-truth folder")
    ap.add_argument("--voxel", type=float, nargs="+", default=[0.1],
                    help="voxel size in um: one value or z y x")
    ap.add_argument("--trackers", nargs="+", default=list(TRACKERS),
                    choices=TRACKERS)
    scenarios = [*SCENARIOS, *BIOFILMS]
    ap.add_argument("--scenarios", nargs="+", default=scenarios,
                    choices=scenarios, help="synthetic data only")
    ap.add_argument("--n-movies", type=int, default=2,
                    help="synthetic movies per scenario")
    ap.add_argument("--frames", type=int, default=12,
                    help="frames per synthetic movie (at most 10 for "
                    "biofilm, 8 for biofilm_fast)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="benchmark_tracking",
                    help="output folder (scores.csv, CTC files)")
    a = ap.parse_args()
    if a.images and not (a.masks and a.gt):
        ap.error("--images needs --masks and --gt")

    out = Path(a.out)
    rows, skipped = [], {}
    for name, imgs, masks, gt_masks, gt_lin, voxel in datasets(a):
        for tr in a.trackers:
            if tr in skipped:
                continue
            method, params = tracker_args(tr, masks, voxel, a.device)
            row = dict(data=name, tracker=tr)
            t0 = time.perf_counter()
            try:
                lin, tracked = bttf.track(masks, imgs, method, voxel,
                                          **params)
                row["seconds"] = round(time.perf_counter() - t0, 1)
                problems = bttf.validate_lineage(lin, tracked)
                row["lineage_problems"] = len(problems)
                row.update(track_scores(gt_masks, gt_lin, tracked, lin,
                                        work_dir=out / "ctc" / name / tr))
            except ImportError as e:  # backend not in this environment
                skipped[tr] = str(e)
                print(f"skip {tr}: {e}")
                continue
            except Exception as e:  # keep going, report the failure
                traceback.print_exc()
                row["error"] = repr(e)[:200]
            rows.append(row)
            shown = {k: (round(v, 3) if isinstance(v, float) else v)
                     for k, v in row.items()
                     if k in ("seconds", "TRA", "LNK", "Division F1",
                              "error")}
            print(name, tr, shown, flush=True)

    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "scores.csv", index=False)
    cols = [c for c in ("TRA", "LNK", "fp_edges", "fn_edges",
                        "Division F1", "lineage_problems", "seconds")
            if c in df]
    group = df.data.str.rsplit("_", n=1).str[0] if not a.images else df.data
    print("\nMean per tracker" + ("" if a.images else " and scenario") + ":")
    print(df.groupby([group, "tracker"], sort=False)[cols]
          .mean(numeric_only=True).round(3).to_string())
    if "error" in df and df.error.notna().any():
        print("\nFailures:")
        print(df[df.error.notna()][["data", "tracker", "error"]]
              .to_string(index=False))
    for tr, why in skipped.items():
        print(f"skipped {tr}: {why}")
    print(f"\nscores: {out / 'scores.csv'}")


if __name__ == "__main__":
    main()
