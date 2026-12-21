"""Compare trackers on an annotated crop: LAP, Trackastra, TabulaTrack.

Every tracker links the same masks, so only the linking is compared;
traccuracy scores the result against Cell Tracking Challenge ground truth
(TRA, link accuracy LNK, division F1).

Run in the TabulaTrack environment, on your data::

    pixi run -e tabulatrack python examples/benchmark_tabulatrack.py \
        --images crop_imgs.tif --masks crop_masks.tif --gt crop_GT/TRA \
        --voxel 0.1 0.1 0.1 --device cuda

`--gt` is a CTC folder (`man_trackNNN.tif` or `maskNNN.tif` and
`man_track.txt`), e.g. tracks corrected in napari and saved with
`bttf.write_ctc(masks, lineage, folder, "man_track.txt")`. Without
`--images`, a synthetic 3D movie with ground truth is used (a smoke test,
not a benchmark).
"""

import argparse
import time

import numpy as np
import pandas as pd
import tifffile

import bactothefuture as bttf
from bactothefuture.evaluate import track_scores

METHODS = {
    "lap": dict(method="lap", max_step_um=1.5, max_gap=1),
    "trackastra": dict(method="trackastra"),
    "tabulatrack": dict(method="tabulatrack"),  # auto synthetic context
    "tabulatrack_bank": dict(method="tabulatrack", context="bank"),
}


def shuffled(labs: np.ndarray, seed: int = 0) -> np.ndarray:
    """Give every frame random ids, as a segmentation would."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(labs)
    for t, f in enumerate(labs):
        ids = np.unique(f[f > 0])
        lut = np.zeros(int(f.max()) + 1, labs.dtype)
        lut[ids] = rng.permutation(len(ids)) + 1
        out[t] = lut[f]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--images", help="T(Z)YX images (TIFF)")
    ap.add_argument("--masks", help="T(Z)YX labels to link (TIFF)")
    ap.add_argument("--gt", help="CTC ground-truth folder")
    ap.add_argument("--voxel", type=float, nargs="+", default=[0.1],
                    help="voxel size in um, one value or z y x")
    ap.add_argument("--methods", nargs="+", default=list(METHODS),
                    choices=list(METHODS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="benchmark_tracking.csv")
    a = ap.parse_args()

    if a.images:
        imgs = tifffile.imread(a.images)
        masks = tifffile.imread(a.masks).astype(np.int32)
        gt_masks, gt_lin = bttf.read_ctc(a.gt)
    else:
        imgs, gt_masks, gt_lin = bttf.synthetic_movie(
            n_t=10, shape=(32, 96, 96), n=10, jitter=3.0,
            drift=(0, 1, 0.5), growth=0.15, seed=42)
        masks = shuffled(gt_masks)
    voxel = a.voxel[0] if len(a.voxel) == 1 else tuple(a.voxel)

    rows = []
    for name in a.methods:
        params = dict(METHODS[name])
        method = params.pop("method")
        if method in ("trackastra", "tabulatrack"):
            params["device"] = a.device
        t0 = time.perf_counter()
        try:
            lin, tracked = bttf.track(masks, imgs, method, voxel, **params)
        except ImportError as e:  # backend not installed here
            print(f"{name}: skipped ({e})")
            continue
        secs = time.perf_counter() - t0
        s = track_scores(gt_masks, gt_lin, tracked, lin,
                         work_dir=f"ctc_eval/{name}")
        rows.append(dict(method=name, seconds=round(secs, 1), **s))
        print(name, {k: round(v, 3) for k, v in rows[-1].items()
                     if isinstance(v, float)})
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    cols = ["method", "TRA", "LNK", "fp_edges", "fn_edges", "Division F1",
            "seconds"]
    print(df[[c for c in cols if c in df]].to_string(index=False))


if __name__ == "__main__":
    main()
