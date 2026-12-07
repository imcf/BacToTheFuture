"""Optional deep-learning backends (skipped when not installed).

Run in the GPU environment: ``pixi run -e gpu test-all``.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest

import bactothefuture as b

MODELS = Path(__file__).parents[1] / "models"
pytestmark = pytest.mark.slow


def test_bcm3d_torch_matches_tf():
    """PyTorch port of the BCM3D net matches CSBDeep/TensorFlow."""
    pytest.importorskip("torch")
    pytest.importorskip("csbdeep")
    if not (MODELS / "bcm3d_ecoli" / "weights_best.h5").exists():
        pytest.skip("run `bttf download-bcm3d models` first")
    from bactothefuture.segment.bcm3d import bcm3d_predict, load_bcm3d

    img = b.normalize(b.synthetic_rods(shape=(30, 70, 66), n=10)[0])
    ref = bcm3d_predict(load_bcm3d(MODELS, device="tf"), img,
                        n_tiles=(1, 1, 1, 1))
    out = bcm3d_predict(load_bcm3d(MODELS, device="cpu"), img,
                        tile=32, margin=32)  # tiled, odd sizes
    err = np.abs(out - ref).max() / (ref.max() - ref.min())
    assert err < 1e-3, err


def test_trackastra_cpu_fallback():
    """A GPU failure (e.g. Windows launch timeout) falls back to CPU."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("trackastra")
    from trackastra.model import Trackastra

    from bactothefuture.track.trackastra import track_trackastra

    img, m = b.synthetic_rods(shape=(24, 48, 48), n=8)[:2]
    imgs = np.stack([np.roll(img, i, 2) for i in range(3)])
    masks = np.stack([np.roll(m, i, 2) for i in range(3)])
    ref = track_trackastra(imgs, masks, device="cpu")[1]
    orig = Trackastra.track

    def flaky(self, *a, **k):
        if not str(self.device).startswith("cpu"):
            raise torch.AcceleratorError("CUDA error: the launch timed out")
        return orig(self, *a, **k)

    Trackastra.track = flaky
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            out = track_trackastra(imgs, masks, device="cuda")[1]
    finally:
        Trackastra.track = orig
    if torch.cuda.is_available():
        assert any("rerunning on CPU" in str(x.message) for x in w)
    assert np.array_equal(out, ref)


def test_trackastra_lineage_divisions():
    pytest.importorskip("trackastra")
    imgs, labs, lin = b.synthetic_movie(n_t=10, shape=(160, 160), n=4,
                                        growth=0.2, jitter=0.3, seed=0)
    pred, tr = b.track(labs.astype(np.int32), imgs, "trackastra",
                       device="cpu")
    assert b.validate_lineage(pred, tr) == []
    assert b.division_scores(lin, pred, labs, tr)["recall"] >= 0.5


def test_delta_segment_and_track():
    """DeLTA (2D phase contrast): masks, lineage with mothers."""
    pytest.importorskip("delta")
    imgs, labs, lin = b.synthetic_movie(n_t=10, shape=(512, 512), n=9,
                                        growth=0.2, jitter=0.3, seed=0)
    phase = 1 - imgs  # dark cells on a bright background
    seg = b.get_segmenter("delta", presets="2D")
    # frame 0's newborn synthetic rods are below the size DeLTA was
    # trained on; from frame 3 on every cell is found
    m = seg(phase[3])
    n_gt = len(np.unique(labs[3])) - 1
    assert m.shape == phase[3].shape and m.max() >= n_gt - 1
    pred, tr = b.track(None, phase, "delta")
    assert tr.shape == labs.shape
    assert b.validate_lineage(pred, tr) == []
    d = b.division_scores(lin, pred, labs, tr)
    assert d["recall"] >= 0.8, d


def test_trackastra_min_voxels():
    pytest.importorskip("trackastra")
    _, labs, _ = b.synthetic_movie(n_t=4, shape=(24, 64, 64), n=4)
    labs = labs.astype(np.int32)
    labs[:, 0, 0, 0] = 999  # one-voxel debris in every frame
    imgs = (labs > 0).astype(np.float32)
    lin, tr = b.track(labs, imgs, "trackastra", device="cpu",
                      min_voxels=50)
    assert (tr[:, 0, 0, 0] == 0).all()  # debris dropped before tracking
    assert labs.max() == 999  # input untouched


@pytest.mark.parametrize("method", ["omnipose", "cellpose"])
def test_dl_segmenters_2d(method):
    pytest.importorskip("cellpose_omni" if method == "omnipose"
                        else "cellpose")
    img, gt = b.synthetic_cells((128, 128), n=6, seed=2)
    seg = b.get_segmenter(method, gpu=False)
    lab = seg(img)
    assert lab.shape == img.shape and lab.max() > 0


def test_trackastra_max_distance_keeps_cells():
    # cells moving 3 voxels / frame: max_distance=1 allows no link, but
    # every cell must still be in the output (as one-frame tracks)
    pytest.importorskip("trackastra")
    from bactothefuture.track.trackastra import track_trackastra

    img, m = b.synthetic_rods(shape=(40, 80, 80), n=12)[:2]
    imgs = np.stack([np.roll(img, 3 * i, 2) for i in range(3)])
    masks = np.stack([np.roll(m, 3 * i, 2) for i in range(3)])
    n = len(np.unique(m)) - 1
    lin, tr = track_trackastra(imgs, masks, device="cpu", max_distance=10)
    assert len(lin) == n  # linked over all 3 frames
    lin, tr = track_trackastra(imgs, masks, device="cpu", max_distance=1)
    assert len(lin) == 3 * n and (lin.t1 == lin.t2).all()
    assert all(np.array_equal(tr[t] > 0, masks[t] > 0) for t in range(3))
