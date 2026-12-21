"""TabulaTrack backend (skipped when not installed).

Run in its environment: ``pixi run -e tabulatrack test-tabulatrack``.
The CatBoost scorer keeps the tests free of model downloads and GPUs.
"""

import numpy as np
import pytest

import bactothefuture as b

pytestmark = pytest.mark.slow
pytest.importorskip("tabulatrack")
pytest.importorskip("catboost")


def shuffled(labs: np.ndarray, seed: int = 0) -> np.ndarray:
    """Relabel every frame with random ids: the tracker must link."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(labs)
    for t, f in enumerate(labs):
        ids = np.unique(f[f > 0])
        lut = np.zeros(int(f.max()) + 1, labs.dtype)
        lut[ids] = rng.permutation(len(ids)) + 1
        out[t] = lut[f]
    return out


def test_tabulatrack_auto_context(tmp_path, caplog):
    """Auto context: tracks a synthetic movie, then reuses the cache."""
    imgs, labs, lin = b.synthetic_movie(n_t=6, shape=(24, 72, 72), n=6,
                                        jitter=1.5, growth=0.2, seed=4)
    seg = shuffled(labs)
    kw = dict(method="tabulatrack", voxel_um=0.1, model="catboost",
              device="cpu", n_synthetic=1, cache=tmp_path / "cache",
              n_draws=1)
    lineage, tracked = b.track(seg, imgs, **kw)
    assert tracked.shape == labs.shape and tracked.dtype == np.int32
    assert lineage.columns.tolist() == ["label", "t1", "t2", "parent"]
    assert not b.validate_lineage(lineage, tracked)
    # most cells end up in tracks spanning several frames
    assert (lineage.t2 - lineage.t1).mean() >= 1
    with caplog.at_level("INFO", logger="bactothefuture"):
        b.track(seg, imgs, **kw)
    assert "reusing" in caplog.text


def test_tabulatrack_needs_images():
    labs = b.synthetic_movie(n_t=2, shape=(32, 32), n=1)[1]
    with pytest.raises(ValueError, match="images"):
        b.track(labs, method="tabulatrack")


def test_pipeline_segment_synthetic(tmp_path):
    """The pipeline segments the synthetic context like the real stack."""
    cfg = {"track": {"method": "tabulatrack",
                     "params": {"segment_synthetic": True,
                                "n_synthetic": 1, "device": "cpu",
                                "model": "catboost", "n_draws": 1}},
           "output": {"dir": str(tmp_path / "out"), "trackmate": False}}
    p = b.Pipeline(cfg)
    p.segment().track()
    assert len(p.lineage) > 0
    assert list((tmp_path / "out" / "cache").glob("tabulatrack_context_*"))
