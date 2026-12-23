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


def test_auto_context_examples(tmp_path):
    """Examples hold divisions and span the duration of the stack."""
    from bactothefuture.track.tabulatrack import _edge_data, auto_context

    imgs, labs, _ = b.synthetic_movie(n_t=30, shape=(160, 160), n=4,
                                      growth=0.03, jitter=1.0,
                                      spacing=25.0, seed=1)
    seen = []

    def segmenter(stack):
        seen.append(stack)
        return (stack > stack.mean()).astype(np.int32)

    paths = auto_context(shuffled(labs), 0.1, n=2, imgs=1000 * imgs,
                         cache=tmp_path)
    data = [_edge_data(p, False) for p in paths]
    assert all((d.is_div & (d.y == 1)).any() for d in data)
    # column 0: frame number
    assert data[0].X[:, 0].min() == 0 and data[1].X[:, 0].max() >= 27
    # the segmenter gets whole movies, without empty frames
    auto_context(shuffled(labs), 0.1, n=2, imgs=imgs, cache=tmp_path,
                 segmenter=segmenter)
    assert len(seen) == 2
    assert all(np.ptp(f) > 0 for stack in seen for f in stack)


def dividing_colony():
    """Two frames of a drifting colony where every cell divides at once."""
    a, b_ = (np.zeros((160, 160), np.int32) for _ in range(2))
    for i in range(4):  # rods 40 x 8, side by side
        x = 40 + 10 * i
        a[50:90, x:x + 8] = i + 1
        b_[56:75, x + 7:x + 15] = 2 * i + 1  # drift (6, 7)
        b_[77:96, x + 7:x + 15] = 2 * i + 2
    return np.stack([a, b_])


def test_mask_shifts_survive_divisions():
    """The drift comes from the covered area, not from the centroids."""
    from bactothefuture.track.colony import mask_shifts

    m = dividing_colony()
    np.testing.assert_array_equal(mask_shifts(m), [[6, 7], [0, 0]])
    vol = np.repeat(m[:, None], 5, axis=1)  # 3D: seen from above
    np.testing.assert_array_equal(mask_shifts(vol), [[6, 7], [0, 0]])
    gap = np.stack([m[0], 0 * m[0], m[1]])  # an empty frame
    np.testing.assert_array_equal(mask_shifts(gap), np.zeros((3, 2)))


def test_mask_shifts_ignore_a_lost_clump():
    """One large object that comes and goes does not move the others."""
    from bactothefuture.track.colony import mask_shifts

    a, c = (np.zeros((400, 400), np.int32) for _ in range(2))
    for i, (y, x) in enumerate(np.random.default_rng(0).integers(
            20, 180, (10, 2))):
        a[y:y + 14, x:x + 7] = c[y:y + 14, x:x + 7] = i + 1
    a[10:30, 300:360] = 11
    c[320:380, 330:350] = 11
    assert np.abs(mask_shifts(np.stack([a, c]))).max() <= 1


@pytest.mark.parametrize("use_intensity", [None, True])
def test_scorer_input(monkeypatch, use_intensity):
    """The scorer gets our drift, and brightness only if asked."""
    from tabulatrack import tracker
    from tabulatrack.features import GEOM, F, X, Y

    m = dividing_colony()
    imgs = m * 10.0 + np.random.default_rng(0).random(m.shape)
    seen = {}

    class Stop(Exception):
        """Enough seen."""

    def spy(inputs, cfg):
        seen.update(query=inputs.d_infer, context=inputs.d_ctx)
        raise Stop

    monkeypatch.setattr(tracker, "score_edges", spy)
    with pytest.raises(Stop):
        b.track(m, imgs, "tabulatrack", 0.1, model="catboost", device="cpu",
                n_synthetic=1, use_intensity=use_intensity)
    bright = [k + c for k in (0, F, 2 * F) for c in (5, 6, 7, 8)]
    bright.append(GEOM + 3)
    for d in seen.values():
        assert np.any(d.X[:, bright]) == bool(use_intensity)
    # each daughter is half a daughter (~10) from its mother, along y
    q = seen["query"].X
    best = np.argsort(q[:, GEOM])[:8]
    assert q[best, GEOM].max() < 12
    assert np.abs(q[best, 2 * F + X]).max() < 1
    assert np.abs(q[best, F + Y] - q[best, Y]).max() < 12


@pytest.mark.parametrize("shape", [(3, 64, 64), (4, 64, 64), (2, 64, 64),
                                   (3, 1, 64, 64), (3, 4, 64, 64)])
def test_tabulatrack_short_or_thin_stacks(shape):
    """3 or 4 frames or planes are not colours; one plane is 2D."""
    n_t, size = shape[0], shape[-2:]
    imgs, labs, _ = b.synthetic_movie(n_t=n_t, shape=size, n=4, jitter=1.0,
                                      phase="random", seed=1)
    if len(shape) == 4:
        labs, imgs = (np.repeat(a[:, None], shape[1], axis=1)
                      for a in (labs, imgs))
    lineage, tracked = b.track(shuffled(labs), imgs, "tabulatrack", 0.1,
                               model="catboost", device="cpu",
                               n_synthetic=1, n_draws=1)
    assert tracked.shape == shape and len(lineage)
    with pytest.raises(ValueError, match="2 frames"):
        b.track(labs[:1], imgs[:1], "tabulatrack")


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


def test_corrected_examples_as_context(tmp_path):
    from bactothefuture.track.tabulatrack import _edge_data, _example_context

    imgs, m, lin = b.synthetic_movie(n_t=6, shape=(24, 96, 96), n=6,
                                     growth=0.3, seed=3)
    f = b.save_examples(tmp_path / "ex", imgs, m, lin, 0.1, (1, 6))
    data = _edge_data(_example_context(f, 0.1, 3, tmp_path / "c"), True)
    # one right link per cell that has a past, in 4 steps
    links = sum(len(np.unique(a)) - 1 for a in m[2:6])
    assert int(np.sum(data.y)) == links
    assert set(data.X[:, 0]) == {1, 2, 3, 4}     # frames of the movie
    for voxel, nd in ((0.2, 3), (0.1, 2)):
        with pytest.raises(ValueError, match="must be the same"):
            _example_context(f, voxel, nd, tmp_path / "c")
