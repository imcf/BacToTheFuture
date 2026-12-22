"""Core checks on synthetic data (CPU, no optional dependencies)."""

import numpy as np
import pandas as pd
import pytest
from scipy import ndimage as ndi

import bactothefuture as b
from bactothefuture.segment import segment_spots, segment_watershed


def toy_movie(n_t: int = 5) -> np.ndarray:
    """3 touching cubes drifting +1 vox/frame in x; cube 4 escapes in y."""
    m = np.zeros((n_t, 10, 80, 60), np.int32)
    for t in range(n_t):
        for lab, x0 in [(1, 10), (2, 16), (3, 22)]:
            m[t, 2:7, 10:15, x0 + t:x0 + t + 5] = lab
        y0 = 16 + 8 * t  # touches cube 1 at t=0, then leaves
        m[t, 2:7, y0:y0 + 5, 10 + t:15 + t] = 4
    return m


# -- synthetic ---------------------------------------------------------------
@pytest.mark.parametrize("kind", ["rod", "coccus", "filament", "mixed"])
@pytest.mark.parametrize("shape", [(96, 96), (32, 96, 96)])
def test_synthetic_cells(kind, shape):
    img, lab = b.synthetic_cells(shape, n=5, kind=kind)
    assert img.shape == lab.shape == shape
    assert 0 < lab.max() <= 5
    assert img.dtype == np.float32 and 0 <= img.min() and img.max() <= 1


def test_synthetic_movie_lineage():
    imgs, labs, lin = b.synthetic_movie(n_t=10, shape=(64, 64), n=4,
                                        growth=0.25, seed=2)
    assert imgs.shape == labs.shape == (10, 64, 64)
    assert (lin.parent > 0).sum() >= 2  # some divisions happened
    for r in lin.itertuples():  # lineage matches the masks
        present = [t for t in range(10) if (labs[t] == r.label).any()]
        assert present[0] == r.t1 and present[-1] == r.t2


def test_synthetic_movie_size_overrides():
    """`radius` / `length` change the cells; the defaults are unchanged."""
    ref = b.synthetic_movie(n_t=2, shape=(64, 64), n=2, seed=0)[1]
    same = b.synthetic_movie(n_t=2, shape=(64, 64), n=2, seed=0,
                             radius=None, length=None)[1]
    np.testing.assert_array_equal(ref, same)
    big = b.synthetic_movie(n_t=2, shape=(64, 64), n=2, seed=0,
                            radius=7.0, length=30.0)[1]
    assert (big[0] > 0).sum() > 1.5 * (ref[0] > 0).sum()


def test_synthetic_params_recovers_settings():
    """The estimate from a known movie lands near its settings."""
    truth = dict(jitter=2.0, growth=0.15, drift=(0.0, 1.0, 0.5))
    imgs, labs, lin = b.synthetic_movie(n_t=10, shape=(40, 112, 112),
                                        n=12, seed=3, **truth)
    p = b.synthetic_params(labs, 0.1, tracked=labs)
    assert p["kind"] == "rod" and p["n_links"] > 50
    assert 3.5 < p["radius"] < 6.0  # true radius 4.5 voxels
    assert 1.2 < p["jitter"] < 3.0
    assert 0.08 < p["growth"] < 0.25
    assert abs(p["drift"][1] - 1.0) < 0.6
    assert p["flat"] < 0.4  # cells lie in-plane (flat=0.1)
    no_motion = b.synthetic_params(labs, 0.1)
    assert no_motion["n_links"] == 0 and no_motion["jitter"] == 0.5


def test_synthetic_from_stack_anisotropic():
    """Movies are simulated on cubic voxels and resampled to the input."""
    imgs, labs, lin = b.synthetic_movie(n_t=6, shape=(36, 96, 96), n=6,
                                        jitter=1.0, seed=1)
    sub = labs[:, ::3]  # z voxels 3x larger: (0.3, 0.1, 0.1) um
    movies = b.synthetic_from_stack(sub, (0.3, 0.1, 0.1), tracked=sub,
                                    n=3, seed=5)
    assert len(movies) == 3
    jit = [m[3]["jitter"] for m in movies]
    assert jit == sorted(jit) and jit[0] < jit[-1]  # spread around
    for simg, slab, slin, _ in movies:
        assert simg.shape == slab.shape
        assert slab.shape[1] <= 13  # z resampled back to 0.3 um
        for r in slin.itertuples():
            present = [t for t in range(len(slab))
                       if (slab[t] == r.label).any()]
            assert present[0] == r.t1 and present[-1] == r.t2


def n_divisions(lin) -> int:
    """Count the mothers with two daughters."""
    return int((lin[lin.parent > 0].parent.value_counts() == 2).sum())


def test_synthetic_movie_random_phase():
    """Cells of all ages: divisions from the first frames on."""
    kw = dict(n_t=6, shape=(192, 192), n=16, growth=0.1, seed=0)
    assert n_divisions(b.synthetic_movie(**kw)[2]) == 0  # all newborn
    for kind in ("rod", "coccus"):
        lin = b.synthetic_movie(phase="random", kind=kind, **kw)[2]
        assert n_divisions(lin) >= 3
        assert lin[lin.parent > 0].t1.nunique() > 1  # not all together
    with pytest.raises(ValueError, match="phase"):
        b.synthetic_movie(phase="old")


def test_push_apart_separates_overlapping_cells():
    """Overlapping rods end up apart, whole, and hardly displaced."""
    from bactothefuture.synthetic import _Cell, _push_apart, draw_capsule

    rng = np.random.default_rng(0)
    pos = rng.uniform(20, 40, (12, 3))
    cells = [_Cell(i + 1, p, d / np.linalg.norm(d), 12.0, 4.0, 12.0)
             for i, (p, d) in enumerate(zip(pos, rng.normal(size=(12, 3))))]

    def shown():
        """Fraction of the volume left visible, i.e. not overlapped."""
        lab, vol = np.zeros((60, 60, 60), np.uint16), 0
        for c in cells:
            vol += draw_capsule(np.zeros_like(lab), c.center, c.direction,
                                c.length, c.radius, 1)
            draw_capsule(lab, c.center, c.direction, c.length, c.radius,
                         c.track_id, overwrite=False)
        return (lab > 0).sum() / vol

    before = shown()
    _push_apart(cells, 200)
    assert before < 0.8 and shown() > 0.95
    assert max(np.linalg.norm(c.center - p)
               for c, p in zip(cells, pos)) < 20


def test_synthetic_movie_spacing():
    """The spacing sets how close the first cells sit."""
    from scipy import ndimage as ndi
    from scipy.spatial import cKDTree
    for spacing in (14.0, 24.0):
        lab = b.synthetic_movie(n_t=1, shape=(256, 256), n=20,
                                spacing=spacing, push=False,
                                radius=3.0, length=4.0)[1][0]
        cen = ndi.center_of_mass(lab > 0, lab, np.unique(lab)[1:])
        near = np.median(cKDTree(cen).query(cen, k=2)[0][:, 1])
        assert abs(near - spacing) < 0.15 * spacing


def test_synthetic_movie_brightness():
    """Cells differ in brightness, daughters look like their mother."""
    from scipy import ndimage as ndi
    imgs, labs, lin = b.synthetic_movie(n_t=8, shape=(256, 256), n=9,
                                        phase="random", brightness=0.5,
                                        noise=0.0, blur=(0, 0, 0), seed=2)
    val = {i: float(ndi.mean(imgs[t], labs[t], i))
           for i, t in zip(lin.label, lin.t1)}
    assert np.std([val[i] for i in lin[lin.parent == 0].label]) > 0.1
    kids = lin[lin.parent > 0]
    assert len(kids)
    ratio = [val[r.label] / val[r.parent] for r in kids.itertuples()]
    assert np.std(np.log(ratio)) < 0.3


def test_synthetic_from_stack_short_movie_has_divisions():
    """Short, slowly growing stacks still give examples of divisions."""
    imgs, labs, lin = b.synthetic_movie(n_t=5, shape=(40, 112, 112), n=16,
                                        growth=0.08, phase="random",
                                        push=True, seed=5)
    movies = b.synthetic_from_stack(labs, 0.1, tracked=labs, n=3)
    assert all(n_divisions(m[2]) >= 1 for m in movies)
    assert sum(n_divisions(m[2]) for m in movies) >= 6


@pytest.mark.parametrize("shape, n, spacing", [
    ((300, 300), 30, 22.0),  # 2D colony
    ((300, 300), 3, 80.0),  # a few cells far apart
    ((16, 200, 200), 40, 18.0),  # one layer of cells in 3D
    ((48, 140, 140), 60, 13.0),  # thick 3D colony
])
def test_synthetic_from_stack_matches_crowding(shape, n, spacing):
    """The cells of the examples sit as close as those of the stack."""
    from bactothefuture.synthetic import _crowding

    _, labs, _ = b.synthetic_movie(n_t=3, shape=shape, n=n, radius=4.0,
                                   length=8.0, spacing=spacing, push=True,
                                   phase="random", growth=0.05, jitter=0.3,
                                   seed=4)
    p = b.synthetic_params(labs, 0.1, tracked=labs)
    lab = b.synthetic_from_stack(labs, 0.1, n=1, params=p)[0][1]
    ones = np.ones(len(shape))
    want = _crowding(labs, range(3), ones)[1]
    got = _crowding(lab, range(3), ones)[1]
    assert 0.75 < got / want < 1.33


@pytest.mark.parametrize("cells", [3000.0, 200.0])
def test_synthetic_from_stack_matches_images(cells):
    """Camera counts, bright or dark cells: the examples look the same."""
    imgs, labs, lin = b.synthetic_movie(n_t=4, shape=(128, 128), n=9,
                                        brightness=0.3, noise=0.03,
                                        phase="random", seed=3)
    raw = 1000 + (cells - 1000) * imgs
    p = b.synthetic_params(labs, 0.1, imgs=raw)
    assert (p["levels"][1] > p["levels"][0]) == (cells > 1000)
    assert 0.05 < p["brightness"] <= 0.8 and 0.01 < p["noise"] < 0.1
    sim, lab, _, q = b.synthetic_from_stack(labs, 0.1, n=1, imgs=raw)[0]
    assert "levels" not in q
    for img, m in ((raw, labs), (sim, lab)):
        assert abs(np.median(img[m == 0]) - p["levels"][0]) < 120
        assert abs(np.median(img[m > 0]) - p["levels"][1]) < 400


# -- labels ------------------------------------------------------------------
def test_filter_and_merge():
    m = np.zeros((20, 20), np.int32)
    m[2:10, 2:10] = 1          # 64 px
    m[2:10, 10:11] = 2         # 8 px sliver touching 1
    m[15:17, 15:17] = 3        # 4 px isolated
    f = b.filter_by_size(m, 10)
    assert set(np.unique(f)) == {0, 1}
    g = b.merge_small(m, 10)
    assert (g == 1).sum() == 72 and 3 not in g
    stack = b.filter_by_size(np.stack([m, m]), 10, stack=True)
    assert stack.shape == (2, 20, 20) and set(np.unique(stack)) == {0, 1}
    assert b.um_to_voxels(0.5, 0.1, 3) == 500


def test_remove_border_and_fill():
    m = np.zeros((10, 10), np.int32)
    m[0:3, 0:3] = 1
    m[4:9, 4:9] = 2
    m[6, 6] = 0
    assert set(np.unique(b.remove_border(m))) == {0, 2}
    assert b.fill_holes(m)[6, 6] == 2


# -- preprocessing / registration -------------------------------------------
def test_preprocess_haze_and_depth():
    img, gt = b.synthetic_rods()
    z = np.arange(img.shape[0], dtype=np.float32)[:, None, None]
    hazy = img * (1 - 0.6 * z / z.max()) + 0.5
    pre = b.preprocess(hazy, 0.1, denoise_um=0, background_um=1.0,
                       depth_max_gain=3.0)
    fg, bg = gt > 0, gt == 0
    assert pre.shape == img.shape and pre.dtype == np.float32
    c_in = np.median(hazy[fg]) / np.median(hazy[bg])
    c_out = np.median(pre[fg]) / np.median(pre[bg])
    assert c_out > 2 * c_in
    q = len(z) // 4
    r_in = np.median(hazy[:q][fg[:q]]) / np.median(hazy[-q:][fg[-q:]])
    r_out = np.median(pre[:q][fg[:q]]) / np.median(pre[-q:][fg[-q:]])
    assert abs(np.log(r_out)) < abs(np.log(r_in))


def test_preprocess_2d_and_deconv():
    img, _ = b.synthetic_cells((96, 96), n=6)
    out = b.preprocess(img, (0.1, 0.1), denoise_um=0.05, background_um=1.0,
                       deconv_sigma_um=0.1, deconv_iter=5)
    assert out.shape == img.shape and np.isfinite(out).all()


def test_isotropic():
    v = np.random.rand(10, 40, 40).astype(np.float32)
    out = b.to_isotropic(v, (0.3, 0.1, 0.1), 0.1)
    assert out.shape == (30, 40, 40)


@pytest.mark.parametrize("ref", ["previous", "first"])
def test_drift(ref):
    img, _ = b.synthetic_rods()
    moves = np.array([[0, 0, 0], [1.0, 3.0, -2.0], [2.0, 5.0, -5.0]])
    imgs = np.stack([ndi.shift(img, m, order=1) for m in moves])
    est = b.estimate_drift(imgs, downsample=1, reference=ref)
    assert np.allclose(est, -moves, atol=0.5), est
    b.apply_drift(imgs, est)
    assert np.abs(imgs[2] - img)[5:-5, 10:-10, 10:-10].mean() < 0.05


# -- segmentation ------------------------------------------------------------
@pytest.mark.parametrize("shape", [(128, 128), (40, 128, 128)])
def test_watershed_rods(shape):
    img, gt = b.synthetic_cells(shape, n=8, kind="rod", seed=3)
    lab = segment_watershed(b.normalize(img), 0.1, seed_h_um=0.1)
    s = b.seg_scores(gt, lab)
    assert s["splits"] == 0, s  # one seed per rod, however long
    assert s["recall"] >= 0.6, s


def test_watershed_splits_touching_cocci():
    lab = np.zeros((60, 60), np.int32)
    yy, xx = np.indices(lab.shape)
    lab[(yy - 30) ** 2 + (xx - 20) ** 2 < 100] = 1
    lab[(yy - 30) ** 2 + (xx - 38) ** 2 < 100] = 2  # touching
    out = segment_watershed((lab > 0).astype(float), 0.1, threshold=0.5,
                            seed_h_um=0.2)
    assert out.max() == 2
    assert b.seg_scores(lab, out)["tp"] == 2


def test_spots_cocci():
    img, gt = b.synthetic_cells((128, 128), n=10, kind="coccus", seed=1)
    lab = segment_spots(b.normalize(img), radius_um=0.5, voxel_um=0.1)
    assert b.seg_scores(gt, lab)["f1"] > 0.8


def test_segment_stack_and_registry():
    imgs = np.stack([b.synthetic_cells((64, 64), n=3, seed=s)[0]
                     for s in range(2)])
    seg = b.get_segmenter("watershed", voxel_um=0.1)
    m = b.segment_stack(imgs, seg, lambda x: b.filter_by_size(x, 20))
    assert m.shape == imgs.shape and m.dtype == np.int32
    with pytest.raises(ValueError):
        b.get_segmenter("magic")


# -- evaluation of tracks ----------------------------------------------------
def gapped_tracks():
    """Mother 1 misses frame 1 and divides; daughter 2 misses 2 frames."""
    m = np.zeros((9, 20, 40), np.int32)
    for t in (0, 2, 3):
        m[t, 5:15, 5:35] = 1
    for t in (4, 7, 8):
        m[t, 5:15, 5:19] = 2
    m[4:, 5:15, 21:35] = 3
    lin = pd.DataFrame({"label": [1, 2, 3], "t1": [0, 4, 4],
                        "t2": [3, 8, 8], "parent": [0, 1, 1]})
    assert not b.validate_lineage(lin, m)
    return m, lin


def test_split_gaps():
    """Tracks are cut at missing frames; daughters follow the last part."""
    from bactothefuture.evaluate import _split_gaps

    m, lin = gapped_tracks()
    before = m.copy()
    cut, out = _split_gaps(m, lin)
    np.testing.assert_array_equal(m, before)
    assert out.values.tolist() == [
        [1, 0, 0, 0], [4, 2, 3, 1], [2, 4, 4, 4], [5, 7, 8, 2],
        [3, 4, 8, 4]]
    assert not b.validate_lineage(out, cut)
    np.testing.assert_array_equal(cut > 0, m > 0)
    for r in out.itertuples():  # no gap left
        assert all((cut[t] == r.label).any()
                   for t in range(r.t1, r.t2 + 1))
    # nothing to cut: same objects
    same = _split_gaps(cut, out)
    assert same[0] is cut and same[1] is out


def test_track_scores_with_gaps(tmp_path):
    """Tracks with closed gaps can be scored, on either side."""
    pytest.importorskip("traccuracy")
    m, lin = gapped_tracks()
    s = b.track_scores(m, lin, m, lin, tmp_path)
    assert s["LNK"] == s["TRA"] == s["Division F1"] == 1
    # a cell missed in one frame costs two links, not a crash
    full = m.copy()
    full[1, 5:15, 5:35] = 1
    full[5:7, 5:15, 5:19] = 2
    lost = full.copy()
    lost[1] = 0
    s = b.track_scores(full, lin, lost, lin, tmp_path)
    assert s["fn_edges"] == 2 and s["Division F1"] == 1
    # a shorter movie in the same folder
    s = b.track_scores(full[:3], lin[:1].assign(t2=2), full[:3],
                       lin[:1].assign(t2=2), tmp_path)
    assert s["TRA"] == 1


def test_simulated_biofilm(monkeypatch):
    """The biofilm of the tracker benchmark: true tracks, right growth."""
    from pathlib import Path
    folder = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(folder))
    from simulate_biofilm import biofilm

    imgs, labs, lin = biofilm(n_t=5, n=12, doubling_min=25.0,
                              shape=(48, 120, 120), seed=1)
    assert imgs.shape == labs.shape and not b.validate_lineage(lin, labs)
    cells = [len(np.unique(f)) - 1 for f in labs]
    assert 2 < cells[-1] / cells[0] < 4.5  # 40 min: 2 ** 1.6 = 3
    size = b.measure(labs[-1], 0.1)
    assert 0.8 < size.width_um.median() < 1.1
    assert 1.8 < size.length_um.median() < 4
    assert labs[-1].any((1, 2)).sum() > 20  # several layers


# -- tracking ----------------------------------------------------------------
@pytest.mark.parametrize("cost", ["distance", "overlap", "mixed"])
def test_lap_divisions(cost):
    _, labs, lin = b.synthetic_movie(n_t=10, shape=(96, 96), n=4,
                                     growth=0.2, jitter=0.3, seed=0)
    pred, tracked = b.track_lap(labs, 1.0, max_step_um=6, cost=cost)
    d = b.division_scores(lin, pred, labs, tracked)
    assert d["n_gt"] >= 2 and d["f1"] >= 0.8, (d, pred)
    # same cells end up in one track (no fragmentation)
    assert len(pred) <= len(lin) + 1, (pred, lin)


def test_lap_lineage_is_valid():
    _, labs, lin = b.synthetic_movie(n_t=12, shape=(128, 128), n=4,
                                     growth=0.2, jitter=0.3, seed=5)
    assert b.validate_lineage(lin, labs) == []  # ground truth itself
    pred, tracked = b.track_lap(labs, 1.0, max_step_um=6, max_gap=1)
    assert b.validate_lineage(pred, tracked) == []
    assert (pred.parent > 0).sum() >= 2
    fam = b.add_generations(pred)
    assert fam.generation.max() >= 1


def test_validate_lineage_finds_problems():
    lin = pd.DataFrame({"label": [1, 2, 3], "t1": [0, 2, 5],
                        "t2": [3, 4, 4], "parent": [0, 1, 9]})
    p = b.validate_lineage(lin)
    assert any("before parent 1" in x for x in p)   # 2 starts too early
    assert any("parent 9 missing" in x for x in p)
    assert any("t1 5 > t2 4" in x for x in p)


def test_split_at_divisions():
    """Mother keeps her id (DeLTA style) -> CTC: both daughters new."""
    m = np.zeros((6, 10, 30), np.int32)
    m[:3, 2:6, 5:15] = 1          # mother, frames 0-2
    m[3:, 2:6, 5:10] = 1          # mother id continues (old pole)
    m[3:, 2:6, 11:16] = 2         # daughter born at frame 3
    m[5, 2:6, 5:7] = 1            # second division of cell 1 at frame 5
    m[5, 2:6, 8:10] = 3
    out, lin = b.split_at_divisions(m, [(2, 1, 3), (3, 1, 5)])
    assert b.validate_lineage(lin, out) == []
    d = lin.set_index("label")
    assert d.at[1, "t2"] == 2                      # mother ends
    kids = set(d.index[d.parent == 1])
    assert len(kids) == 2 and 2 in kids            # 2 + continuation
    cont = (kids - {2}).pop()
    assert set(d.index[d.parent == cont]) >= {3}   # second division
    assert (m > 0).sum() == (out > 0).sum()


def test_filter_tracks_keeps_grandmother():
    lin = pd.DataFrame({"label": [1, 2, 3], "t1": [0, 5, 6],
                        "t2": [4, 5, 9], "parent": [0, 1, 2]})
    tr = np.zeros((10, 4, 4), np.int32)
    for r in lin.itertuples():
        tr[r.t1:r.t2 + 1, 0, r.label] = r.label
    from bactothefuture.track import filter_tracks

    out, new = filter_tracks(tr, lin, min_length=2, keep_families=False)
    d = new.set_index("label")
    assert 2 not in d.index and d.at[3, "parent"] == 1
    assert b.validate_lineage(new, out) == []


def test_lap_gap_closing():
    m = toy_movie()[:, :, :, :]
    m[2][m[2] == 2] = 0  # cell 2 missing in frame 2
    lin0, _ = b.track_lap(m, 0.5, max_step_um=2.0, max_gap=0,
                          divisions=False)
    lin1, tr = b.track_lap(m, 0.5, max_step_um=2.0, max_gap=1,
                           divisions=False)
    assert len(lin1) == len(lin0) - 1
    ids = {int(v) for v in np.unique(tr[[0, 4]][toy_movie()[[0, 4]] == 2])}
    assert len(ids) == 1  # cell 2 keeps one id across the gap


def test_lineage_helpers():
    lin = pd.DataFrame({"label": [1, 2, 3, 4, 5], "t1": [0, 3, 3, 6, 6],
                        "t2": [2, 5, 9, 9, 9], "parent": [0, 1, 1, 2, 2]})
    from bactothefuture.track import (add_generations, ancestors,
                                      descendants)

    assert ancestors(lin, 5) == [2, 1]
    assert sorted(descendants(lin, 1)) == [2, 3, 4, 5]
    g = add_generations(lin)
    assert list(g.generation) == [0, 1, 1, 2, 2] and set(g.root) == {1}


def test_clean_tracks():
    T = 5
    m = np.zeros((T, 10, 40, 80), np.int32)
    for t in range(T):
        if t != 2:
            m[t, 2:6, 2:6, 2 + t:6 + t] = 1 if t < 2 else 2
        m[t, 2:6, 20:24, 2:6] = 3 if t < 3 else 4
        if t < 3:
            m[t, 2:6, 30:34, 40:48] = 5
        else:
            m[t, 2:6, 30:34, 39:43] = 6
            m[t, 2:6, 30:34, 45:49] = 7
    lin = pd.DataFrame({"label": [1, 2, 3, 4, 5, 6, 7],
                        "t1": [0, 3, 0, 3, 0, 3, 3],
                        "t2": [1, 4, 2, 4, 2, 4, 4],
                        "parent": [0, 0, 0, 3, 0, 5, 5]})
    new, m2, n = b.clean_tracks(m, lin, 0.5, max_gap=2, max_step_um=2.0)
    assert n["divisions_kept"] == 1 and n["gaps_closed"] == 1, n
    assert n["divisions_to_continuation"] == 1, n
    assert len(new) == 5 and (new.parent > 0).sum() == 2, new
    assert b.validate_lineage(new, m2) == []


def test_clean_tracks_gap_size():
    # a track ends; nearby, a 3x bigger object starts: distance alone joins
    # them, the size check does not; a same-size object is still joined
    m = np.zeros((3, 10, 30, 60), np.int32)
    m[0, 2:6, 2:6, 2:6] = 1
    m[2, 2:6, 2:6, 4:16] = 2  # 3x the volume, 1 um away
    lin = pd.DataFrame({"label": [1, 2], "t1": [0, 2], "t2": [0, 2],
                        "parent": [0, 0]})
    n = b.clean_tracks(m.copy(), lin, 0.5, max_step_um=5.0)[2]
    assert n["gaps_closed"] == 1
    n = b.clean_tracks(m.copy(), lin, 0.5, max_step_um=5.0,
                       gap_size_ratio=1.5)[2]
    assert n["gaps_closed"] == 0
    m[2] = 0
    m[2, 2:6, 2:6, 4:8] = 2  # same size
    n = b.clean_tracks(m.copy(), lin, 0.5, max_step_um=5.0,
                       gap_size_ratio=1.5)[2]
    assert n["gaps_closed"] == 1


@pytest.mark.parametrize("q", [None, 1.5])
def test_gap_matches_equals_dense(q):
    """Sparse gap matching reaches the dense assignment's optimum."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    from bactothefuture.track.lineage import _gap_matches

    rng = np.random.default_rng(0)
    pe, ps = rng.uniform(0, 30, (300, 3)), rng.uniform(0, 30, (280, 3))
    te, ts = rng.integers(0, 20, 300), rng.integers(0, 20, 280)
    ve, vs = rng.uniform(1, 3, 300), rng.uniform(1, 3, 280)
    dt = ts[None] - te[:, None]
    d = cdist(pe, ps)
    ok = (dt >= 1) & (dt <= 3) & (d <= 2.0 * dt)
    if q is not None:
        ok &= (np.minimum(ve[:, None], vs) / np.maximum(ve[:, None], vs)
               >= 1 / q)
    c = np.where(ok, d + 1e-3 * dt, 1e9)
    dense = [(i, j) for i, j in zip(*linear_sum_assignment(c))
             if c[i, j] < 1e9]
    sparse = _gap_matches(pe, te, ps, ts, 2, 2.0,
                          None if q is None else (ve, vs, q))
    assert len(sparse) == len(dense)
    assert np.isclose(sum(c[i, j] for i, j in sparse),
                      sum(c[i, j] for i, j in dense))
    # greedy path (components too big for an exact solve): still
    # one-to-one, feasible, and nearly as many links
    greedy = _gap_matches(pe, te, ps, ts, 2, 2.0,
                          None if q is None else (ve, vs, q), max_exact=0)
    e, s_ = zip(*greedy)
    assert len(set(e)) == len(e) and len(set(s_)) == len(s_)
    assert all(c[i, j] < 1e9 for i, j in greedy)
    assert len(greedy) >= 0.9 * len(dense)

def test_split_by_cores():
    """Two cells fused in one label are split at their cores; a coreless
    object stays whole; the foreground is unchanged."""
    img = np.zeros((20, 40), np.float32)
    img[5:15, 2:18] = img[5:15, 22:38] = 1.0
    img[5:15, 18:22] = 0.5  # dimmer contact between the two cells
    img[2:4, 2:6] = 1.0  # small coreless object
    loose = np.zeros(img.shape, np.int32)
    loose[5:15, 2:38] = 1
    loose[2:4, 2:6] = 2
    cores = np.zeros_like(loose)
    cores[8:12, 6:12], cores[8:12, 28:34] = 1, 2
    out = b.split_by_cores(loose, cores, img)
    assert ((out > 0) == (loose > 0)).all()
    assert len(np.unique(out[loose == 1])) == 2
    assert out[8, 8] != out[8, 30]
    assert len(np.unique(out[loose == 2])) == 1

# -- measurements, growth, motion, clusters ----------------------------------
def test_measure_rod_shape():
    lab = np.zeros((30, 80, 80), np.uint16)
    from bactothefuture.synthetic import draw_capsule

    draw_capsule(lab, (15, 40, 40), (0, 0, 1), 30, 5, 1)  # along x
    draw_capsule(lab, (15, 15, 15), (0, 1, 0), 0, 6, 2)   # sphere
    p = b.measure(lab, 0.1, skeleton=True).set_index("label")
    assert abs(p.at[1, "length_skel_um"] - 4.0) < 0.6, p
    assert abs(abs(p.at[1, "dir_x"]) - 1) < 0.01
    assert p.at[1, "aspect_ratio"] > 2 > p.at[2, "aspect_ratio"]
    shapes = b.classify_shape(p)
    assert shapes[1] == "rod" and shapes[2] == "coccus"


def test_measure_anisotropic():
    lab = np.zeros((10, 50, 50), np.uint8)
    lab[2:6, 10:20, 10:30] = 1  # 4 x 10 x 20 voxels
    p = b.measure(lab, (0.5, 0.1, 0.1))
    assert np.isclose(p.volume_um3[0], 4 * 0.5 * 1.0 * 2.0)


def test_measure_degenerate_3d():
    # a diagonal 1-voxel line: skimage's axis_minor_length raises
    # "math domain error" on it (rounding gives sqrt of a tiny negative)
    from skimage.draw import line_nd
    from skimage.measure import regionprops

    lab = np.zeros((20, 60, 60), np.uint16)
    lab[line_nd((1, 17, 28), (8, 24, 1))] = 1  # crashes skimage 0.1 um
    lab[12:16, 30:40, 30:50] = 2  # normal box: must match skimage
    p = b.measure(lab, 0.1).set_index("label")
    assert p.at[1, "width_um"] >= 0 and p.at[1, "length_um"] > 2
    r = regionprops(lab, spacing=(0.1,) * 3)[1]
    assert np.isclose(p.at[2, "length_um"], r.axis_major_length)
    assert np.isclose(p.at[2, "width_um"], r.axis_minor_length)


def test_growth_rates_exponential():
    t = np.arange(10)
    df = pd.DataFrame({"track_id": 1, "t": t,
                       "volume_um3": 1.0 * np.exp(0.5 * t * 600 / 3600)})
    g = b.growth_rates(df, 600).iloc[0]
    assert np.isclose(g.rate_per_h, 0.5) and g.r2 > 0.999
    assert np.isclose(g.doubling_min, np.log(2) / 0.5 * 60)


def test_cell_cycles():
    # one founder with room to grow: 1 -> 2 -> 4 cells, no crowding
    _, labs, lin = b.synthetic_movie(n_t=14, shape=(192, 192), n=1,
                                     growth=0.2, jitter=0.2, seed=4)
    table = b.track_table(labs, 0.1)
    cc = b.cell_cycles(lin, table, dt_s=300)
    done = cc[cc.complete]
    assert len(done) == 2, cc  # the two daughters of the founder
    # rods double in volume, a 2D section's area grows a bit less
    assert (done.division_size > 1.3 * done.birth_size).all(), done
    assert (done.cycle_min > 0).all()
    # length grows 20 % / 5 min: area rate between 0.5x and 1x ln(1.2)/h
    true = np.log(1.2) * 12
    assert ((done.rate_per_h > 0.5 * true)
            & (done.rate_per_h < 1.05 * true)).all(), done.rate_per_h


def test_cluster_exit_speed():
    masks = toy_movie(4)
    voxel, dt = 0.5, 30.0
    assert b.cluster_membership(masks[0], voxel, 1.0) == {
        1: True, 2: True, 3: True, 4: True}
    assert b.cluster_membership(masks[3], voxel, 1.0)[4] is False
    df = b.add_cluster_and_motion(b.track_table(masks, voxel), masks,
                                  voxel, dt, link_um=1.0)
    c = df[(df.track_id < 4) & (df.t > 0)]
    assert np.allclose(c.speed_um_min, 1.0)
    assert np.allclose(c.speed_rel_um_min, 0.0)
    assert list(df[df.exit].track_id) == [4]
    s = b.summary_per_frame(df, dt)
    assert s.cum_exits.iloc[-1] == 1 and s.n_outside.iloc[-1] == 1


def test_escape_tracks():
    cells = b.frame_table(toy_movie(), 0.5, link_um=1.0)
    esc = b.escape_tracks(cells, dt_s=30.0, max_step_um=6.0)
    assert set(esc.label) == {4}
    assert esc.exit.sum() == 1 and esc.loc[esc.exit, "t"].item() == 1
    assert esc.escape_id.nunique() == 1 and esc.n_frames.iloc[0] == 4
    assert np.allclose(esc.speed_um_min, np.hypot(8, 1) * 0.5 * 2)


def test_msd_directed_vs_diffusive():
    rng = np.random.default_rng(0)
    t = np.arange(50)
    rows = []
    for i in range(20):  # directed: alpha ~ 2
        rows += [(i, k, 0.0, 0.5 * k) for k in t]
    for i in range(20, 220):  # random walk: alpha ~ 1
        p = np.cumsum(rng.normal(0, 0.3, (50, 2)), 0)
        rows += [(i, k, *p[k]) for k in t]
    df = pd.DataFrame(rows, columns=["track_id", "t", "y", "x"])
    a_dir = b.fit_msd(b.msd(df[df.track_id < 20], 1.0), 2)["alpha"]
    a_rw = b.fit_msd(b.msd(df[df.track_id >= 20], 1.0), 2,
                     max_lag=10)["alpha"]
    assert abs(a_dir - 2) < 0.05 and abs(a_rw - 1) < 0.2
    mot = b.track_motility(df[df.track_id < 20], 60.0)
    assert np.allclose(mot.straightness, 1)


def test_flow_speeds():
    frames = [b.synthetic_rods(shift=(0, 0, 2 * t)) for t in range(3)]
    imgs = np.stack([f[0] for f in frames])
    masks = np.stack([f[1] for f in frames]).astype(np.int32)
    df = b.flow_cell_speeds(imgs, masks, 0.1, 60.0, link_um=5.0,
                            downsample=1, radius=5)
    assert abs(df.speed_um_min.median() - 0.2) < 0.06
    assert df.vx.median() > 0.14
    assert df.speed_rel_um_min.median() < 0.06
    one = b.flow_cell_speeds(imgs, masks, 0.1, 60.0, link_um=5.0,
                             downsample=1, radius=5, n_jobs=1)
    pd.testing.assert_frame_equal(df, one)  # workers = same result
    from skimage.registration import optical_flow_ilk
    a, c = imgs[0].astype(np.float32), imgs[1].astype(np.float32)
    assert np.allclose(b.flow.optical_flow(a, c, radius=5),  # fast solver
                       optical_flow_ilk(a, c, radius=5), atol=1e-3)
    empty = b.flow_cell_speeds(imgs, np.zeros_like(masks), 0.1, 60.0,
                               n_jobs=1)
    assert empty.empty and "speed_rel_um_min" in empty


# -- evaluation, io ----------------------------------------------------------
def test_seg_scores():
    _, gt = b.synthetic_rods()
    gt = gt.astype(np.int32)
    s = b.seg_scores(gt, gt)
    assert s["f1"] == 1 and s["splits"] == s["merges"] == 0
    merged = gt.copy()
    merged[merged == 2] = 1
    assert b.seg_scores(gt, merged)["merges"] == 1
    split = gt.copy()
    zz, yy, xx = np.nonzero(split == 3)
    half = xx > np.median(xx)
    split[zz[half], yy[half], xx[half]] = 999
    assert b.seg_scores(gt, split)["splits"] == 1
    assert b.average_precision(gt, gt)["mean"] == 1


def test_ctc_and_trackmate_roundtrip(tmp_path):
    import xml.etree.ElementTree as ET

    _, labs, lin = b.synthetic_movie(n_t=8, shape=(64, 64), n=3,
                                     growth=0.25, seed=1)
    b.write_ctc(labs, lin, tmp_path / "ctc")
    m2, lin2 = b.read_ctc(tmp_path / "ctc")
    assert np.array_equal(m2, labs) and lin2.equals(lin)
    table = b.track_table(labs, 0.1)
    f = b.export_trackmate(table, lin, tmp_path / "t.xml", dt_s=60)
    root = ET.parse(f).getroot()
    spots = root.findall(".//Spot")
    edges = root.findall(".//Edge")
    assert len(spots) == len(table)
    n_div = (lin.parent > 0).sum()
    links = sum(len(g) - 1 for _, g in table.groupby("track_id"))
    assert len(edges) == links + n_div
    # one TrackMate track per founder cell
    assert len(root.findall(".//Track")) == (lin.parent == 0).sum()


def test_save_and_load_tif(tmp_path):
    m = np.random.randint(0, 5, (3, 4, 16, 16)).astype(np.int32)
    b.save_tif(tmp_path / "m.tif", m, "TZYX", (0.5, 0.1, 0.1))
    arr, vox, names = b.io._load_tiff(tmp_path / "m.tif")
    assert arr.shape == (3, 1, 4, 16, 16)
    assert np.allclose(vox, (0.5, 0.1, 0.1), atol=1e-4)


def test_load_image_units(tmp_path):
    # pixel sizes stored in nm must come back in um (OME and ImageJ TIFF)
    import tifffile

    a = np.zeros((2, 3, 8, 8), np.uint8)  # TZYX
    ome = tmp_path / "nm.ome.tif"
    tifffile.imwrite(ome, a, ome=True, metadata={
        "axes": "TZYX", "PhysicalSizeZ": 200.0, "PhysicalSizeZUnit": "nm",
        "PhysicalSizeY": 168.6, "PhysicalSizeYUnit": "nm",
        "PhysicalSizeX": 168.6, "PhysicalSizeXUnit": "nm"})
    data, voxel, _ = b.load_image(ome)
    assert data.shape == (2, 1, 3, 8, 8)
    assert np.allclose(voxel, (0.2, 0.1686, 0.1686)), voxel

    ij = tmp_path / "nm.tif"
    tifffile.imwrite(ij, a, imagej=True, resolution=(1 / 168.6, 1 / 168.6),
                     metadata={"axes": "TZYX", "spacing": 200.0,
                               "unit": "nm"})
    from bactothefuture.io import _load_tiff

    assert np.allclose(_load_tiff(ij)[1], (0.2, 0.1686, 0.1686))
    assert np.allclose(_load_tiff(ome)[1], (0.2, 0.1686, 0.1686))


def test_merge_fragments():
    # rod cut in two -> merged; two rods side by side and two rods end to
    # end, touching -> kept apart (dim contact: cells are dim at the edge)
    from skimage.segmentation import find_boundaries

    from bactothefuture.synthetic import draw_capsule

    true = np.zeros((30, 90, 120), np.uint16)
    draw_capsule(true, (15, 20, 40), (0, 0, 1), 25, 5, 1)  # 3.5 um rod
    draw_capsule(true, (15, 50, 40), (0, 0, 1), 25, 5, 3)  # side by side
    draw_capsule(true, (15, 59, 40), (0, 0, 1), 25, 5, 4)
    draw_capsule(true, (15, 80, 25), (0, 0, 1), 25, 5, 5)  # end to end
    draw_capsule(true, (15, 80, 58), (0, 0, 1), 25, 5, 6)
    core = (true > 0) & ~find_boundaries(true)
    img = ndi.gaussian_filter(ndi.distance_transform_edt(core), 1)
    lab = true.copy()
    lab[:, :, 40:][lab[:, :, 40:] == 1] = 2  # cut the first rod in half
    out = b.merge_fragments(lab, img, 0.1)
    assert out[15, 20, 30] == out[15, 20, 50]  # halves merged
    assert len(np.unique(out)) - 1 == 5
    assert np.array_equal(out > 0, lab > 0)
    # without the intensity test, the shape limits still block both
    out = b.merge_fragments(lab, img, 0.1, min_ratio=0)
    assert out[15, 80, 25] != out[15, 80, 58]  # length seen from above
    assert out[15, 50, 40] != out[15, 59, 40]  # width seen from above


def test_merge_fragments_z_blur():
    # a cell made 5 um tall by z blur, cut into a top and a bottom piece:
    # merged (length is measured from above), unless max_height_um forbids
    from bactothefuture.synthetic import draw_capsule

    lab = np.zeros((70, 40, 80), np.uint16)
    for z in range(10, 60):  # 4 um rod, 5 um tall streak
        draw_capsule(lab[z], (20, 40), (0, 1), 30, 5, 1)
    img = ndi.gaussian_filter(ndi.distance_transform_edt(lab > 0), 1)
    lab[35:][lab[35:] == 1] = 2
    out = b.merge_fragments(lab, img, 0.1)
    assert len(np.unique(out)) - 1 == 1
    out = b.merge_fragments(lab, img, 0.1, max_height_um=4.0)
    assert len(np.unique(out)) - 1 == 2
    # z contact: a strict side-to-side threshold does not apply to it
    out = b.merge_fragments(lab, img, 0.1, min_ratio_xy=5.0)
    assert len(np.unique(out)) - 1 == 1
    # the same cell cut lengthwise (side contact) needs min_ratio_xy
    lab2 = (lab > 0).astype(np.uint16)
    lab2[:, :, 40:][lab2[:, :, 40:] == 1] = 2
    assert len(np.unique(b.merge_fragments(lab2, img, 0.1))) - 1 == 1
    out = b.merge_fragments(lab2, img, 0.1, min_ratio_xy=5.0)
    assert len(np.unique(out)) - 1 == 2


def test_cluster_footprint_registration():
    # a colony (touching rods) plus more, separate cells that drift the
    # other way: the footprint follows the colony, all cells do not
    from bactothefuture.synthetic import draw_capsule

    def frame(shift_x, stray_x):
        lab = np.zeros((24, 100, 160), np.uint16)
        for i, (y, x) in enumerate([(20, 40), (31, 40), (20, 66), (31, 66),
                                    (42, 53)], start=1):
            draw_capsule(lab, (12, y, x + shift_x), (0, 0, 1), 20, 5, i)
        for i, x in enumerate(range(20, 140, 20), start=10):  # 2 um apart
            draw_capsule(lab, (12, 75, x + stray_x), (1, 0, 0), 0, 5, i)
            draw_capsule(lab, (12, 90, x + stray_x), (1, 0, 0), 0, 5, i + 10)
        return lab

    f = np.stack([frame(0, 0), frame(4, -6)])  # colony +4 voxels, rest -6
    fp = np.stack([b.cluster_footprint(m, 0.1, 1.0) for m in f])
    assert fp[0][12, 25, 53] and not fp[0][12, 75, 20]  # gap in, stray out
    blur = (0, 2, 2, 2)
    sh = b.estimate_drift(ndi.gaussian_filter(fp.astype(np.float32), blur),
                          downsample=1)
    assert np.allclose(sh[1], (0, 0, -4), atol=0.5), sh
    allc = b.estimate_drift(ndi.gaussian_filter((f > 0).astype(np.float32),
                                                blur), downsample=1)
    assert not np.allclose(allc[1], (0, 0, -4), atol=0.5), allc
    # the same through cluster_drift (top-view outline + z centroid)
    cd = b.cluster_drift(f, 0.1, 1.0, downsample=1)
    assert np.allclose(cd[1], (0, 0, -4), atol=0.5), cd
    up = np.stack([np.roll(f[0], 3, 0), np.roll(f[1], 3, 0)])
    up[1] = np.roll(f[1], 5, 0)  # colony also 2 voxels higher in frame 1
    assert np.allclose(b.cluster_drift(up, 0.1, 1.0, downsample=1)[1],
                       (-2, 0, -4), atol=0.5)
