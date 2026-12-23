"""StarDist OPP post-processing (`segment_stardist(..., opp=True)`).

The accuracy tests replace the network by an oracle: the probabilities and
distances are computed from the true labels with StarDist's own functions.
"""

from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from bactothefuture.segment import stardist as bs
from bactothefuture.synthetic import draw_capsule


def test_opp_plumbing(monkeypatch):
    """Arguments reach `predict` and the fusion; no dependency needed."""
    seen = {}

    def fuse(prob, dist, shape, grid, thresh, rays, patience):
        seen.update(shape=shape, grid=grid, thresh=thresh, rays=rays,
                    patience=patience)
        return np.zeros(shape, np.int32)

    rays3d = ModuleType("fake_rays3d")
    rays3d.rays_from_json = lambda j: ("rays", j)
    monkeypatch.setattr(bs, "require", {"stardist.rays3d": rays3d}.get)
    monkeypatch.setattr(bs, "fuse_shapes", fuse)

    def predict(x, n_tiles=None, **kw):
        seen.update(n_tiles=n_tiles, predict_kw=kw)
        return None, None

    model = SimpleNamespace(config=SimpleNamespace(grid=(2, 2)),
                            thresholds=SimpleNamespace(prob=0.42),
                            predict=predict)
    img = np.random.default_rng(0).random((7, 9))
    bs.segment_stardist(model, img, opp=True, n_tiles=(1, 2),
                        show_tile_progress=False)
    assert seen == {"n_tiles": (1, 2), "shape": (7, 9), "grid": (2, 2),
                    "predict_kw": {"show_tile_progress": False},
                    "thresh": 0.42, "rays": None, "patience": 2}
    bs.segment_stardist(model, img, opp=True, prob_thresh=0.7,
                        opp_patience=5)
    assert seen["thresh"] == 0.7 and seen["patience"] == 5
    with pytest.raises(ValueError, match="nms_thresh"):
        bs.segment_stardist(model, img, opp=True, nms_thresh=0.3)
    model.config = SimpleNamespace(grid=(1, 2, 2), rays_json="j")
    bs.segment_stardist(model, np.zeros((3, 7, 9)), opp=True)
    assert seen["rays"] == ("rays", "j") and seen["shape"] == (3, 7, 9)


def test_fusion_rule(monkeypatch):
    """Pieces that overlap make one cell; a later cell takes only the rest."""
    def squares(dists, points, shape):  # fake shapes: squares
        out = np.zeros(shape, int)
        (y, x), r = np.asarray(points)[0], int(dists[0, 0])
        out[max(y - r, 0):y + r + 1, max(x - r, 0):x + r + 1] = 1
        return out

    geometry = ModuleType("fake_geometry")
    geometry.polygons_to_label = squares
    monkeypatch.setattr(bs, "require", {"stardist.geometry": geometry}.get)
    prob = np.zeros((10, 20))
    dist = np.full((10, 20, 4), 2.0)
    prob[4, [3, 5, 7]] = 0.9, 0.8, 0.7  # each piece reaches the next point
    prob[4, 12] = 0.6                   # another cell
    prob[9, 19] = 0.3                   # too weak
    keep = prob.copy()
    lab = bs.fuse_shapes(prob, dist, (9, 19), (1, 1), 0.5)
    assert lab.shape == (9, 19) and lab.dtype == np.int32
    assert lab.max() == 2 and (lab == 1).sum() == 45  # 5 rows x 9 columns
    assert set(np.flatnonzero((lab == 2).any(0))) == set(range(10, 15))
    np.testing.assert_array_equal(prob, keep)
    dist[4, 12] = 5  # covers point 7, but that one already has a cell
    lab = bs.fuse_shapes(prob, dist, (10, 20), (1, 1), 0.5)
    assert lab.max() == 2 and lab[4, 7] == 1 and lab[4, 10] == 2
    prob[4, 12] = 0.95  # now first: it takes the chain of pieces along
    lab = bs.fuse_shapes(prob, dist, (10, 20), (1, 1), 0.5)
    assert lab.max() == 1 and lab[4, 3] == 1
    assert bs.fuse_shapes(prob * 0, dist, (10, 20), (1, 1)).max() == 0


class Oracle:
    """A StarDist model that predicts the truth of `labels`."""

    def __init__(self, labels, grid):
        from stardist import Rays_GoldenSpiral
        from stardist.geometry import star_dist, star_dist3D
        from stardist.utils import edt_prob

        nd = labels.ndim
        self.config = SimpleNamespace(grid=(grid,) * nd)
        if nd == 3:
            self.rays = Rays_GoldenSpiral(96)
            self.config.rays_json = self.rays.to_json()
            dist = star_dist3D(labels, self.rays, grid=self.config.grid)
        else:
            self.rays = None
            dist = star_dist(labels, 32, grid=self.config.grid)
        self.dist = np.maximum(dist, 1e-3).astype(np.float32)
        sub = (slice(None, None, grid),) * nd
        self.prob = edt_prob(labels).astype(np.float32)[sub]
        self.thresholds = SimpleNamespace(prob=0.3, nms=0.4)

    def predict(self, x, n_tiles=None):
        return self.prob, self.dist

    def predict_instances(self, x, prob_thresh=None, nms_thresh=None,
                          n_tiles=None):
        from stardist.geometry import polygons_to_label, polyhedron_to_label
        from stardist.nms import (non_maximum_suppression,
                                  non_maximum_suppression_3d)

        kw = dict(grid=self.config.grid, prob_thresh=self.thresholds.prob,
                  nms_thresh=self.thresholds.nms)
        if self.rays is None:
            points, prob, dist = non_maximum_suppression(
                self.dist, self.prob, **kw)
            return polygons_to_label(dist, points, prob=prob,
                                     shape=x.shape), None
        points, prob, dist = non_maximum_suppression_3d(
            self.dist, self.prob, self.rays, verbose=False, **kw)
        return polyhedron_to_label(dist, points, rays=self.rays, prob=prob,
                                   shape=x.shape, verbose=False), None


def capsules(shape, specs):
    labels = np.zeros(shape, np.uint16)
    for i, (center, direction, length, radius) in enumerate(specs, 1):
        draw_capsule(labels, center, direction, length, radius, i,
                     overwrite=False)
    return labels


def best_ious(truth, pred):
    out = []
    for i in range(1, truth.max() + 1):
        cell = truth == i
        out.append(max(((cell & (pred == j)).sum()
                        / (cell | (pred == j)).sum()
                        for j in np.unique(pred[cell]) if j), default=0.0))
    return out


# length / width = 7 to 8; the last two cells of each case touch
RODS = {
    2: capsules((96, 128), [((16, 60), (0, 1), 70, 5),
                            ((50, 64), (0, 1), 70, 5),
                            ((60, 64), (0, 1), 70, 5)]),
    3: capsules((24, 48, 112), [((12, 19, 56), (0, 0, 1), 60, 5),
                                ((12, 29, 56), (0, 0, 1), 60, 5)]),
}


@pytest.mark.parametrize("grid", [1, 2])
@pytest.mark.parametrize("ndim", [2, 3])
def test_opp_long_rods(ndim, grid):
    """OPP keeps long rods whole where NMS cuts them."""
    pytest.importorskip("stardist")
    truth = RODS[ndim]
    model = Oracle(truth, grid)
    img = (truth > 0).astype(np.float32)
    nms = bs.segment_stardist(model, img, normalize=False)
    opp = bs.segment_stardist(model, img, normalize=False, opp=True,
                              opp_patience=30)
    assert opp.shape == truth.shape and opp.dtype == np.int32
    n = truth.max()
    assert len(np.unique(opp)) - 1 == n
    # StarDist's 3D distances and rendering overshoot by about one voxel,
    # which limits the IoU of thin cells (a single sphere gives 0.79)
    assert min(best_ious(truth, opp)) > (0.95 if ndim == 2 else 0.68)
    assert np.mean(best_ious(truth, nms)) < np.mean(best_ious(truth, opp))
    assert min(best_ious(truth, nms)) < (0.85 if ndim == 2 else 0.6)


@pytest.mark.parametrize("grid", [(1, 2), (2, 2)])
def test_opp_bent_rod(grid):
    """A half ring is far from star-convex and still comes out as one."""
    pytest.importorskip("stardist")
    from stardist.geometry import star_dist
    from stardist.utils import edt_prob

    truth = np.zeros((96, 128), np.uint16)
    for a in np.linspace(0, np.pi, 80):
        center = (20 + 45 * np.sin(a), 64 - 45 * np.cos(a))
        draw_capsule(truth, center, (0, 1), 0, 4, 1)
    model = Oracle(truth, 1)
    model.config.grid = grid
    model.dist = np.maximum(star_dist(truth, 32, grid=grid), 1e-3)
    model.prob = edt_prob(truth).astype(np.float32)[::grid[0], ::grid[1]]
    lab = bs.segment_stardist(model, truth > 0, normalize=False, opp=True,
                              opp_patience=30)
    assert lab.shape == truth.shape and lab.max() == 1
    assert best_ious(truth, lab)[0] > 0.85


@pytest.mark.parametrize("ndim", [2, 3])
def test_same_as_published_package(ndim):
    """Same cells as merge-stardist-masks (they differ by rounding)."""
    pytest.importorskip("stardist")
    fusion = pytest.importorskip("merge_stardist_masks.naive_fusion")
    truth = RODS[ndim]
    model = Oracle(truth, 2)
    ours = bs.fuse_shapes(model.prob, model.dist, truth.shape, (2,) * ndim,
                          0.3, model.rays, 30)
    package = fusion.naive_fusion(
        model.dist, model.prob, model.rays, prob_thresh=0.3,
        grid=(2,) * ndim, max_full_overlaps=30)
    package = package[tuple(slice(n) for n in truth.shape)]
    assert ours.max() == package.max()
    assert min(best_ious(package, ours)) > 0.9
