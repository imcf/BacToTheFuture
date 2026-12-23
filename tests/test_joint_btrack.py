"""Joint and btrack trackers (btrack only where it is installed)."""

import importlib

import numpy as np
import pytest

import bactothefuture as b
from bactothefuture.track.btrack import track_btrack
from bactothefuture.track.joint import track_joint

TRACKERS = {"joint": track_joint, "btrack": track_btrack}


def shuffled(labs: np.ndarray, seed: int = 0) -> np.ndarray:
    """Relabel every frame with random ids: the tracker must link."""
    rng = np.random.default_rng(seed)
    out = np.zeros(labs.shape, np.int32)
    for t, f in enumerate(labs):
        ids = np.unique(f[f > 0])
        lut = np.zeros(int(f.max()) + 1, np.int32)
        lut[ids] = rng.permutation(len(ids)) + 1
        out[t] = lut[f]
    return out


def wrong_links(labs, lin, tracked, lineage) -> int:
    """Count true links and divisions that the tracker does not have."""
    def pairs(a, ln):
        parent = dict(zip(ln.label, ln.parent))
        out = set()
        for t in range(1, len(a)):
            before = set(np.unique(a[t - 1])) - {0}
            for i in set(np.unique(a[t])) - {0}:
                old = i if i in before else parent[i]
                if old in before:
                    # the first voxel names the cell in both masks
                    out.add((t, np.argmax(a[t - 1].ravel() == old),
                             np.argmax(a[t].ravel() == i)))
        return out
    return len(pairs(labs, lin) ^ pairs(tracked, lineage))


def colony(shape=(40, 120, 120), n=10, seed=3):
    """A crowded colony where cells push each other and divide."""
    return b.synthetic_movie(n_t=6, shape=shape, n=n, growth=0.25, seed=seed,
                             spacing=12.0, push=True, phase="random")


@pytest.mark.parametrize("name", TRACKERS)
def test_wrong_input(name):
    """Clear errors, also without the optional package."""
    track = TRACKERS[name]
    masks = np.zeros((3, 8, 8), int)
    with pytest.raises(ValueError, match="integer labels"):
        track(masks.astype(float))
    with pytest.raises(ValueError, match="integer labels"):
        track(masks[0])
    with pytest.raises(ValueError, match="max_step_um"):
        track(masks, max_step_um=0)
    with pytest.raises(ValueError, match="max_gap"):
        track(masks, max_gap=-1)


def test_not_installed(monkeypatch):
    """A missing package is named, with the way to install it."""
    def missing(module, *args):
        raise ImportError(module)

    monkeypatch.setattr(importlib, "import_module", missing)
    with pytest.raises(ImportError, match=r"bactothefuture\[btrack\]"):
        track_btrack(np.ones((2, 8, 8), int))


@pytest.mark.parametrize("name", TRACKERS)
def test_output(name):
    """Empty frames, unsorted labels, and no change of the input."""
    if name == "btrack":
        pytest.importorskip(name)
    track = TRACKERS[name]
    lineage, tracked = track(np.zeros((3, 8, 8), int))
    assert not len(lineage) and tracked.shape == (3, 8, 8)
    labs = b.synthetic_movie(n_t=6, shape=(120, 120), n=5, growth=0.05,
                             seed=1)[1]
    masks = shuffled(labs) * 7
    masks[3] = 0
    before = masks.copy()
    lineage, tracked = track(masks, voxel_um=0.1, max_step_um=2.0)
    assert np.array_equal(masks, before)
    assert tracked.dtype == np.int32
    assert np.array_equal(tracked > 0, masks > 0)
    assert lineage.columns.tolist() == ["label", "t1", "t2", "parent"]
    assert not b.validate_lineage(lineage, tracked)
    # the gap is closed, or not when told so
    assert (lineage.t1 == 0).sum() == len(lineage)
    lineage, tracked = track(masks, voxel_um=0.1, max_step_um=2.0,
                             max_gap=0)
    assert (lineage.t1 == 4).any()


@pytest.mark.parametrize("shape", [(40, 120, 120), (160, 160)])
def test_joint_colony(shape):
    """All links and divisions of a crowded colony, in 2D and 3D."""
    _, labs, lin = colony(shape)
    assert (lin.parent > 0).sum() >= 10
    lineage, tracked = track_joint(shuffled(labs), voxel_um=0.1)
    assert not b.validate_lineage(lineage, tracked)
    n = sum(len(np.unique(f)) - 1 for f in labs[1:])
    assert wrong_links(labs, lin, tracked, lineage) <= 0.05 * n
    lineage, _ = track_joint(shuffled(labs), voxel_um=0.1, divisions=False)
    assert not lineage.parent.any()


def test_joint_solution():
    """The ILP finds the best combination, not the best single link."""
    from bactothefuture.track.joint import _solve

    # cells 0, 1 | 2, 3, 4: greedy takes 0 -> 2 (-9), then only 1 -> 3
    cells = dict(t=np.array([0, 0, 1, 1, 1]))
    links = dict(i=np.array([0, 0, 1]), j=np.array([2, 3, 2]),
                 cost=np.array([-9.0, -8.0, -7.0]))
    splits = dict(i=np.array([1]), j=np.array([2]), k=np.array([4]),
                  cost=np.array([-8.5]))
    links, splits = _solve(cells, links, splits, max_gap=1)
    assert list(zip(links["i"], links["j"])) == [(0, 3)]
    assert splits["i"].tolist() == [1]


def test_joint_windows(monkeypatch):
    """Time windows give the same tracks as the whole movie at once."""
    module = importlib.import_module("bactothefuture.track.joint")
    _, labs, _ = colony((160, 160))
    masks = shuffled(labs)
    masks[2][masks[2] == 3] = 0  # a missed cell
    monkeypatch.setattr(module, "_BATCH", 10 ** 9)
    whole, _ = track_joint(masks, voxel_um=0.1, max_gap=2)
    monkeypatch.setattr(module, "_BATCH", 1)
    parts, _ = track_joint(masks, voxel_um=0.1, max_gap=2)
    assert whole.values.tolist() == parts.values.tolist()


def test_btrack_steady_cells():
    """Cells that cross at constant speed keep their identity."""
    pytest.importorskip("btrack")
    labs = np.zeros((12, 60, 200), np.int32)
    for t in range(12):
        labs[t, 20:26, 10 + 14 * t:22 + 14 * t] = 1   # to the right
        labs[t, 32:38, 180 - 14 * t:192 - 14 * t] = 2  # to the left
    lineage, tracked = track_btrack(shuffled(labs), voxel_um=0.1,
                                    max_step_um=3.0)
    assert lineage[["t1", "t2", "parent"]].values.tolist() == [[0, 11, 0]] * 2


def test_btrack_division():
    """A division in a loose movie is found."""
    pytest.importorskip("btrack")
    _, labs, lin = b.synthetic_movie(n_t=4, shape=(64, 64), n=1, growth=0.4,
                                     seed=0)
    lineage, tracked = track_btrack(shuffled(labs), voxel_um=0.1)
    assert not b.validate_lineage(lineage, tracked)
    assert lineage.values.tolist() == lin.values.tolist()


def test_joint_in_track():
    """`track` and the pipeline know the method."""
    _, labs, lin = b.synthetic_movie(n_t=4, shape=(64, 64), n=1, growth=0.4,
                                     seed=0)
    lineage, _ = b.track(shuffled(labs), method="joint", max_step_um=8.0)
    assert lineage.values.tolist() == lin.values.tolist()
    assert {"joint", "btrack"} <= set(b.track.__globals__["METHODS"])


@pytest.mark.parametrize("max_gap", [0, 1, 2])
@pytest.mark.parametrize("missing", [0, 1, 2, 3])
def test_btrack_respects_max_gap(max_gap, missing):
    """A cell is followed over `max_gap` missing frames, not more."""
    pytest.importorskip("btrack")
    m = np.zeros((12, 100, 300), np.uint16)
    for t in range(12):
        for k in range(3):
            m[t, 20 + 25 * k:26 + 25 * k, 10 + 20 * t:24 + 20 * t] = k + 1
    for t in range(4, 4 + missing):
        m[t][m[t] == 1] = 0
    lin, tracked = b.track(m, None, "btrack", 0.1, max_gap=max_gap)
    assert not b.validate_lineage(lin, tracked)
    assert len(lin) == (3 if missing <= max_gap else 4)
