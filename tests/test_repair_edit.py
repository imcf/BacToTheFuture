"""Mask repair, suspects, hand corrections and examples."""

import json

import numpy as np
import pandas as pd
import pytest

import bactothefuture as b
from bactothefuture.track.colony import (colony_motion, local_motion,
                                         predict)


def _movie(n_t=6, seed=3, **kw):
    """Make a 3D movie of cells that do not touch much."""
    opts = dict(shape=(24, 96, 96), n=8, growth=0.05, drift=(0, 1.0, 0.5))
    return b.synthetic_movie(n_t=n_t, seed=seed, **{**opts, **kw})


def _cell(shape, *boxes):
    """Draw boxes `(label, slices...)` in an empty frame."""
    out = np.zeros(shape, np.int32)
    for label, *box in boxes:
        out[tuple(box)] = label
    return out


# -- colony motion ----------------------------------------------------------
def test_local_motion_ignores_the_cell_itself_and_outliers():
    pos = np.stack(np.meshgrid(np.arange(5.0), np.arange(5.0)),
                   -1).reshape(-1, 2)
    step = 0.1 * (pos - 2)             # expansion
    step[12] = [3, 3]                  # a wrong link in the middle
    move = local_motion(pos, pos, step, k=8)
    assert np.abs(move[12]).max() < 1e-9
    assert np.abs(move[0] - [-0.2, -0.2]).max() < 0.11
    # one neighbour: its motion, not the mean with the wrong link
    assert np.abs(local_motion(pos, pos, step, k=1)[12]).max() < 0.2
    assert not local_motion(pos, pos[:3], step[:3]).any()  # too few
    assert local_motion(pos[:0], pos, step).shape == (0, 2)


@pytest.mark.parametrize("nd", [2, 3])
def test_colony_motion_and_predict(nd):
    shape = (24, 96, 96)[-nd:]
    _, m, _ = _movie(2, shape=shape, jitter=0.0, growth=0.0,
                     drift=(0, 6.0, -4.0)[-nd:])
    motion = colony_motion(m)
    assert len(motion) == 2 and len(motion[0]["pos"]) >= 5
    at = np.array([[0.0, 48.0, 48.0]])
    assert np.abs(predict(at, motion[0]) - [0, 6, -4]).max() < 1
    empty = colony_motion(np.zeros((3, *shape), int))
    assert not predict(at, empty[0]).any()


def test_follow_helps_an_expanding_colony():
    # a grid of discs that expands by 25 %: the outer ones move further
    # than half of the distance between two of them
    y, x = np.mgrid[:260, :260]
    grid = np.stack(np.meshgrid(np.arange(-4, 5), np.arange(-4, 5)),
                    -1).reshape(-1, 2)
    frames = []
    for d in (18.0, 23.0):
        f = np.zeros(y.shape, np.int32)
        for i, (a, c) in enumerate(grid * d + 130, 1):
            f[(y - a) ** 2 + (x - c) ** 2 < 25] = i
        frames.append(f)
    m = np.stack(frames)
    right = []
    for follow in (0, 2):
        _, t = b.track_lap(m, 1.0, max_step_um=25, divisions=False,
                           follow=follow)
        right.append(np.mean([t[0][m[0] == i][0] == t[1][m[1] == i][0]
                              for i in range(1, 82)]))
    assert right[1] > right[0] and right[1] > 0.95


# -- repair -----------------------------------------------------------------
def test_repair_leaves_good_masks_alone():
    imgs, m, _ = _movie()
    before = m.copy()
    fixed, ev = b.repair_masks(m, imgs, 0.1)
    assert np.array_equal(fixed, m) and not len(ev)
    assert np.array_equal(m, before)
    assert list(ev.columns) == ["t", "action", "label", "z", "y", "x"]


@pytest.mark.parametrize("nd", [2, 3])
@pytest.mark.parametrize("frames", [(3,), (2, 3)])
def test_repair_recovers_each_error(nd, frames):
    shape = (24, 96, 96)[-nd:]
    imgs, m, _ = _movie(7, seed=1, shape=shape, growth=0.02, n=6,
                        drift=(0, 1.0, 0.5)[-nd:])
    ids = [i for i in np.unique(m) if i and all((f == i).any() for f in m)]
    i = max(ids, key=lambda i: (m == i).sum())
    vox = [0.1] * nd
    # missed
    bad = m.copy()
    for t in frames:
        bad[t][bad[t] == i] = 0
    fixed, ev = b.repair_masks(bad, imgs, vox)
    assert ev.action.tolist() == ["fill"] * len(frames)
    for t in frames:
        new = fixed[t][m[t] == i]
        assert (new > 0).mean() > 0.6
    # not there in the images either: nothing to add
    dark = imgs.copy()
    for t in frames:
        dark[t][m[t] == i] = np.median(imgs[t])
    assert not len(b.repair_masks(bad, dark, vox)[1])
    assert not len(b.repair_masks(bad, imgs, vox, fill=False)[1])
    # cut in two
    bad = m.copy()
    for t in frames:
        w = np.argwhere(m[t] == i)
        ax = np.ptp(w, 0).argmax()
        half = w[w[:, ax] > np.median(w[:, ax])]
        bad[t][tuple(half.T)] = 900
    fixed, ev = b.repair_masks(bad, imgs, vox)
    assert ev.action.tolist() == ["merge"] * len(frames)
    for t in frames:
        assert len(np.unique(fixed[t][m[t] == i])) == 1
    assert not len(b.repair_masks(bad, imgs, vox, merge=False)[1])


def test_repair_cuts_merged_cells_where_they_meet():
    a, c = slice(4, 18), slice(19, 34)
    y = slice(5, 12)
    good = _cell((20, 40), (1, y, a), (2, y, c))
    bad = _cell((20, 40), (1, y, slice(4, 34)))
    m = np.stack([good, good, bad, bad, good])
    fixed, ev = b.repair_masks(m)
    assert ev.action.tolist() == ["split"] * 4
    assert ev.t.tolist() == [2, 2, 3, 3]
    for f in fixed[2:4]:
        ids = [i for i in np.unique(f) if i]
        assert len(ids) == 2
        for box in (a, c):
            assert len(np.unique(f[y, box])) == 1
    # the event points to the cell
    r = ev.iloc[0]
    assert fixed[r.t][int(round(r.y)), int(round(r.x))] == r.label
    # longer than max_frames, or not wanted
    assert not len(b.repair_masks(m, max_frames=1)[1])
    assert not len(b.repair_masks(m, split=False)[1])


def test_repair_keeps_true_divisions():
    y = slice(5, 12)
    one = _cell((20, 40), (1, y, slice(4, 34)))
    two = _cell((20, 40), (1, y, slice(3, 18)), (2, y, slice(20, 35)))
    touch = _cell((20, 40), (1, y, slice(3, 19)), (2, y, slice(19, 35)))
    for frames in ([one, one, two, two], [one, two, two, two],
                   [one, touch, touch, touch], [one, one, touch, touch]):
        m = np.stack(frames)
        fixed, ev = b.repair_masks(m)
        assert not len(ev) and np.array_equal(fixed, m)


def test_repair_follows_the_drift():
    # cells 7 wide that move by 10 per frame
    m = np.zeros((4, 60, 120), np.int32)
    for t in range(4):
        for i in range(8):
            a, c = 5 + 28 * (i // 4), 5 + 20 * (i % 4) + 10 * t
            m[t, a:a + 16, c:c + 7] = i + 1
    bad = m.copy()
    bad[2][bad[2] == 6] = 0
    fixed, ev = b.repair_masks(bad, 1.0 * (m > 0))
    assert ev.action.tolist() == ["fill"]
    assert np.array_equal(fixed[2] > 0, m[2] > 0)


def test_repair_does_not_add_what_does_not_fit():
    y = slice(5, 12)
    empty = np.zeros((20, 40), np.int32)
    big = _cell((20, 40), (1, y, slice(4, 34)))
    small = _cell((20, 40), (1, y, slice(4, 12)))
    # another cell nearby, or something that comes and goes
    imgs = np.stack([1.0 * (big > 0)] * 3)
    for frames, n in (([big, empty, small], 0), ([big, empty, empty], 0),
                      ([big, empty, big], 1)):
        assert len(b.repair_masks(np.stack(frames), imgs)[1]) == n
    # without images, nothing is made up
    assert not len(b.repair_masks(np.stack([big, empty, big]))[1])


def test_repair_large_labels():
    y = slice(5, 12)
    good = _cell((20, 40), (1, y, slice(4, 18)),
                 (2, y, slice(19, 34))).astype(np.int64)
    good[good > 0] += 2 ** 32
    bad = good.copy()
    bad[y, 4:34] = 2 ** 33
    fixed, ev = b.repair_masks(np.stack([good, bad, good]))
    assert fixed.dtype == np.int32 and ev.action.tolist() == ["split"] * 2
    assert np.array_equal(fixed[0] > 0, good > 0)
    # a frame without background
    one = np.full((3, 6, 6), 2 ** 40)
    assert np.array_equal(b.repair_masks(one)[0], np.ones((3, 6, 6)))


def test_repair_short_and_empty():
    for m in (np.zeros((4, 8, 8), int), np.ones((2, 8, 8), int),
              np.stack([np.ones((8, 8), int), np.zeros((8, 8), int),
                        np.zeros((8, 8), int)])):
        fixed, ev = b.repair_masks(m)
        assert np.array_equal(fixed, m) and not len(ev)


# -- suspects ---------------------------------------------------------------
def test_suspects_of_true_tracks_are_few():
    _, m, lin = _movie(10, n=10, growth=0.1)
    s = b.find_suspects(m, lin, 0.1)
    assert len(s) <= 3
    assert list(s.columns) == ["t", "track_id", "z", "y", "x", "score",
                               "reason"]


def test_suspects_find_each_kind():
    _, m, lin = _movie(8, n=12, growth=0.02, drift=(0, 0, 0))
    r = lin[(lin.t1 == 0) & (lin.t2 == 7)]
    inner = [i for i in r.label if not any(
        (np.take(m, e, ax) == i).any() for ax in (1, 2, 3) for e in (0, -1))]
    i, j = inner[:2]

    def reasons(tracked, lineage, track, t):
        s = b.find_suspects(tracked, lineage, 0.1)
        assert (s.score.diff().dropna() <= 0).all()
        s = s[(s.track_id == track) & (s.t == t)]
        return s.reason.iloc[0] if len(s) else ""

    bad = m.copy()                                  # half of the cell
    w = np.argwhere(bad[4] == i)
    bad[4][tuple(w[:len(w) // 2].T)] = 0
    assert "volume jump" in reasons(bad, lin, i, 4)
    bad = m.copy()                                  # not seen
    bad[4][bad[4] == i] = 0
    assert "missing frames" in reasons(bad, lin, i, 5)
    bad = m.copy()                                  # two swapped cells
    for f in bad[4:]:
        f[...] = np.where(f == i, j, np.where(f == j, i, f))
    assert "moves alone" in reasons(bad, lin, i, 4)
    # a new track in the middle
    l2, cut = b.cut_track(m, lin, i, 4)
    new = int(l2.label.max())
    assert "appears" in reasons(cut, l2, new, 4)
    assert "disappears" in reasons(cut, l2, i, 3)
    # one daughter; poles
    l2.loc[l2.label == new, "parent"] = i
    assert "1 daughter" in reasons(cut, l2, i, 3)
    tr = pd.DataFrame(dict(track_id=[i], pole_confidence=[0.1]))
    s = b.find_suspects(m, lin, 0.1, tracks=tr)
    assert "poles not sure" in s[s.track_id == i].reason.iloc[0]


def _table(n=8, n_t=12):
    """Make a table of growing cells; cell i divides into 10 i and 10 i + 1."""
    rows, lin = [], []
    for i in range(1, n + 1):
        lin.append((i, 0, 2, 0))
        for k in (0, 1):
            lin.append((10 * i + k, 3, 8, i))
            lin += [(100 * i + 2 * k + j, 9, n_t - 1, 10 * i + k)
                    for j in (0, 1)]
    for i, t1, t2, p in lin:
        for t in range(t1, t2 + 1):
            size = 1 + 0.1 * (t - t1) + 0.001 * (i % 7)
            rows.append((i, t, i % 13, i % 11, size, 1.0))
    return (pd.DataFrame(rows, columns=["track_id", "t", "y", "x",
                                        "area_um2", "width_um"]),
            pd.DataFrame(lin, columns=["label", "t1", "t2", "parent"]))


def test_suspects_of_divisions_and_size():
    none = np.zeros((12, 4, 4), int)
    tab, lin = _table()
    assert not len(b.find_suspects(none, lin, table=tab))
    # the daughters of 1 are small, and stay so
    odd = tab.copy()
    odd.loc[odd.track_id.isin([10, 11]), "area_um2"] *= 0.4
    s = b.find_suspects(none, lin, table=odd)
    s = s[s.reason.str.contains("daughters do not add up")]
    assert set(s.track_id) == {1, 10, 11}   # theirs do not add up either
    assert s.t[s.track_id == 1].tolist() == [2]
    # 10 divides after 2 frames instead of 6
    early, l2 = tab.copy(), lin.copy()
    move = early.track_id.isin([100, 101])
    old = early[(early.track_id == 10) & (early.t > 4)]
    early = early.drop(old.index)
    more = pd.concat([early[move & (early.t == 9)].assign(t=t)
                      for t in range(5, 9)])
    early = pd.concat([early, more], ignore_index=True)
    l2.loc[l2.label == 10, "t2"] = 4
    l2.loc[l2.label.isin([100, 101]), "t1"] = 5
    s = b.find_suspects(none, l2, table=early)
    s = s[s.reason.str.contains("divides early")]
    assert s[["t", "track_id"]].to_numpy().tolist() == [[4, 10]]
    # one cell is twice as large as any other
    big = tab.copy()
    big.loc[big.track_id == 800, "area_um2"] *= 2.5
    s = b.find_suspects(none, lin, table=big)
    s = s[s.reason.str.contains("very large")]
    assert set(s.track_id) == {800}


def test_suspects_can_cross_the_border():
    m = np.zeros((6, 40, 40), int)
    m[:, 20:24, 20:30] = 1
    m[3:, 30:34, 30:40] = 2                 # comes in from the side
    m[:3, 5:9, 0:10] = 3                    # leaves
    lin = b.refresh_lineage(m, pd.DataFrame(
        columns=["label", "t1", "t2", "parent"]))
    assert not len(b.find_suspects(m, lin))
    m[:, :, [0, -1]] = 0
    s = b.find_suspects(m, lin)
    assert sorted(s.reason) == ["appears", "disappears"]


def test_suspects_ignore_cells_cut_by_the_border():
    from bactothefuture.suspects import _at_border

    # perfect tracks seen through a window, with and without registration
    _, m, lin = b.synthetic_movie(shape=(240, 240), seed=1, n_t=8, n=60,
                                  growth=0.03, jitter=0.3)
    view = np.stack([m[t, 40 - t:160 - t, 40:160]
                     for t in range(8)]).astype(np.int32)
    lin = b.refresh_lineage(view, lin)
    raw = b.find_suspects(view, lin, 0.1)
    assert len(raw) <= 14
    shifts = np.array([[-1.0 * t, 0.0] for t in range(8)])
    before = _at_border(view)
    b.apply_drift(view, shifts, labels=True)
    reg = b.find_suspects(view, lin, 0.1, shifts=shifts)
    assert not reg.reason.str.contains("appears").any()
    assert len(reg) <= 14
    # the border moved with the shifts; more cells are cut at the other end
    moved, still = _at_border(view, shifts), _at_border(view)
    there = {(int(i), t) for t, f in enumerate(view) for i in np.unique(f)}
    assert before & there <= moved and not before & there <= still


def test_suspects_without_cells():
    lin = pd.DataFrame(columns=["label", "t1", "t2", "parent"])
    assert not len(b.find_suspects(np.zeros((3, 8, 8), int), lin))


# -- corrections ------------------------------------------------------------
def _tracks():
    """Two cells side by side for 5 frames; 1 divides into 3 and 4."""
    m = np.array([[1, 1, 0, 2], [1, 1, 0, 2], [1, 1, 0, 2], [3, 4, 0, 2],
                  [3, 4, 0, 2]])
    return m, pd.DataFrame(dict(label=[1, 2, 3, 4], t1=[0, 0, 3, 3],
                                t2=[2, 4, 4, 4], parent=[0, 0, 1, 1]))


def _same(lin, rows):
    """Compare a lineage with a list of `(label, t1, t2, parent)`."""
    assert lin.to_numpy(int).tolist() == [list(r) for r in rows]


def test_cut_track():
    m, lin = _tracks()
    l2, new = b.cut_track(m, lin, 1, 1)
    assert new[:, 0].tolist() == [1, 5, 5, 3, 3]
    _same(l2, [(1, 0, 0, 0), (2, 0, 4, 0), (3, 3, 4, 5), (4, 3, 4, 5),
               (5, 1, 2, 0)])
    assert m[1, 0] == 1 and len(lin) == 4  # inputs not modified
    l2, new = b.cut_track(m, lin, 3, 3)    # at its start: loses its mother
    assert np.array_equal(new, m) and l2.parent.tolist() == [0, 0, 0, 1]
    with pytest.raises(ValueError, match="not in frame"):
        b.cut_track(m, lin, 1, 4)
    with pytest.raises(ValueError, match="no frame"):
        b.cut_track(m, lin, 1, 5)


def test_join_undoes_a_cut_and_a_swap():
    m, lin = _tracks()
    l2, cut = b.cut_track(m, lin, 1, 1)
    l3, new = b.join_tracks(cut, l2, 1, 5, 1)
    assert np.array_equal(new, m)
    _same(l3, lin.to_numpy())
    # swapped from frame 1 on, with the daughters of 1 now those of 2
    bad = m.copy()
    bad[1:3] = np.array([0, 2, 1])[bad[1:3]]
    bad[3:][m[3:] == 2] = 1
    lin2 = lin.assign(parent=[0, 0, 2, 2], t2=[4, 2, 4, 4])
    l3, new = b.join_tracks(bad, lin2, 1, 2, 1)
    assert np.array_equal(new, m)
    _same(l3, lin.to_numpy())


def test_join_with_a_track_that_ends_or_goes_on():
    m, lin = _tracks()
    # 1 did not divide: it went on as 3
    l2, new = b.join_tracks(m, lin, 1, 3, 3)
    assert new[:, 0].tolist() == [1] * 5 and new[4, 1] == 4
    _same(l2, [(1, 0, 4, 0), (2, 0, 4, 0), (4, 3, 4, 0)])
    # 2 goes on elsewhere: its old end becomes a new track
    l2, new = b.join_tracks(m, lin, 2, 3, 3)
    assert new[3:, 0].tolist() == [2, 2]
    assert new[3, 3] == new[4, 3] == 5
    for bad in ((1, 1, 1), (4, 2, 3), (1, 9, 3)):
        with pytest.raises(ValueError):
            b.join_tracks(m, lin, *bad)


def test_join_fills_a_gap():
    m = np.array([[1, 0], [1, 0], [2, 0], [1, 0], [1, 0]])
    lin = pd.DataFrame(dict(label=[1, 2], t1=[0, 2], t2=[4, 2],
                            parent=[0, 0]))
    l2, new = b.join_tracks(m, lin, 1, 2, 2)
    assert new[:, 0].tolist() == [1] * 5
    _same(l2, [(1, 0, 4, 0)])


def test_random_edits_keep_a_valid_lineage():
    rng = np.random.default_rng(0)
    for _ in range(60):
        m = np.stack([rng.permutation(6) for _ in range(7)])
        m[rng.random(m.shape) < 0.2] = 0       # gaps
        lin = b.refresh_lineage(m, pd.DataFrame(
            columns=["label", "t1", "t2", "parent"]))
        for _ in range(6):
            t = int(rng.integers(1, 7))
            now = [int(i) for i in m[t] if i]
            old = [int(i) for i in lin.label[lin.t1 < t]]
            if len(now) < 2 or not old:
                continue
            x, z = rng.choice(now, 2, replace=False)
            a = int(rng.choice(old))
            kind = rng.integers(3)
            if kind == 0:
                l2, new = b.cut_track(m, lin, x, t)
            elif kind == 1 and a != x:
                l2, new = b.join_tracks(m, lin, a, x, t)
                assert new[t][m[t] == x] == a
            else:
                l2, new = b.set_division(m, lin, a, (x, z), t)
                kids = l2[l2.parent == a]
                assert len(kids) == 2 and (kids.t1 == t).all()
            assert np.array_equal(new > 0, m > 0)
            assert np.array_equal(new[:t], m[:t])
            assert b.validate_lineage(l2, new) == []
            for f in new:                      # no cell twice in a frame
                assert len(set(f[f > 0])) == (f > 0).sum()
            m, lin = new, l2


def test_set_division():
    m, lin = _tracks()
    l2, new = b.set_division(m, lin, 1, (3, 4), 3)
    assert np.array_equal(new, m)
    _same(l2, lin.to_numpy())
    # the mother was linked to one daughter, the other one came from nowhere
    bad = m.copy()
    bad[bad == 3] = 1
    lin2 = pd.DataFrame(dict(label=[1, 2, 4], t1=[0, 0, 3], t2=[4, 4, 4],
                             parent=[0, 0, 0]))
    l2, new = b.set_division(bad, lin2, 1, (1, 4), 3)
    _same(l2, [(1, 0, 2, 0), (2, 0, 4, 0), (4, 3, 4, 1), (5, 3, 4, 1)])
    assert new[3].tolist() == [5, 4, 0, 2]
    # wrong daughters are let go
    l2, new = b.set_division(m, lin, 1, (3, 2), 3)
    assert l2.set_index("label").parent.to_dict() == {
        1: 0, 2: 0, 3: 1, 4: 0, 5: 1}
    assert b.validate_lineage(l2, new) == []
    for bad in ((1, (3, 3)), (1, (3, 9)), (4, (3, 2))):
        with pytest.raises(ValueError):
            b.set_division(m, lin, *bad, 3)


def test_refresh_lineage_drops_impossible_mothers():
    m, lin = _tracks()
    m[3, 2] = 1       # painted: the mother is still there with daughters
    l2 = b.refresh_lineage(m, lin)
    assert l2.parent.tolist() == [0, 0, 0, 0] and l2.t2[0] == 3


def test_examples_roundtrip_and_crop(tmp_path):
    imgs, m, lin = _movie(6, n=10, growth=0.3)
    m = m.astype(int)
    m = np.where(m, m + 70000, 0)             # too large for 16 bits
    lin = lin.assign(label=lin.label + 70000,
                     parent=np.where(lin.parent, lin.parent + 70000, 0))
    f = b.save_examples(tmp_path / "ex", imgs, m, lin, 0.1, (1, 5))
    im, t, l2, info = b.load_examples(f)
    assert im.shape == t.shape == (4, *m.shape[1:])
    assert np.array_equal(t > 0, m[1:5] > 0)
    assert info["first_frame"] == 1 and info["voxel_um"] == [0.1] * 3
    assert b.validate_lineage(l2, t) == []
    new = {int(k): int(t[m[1:5] == k][0]) for k in np.unique(m[1:5]) if k}
    true = {(new[r.parent], new[r.label]) for r in lin.itertuples()
            if r.parent and 2 <= r.t1 < 5}
    assert true and true == {(r.parent, r.label) for r in l2.itertuples()
                             if r.parent}
    # fewer frames and a region: old files are replaced, cells stay whole
    f = b.save_examples(f, imgs, m, lin, 0.1, (0, 3),
                        crop=(None, (0, 48), (0, 96)))
    _, t2, l3, info2 = b.load_examples(f)
    assert len(t2) == 3 and info2["digest"] != info["digest"]
    for k in range(3):
        for i in np.unique(m[k])[1:]:
            inside = np.argwhere(m[k] == i)[:, 1].mean() < 48
            assert (t2[k][m[k] == i] > 0).mean() == inside
    assert b.validate_lineage(l3, t2) == []
    # other images, other digest: tracks made with them are not reused
    f = b.save_examples(f, imgs + 1, m, lin, 0.1, (0, 3),
                        crop=(None, (0, 48), (0, 96)))
    assert b.load_examples(f)[3]["digest"] != info2["digest"]
    for kw in (dict(frames=(0, 1)), dict(crop=((0, 1),)),
               dict(crop=(None, (95, 96), (95, 96)))):
        with pytest.raises(ValueError):
            b.save_examples(f, imgs, m, lin, 0.1, **kw)


def test_example_that_leaves_the_region_and_returns(tmp_path):
    m = np.zeros((5, 10, 10), int)
    for t, x in enumerate((1, 1, 7, 1, 1)):
        m[t, 2:4, x:x + 2] = 1
    lin = pd.DataFrame(dict(label=[1], t1=[0], t2=[4], parent=[0]))
    f = b.save_examples(tmp_path, m * 1.0, m, lin, crop=(None, (0, 5)))
    _, _, l2, _ = b.load_examples(f)
    _same(l2, [(1, 0, 1, 0), (2, 3, 4, 0)])


# -- pipeline ---------------------------------------------------------------
def test_pipeline_repair_corrected_and_biofilm(tmp_path):
    cfg = {"output": {"dir": str(tmp_path / "a")}, "repair": {},
           "analysis": {"biofilm": {"radius_um": 3.0}}}
    p = b.Pipeline(cfg).run()
    for f in ("repairs.csv", "suspects.csv"):
        assert (tmp_path / "a" / f).exists()
    assert {"depth_um", "local_order"} <= set(p.cells)
    assert {"n_inside", "roughness"} <= set(p.summary)
    q = b.Pipeline(cfg).analyse()
    assert np.array_equal(p.tracked, q.tracked)
    assert len(p.repairs) == len(q.repairs)
    # without the repair, the tracks are not the cached ones
    b.Pipeline({**cfg, "repair": None}).track()
    assert len(list((tmp_path / "a" / "cache").glob("track_*"))) == 2
    # corrected tracks replace the automatic ones, and are analysed
    r = p.lineage[p.lineage.t2 > p.lineage.t1].iloc[0]
    lin, new = b.cut_track(p.tracked, p.lineage, int(r.label), int(r.t2))
    out = tmp_path / "corrected"
    out.mkdir()
    b.save_tif(out / "tracked.tif", new, "TZYX", p.voxel)
    lin.to_csv(out / "lineage.csv", index=False)
    cfg["track"] = {"corrected": str(out)}
    q = b.Pipeline(cfg).analyse()
    assert np.array_equal(q.tracked, new)
    assert len(q.tracks) == len(p.tracks) + 1
    # not if the voxels are elsewhere now
    (out / "made_from.json").write_text(json.dumps(p._made_from()))
    b.Pipeline(cfg).track()
    with pytest.raises(ValueError, match="other settings for register"):
        b.Pipeline({**cfg, "register": {"enabled": True}}).track()
    b.save_tif(out / "tracked.tif", np.roll(new, 20, -1), "TZYX", p.voxel)
    with pytest.warns(UserWarning, match="of the masks"):
        b.Pipeline(cfg).track()
    cfg["track"]["corrected"] = str(tmp_path)
    with pytest.raises(ValueError, match="no corrected tracks"):
        b.Pipeline(cfg).track()


def test_pipeline_with_an_empty_frame(tmp_path):
    imgs, _, _ = b.synthetic_movie(n_t=5, shape=(96, 96), n=6, seed=2)
    imgs = np.array(imgs)
    imgs[2] = np.median(imgs)
    f = b.save_tif(tmp_path / "m.tif", imgs, "TYX", (0.1, 0.1))
    cfg = {"input": {"path": str(f or tmp_path / "m.tif"),
                     "voxel_um": [0.1, 0.1]},
           "segment": {"method": "threshold", "min_cell_um3": 0.3,
                       "params": {"threshold": 0.5}},
           "analysis": {"biofilm": {"base_um": 0.5}},
           "output": {"dir": str(tmp_path / "out")}}
    p = b.Pipeline(cfg).analyse()
    assert not p.masks[2].any() and p.masks[1].any()
    assert p.summary.index.tolist() == [0, 1, 2, 3, 4]
    assert p.cells.track_id.dtype.kind == "i"
    cfg["segment"]["params"] = {"threshold": 99}
    with pytest.raises(ValueError, match="no cells"):
        b.Pipeline(cfg).analyse()


def test_examples_change_the_cache_key(tmp_path):
    ex = tmp_path / "ex"
    ex.mkdir()
    p = b.Pipeline({"output": {"dir": str(tmp_path)}, "track": {
        "method": "tabulatrack", "params": {"context": ["auto", str(ex)]}}})
    assert p._track_inputs() == {}
    keys = []
    for digest in "ab":
        (ex / "info.json").write_text(json.dumps(dict(digest=digest)))
        keys.append(p._dir("track", **p._track_inputs()).name)
    assert keys[0] != keys[1]


def test_centres_for_napari():
    from bactothefuture.viz.napari import _centres

    _, m, _ = _movie(3)
    tab = b.track_table(m, 1.0).sort_values(["t", "track_id"])
    got = _centres(m)
    got = got[np.lexsort((got[:, 0], got[:, 1]))]
    assert np.allclose(got, tab[["track_id", "t", "z", "y", "x"]])
    assert set(_centres(m, [1])[:, 1]) == {1}
    assert _centres(m[:, :0]).shape == (0, 5)
