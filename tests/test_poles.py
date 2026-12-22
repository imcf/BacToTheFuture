"""Old and new poles of rods."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import bactothefuture as b
from bactothefuture.synthetic import draw_capsule

OLD = [f"old_pole_{a}" for a in "zyx"]
NEW = [f"new_pole_{a}" for a in "zyx"]


def rod(frame, center, angle, value, length=12, radius=4):
    """Draw a rod in the XY plane, at `angle` degrees from the x axis."""
    a = np.radians(angle)
    d = [0] * (frame.ndim - 2) + [np.sin(a), np.cos(a)]
    draw_capsule(frame, center, d, length, radius, value, overwrite=False)


def family():
    """Two divisions along x. 1 -> 2 (left), 3; 2 -> 4 (left), 5."""
    m = np.zeros((6, 40, 120), np.int32)
    rod(m[0], (20, 60), 0, 1, 60)
    rod(m[1], (20, 40), 0, 2, 26)
    rod(m[2], (20, 40), 0, 2, 28)
    for t in range(1, 6):
        rod(m[t], (20, 80), 0, 3, 26)
    for t in range(3, 6):
        rod(m[t], (20, 28), 0, 4, 9)
        rod(m[t], (20, 48), 0, 5, 9)
    lin = b.lineage_from_masks(m, {2: 1, 3: 1, 4: 2, 5: 2})
    assert not b.validate_lineage(lin, m)
    return m, lin


@pytest.mark.parametrize("angle", [0, 35, 90, 160])
def test_cell_poles_position(angle):
    m = np.zeros((90, 90), np.int32)
    rod(m, (45, 45), angle, 7, 40, 5)
    p = b.cell_poles(m, (0.2, 0.2)).iloc[0]
    a = np.radians(angle)
    end = np.array([np.sin(a), np.cos(a)]) * 25
    got = np.array([[p.pole1_y, p.pole1_x], [p.pole2_y, p.pole2_x]]) / 0.2
    want = np.array([45 + end, 45 - end])
    if np.linalg.norm(got[0] - want[0]) > np.linalg.norm(got[0] - want[1]):
        got = got[::-1]
    assert np.abs(got - want).max() < 1.5
    assert p.label == 7 and p.elongation > 3


def test_cell_poles_edge_cases():
    assert b.cell_poles(np.zeros((4, 5, 6), int)).empty
    m = np.zeros((40, 40), int)
    m[1, 1] = 1                                  # one pixel
    m[5, 5:12] = 2                               # one pixel wide
    draw_capsule(m, (25, 25), (0, 1), 0, 6, 3)   # round
    p = b.cell_poles(m).set_index("label")
    assert p.index.tolist() == [1, 2, 3]
    assert p.elongation[3] < 1.1
    assert sorted([p.pole1_x[2], p.pole2_x[2]]) == [5, 11]


def test_anisotropic_voxels():
    """A rod along z in thick slices keeps its real length."""
    m = np.zeros((10, 20, 20), int)
    m[2:8, 8:12, 8:12] = 1
    p = b.cell_poles(m, (0.5, 0.1, 0.1)).iloc[0]
    assert abs(p.pole1_z - p.pole2_z) == pytest.approx(2.5)
    assert p.pole1_y == pytest.approx(0.95)


def test_ages_and_daughters():
    m, lin = family()
    pos, trk = b.track_poles(m, lin)
    trk = trk.set_index("track_id")
    assert trk.daughter[[4, 5]].tolist() == ["old_pole", "new_pole"]
    assert trk.daughter[[1, 2, 3]].isna().all()  # poles of 1 not known
    assert trk.old_pole_min_age.tolist() == [0, 1, 1, 2, 1]
    # only the pole made at the first division has a known age
    assert trk.old_pole_age[5] == 1
    assert trk.old_pole_age[[1, 2, 3, 4]].isna().all()
    assert np.isnan(trk.new_pole_age[1])
    assert (trk.new_pole_age[[2, 3, 4, 5]] == 0).all()
    assert (trk.pole_confidence[[2, 3, 4, 5]] > 0.8).all()
    first = pos.groupby("track_id").first()
    assert not first.poles_known[1] and first.poles_known[[2, 3]].all()
    for i, left in ((2, True), (3, False), (4, True), (5, False)):
        assert (first.old_pole_x[i] < first.new_pole_x[i]) == left
    assert len(pos) == len(b.track_table(m))
    assert "old_pole_z" not in pos


def test_poles_follow_a_turning_cell():
    """Half a turn in steps of 30 degrees; the mask itself is symmetric."""
    m = np.zeros((8, 60, 130), np.int32)
    rod(m[0], (30, 65), 0, 1, 60)
    for t in range(1, 8):
        # the whole family also jumps by 5 pixels per frame
        rod(m[t], (30 + 5 * (t % 2), 50), 30 * (t - 1), 2, 20)
        rod(m[t], (30 + 5 * (t % 2), 80), 0, 3, 20)
    lin = b.lineage_from_masks(m, {2: 1, 3: 1})
    pos, trk = b.track_poles(m, lin)
    p = pos[pos.track_id == 2].set_index("t")
    assert p.old_pole_x[1] < p.new_pole_x[1]
    assert p.old_pole_x[7] > p.new_pole_x[7]  # turned by 180 degrees
    c = trk.set_index("track_id").pole_confidence
    assert c[2] == pytest.approx(np.cos(np.radians(30)), abs=0.05)
    assert c[3] > c[2]


@pytest.mark.parametrize("seed", range(3))
def test_four_generations(seed):
    """Ages, daughters and confidences in a large tree, in any order."""
    g = np.random.default_rng(seed)
    ids = iter((g.permutation(60) + 1).tolist())
    m = np.zeros((10, 13, 700), np.int32)
    rows, truth, sides = [], {}, {}

    def grow(t, a, b_, tips, parent, sister, gen):
        """Draw the cell from x = a to b_ and its descendants.

        `tips` holds (minimum age, exact age) of the left and right tip.
        """
        i = next(ids)
        last = min(t + 1, 9)
        rad = 5
        for f in (t, last):
            draw_capsule(m[f], (6, (a + b_) / 2), (0, 1),
                         b_ - a - 2 * rad, rad, i, overwrite=False)
        rows.append((i, t, last, parent))
        truth[i], sides[i] = (tips, sister), gen
        if gen == 4:
            return
        cut = a + (b_ - a) * g.uniform(0.46, 0.54)
        up = [(lo + 1, ex + 1) for lo, ex in tips]
        # which tip of this cell is its old one
        old = None if tips[0][0] == tips[1][0] else int(
            tips[1][0] > tips[0][0])
        for side, x in enumerate(((a, cut - 1.5), (cut + 1.5, b_))):
            new = (0, 0)
            kind = None if old is None else (
                "old_pole" if side == old else "new_pole")
            grow(t + 2, *x, (up[0], new) if side == 0 else (new, up[1]), i,
                 kind, gen + 1)

    grow(0, 10, 690, ((0, np.nan), (0, np.nan)), 0, None, 0)
    lin = pd.DataFrame(rows, columns=["label", "t1", "t2", "parent"])
    lin = lin.iloc[g.permutation(len(lin))].reset_index(drop=True)
    assert not b.validate_lineage(lin, m) and len(lin) == 31
    pos, trk = b.track_poles(m, lin)
    assert trk.track_id.tolist() == lin.label.tolist()
    first = pos.groupby("track_id").first()
    for r in trk.itertuples():
        tips, kind = truth[r.track_id]
        if sides[r.track_id] == 0:
            continue
        old, new = sorted(tips, key=lambda x: -x[0])
        assert (r.old_pole_min_age, r.new_pole_age) == (old[0], 0)
        np.testing.assert_equal(r.old_pole_age, old[1])
        assert (pd.isna(r.daughter) if kind is None else r.daughter == kind)
        f = first.loc[r.track_id]
        assert (f.old_pole_x < f.new_pole_x) == (tips[0][0] > tips[1][0])
    assert trk.old_pole_min_age.max() == 4 and trk.old_pole_age.max() == 3
    # the confidence of the ages is the worst one of the family line
    c = trk.set_index("track_id")
    parent = lin.set_index("label").parent
    for i in c.index[c.pole_confidence.notna()]:
        p = parent[i]
        want = c.pole_confidence[i]
        if parent[p]:
            want = min(want, c.age_confidence[p])
        assert c.age_confidence[i] == want


def turning_mother(angles, late=0, sister_round=False):
    """1 -> 2, 3; 2 turns through `angles`, then gives 4 (old pole), 5."""
    n = len(angles)
    m = np.zeros((n + 4, 90, 150), np.int32)
    rod(m[0], (45, 75), 0, 1, 52, 5)
    for t, a in enumerate(angles, 1):
        rod(m[t], (45, 59), a, 2, 18, 5)
    for t in range(1 + late, n + 4):
        rod(m[t], (45, 92), 0, 3, 18, 5)
    if sister_round:
        for t in range(1, 1 + late):
            rod(m[t], (45, 92), 0, 3, 0, 5)
    # the old pole of 2 was on its left (-x) before it turned
    end = np.radians(angles[-1])
    d = np.array([np.sin(end), np.cos(end)])
    for t in range(n + 1, n + 4):
        for i, s in ((4, -1), (5, 1)):
            draw_capsule(m[t], np.array([45, 59]) + s * 8.5 * d, d, 6, 5, i,
                         overwrite=False)
    lin = b.lineage_from_masks(m, {2: 1, 3: 1, 4: 2, 5: 2})
    return m, lin


def test_mother_that_turned():
    """The daughters get the poles as they are when the mother divides."""
    m, lin = turning_mother([0, 40, 80, 120, 160])
    trk = b.track_poles(m, lin)[1].set_index("track_id")
    assert trk.daughter[[4, 5]].tolist() == ["old_pole", "new_pole"]
    # turned by 40 degrees per frame: less sure, for the daughters too
    assert trk.pole_confidence[2] < 0.8
    assert trk.age_confidence[4] == trk.pole_confidence[2]
    assert trk.pole_confidence[4] > trk.age_confidence[4]


@pytest.mark.parametrize("sister_round", [False, True])
def test_sister_seen_late(sister_round):
    """A daughter that turned before its sister is seen keeps its poles."""
    m, lin = turning_mother([0, 25, 50, 75, 100, 125, 150], late=6,
                            sister_round=sister_round)
    pos, trk = b.track_poles(m, lin)
    p = pos[(pos.track_id == 2)].set_index("t")
    assert p.poles_known.all() and p.old_pole_x[1] < p.new_pole_x[1]
    # seen together, the two daughters say something else: not sure at all
    assert trk.set_index("track_id").pole_confidence[2] == 0


def test_missing_frames_lower_the_confidence():
    m, lin = family()
    sure = b.track_poles(m, lin)[1].set_index("track_id").pole_confidence
    m[2:5][m[2:5] == 3] = 0  # 3 is seen at t = 1 and 5
    less = b.track_poles(m, lin)[1].set_index("track_id").pole_confidence
    assert less[3] == pytest.approx(0.5, abs=0.02) and sure[3] > 0.8
    assert less[4] == sure[4]
    # the birth itself is not seen for 4 frames
    m, lin = turning_mother([0] * 6)
    sure = b.track_poles(m, lin)[1].set_index("track_id").pole_confidence
    m[1:4][m[1:4] > 1] = 0
    less = b.track_poles(m, lin)[1].set_index("track_id").pole_confidence
    assert less[2] == pytest.approx(sure[2] / 2)


def test_bent_cell_and_round_warning(caplog):
    """Tips stay on a bent cell; many round cells in rods give a warning."""
    yy, xx = np.mgrid[:120, :120]
    d = np.hypot(yy - 20, xx - 60)
    m = ((d > 54) & (d < 66) & (yy - 20 > np.abs(xx - 60) * 0.6)).astype(int)
    p = b.cell_poles(m).iloc[0]
    for k in (1, 2):
        assert m[round(p[f"pole{k}_y"]), round(p[f"pole{k}_x"])]
    r = np.zeros((2, 40, 60), np.int32)
    draw_capsule(r[0], (20, 30), (0, 1), 0, 8, 1)
    for i in (2, 3):
        draw_capsule(r[1], (20, 20 * (i - 1)), (0, 1), 0, 6, i)
    b.track_poles(r, b.lineage_from_masks(r, {2: 1, 3: 1}))
    assert "too round" in caplog.text


def test_poles_not_known():
    """Lone daughters, three daughters and cocci: unknown, not invented."""
    m, lin = family()
    for sisters in ([3], [3, 4, 5]):
        k = lin.copy()
        k["parent"] = [1 if i in sisters else 0 for i in k.label]
        k.loc[k.label == 1, "t2"] = 0
        pos, trk = b.track_poles(m, k)
        assert trk.daughter.isna().all() and not pos.poles_known.any()
        assert pos.old_pole_x.notna().all()  # still two tips
    r = np.zeros((3, 40, 60), np.int32)
    draw_capsule(r[0], (20, 30), (0, 1), 0, 8, 1)
    for t in (1, 2):
        draw_capsule(r[t], (20, 20), (0, 1), 0, 6, 2)
        draw_capsule(r[t], (20, 40), (0, 1), 0, 6, 3)
    pos, trk = b.track_poles(r, b.lineage_from_masks(r, {2: 1, 3: 1}))
    assert pos.old_pole_x.isna().all() and not pos.poles_known.any()
    assert trk.new_pole_age.isna().all()
    # nothing at all
    e = np.zeros((2, 9, 9), int)
    pos, trk = b.track_poles(e, b.lineage_from_masks(e))
    assert pos.empty and trk.empty


def test_inputs_not_modified_and_gaps():
    m, lin = family()
    m[4][m[4] == 5] = 0  # a missed frame
    before, lin0 = m.copy(), lin.copy()
    pos, trk = b.track_poles(m, lin)
    np.testing.assert_array_equal(m, before)
    pd.testing.assert_frame_equal(lin, lin0)
    assert trk.set_index("track_id").daughter[5] == "new_pole"
    assert pos[pos.track_id == 5].t.tolist() == [3, 5]


def test_simulated_biofilm_poles(monkeypatch):
    """Cells that grow, push and tilt in 3D: compare with the true poles."""
    folder = Path(__file__).parents[1] / "examples"
    monkeypatch.syspath_prepend(str(folder))
    from simulate_biofilm import VOXEL_UM, biofilm

    _, labs, lin, truth = biofilm(n_t=7, n=8, doubling_min=22.0,
                                  shape=(48, 130, 130), seed=3,
                                  return_poles=True)
    pos, trk = b.track_poles(labs, lin, VOXEL_UM)
    d = pos[pos.poles_known].merge(truth, on=["track_id", "t"],
                                   suffixes=("", "_true"))
    assert len(d) > 60

    def off(a, c):
        """Distance between a measured and a true pole."""
        return np.linalg.norm(
            d[a].to_numpy() - d[[f"{k}_true" for k in c]].to_numpy(), axis=1)
    assert (off(OLD, OLD) < off(OLD, NEW)).mean() > 0.97
    assert np.median(off(OLD, OLD)) < 0.15
    real = truth.groupby("track_id").daughter.first()
    known = trk[trk.daughter.notna()]
    assert len(known) > 20
    assert (known.daughter == known.track_id.map(real)).mean() > 0.97
