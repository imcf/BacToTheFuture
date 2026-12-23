"""Architecture of biofilms: cases with known answers."""
import numpy as np
import pandas as pd
import pytest

import bactothefuture as b
from bactothefuture.maps import (add_architecture, biofilm_map,
                                 biofilm_shape, plot_map)

R = 5.0
MID = 8.0  # centre of the half ball in y and x, um
# (height above the glass, offset in y, offset in x), um
POINTS = np.array([[0.25, 0, 0], [2.0, 0, 0], [4.0, 0, 0], [0.5, 3.0, 0],
                   [0.25, 0, -4.0], [2.0, 2.0, 2.0]])


def half_ball(voxel, glass=4, side=16.0):
    """Draw a half ball of radius R lying on the glass at slice `glass`."""
    s = np.array(voxel)
    n = np.round(np.array([8.0, side, side]) / s).astype(int)
    z, y, x = np.ogrid[:n[0], :n[1], :n[2]]
    up = (z - glass + 0.5) * s[0]
    r2 = up ** 2 + (y * s[1] - MID) ** 2 + (x * s[2] - MID) ** 2
    m = ((r2 <= R ** 2) & (up > 0)).astype(np.uint16)
    z_um = (glass - 0.5) * s[0] + POINTS[:, 0]
    cells = pd.DataFrame({"t": 0, "track_id": range(1, len(POINTS) + 1),
                          "z": z_um, "y": MID + POINTS[:, 1],
                          "x": MID + POINTS[:, 2]})
    return m[None], cells


@pytest.mark.parametrize("voxel", [(0.2, 0.2, 0.2), (0.5, 0.2, 0.2),
                                   (0.25, 0.25, 0.25)])
def test_half_ball_depth_and_height(voxel):
    m, cells = half_ball(voxel)
    out = add_architecture(cells, m, voxel)
    assert out.attrs["substrate"] == "low"
    assert np.allclose(out.height_um, POINTS[:, 0], atol=0.01)
    want = R - np.linalg.norm(POINTS, axis=1)
    assert np.abs(out.depth_um - want).max() < 0.35
    assert "depth_um" not in cells  # input untouched
    # a full ball around a point deep inside, cut by the glass
    assert out.local_density[0] == pytest.approx(1.0, abs=0.02)


def test_substrate_high():
    voxel = (0.25, 0.25, 0.25)
    m, cells = half_ball(voxel)
    low = add_architecture(cells, m, voxel)
    flipped = cells.assign(z=(m.shape[1] - 1) * voxel[0] - cells.z)
    high = add_architecture(flipped, m[:, ::-1], voxel)
    assert high.attrs["substrate"] == "high"
    for c in ("height_um", "depth_um", "local_density"):
        assert np.allclose(low[c], high[c])
    # without glass the flat side is surface too
    none = add_architecture(cells, m, voxel, substrate=None)
    assert none.depth_um[0] < 0.5 and none.height_um.isna().all()


def test_image_border_is_not_surface():
    voxel = (0.25, 0.25, 0.25)
    m, cells = half_ball(voxel)
    cut = int(MID / 0.25)  # keep x >= MID: a quarter ball
    cells = cells.iloc[[0, 1, 2]].assign(x=0.0)
    out = add_architecture(cells, m[..., cut:], voxel)
    assert np.abs(out.depth_um - (R - POINTS[:3, 0])).max() < 0.35


def test_empty_frame_and_full_view():
    m = np.zeros((2, 4, 10, 10), np.int32)
    m[1] = 70000
    cells = pd.DataFrame({"t": [1], "z": [0.5], "y": [2.0], "x": [2.0]})
    out = add_architecture(cells, m, 0.5)
    assert np.isnan(out.depth_um[0])  # no surface in view
    assert out.local_density[0] == 1.0 and out.n_neighbours[0] == 0
    assert np.isnan(out.local_order[0])
    s = biofilm_shape(m, 0.5)
    assert s.n_cells.tolist() == [0, 1]
    assert s.biovolume_um3.tolist() == [0.0, 50.0]
    assert np.isnan(s.mean_thickness_um[0]) and s.surface_um2[0] == 0
    empty = add_architecture(cells.iloc[:0], m, 0.5)
    assert len(empty) == 0 and "depth_um" in empty


def test_density_of_stripes():
    m = np.zeros((1, 20, 80, 80), np.uint16)
    m[..., ::2] = 1
    cells = pd.DataFrame({"t": 0, "z": [1.0, 0.0], "y": [4.0, 0.0],
                          "x": [4.0, 0.0]})
    out = add_architecture(cells, m, 0.1)
    assert np.allclose(out.local_density, 0.5, atol=0.03)


@pytest.mark.parametrize("nd", [2, 3])
def test_order_and_neighbours(nd):
    m = np.zeros((1, *[20] * nd), np.uint16)
    m[0, 5] = 1
    cells = pd.DataFrame({"t": 0, "y": [1.0, 1.5, 2.0, 8.0],
                          "x": [1.0, 1.0, 1.0, 8.0]})
    if nd == 3:
        cells["z"] = 2.0
        aligned = cells.assign(dir_z=1.0, dir_y=0.0, dir_x=0.0)
        mixed = cells.assign(dir_z=[1.0, 0, 0, 0], dir_y=[0, 1.0, 0, 0],
                             dir_x=[0, 0, -1.0, 1])
    else:
        aligned = cells.assign(orientation=[90, -90, 90, 0])
        mixed = cells.assign(orientation=[0, 60, -60, 0])
    for table, order in ((aligned, 1.0), (mixed, 0.0)):
        out = add_architecture(table, m, 0.5)
        assert out.n_neighbours.tolist() == [2, 2, 2, 0]
        assert np.allclose(out.local_order[:3], order, atol=1e-9)
        assert np.isnan(out.local_order[3])
    if nd == 3:
        assert add_architecture(aligned, m, 0.5).verticality.eq(1).all()
    else:
        assert out.height_um.isna().all()


def test_measured_colony_2d():
    m = np.zeros((2, 100, 100), np.int32)
    y, x = np.ogrid[:100, :100]
    m[:, (y - 50) ** 2 + (x - 50) ** 2 <= 40 ** 2] = 1
    out = add_architecture(b.measure_stack(m, 0.2), m, 0.2)
    assert np.allclose(out.depth_um, 8.0, atol=0.2)
    s = biofilm_shape(m, 0.2).iloc[0]
    assert s.perimeter_um == pytest.approx(2 * np.pi * 8, rel=0.08)
    assert s.footprint_um2 == pytest.approx(np.pi * 64, rel=0.03)


def test_shape_slab_steps_and_ball():
    m = np.zeros((1, 30, 40, 40), np.uint16)
    m[0, 2:12] = 1
    s = biofilm_shape(m, (0.2, 0.2, 0.2)).iloc[0]
    assert s.roughness == 0 and s.max_thickness_um == pytest.approx(2.0)
    assert s.surface_um2 == pytest.approx(64.0, rel=0.02)
    assert s.base_coverage == 1
    m[0, 12:22, :, :20] = 1
    s = biofilm_shape(m, (0.2, 0.2, 0.2)).iloc[0]
    assert s.mean_thickness_um == pytest.approx(3.0)
    assert s.roughness == pytest.approx(1 / 3)
    ball, _ = half_ball((0.2, 0.2, 0.2))
    s = biofilm_shape(ball, 0.2).iloc[0]
    assert s.surface_um2 == pytest.approx(2 * np.pi * R ** 2, rel=0.1)
    assert s.biovolume_um3 == pytest.approx(2 / 3 * np.pi * R ** 3, rel=0.02)


def test_map():
    cells = pd.DataFrame({
        "t": [0] * 5 + [2] * 3, "y": [0, 0, 0, 0, 0, 1, 1, 1],
        "x": [0.0, 2, 4, 6, 8, 3, 3, 3],
        "depth_um": [0.1, 0.2, 0.3, 0.4, 2.5, 2.1, 2.2, 2.3],
        "v": [1.0, 2, 3, 4, 100, 5, np.nan, 7]})
    out = biofilm_map(cells, "v", dt_s=1800)
    assert out.depth_um.tolist() == [0.5, 1.5, 2.5] * 2
    assert out.time_h.tolist() == [0, 0, 0, 1, 1, 1]
    assert out.n_cells.tolist() == [4, 0, 1, 0, 0, 2]
    assert out["median"][0] == 2.5 and out.q25[0] == 1.75
    assert out["median"][1:].isna().all()
    r = biofilm_map(cells, "v", by="radius_um", bin_um=2.0, min_cells=1)
    assert r[r.t == 0].n_cells.tolist() == [1, 2, 2]
    assert r[r.t == 2].n_cells.tolist() == [2, 0, 0]


def test_plot():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    cells = pd.DataFrame({"t": [1, 3], "depth_um": [0.5, 1.5], "v": 1.0})
    ax = plot_map(biofilm_map(cells, "v", dt_s=3600, min_cells=1))
    assert ax.get_xlim() == (0.5, 3.5) and ax.get_ylim() == (2.0, 0.0)
