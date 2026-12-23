"""Training of the BCM3D network on simulated stacks (tiny, CPU)."""

import hashlib

import numpy as np
import pytest

import bactothefuture as bttf

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


def _slab(gap=1):
    """Return two flat cells on top of each other, `gap` voxels apart."""
    lab = np.zeros((40, 40, 40), np.uint16)
    lab[8:18, 8:32, 8:32] = 1
    lab[18 + gap:28 + gap, 8:32, 8:32] = 2
    return lab


@pytest.fixture
def torch():
    """PyTorch on one thread: faster on such tiny patches."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("h5py")
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield torch
    torch.set_num_threads(n)


@pytest.fixture(scope="module")
def pairs():
    """Four small simulated volumes with their images."""
    from bactothefuture.segment.training import simulate_optics

    out = []
    for s in range(4):
        lab = bttf.synthetic_cells((24, 48, 48), n=12, radius=4.0,
                                   length=8.0, seed=s)[1]
        out.append((simulate_optics(lab, 0.1, seed=s), lab))
    return out


def _digest(path):
    """Return the hash of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


# -- targets ------------------------------------------------------------------
def test_targets_give_the_labels_back():
    """The post-processing recovers crowded cells from perfect maps."""
    from bactothefuture.segment.bcm3d import bcm3d_postprocess
    from bactothefuture.segment.training import bcm3d_targets

    lab = bttf.synthetic_movie(n_t=1, shape=(40, 90, 90), n=30, radius=4.5,
                               length=14, spacing=11, push=True,
                               phase="random", seed=2)[1][0]
    before = lab.copy()
    maps = bcm3d_targets(lab)
    assert maps.shape == (40, 2, 90, 90) and maps.dtype == np.float32
    assert maps.min() >= 0 and maps.max() <= 1
    s = bttf.seg_scores(lab, bcm3d_postprocess(maps))
    assert s["n_gt"] >= 25
    assert s["f1"] > 0.95 and s["mean_iou"] > 0.75, s
    assert np.array_equal(lab, before)


def test_targets_boundary_only_between_cells():
    """The boundary map is high at contacts, low on free surfaces."""
    from bactothefuture.segment.training import bcm3d_targets

    maps = bcm3d_targets(_slab(gap=0))
    edge = maps[:, 1, 20, 20]
    assert edge[17:19].min() > 5 * edge[8]
    assert maps[13, 0, 20, 20] > 0.5 > maps[17, 0, 20, 20]
    alone = bcm3d_targets(np.where(_slab() == 1, 1, 0))
    assert alone[:, 1].max() == 0  # no neighbour
    assert not bcm3d_targets(np.zeros((8, 8, 8), int)).any()
    with pytest.raises(ValueError):
        bcm3d_targets(np.zeros((8, 8), int))


# -- optics -------------------------------------------------------------------
def test_blur_is_stronger_along_z():
    """Cells stacked in z merge, cells side by side do not."""
    from bactothefuture.segment.training import simulate_optics

    quiet = dict(gain=0.0, read_noise=0.0, photon=0.0, background=0.0)
    lab = _slab(gap=4)
    img = simulate_optics(lab, 0.1, **quiet)
    dip_z = img[20, 20, 20] / img[13, 20, 20]
    side = simulate_optics(lab.transpose(1, 0, 2), 0.1, **quiet)
    dip_y = side[20, 20, 20] / side[20, 13, 20]
    assert dip_z > 0.5 > 0.2 > dip_y
    # a measured PSF of the same shape gives the same image
    z, y, x = np.mgrid[-14:15, -6:7, -6:7]
    bead = np.exp(-(z ** 2 / 3.5 ** 2 + (y ** 2 + x ** 2) / 1.2 ** 2) / 2)
    same = simulate_optics(lab, 0.1, psf=bead, **quiet)
    assert np.abs(same - img).max() < 0.02 * img.max()


def test_optics_options():
    """Depth loss, membrane dye, thick z steps, seeds, untouched input."""
    from bactothefuture.segment.training import simulate_optics

    quiet = dict(gain=0.0, read_noise=0.0, photon=0.0, background=0.0)
    lab = _slab(gap=2)
    before = lab.copy()
    deep = simulate_optics(lab, 0.1, attenuation_um=2.0, **quiet)
    ratio = deep[25, 20, 20] / deep[13, 20, 20]
    assert 0.8 < ratio / np.exp(-1.2 / 2.0) < 1.2
    ring = simulate_optics(lab, 0.1, membrane=1.0,
                           psf_sigma_um=(0.05, 0.05, 0.05), **quiet)
    assert ring[13, 20, 20] < 0.1 * ring[13, 20, 8]
    thick = simulate_optics(lab, 0.1, sample_um=(0.4, 0.1, 0.1))
    assert thick.shape == (10, 40, 40)
    a = simulate_optics(lab, 0.1, seed=3)
    assert a.dtype == np.float32
    assert np.array_equal(a, simulate_optics(lab, 0.1, seed=3))
    assert not np.array_equal(a, simulate_optics(lab, 0.1, seed=4))
    assert np.array_equal(lab, before)
    with pytest.raises(ValueError):
        simulate_optics(lab, 0.1, gain=[0, 1])


def test_optics_measured_on_a_stack_and_reproduced():
    """The settings of an image are found back, and copied."""
    from bactothefuture.segment.training import (estimate_optics,
                                                 simulate_optics)

    lab = bttf.synthetic_cells((60, 120, 120), n=60, seed=1)[1]
    true = dict(background=350.0, signal=1500.0, read_noise=60.0,
                photon=12.0, attenuation_um=6.0, gain=0.25)
    img = simulate_optics(lab, 0.1, seed=1, **true)
    got = estimate_optics(img, lab, 0.1)
    assert abs(got["background"] - 350) < 15
    assert abs(got["signal"] / 1500 - 1) < 0.25
    assert abs(got["read_noise"] / 60 - 1) < 0.15
    assert abs(got["photon"] / 12 - 1) < 0.35
    assert 4 < got["attenuation_um"] < 9
    assert 0.12 < got["gain"] < 0.4
    copy = simulate_optics(lab, 0.1, seed=5, **got)
    for a, b in ((copy[lab == 0], img[lab == 0]),
                 (copy[lab > 0], img[lab > 0])):
        assert abs(a.mean() - b.mean()) < 0.15 * (img[lab > 0].mean() - 350)
        assert abs(a.std() / b.std() - 1) < 0.25
    with pytest.raises(ValueError):
        estimate_optics(img, np.zeros_like(lab), 0.1)


@pytest.fixture(scope="module")
def crowd():
    """A crowded volume of cells lying in all directions."""
    return bttf.synthetic_movie(n_t=1, shape=(48, 100, 100), n=60,
                                radius=4.5, length=14, spacing=11, push=True,
                                flat=1.0, phase="random", seed=2)[1][0]


@pytest.mark.parametrize("blur", [(0.2, 0.1, 0.1), (0.4, 0.17, 0.17)])
def test_blur_measured_with_rough_masks(crowd, blur):
    """The blur is found without a bead, also with bad masks."""
    from bactothefuture.segment.training import estimate_blur, simulate_optics

    img = simulate_optics(crowd, 0.1, blur, read_noise=40, seed=1)
    before = img.copy()
    rough = bttf.segment_stack(img[None], "watershed", voxel_um=0.1,
                               seed_h_um=0.05)
    for masks in (rough, crowd[None]):
        z, y, x = estimate_blur(img[None], masks, 0.1)
        assert 0.75 < z / blur[0] < 1.2, z
        assert 0.7 < y / blur[1] < 1.35 and x == y, y
    assert np.array_equal(img, before)


def test_blur_with_thick_z_steps_and_errors(crowd):
    """Thick z steps are handled; no cell or only noise: clear errors."""
    from bactothefuture.segment.training import estimate_blur, simulate_optics

    img = simulate_optics(crowd, 0.1, (0.3, 0.12, 0.12), read_noise=40)
    z = estimate_blur(img[::3], crowd[::3], (0.3, 0.1, 0.1))[0]
    assert 0.22 < z < 0.38
    with pytest.raises(ValueError, match="no cells"):
        estimate_blur(img, np.zeros_like(crowd), 0.1)
    with pytest.raises(ValueError, match="same shape"):
        estimate_blur(img, crowd[1:], 0.1)
    noise = np.random.default_rng(0).normal(100, 5, crowd.shape)
    with pytest.raises(ValueError, match="noise|voxels"):
        estimate_blur(noise, crowd, 0.1)


def test_cell_size_ignores_crumbs(crowd):
    """Crumbs around the cells of rough masks do not change their size."""
    from bactothefuture.segment.training import _cell_settings

    vox = np.full(3, 0.1)
    dirty = crowd.astype(np.int32)
    free = np.argwhere(crowd == 0)
    pick = np.random.default_rng(0).choice(len(free), 400, replace=False)
    dirty[tuple(free[pick].T)] = np.arange(1000, 1400)
    clean, got = (_cell_settings(m[None], vox) for m in (crowd, dirty))
    assert got["kind"] == clean["kind"] == "rod"
    assert abs(got["radius"] / clean["radius"] - 1) < 0.1


# -- training -----------------------------------------------------------------
def test_training_saves_a_usable_network(torch, pairs, tmp_path):
    """A few steps lower the error; the saved file is what was trained."""
    from bactothefuture.segment.bcm3d import bcm3d_predict, load_bcm3d
    from bactothefuture.segment.training import train_bcm3d

    kw = dict(steps=20, patch=(16, 24, 24), batch=2, lr=5e-3, width=8,
              val_every=5, device="cpu")
    images = [p[0].copy() for p in pairs]
    first = train_bcm3d(pairs, tmp_path, "first", **kw)
    h = first["history"]
    assert h.step.tolist() == [0, 5, 10, 15, 20]
    assert h.val_loss.min() < 0.8 * h.val_loss[0]
    assert all(np.array_equal(a, p[0]) for a, p in zip(images, pairs))

    # same seed, same network; read back, same prediction every time
    again = train_bcm3d(pairs, tmp_path, "again", **kw)
    assert np.allclose(h.val_loss, again["history"].val_loss, rtol=1e-5)
    vol = pairs[0][0]
    preds = [bcm3d_predict(load_bcm3d(tmp_path, n, device="cpu"), vol)
             for n in ("first", "again")]
    assert np.allclose(*preds, atol=1e-3 * np.ptp(preds[0]))
    seg = bttf.get_segmenter("bcm3d", model_dir=str(tmp_path), name="first",
                             device="cpu", voxel_um=0.1)
    assert seg(vol).shape == vol.shape

    # fine-tuning starts from the file, and only reads it
    file = tmp_path / "first" / "weights_best.h5"
    before = _digest(file)
    tuned = train_bcm3d(pairs, tmp_path, "tuned", start=file, seed=0,
                        **dict(kw, steps=5, lr=1e-4, val_every=5))
    assert tuned["history"].val_loss[0] == pytest.approx(h.val_loss.min(),
                                                         rel=1e-4)
    assert _digest(file) == before
    for bad in (dict(name="first", start=file), dict(name="bcm3d_ecoli")):
        with pytest.raises(ValueError):
            train_bcm3d(pairs, tmp_path, **bad)
    assert _digest(file) == before
    assert not list(tmp_path.rglob("*.tmp"))


def test_saved_weights_are_the_network(torch, tmp_path):
    """Writing then reading a network changes nothing."""
    from bactothefuture.segment.bcm3d import bcm3d_net, load_bcm3d
    from bactothefuture.segment.training import _save_bcm3d

    net = bcm3d_net(width=8)
    (tmp_path / "net").mkdir()
    _save_bcm3d(net, tmp_path / "net" / "weights_best.h5")
    back = load_bcm3d(tmp_path, "net", device="cpu")
    x = torch.rand(1, 2, 8, 16, 16)
    with torch.no_grad():
        assert torch.equal(net(x), back(x))


def test_train_on_stack(torch, tmp_path):
    """From a stack with thick z steps and rough masks to a network."""
    from bactothefuture.segment.training import (simulate_optics,
                                                 train_on_stack)

    voxel = (0.3, 0.1, 0.1)
    lab = bttf.synthetic_cells((36, 64, 64), n=16, radius=4.0, length=8.0,
                               seed=0)[1]
    imgs = np.stack([simulate_optics(lab, 0.1, sample_um=voxel, seed=s)
                     for s in range(2)])
    rough = bttf.segment_stack(imgs, "watershed", voxel_um=voxel,
                               smooth_um=0.1, seed_h_um=0.1)
    seen = []

    def other(img):
        """Record the image and find nothing."""
        seen.append(img.shape)
        return np.zeros(img.shape, int)

    r = train_on_stack(imgs, rough, voxel, tmp_path, "mine", n_volumes=3,
                       steps=2, patch=(16, 24, 24), batch=1, width=4,
                       device="cpu", compare=other)
    assert r["work_um"] == pytest.approx(0.1, abs=0.02)
    assert r["f1_before"] is None and 0 <= r["f1_after"] <= 1
    assert r["f1_compare"] == 0 and len(seen) == 1
    assert (tmp_path / "mine" / "weights_best.h5").exists()
    img = bttf.load_image(tmp_path / "mine" / "simulated.tif")[0]
    assert img.shape[-3:] == seen[0]
    with pytest.raises(FileNotFoundError):
        train_on_stack(imgs, rough, voxel, tmp_path, start=tmp_path / "no")
    with pytest.raises(ValueError):
        train_on_stack(imgs, rough[:1], voxel, tmp_path)


def test_unknown_voxels_teach_nothing(torch, pairs, tmp_path, monkeypatch):
    """What the network should predict in uncorrected parts is ignored."""
    from bactothefuture.segment import training

    targets, out = training.bcm3d_targets, []
    partly = []
    for img, lab in pairs:
        lab = lab.astype(np.int32)
        lab[:, :, 24:] = -1
        partly.append((img, lab))
    kw = dict(steps=4, patch=(16, 24, 24), batch=2, width=4, val_every=2,
              device="cpu")
    for wrong in (0, 5):
        def changed(lab, wrong=wrong):
            """Return the targets, wrong in the part labelled -1."""
            maps = targets(lab)
            maps[..., 24:] += wrong
            return maps

        monkeypatch.setattr(training, "bcm3d_targets", changed)
        r = training.train_bcm3d(partly, tmp_path, f"w{wrong}", **kw)
        out.append(r["history"].val_loss.to_numpy())
    assert np.allclose(*out)
    with pytest.raises(ValueError, match="annotated"):
        training.train_bcm3d([(i, np.full(i.shape, -1)) for i, _ in pairs],
                             tmp_path, **kw)


def test_train_on_masks(torch, pairs, tmp_path):
    """Fine-tuning on partly corrected crops with thick z steps."""
    from bactothefuture.segment.training import train_on_masks

    voxel = (0.2, 0.1, 0.1)
    imgs = [pairs[0][0][::2], pairs[1][0][::2, :40]]
    masks = [pairs[0][1][::2].astype(np.int32),
             pairs[1][1][::2, :40].astype(np.int32)]
    masks[0][:, 30:, :10] = -1
    before = [m.copy() for m in masks]
    kw = dict(steps=2, patch=(16, 24, 24), batch=1, device="cpu")
    r = train_on_masks(imgs, masks, voxel, tmp_path, "one", width=4, **kw)
    assert r["work_um"] == 0.1 and r["f1_before"] is None
    assert 0 <= r["f1_after"] <= 1
    # the voxel size of the first network is remembered
    r = train_on_masks(imgs, masks, voxel, tmp_path, "two", width=4,
                       work_um=0.125, **kw)
    r = train_on_masks(imgs, masks, voxel, tmp_path, "three",
                       start=tmp_path / "two", **kw)
    assert r["work_um"] == 0.125 and r["f1_before"] is not None
    assert all(np.array_equal(a, b) for a, b in zip(before, masks))
    none = [np.full_like(m, -1) for m in masks]
    for bad in ((imgs[:1], masks), (imgs, none), (imgs, masks[::-1])):
        with pytest.raises(ValueError):
            train_on_masks(*bad, voxel, tmp_path, "bad", **kw)
    with pytest.raises(ValueError, match="test"):
        train_on_masks(imgs, masks, voxel, tmp_path, "bad", test=1.5, **kw)
