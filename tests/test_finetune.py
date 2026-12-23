"""Fine-tuning of Trackastra (tiny random network, CPU, no download)."""

import importlib

import numpy as np
import pytest

import bactothefuture as bttf
from bactothefuture.track.finetune import (_model_zoom, finetune_on_stack,
                                           finetune_trackastra)


@pytest.fixture(scope="module")
def movies():
    """Three small 2D movies with their tracks."""
    return [bttf.synthetic_movie(n_t=6, shape=(64, 64), n=4, growth=0.3,
                                 seed=s) for s in range(3)]


@pytest.fixture
def start(tmp_path):
    """Folder of a small untrained Trackastra model."""
    torch = pytest.importorskip("torch")
    model = pytest.importorskip("trackastra.model")
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        net = model.TrackingTransformer(
            coord_dim=2, feat_dim=7, d_model=32, nhead=2,
            num_encoder_layers=1, num_decoder_layers=1, dropout=0.0,
            pos_embed_per_dim=8, feat_embed_per_dim=8, window=4)
    net.save(tmp_path / "start")
    (tmp_path / "start" / "train_config.yaml").write_text(
        "features: wrfeat\n")
    yield tmp_path / "start"
    torch.set_num_threads(n)


def test_zoom():
    """Small cells are enlarged, thick planes stretched, large ones kept."""
    assert np.allclose(_model_zoom(np.full(5, 1000.0), 0.1, 2), 1)
    small = _model_zoom(np.full(5, 16 * np.pi), 0.1, 2)  # 8 pixels wide
    assert np.allclose(small, 2)
    thick = _model_zoom(np.full(5, 1e6), (0.3, 0.1, 0.1), 3)
    assert np.allclose(thick, (3, 1, 1))


def test_errors(movies, tmp_path):
    """Wrong input is refused before anything is loaded."""
    imgs, masks, lineage = movies[0]
    with pytest.raises(ValueError, match="no example"):
        finetune_trackastra([], tmp_path)
    with pytest.raises(ValueError, match="same shape"):
        finetune_trackastra([(imgs[:3], masks, lineage)], tmp_path)
    with pytest.raises(ValueError, match="lineage"):
        finetune_trackastra([(imgs, masks, lineage[1:])], tmp_path)
    with pytest.raises(ValueError, match="same shape"):
        finetune_on_stack(imgs[:3], masks, 0.1, tmp_path)
    with pytest.raises(ValueError, match="2 frames"):
        finetune_on_stack(imgs[:1], masks[:1], 0.1, tmp_path)
    with pytest.raises(ValueError, match="n_movies"):
        finetune_on_stack(imgs, masks, 0.1, tmp_path, n_movies=1)


def test_rescale_is_a_zoom(movies, start):
    """The rescaled network reads a cell as the old one an enlarged one."""
    import torch

    from bactothefuture.track.finetune import _load, _rescale, _windows

    net = _load(start).transformer
    xyz, feat, when, *_ = _windows(movies[0], net)[0]
    at = torch.from_numpy(np.c_[when, xyz]).float()[None]
    feat = torch.from_numpy(feat).float()[None]
    grown = feat * torch.tensor([2, 1, 4, 4, 4, 4, 1.0])
    for block in (net.encoder[0], net.decoder[0]):
        block.attn.attn_dist_mode = "v1"  # its closeness term scales too
    with torch.no_grad():
        want = net(at * torch.tensor([1, 2, 2.0]), grown)
        assert not torch.allclose(net(at, feat), want, atol=1e-3)
        _rescale(net, np.array([2.0, 2.0]))
        assert torch.allclose(net(at, feat), want, atol=1e-3)


def test_published_model_is_rescaled(movies, start, monkeypatch):
    """`track_trackastra` adapts a published model, not one of a folder."""
    from trackastra.model import Trackastra

    from bactothefuture.track import finetune
    from bactothefuture.track.trackastra import track_trackastra

    zooms = []
    monkeypatch.setattr(Trackastra, "from_pretrained",
                        lambda *a, **k: finetune._load(start))
    monkeypatch.setattr(finetune, "_rescale",
                        lambda net, zoom: zooms.append(zoom))
    imgs, masks = (a[:, ::2, ::2] for a in movies[0][:2])  # small cells
    track_trackastra(imgs, masks, device="cpu")
    track_trackastra(imgs, masks, device="cpu", voxel_um=(0.2, 0.1))
    assert len(zooms) == 2
    assert zooms[0][0] == zooms[0][1] > 1
    assert np.isclose(zooms[1][0], 2 * zooms[1][1])
    track_trackastra(imgs, masks, device="cpu", rescale=False)
    track_trackastra(imgs, masks, model_name=start, device="cpu")
    assert len(zooms) == 2


def test_finetune_and_track(movies, start, tmp_path):
    """The training lowers the error; the folder works in `track`."""
    imgs, masks, lineage = movies[0]
    before = [a.copy() for m in movies for a in m[:2]]
    weights = (start / "model.pt").read_bytes()
    folder = bttf.save_examples(tmp_path / "mine", *movies[2], 0.1)
    r = finetune_trackastra([*movies[:2], folder], tmp_path, "new",
                            start=start, voxel_um=0.1, steps=60, lr=3e-3,
                            device="cpu")
    loss = r["history"].val_loss
    assert r["best_step"] > 0 and loss.min() < 0.8 * loss[0]
    assert (start / "model.pt").read_bytes() == weights
    assert all(np.array_equal(a, b) for a, b in zip(
        before, [a for m in movies for a in m[:2]]))
    for model in (r["model"], tmp_path / "new"):
        lin, tracked = bttf.track(masks, imgs, "trackastra",
                                  model_name=model, device="cpu")
        assert np.array_equal(tracked > 0, masks > 0)
    with pytest.raises(ValueError, match="overwrite"):
        finetune_trackastra(movies, tmp_path, "new", start=r["model"])
    # trained again: the scale is not applied twice
    again = finetune_trackastra(movies, tmp_path, "again", steps=0,
                                start=r["model"], device="cpu")
    import yaml

    cutoff = [yaml.safe_load((tmp_path / n / "config.yaml").read_text())
              ["spatial_pos_cutoff"] for n in ("new", "again")]
    assert again["best_step"] == 0 and np.isclose(*cutoff)


def test_on_stack(movies, start, tmp_path):
    """One call from a stack, one movie of examples is enough too."""
    imgs, masks, lineage = movies[0]
    r = finetune_on_stack(imgs, masks, 0.1, tmp_path, "sim", n_movies=2,
                          start=start, steps=2, device="cpu")
    assert (tmp_path / "sim" / "model.pt").exists()
    assert r["params"]["n_t"] >= 2 and len(r["history"]) == 3
    r = finetune_trackastra([movies[0]], tmp_path, "one", start=start,
                            steps=2, device="cpu")
    assert len(r["history"]) == 3


def test_model_follows_the_dimensions(monkeypatch):
    """2D movies get the 2D model; `track` passes the voxel size on."""
    import bactothefuture as bttf

    pytest.importorskip("trackastra")
    model = importlib.import_module("trackastra.model")
    asked = []

    class Stop(Exception):
        pass

    def from_pretrained(name, device=None):
        asked.append(name)
        raise Stop

    monkeypatch.setattr(model.Trackastra, "from_pretrained", from_pretrained)
    for shape in ((2, 8, 8), (2, 4, 8, 8)):
        with pytest.raises(Stop):
            bttf.track(np.ones(shape, int), np.ones(shape), "trackastra",
                       voxel_um=0.1, device="cpu")
    assert asked == ["general_2d", "ctc"]


def test_model_folder_without_a_slash(monkeypatch, tmp_path):
    """The name of a folder that exists is a model folder."""
    pytest.importorskip("trackastra")
    model = importlib.import_module("trackastra.model")
    (tmp_path / "mine").mkdir()
    monkeypatch.chdir(tmp_path)

    class Stop(Exception):
        pass

    def from_folder(path, device=None):
        raise Stop

    monkeypatch.setattr(model.Trackastra, "from_folder", from_folder)
    masks = [np.ones((8, 8), int)] * 2  # lists are fine too
    with pytest.raises(Stop):
        bttf.track(masks, masks, "trackastra", model_name="mine",
                   device="cpu")
