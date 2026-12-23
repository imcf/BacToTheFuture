"""nnU-Net and micro-SAM wrappers.

The parts that need neither package always run; training nnU-Net runs
where `nnunetv2` is installed and is marked slow. micro-SAM needs weights
from the internet, so only its arguments are tested, with a stand-in.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import bactothefuture as bttf
from bactothefuture.segment import microsam as ms
from bactothefuture.segment import nnunet as nn
from bactothefuture.synthetic import draw_capsule


def touching(ndim):
    """Thin cells side by side, end to end, and one of a few voxels."""
    lab = np.zeros((14, 40, 40)[-ndim:], np.uint16)
    for i, y in enumerate((8, 14, 20), 1):
        c = (6, y, 14)[-ndim:]
        draw_capsule(lab, c, (0, 0, 1)[-ndim:], 10, 3, i, overwrite=False)
    draw_capsule(lab, (6, 14, 30)[-ndim:], (0, 0, 1)[-ndim:], 10, 3, 4,
                 overwrite=False)
    lab[(slice(6, 7), slice(34, 35), slice(5, 8))[-ndim:]] = 9
    return lab


@pytest.mark.parametrize("ndim", [2, 3])
def test_target_round_trip(ndim):
    lab = touching(ndim)
    before = lab.copy()
    classes = nn.nnunet_target(lab)
    assert classes.dtype == np.uint8 and set(np.unique(classes)) == {0, 1, 2}
    assert np.array_equal(classes > 0, lab > 0)
    back = nn.nnunet_instances(classes, 0.1)
    assert back.dtype == np.int32
    s = bttf.seg_scores(lab, back)
    assert s["n_gt"] == s["n_pred"] == s["tp"] == 5
    assert s["mean_iou"] > 0.95
    assert np.array_equal(lab, before)


def test_target_one_core_per_cell():
    # a waist of 2 pixels has no core: only the larger half keeps one
    lab = np.zeros((9, 24), int)
    lab[1:8, 1:9] = lab[1:8, 13:23] = lab[4:6, 9:13] = 3
    classes = nn.nnunet_target(lab)
    assert not (classes[:, :9] == 1).any()
    assert nn.nnunet_instances(classes).max() == 1


def test_instances_without_core():
    classes = np.zeros((10, 20), np.uint8)
    classes[2:4, 2:5] = 2  # border only
    classes[2:8, 10:18], classes[3:7, 11:17] = 2, 1
    lab = nn.nnunet_instances(classes)
    assert lab[2, 2] and lab[2, 10] and lab[2, 2] != lab[2, 10]
    small = nn.nnunet_instances(classes, min_size=10)
    assert small.max() == 1 and not small[2, 2] and small[2, 10] == 1
    assert not nn.nnunet_instances(np.zeros((4, 4, 4), int)).any()


@pytest.mark.parametrize("ndim", [2, 3])
def test_save_dataset(tmp_path, ndim):
    import tifffile

    lab = touching(ndim)
    img = lab.astype(np.uint16) * 10
    voxel = (0.1, 0.1, 0.1)[-ndim:]
    d = nn.save_nnunet_dataset([(img, lab)] * 2, tmp_path, 7, "rods", voxel)
    assert d == tmp_path / "nnUNet_raw" / "Dataset007_rods"
    info = json.loads((d / "dataset.json").read_text())
    assert info["numTraining"] == 2 and info["labels"] == nn.NNUNET_LABELS
    x = tifffile.imread(d / "imagesTr" / "cells_0001_0000.tif")
    y = tifffile.imread(d / "labelsTr" / "cells_0001.tif")
    assert np.array_equal(x.reshape(img.shape), img)
    assert np.array_equal(y.reshape(lab.shape), nn.nnunet_target(lab))
    spacing = json.loads((d / "imagesTr" / "cells_0001.json").read_text())
    assert spacing["spacing"] == [0.1 if ndim == 3 else 999, 0.1, 0.1]
    with pytest.raises(ValueError, match="already"):
        nn.save_nnunet_dataset([(img, lab)], tmp_path, 7)


def test_nnunet_errors(tmp_path):
    a = np.zeros((5, 5), int)
    for pairs in ([], [(a, a[:4])], [(a, a), (a[None], a[None])]):
        with pytest.raises(ValueError):
            nn.save_nnunet_dataset(pairs, tmp_path)
    with pytest.raises(ValueError, match="integer"):
        nn.nnunet_target(a.astype(float))
    with pytest.raises(ValueError, match="dataset_id"):
        nn.save_nnunet_dataset([(a, a)], tmp_path, 0)
    with pytest.raises(ValueError, match="not a dataset"):
        nn.train_nnunet(tmp_path)
    with pytest.raises(FileNotFoundError):
        nn.load_nnunet(tmp_path)
    (tmp_path / "fold_all").mkdir()
    (tmp_path / "plans.json").write_text("{}")
    (tmp_path / "dataset.json").write_text('{"labels": {"cell": 1}}')
    with pytest.raises(ValueError, match="this model predicts"):
        nn.load_nnunet(tmp_path)


@pytest.mark.slow
def test_nnunet_end_to_end(tmp_path):
    """Two steps of training: checks the plumbing, not the quality."""
    import os

    pytest.importorskip("nnunetv2")
    pairs = [bttf.synthetic_cells((64, 64), n=6, seed=i) for i in range(2)]
    before = dict(os.environ)
    data = nn.save_nnunet_dataset(pairs, tmp_path, voxel_um=0.1)
    folder = nn.train_nnunet(data, epochs=1, steps=2, gpu_memory_gb=0.3,
                             device="cpu", n_jobs=1)
    assert dict(os.environ) == before
    model = nn.load_nnunet(folder, "cpu")
    img = pairs[0][0].copy()
    lab = nn.segment_nnunet(model, img, 0.1)
    assert lab.shape == img.shape and lab.dtype == np.int32
    assert np.array_equal(img, pairs[0][0])
    with pytest.raises(ValueError, match="2D"):
        nn.segment_nnunet(model, img[None], 0.1)
    with pytest.raises(RuntimeError, match="nnU-Net failed"):
        nn.train_nnunet(data, planner="NoSuchPlanner", n_jobs=1)


def test_microsam_arguments(monkeypatch):
    seen = {}

    def auto(predictor, segmenter, img, **kw):
        seen.clear()
        seen.update(kw, model=(predictor, segmenter))
        return np.ones(img.shape, np.uint32)

    monkeypatch.setattr(ms, "require", lambda name: SimpleNamespace(
        automatic_instance_segmentation=auto))
    lab = ms.segment_microsam(("p", "s"), np.zeros((8, 9)),
                              foreground_threshold=0.4)
    assert lab.dtype == np.int32 and lab.shape == (8, 9)
    assert seen["model"] == ("p", "s") and seen["ndim"] == 2
    assert seen["foreground_threshold"] == 0.4 and "min_size" not in seen
    ms.segment_microsam(("p", "s"), np.zeros((3, 8, 9)), (0.3, 0.1, 0.1),
                        min_size=5)
    assert seen["ndim"] == 3 and seen["min_size"] == 5
    assert np.allclose(seen["spacing"], (3, 1, 1))
    with pytest.raises(ValueError, match="YX"):
        ms.segment_microsam(("p", "s"), np.zeros((2, 3, 8, 9)))


def test_microsam_correction(monkeypatch):
    def annotator(img, segmentation_result, **kw):
        assert kw["return_viewer"] and kw["ndim"] == img.ndim
        return SimpleNamespace(layers={"committed_objects":
                               SimpleNamespace(data=segmentation_result)})

    state = SimpleNamespace(reset_state=lambda: None)
    monkeypatch.setattr(ms, "require", lambda name: SimpleNamespace(
        annotator=annotator, AnnotatorState=lambda: state))
    masks = touching(2).astype(np.int32)
    before = masks.copy()
    viewer = ms.correct_microsam(np.zeros(masks.shape), masks)
    viewer.layers["committed_objects"].data[:] = 1  # an edit in the window
    out = ms.corrected_labels(viewer)
    assert out.dtype == np.int32 and (out == 1).all()
    assert np.array_equal(masks, before)
    with pytest.raises(ValueError, match="same shape"):
        ms.correct_microsam(np.zeros((5, 5)), masks)
    with pytest.raises(ValueError, match="YX"):
        ms.correct_microsam(np.zeros((2, 3, 5, 5)))


@pytest.mark.parametrize("method", ["nnunet", "microsam"])
def test_get_segmenter_routes_options(monkeypatch, method):
    import importlib

    module = importlib.import_module(f"bactothefuture.segment.{method}")
    seen = {}
    monkeypatch.setattr(module, f"load_{method}",
                        lambda **kw: seen.update(load=kw) or "model")
    monkeypatch.setattr(module, f"segment_{method}",
                        lambda model, img, **kw: (model, kw))
    from bactothefuture.segment import get_segmenter

    where = {"nnunet": "model_dir", "microsam": "model"}[method]
    seg = get_segmenter(method, voxel_um=0.1, device="cpu", **{where: "x"})
    assert seg(np.zeros((4, 4))) == ("model", {"voxel_um": 0.1})
    assert seen["load"] == {where: "x", "device": "cpu"}


def test_thick_z_steps(tmp_path):
    """A perfect network gives the cells back, in the voxels of the image."""
    import tifffile

    lab = bttf.synthetic_movie(n_t=1, shape=(40, 96, 96), n=90, kind="rod",
                               radius=4.0, length=14, seed=3)[1][0]
    lab = lab[1::3].astype(np.uint16)
    vox = (0.3, 0.1, 0.1)
    data = nn.save_nnunet_dataset([(lab, lab)], tmp_path, voxel_um=vox)
    spacing = json.loads(next(data.glob("labelsTr/*.json")).read_text())
    assert spacing["spacing"] == pytest.approx([0.1] * 3)

    def predict(planes, properties):
        assert properties == spacing and planes.shape[0] == 1
        target = tifffile.imread(next(data.glob("labelsTr/*.tif")))
        assert planes.shape[1:] == target.shape
        return target

    model = SimpleNamespace(
        configuration_manager=SimpleNamespace(patch_size=(8, 8, 8)),
        predict_single_npy_array=predict)
    back = nn.segment_nnunet(model, lab, vox)
    assert back.shape == lab.shape
    assert bttf.seg_scores(lab, back)["f1"] > 0.95


def test_bad_labels_leave_no_dataset(tmp_path):
    img = np.zeros((8, 8), np.float32)
    with pytest.raises(ValueError, match="integer"):
        nn.save_nnunet_dataset([(img, img)], tmp_path)
    nn.save_nnunet_dataset([(img, img.astype(int))], tmp_path)
