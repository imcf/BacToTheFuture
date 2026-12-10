"""Pipeline and command line tests."""

import json
import os

import numpy as np
import pandas as pd
import pytest

import bactothefuture as b
from bactothefuture.cli import main


def test_demo_cli(tmp_path, capsys):
    out = tmp_path / "demo"
    assert main(["-q", "demo", str(out)]) == 0
    txt = capsys.readouterr().out
    assert "Great Scott" in txt
    for f in ("cells.csv", "tracks.csv", "lineage.csv", "per_frame.csv",
              "masks.tif", "tracked.tif", "tracks.xml", "ctc/res_track.txt",
              "qc_summary.png", "config_used.json"):
        assert (out / f).exists(), f
    cells = pd.read_csv(out / "cells.csv")
    for c in ("track_id", "t", "z", "y", "x", "volume_um3", "length_um",
              "shape", "inside", "exit", "speed_um_min", "growth_per_h",
              "intensity_mean", "parent", "generation", "root"):
        assert c in cells, c


def test_demo_quality_and_cache(tmp_path):
    p = b.Pipeline({"output": {"dir": str(tmp_path)}}).run()
    s = p.score()
    assert s["seg_mean_iou"] > 0.7, s
    assert s["division_f1"] >= 0.5, s
    assert b.validate_lineage(p.lineage, p.tracked) == []
    # every cell row knows its mother, generation and founder
    kids = p.cells[p.cells.parent > 0]
    assert len(kids) and (kids.generation >= 1).all()
    assert set(kids.parent) <= set(p.lineage.label)
    # second run reuses every cached step and gives the same tracks
    q = b.Pipeline({"output": {"dir": str(tmp_path)}}).run()
    assert np.array_equal(p.tracked, q.tracked)
    assert len(list((tmp_path / "cache").glob("track_*"))) == 1


def test_config_roundtrip(tmp_path):
    f = tmp_path / "c.yaml"
    assert main(["init-config", str(f)]) == 0
    cfg = b.load_config(f)
    assert cfg["segment"]["method"] == "watershed"
    assert cfg["track"]["params"]["max_step_um"] == 3.0
    j = tmp_path / "c.json"
    j.write_text(json.dumps({"track": {"method": "lap",
                                       "params": {"max_gap": 3}}}))
    cfg = b.load_config(j)
    assert cfg["track"]["params"] == {"max_gap": 3}  # params replaced
    assert cfg["input"]["dt_s"] == 60.0               # defaults kept


def test_config_validation():
    with pytest.raises(ValueError, match="min_cell_um3"):
        b.load_config({"segment": {"min_cell_um": 0.5}})
    with pytest.raises(ValueError, match="unknown config key"):
        b.load_config({"bogus_section": {}})
    # params and clean remain free-form
    cfg = b.load_config({"segment": {"params": {"custom_arg": 42}},
                         "clean": {"vol_tol": 0.5}})
    assert cfg["segment"]["params"]["custom_arg"] == 42
    assert cfg["clean"]["vol_tol"] == 0.5


def test_run_on_tiff_2d(tmp_path):
    imgs, _, _ = b.synthetic_movie(n_t=6, shape=(96, 96), n=4, seed=3)
    b.save_tif(tmp_path / "movie.tif", imgs, "TYX", 0.1)
    cfg = {"input": {"path": str(tmp_path / "movie.tif"), "dt_s": 120},
           "segment": {"min_cell_um3": 0.2},
           "output": {"dir": str(tmp_path / "out"), "trackmate": True}}
    p = b.run(cfg)
    assert p.imgs.ndim == 3 and p.tracked.shape == imgs.shape
    assert "area_um2" in p.cells and len(p.lineage) >= 4


def test_cache_invalidates_on_input_change(tmp_path):
    movie = tmp_path / "movie.tif"
    imgs1, _, _ = b.synthetic_movie(n_t=3, shape=(64, 64), n=2, seed=1)
    b.save_tif(movie, imgs1, "TYX", 0.1)
    cfg = {"input": {"path": str(movie)},
           "output": {"dir": str(tmp_path / "out"), "report": False}}
    p1 = b.Pipeline(cfg).load()

    imgs2, _, _ = b.synthetic_movie(n_t=4, shape=(64, 64), n=3, seed=2)
    b.save_tif(movie, imgs2, "TYX", 0.1)
    st = movie.stat()
    os.utime(movie, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    p2 = b.Pipeline(cfg).load()
    assert len(p1.imgs) == 3 and len(p2.imgs) == 4
    assert len(list((tmp_path / "out" / "cache").glob("load_*"))) == 2


def test_register_guard_idempotent_and_clean(tmp_path):
    imgs, _, _ = b.synthetic_movie(n_t=5, shape=(64, 64), n=3,
                                   drift=(1.0, 0.5), seed=4)
    movie = tmp_path / "drift.tif"
    b.save_tif(movie, imgs, "TYX", 0.1)
    cfg = {"input": {"path": str(movie)},
           "segment": {"min_cell_um3": 0.15},
           "register": {"enabled": True, "downsample": 1},
           "clean": {"vol_tol": 0.6, "max_gap": 1},
           "output": {"dir": str(tmp_path / "out"), "report": False}}
    # Calling register() before segment() auto-runs load+segment and is
    # idempotent when called a second time.
    p = b.Pipeline(cfg).register()
    snap = p.imgs.copy()
    p.register()
    assert np.array_equal(p.imgs, snap)
    p.track().analyse().export()
    assert len(p.lineage) >= 1


def test_empty_movie_pipeline(tmp_path):
    movie = tmp_path / "empty.tif"
    b.save_tif(movie, np.zeros((3, 48, 48), np.uint16), "TYX", 0.1)
    cfg = {"input": {"path": str(movie)},
           "output": {"dir": str(tmp_path / "out")}}
    p = b.run(cfg)
    assert len(p.cells) == 0 and len(p.lineage) == 0
    assert (tmp_path / "out" / "cells.csv").exists()
    assert (tmp_path / "out" / "qc_summary.png").exists()


def test_multichannel_measure_channels(tmp_path):
    imgs, labs, _ = b.synthetic_movie(n_t=4, shape=(64, 64), n=3, seed=5)
    # Channel 0: bacteria; Channel 1: quantitative GFP signal (100 inside)
    gfp = (labs > 0).astype(np.float32) * 100.0 + 5.0
    tcyx = np.stack([imgs.astype(np.float32), gfp], axis=1)
    movie = tmp_path / "two_ch.tif"
    b.save_tif(movie, tcyx, "TCYX", 0.1)
    cfg = {"input": {"path": str(movie), "channel": 0,
                     "measure_channels": {"gfp": 1}},
           "segment": {"min_cell_um3": 0.15},
           "output": {"dir": str(tmp_path / "out"), "report": False}}
    p = b.run(cfg)
    assert "gfp_mean" in p.cells and "gfp_sum" in p.cells
    assert p.cells["gfp_mean"].median() > 50.0
    # Second run loads cached extra_gfp.tif cleanly
    q = b.Pipeline(cfg).load()
    assert "gfp" in q.extra_imgs
    assert np.allclose(q.extra_imgs["gfp"], p.extra_imgs["gfp"])


def test_delta_pipeline_skips_segment(tmp_path, monkeypatch):
    imgs, labs, lin = b.synthetic_movie(n_t=3, shape=(48, 48), n=2, seed=6)
    movie = tmp_path / "phase.tif"
    b.save_tif(movie, imgs, "TYX", 0.1)
    called = {}

    def fake_track(masks, images, method="lap", voxel_um=1.0, **kwargs):
        called["masks"] = masks
        called["method"] = method
        return lin, labs.astype(np.int32)

    import importlib

    track_mod = importlib.import_module("bactothefuture.track")
    monkeypatch.setattr(track_mod, "track", fake_track)
    cfg = {"input": {"path": str(movie)},
           "track": {"method": "delta", "params": {}},
           "output": {"dir": str(tmp_path / "out"), "report": False}}
    p = b.run(cfg)
    assert called["method"] == "delta" and called["masks"] is None
    assert p.masks is not None and np.array_equal(p.masks, p.tracked)


def test_cli_info_run_batch_score_and_crops(tmp_path, capsys):
    imgs, labs, lin = b.synthetic_movie(n_t=4, shape=(64, 64), n=3, seed=7)
    m1 = tmp_path / "m1.tif"
    m2 = tmp_path / "m2.tif"
    b.save_tif(m1, imgs, "TYX", 0.1)
    b.save_tif(m2, imgs, "TYX", 0.1)

    # bttf info
    assert main(["-q", "info", str(m1)]) == 0
    info_out = capsys.readouterr().out
    assert "TCZYX shape:" in info_out

    # bttf run with -i and -o overrides
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps({
        "segment": {"min_cell_um3": 0.15},
        "output": {"report": False, "trackmate": False},
    }))
    run_out = tmp_path / "run_out"
    assert main(["-q", "run", str(cfg_path), "-i", str(m1),
                 "-o", str(run_out)]) == 0
    assert (run_out / "cells.csv").exists()

    # bttf run --scene all
    sc_out = tmp_path / "scene_out"
    assert main(["-q", "run", str(cfg_path), "-i", str(m1),
                 "--scene", "all", "-o", str(sc_out)]) == 0
    assert (sc_out / "batch_summary.csv").exists()

    # bttf batch
    batch_out = tmp_path / "batch_out"
    assert main(["-q", "batch", str(cfg_path), str(m1), str(m2),
                 "-o", str(batch_out)]) == 0
    summary = pd.read_csv(batch_out / "batch_summary.csv")
    assert len(summary) == 2 and set(summary["run"]) == {"m1", "m2"}

    # bttf score (folder vs CTC folder, JSON output)
    gt_dir = tmp_path / "gt_ctc"
    b.write_ctc(labs, lin, gt_dir)
    capsys.readouterr()
    assert main(["-q", "score", str(gt_dir), str(run_out), "--json"]) == 0
    scores = json.loads(capsys.readouterr().out)
    assert "f1" in scores and "division_f1" in scores

    # bttf export-crops
    crops_dir = tmp_path / "crops"
    assert main(["-q", "export-crops", str(m1), str(run_out / "masks.tif"),
                 str(crops_dir), "--crop", "a=0:2,0:32,0:32"]) == 0
    assert (crops_dir / "a_img.tif").exists()
    assert (crops_dir / "a_labels.tif").exists()
