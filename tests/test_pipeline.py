"""Pipeline and command line on the synthetic demo."""

import json

import numpy as np
import pandas as pd

import bactothefuture as b
from bactothefuture.cli import main


def test_demo_cli(tmp_path, capsys):
    out = tmp_path / "demo"
    assert main(["-q", "demo", str(out)]) == 0
    txt = capsys.readouterr().out
    assert "Great Scott" in txt
    for f in ("cells.csv", "tracks.csv", "lineage.csv", "per_frame.csv",
              "masks.tif", "tracked.tif", "tracks.xml", "ctc/res_track.txt",
              "config_used.json"):
        assert (out / f).exists(), f
    cells = pd.read_csv(out / "cells.csv")
    for c in ("track_id", "t", "z", "y", "x", "volume_um3", "length_um",
              "shape", "inside", "exit", "speed_um_min", "growth_per_h",
              "intensity_mean", "parent", "generation", "root",
              "old_pole_x", "new_pole_z", "poles_known"):
        assert c in cells, c
    tracks = pd.read_csv(out / "tracks.csv")
    assert len(tracks) == cells.track_id.nunique()
    for c in ("cycle_min", "old_pole_age", "daughter", "pole_confidence"):
        assert c in tracks, c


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


def test_run_on_tiff_2d(tmp_path):
    imgs, _, _ = b.synthetic_movie(n_t=6, shape=(96, 96), n=4, seed=3)
    b.save_tif(tmp_path / "movie.tif", imgs, "TYX", 0.1)
    cfg = {"input": {"path": str(tmp_path / "movie.tif"), "dt_s": 120},
           "segment": {"min_cell_um3": 0.2},
           "output": {"dir": str(tmp_path / "out"), "trackmate": True}}
    p = b.run(cfg)
    assert p.imgs.ndim == 3 and p.tracked.shape == imgs.shape
    assert "area_um2" in p.cells and len(p.lineage) >= 4


def test_new_model_under_the_same_name_changes_the_cache(tmp_path):
    """The cache key follows the model files, not only their name."""
    from bactothefuture.pipeline import _model_files

    model = tmp_path / "models" / "mine"
    model.mkdir(parents=True)
    (tmp_path / "models" / "other.h5").write_text("other")
    weights = model / "weights_best.h5"
    weights.write_text("old")
    segment = {"params": {"model_dir": str(model.parent), "name": "mine"}}
    track = {"params": {"model_name": str(model)}}
    old = _model_files(segment), _model_files(track)
    assert old[0] == _model_files(segment) and len(
        old[0]["model_files"]) == 1
    weights.write_text("newer")
    assert _model_files(segment) != old[0] and _model_files(track) != old[1]
    assert _model_files({"params": {"model_name": "ctc"}}) == {}
    assert _model_files({}) == {}
