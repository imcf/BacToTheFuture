"""Tests of the downloads from Zenodo, on a small local archive."""

import zipfile

import numpy as np
import pytest
import tifffile

from bactothefuture import datasets

REAL = "training-data-from-experimentally-acquired-images"


@pytest.fixture
def archive(tmp_path):
    img = np.random.default_rng(0).integers(0, 999, (5, 40, 40), np.uint16)
    lab = np.zeros((5, 40, 40), np.int32)
    lab[1, 5:9, 5:30] = 7
    path = tmp_path / "all.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for a, name in ((img, "raw"), (lab, "labels")):
            tifffile.imwrite(tmp_path / "x.tif", a)
            z.write(tmp_path / "x.tif", f"{REAL}/fully-manual-annotation/"
                                        f"biofilm_1_cropped_{name}.tif")
        for f in ("config.json", "thresholds.json", "weights_best.h5"):
            z.writestr(f"trained-models/stardist-opp-8/{f}", f)
    return path, img, lab


def _serve(monkeypatch, path, fail=0):
    """Answer range requests from a file; the first `fail` ones break."""
    data, seen = path.read_bytes(), []

    class Answer:
        def __init__(self, a, b):
            self.body = data[a:b + 1]
            self.headers = {"Content-Range": f"bytes {a}-{b}/{len(data)}"}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self):
            return self.body

    def urlopen(req, timeout):
        a, b = map(int, req.get_header("Range")[6:].split("-"))
        seen.append((a, b))
        if len(seen) <= fail:
            raise OSError("busy")
        return Answer(a, b)

    monkeypatch.setattr(datasets.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(datasets.time, "sleep", lambda s: None)
    return seen


def test_biofilm_from_web(archive, tmp_path, monkeypatch):
    path, img, lab = archive
    seen = _serve(monkeypatch, path, fail=2)
    got = datasets.annotated_biofilm("manual", tmp_path / "d")
    np.testing.assert_array_equal(got[0], img)
    np.testing.assert_array_equal(got[1], lab)
    assert got[1].dtype == np.int32 and got[2] == (0.1, 0.061, 0.061)
    n = len(seen)
    datasets.annotated_biofilm("manual", tmp_path / "d")
    assert len(seen) == n  # not fetched twice
    assert not list((tmp_path / "d").glob("*.part"))


def test_small_blocks(archive, monkeypatch):
    path, *_ = archive
    _serve(monkeypatch, path)
    f = datasets._RemoteFile("http://x", block=100)
    data = path.read_bytes()
    f.seek(-50, 2)
    assert f.read(10) == data[-50:-40]
    f.seek(30)
    assert f.read(500) == data[30:530]
    assert f.read(20) == data[530:550] and f.tell() == 550


def test_cut_transfer_leaves_no_file(archive, tmp_path, monkeypatch):
    path, *_ = archive
    _serve(monkeypatch, path, fail=99)
    with pytest.raises(OSError, match="busy"):
        datasets.annotated_biofilm("manual", tmp_path / "d")
    assert not (tmp_path / "d" / "manual_raw.tif").exists()


def test_model_from_local_copy(archive, tmp_path):
    out = datasets.download_stardist_opp(tmp_path / "m", source=archive[0])
    assert out == tmp_path / "m" / "stardist-opp-8"
    assert (out / "weights_best.h5").read_text() == "weights_best.h5"


def test_wrong_names():
    with pytest.raises(ValueError, match="manual"):
        datasets.annotated_biofilm(9)
    with pytest.raises(ValueError, match="stardist-opp-8"):
        datasets.download_stardist_opp(name="other")


def test_dropped_connection_is_retried(monkeypatch):
    """A transfer cut in the middle does not stop the download."""
    import http.client

    calls = []

    class Reply:
        headers = {"Content-Range": "bytes 0-0/1"}

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def read(self):
            calls.append(1)
            if len(calls) == 1:
                raise http.client.IncompleteRead(b"")
            return b"x"

    monkeypatch.setattr(datasets.urllib.request, "urlopen",
                        lambda *a, **k: Reply())
    monkeypatch.setattr(datasets.time, "sleep", lambda s: None)
    datasets._RemoteFile("http://localhost/none")
    assert len(calls) == 2
