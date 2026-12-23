"""Real annotated biofilms and trained models, to test on true data.

Jelli et al. (2023) published 3D images of *Vibrio cholerae* biofilms in
which every cell is outlined, and the StarDist networks trained on them
(Zenodo, doi:10.5281/zenodo.7704410, licence CC BY 4.0: cite the paper if
you use them). The archive is one file of 8.3 GB; the functions here fetch
only the parts you ask for.

- `annotated_biofilm`: image, true cells and voxel size.
- `download_stardist_opp`: networks for `segment_stardist(..., opp=True)`.
"""

from __future__ import annotations

import http.client
import io
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from ._utils import log

ZENODO = "https://zenodo.org/api/records/7704410/files/ZENODO.zip/content"
OPP_MODELS = ("stardist-opp-6", "stardist-opp-7", "stardist-opp-8",
              "stardist-opp-10", "stardist-opp-12")
_REAL = "training-data-from-experimentally-acquired-images"


class _RemoteFile(io.RawIOBase):
    """Read-only file on a web server, fetched block by block.

    Parameters
    ----------
    url : str
        Address; the server must accept range requests.
    block : int, optional
        Bytes fetched at once (default 16 MiB).
    """

    def __init__(self, url: str, block: int = 16 << 20):
        super().__init__()
        self.url, self.block = url, block
        self._pos, self._start, self._data = 0, 0, b""
        self._size = self._fetch(0, 0)[1]

    def _fetch(self, first: int, last: int, tries: int = 6):
        """Bytes `first` to `last` (included), and the size of the file."""
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={first}-{last}"})
        for i in range(tries):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    size = r.headers.get("Content-Range", "/").split("/")[1]
                    if not size.isdigit():
                        raise ValueError("the server ignores byte ranges")
                    data = r.read()
                if len(data) == last - first + 1:
                    return data, int(size)
                raise OSError("transfer cut off")
            except (OSError, http.client.HTTPException) as e:
                if i == tries - 1:
                    raise
                log.info("download: %s, trying again", e)
                time.sleep(2 ** i)

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self._pos = offset + (0, self._pos, self._size)[whence]
        return self._pos

    def read(self, n: int = -1) -> bytes:
        left = self._size - self._pos
        n = left if n is None or n < 0 else min(n, left)
        if n <= 0:
            return b""
        i = self._pos - self._start
        if i < 0 or i + n > len(self._data):
            last = min(self._pos + max(n, self.block), self._size) - 1
            self._start = self._pos
            self._data = self._fetch(self._pos, last)[0]
            i = 0
        self._pos += n
        return self._data[i:i + n]


def _extract(names: dict, source=ZENODO) -> None:
    """Fetch files out of the archive; files already there are kept.

    Parameters
    ----------
    names : dict
        `{path in the archive: Path of the copy}`.
    source : str or Path, optional
        Web address, or a copy of the archive on disk.
    """
    names = {k: Path(v) for k, v in names.items() if not Path(v).exists()}
    if not names:
        return
    web = str(source).startswith("http")
    with zipfile.ZipFile(_RemoteFile(source) if web else source) as z:
        for name, path in names.items():
            mb = z.getinfo(name).compress_size / 1e6
            log.info("downloading %s (%.0f MB)", path.name, mb)
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(path.name + ".part")
            with z.open(name) as a, open(part, "wb") as b:
                while chunk := a.read(1 << 22):
                    b.write(chunk)
            part.replace(path)  # a cut download never looks complete


def download_stardist_opp(model_dir="models", name: str = "stardist-opp-8",
                          source=ZENODO) -> Path:
    """Download a 3D StarDist network trained on real biofilms (5 MB).

    Trained on five *V. cholerae* biofilms (spinning disc confocal,
    0.061 x 0.061 x 0.1 um voxels). Resample your images to these voxels.

    Parameters
    ----------
    model_dir : str or Path, optional
        Folder of the models (default "models").
    name : str, optional
        One of `OPP_MODELS`, the same network trained from different random
        starts (default "stardist-opp-8", used in the paper's examples).
    source : str or Path, optional
        Address or local copy of the archive (default Zenodo).

    Returns
    -------
    Path
        `<model_dir>/<name>`, for `load_stardist`.

    Raises
    ------
    ValueError
        If `name` is unknown.

    See Also
    --------
    bactothefuture.segment.stardist.segment_stardist : Run it.

    Examples
    --------
    >>> from bactothefuture.datasets import download_stardist_opp
    >>> path = download_stardist_opp("models")  # doctest: +SKIP
    >>> seg = bttf.get_segmenter("stardist", model=path, ndim=3,
    ...                          opp=True)  # doctest: +SKIP
    """
    if name not in OPP_MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {OPP_MODELS}")
    out = Path(model_dir) / name
    _extract({f"trained-models/{name}/{f}": out / f for f in
              ("config.json", "thresholds.json", "weights_best.h5")}, source)
    return out


def annotated_biofilm(which="manual", folder="data", source=ZENODO):
    """Real 3D biofilm in which the cells are outlined.

    Use it to see how good a segmentation is on true images, or as
    training data.

    Parameters
    ----------
    which : str or int, optional
        "manual" = a crop of 129 x 257 x 257 voxels outlined by hand from
        scratch (15 MB); 1 to 5 = whole biofilms (190 to 450 MB), outlined
        by a program and corrected by hand (default "manual").
    folder : str or Path, optional
        Where to keep the files (default "data").
    source : str or Path, optional
        Address or local copy of the archive (default Zenodo).

    Returns
    -------
    img : np.ndarray
        ZYX raw image (uint16).
    labels : np.ndarray
        ZYX int32 true cells.
    voxel_um : tuple of float
        Voxel size along z, y, x in um.

    Raises
    ------
    ValueError
        If `which` is unknown.

    See Also
    --------
    bactothefuture.evaluate.seg_scores : Score masks against the truth.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.datasets import annotated_biofilm
    >>> img, true, voxel = annotated_biofilm()  # doctest: +SKIP
    >>> masks = bttf.segment(img, "watershed",
    ...                      voxel_um=voxel)  # doctest: +SKIP
    >>> bttf.seg_scores(true, masks)["f1"]  # doctest: +SKIP
    """
    import tifffile

    folder = Path(folder)
    if which == "manual":
        base = f"{_REAL}/fully-manual-annotation/biofilm_1_cropped"
        names = {f"{base}_raw.tif": folder / "manual_raw.tif",
                 f"{base}_labels.tif": folder / "manual_labels.tif"}
    elif which in (1, 2, 3, 4, 5):
        names = {
            f"{_REAL}/raw-data/biofilm_{which}_raw.tif":
                folder / f"biofilm_{which}_raw.tif",
            f"{_REAL}/semi-manual-annotation/biofilm_{which}_labels.tif":
                folder / f"biofilm_{which}_labels.tif"}
    else:
        raise ValueError(f"which must be 'manual' or 1 to 5, not {which!r}")
    _extract(names, source)
    img, labels = (tifffile.imread(p) for p in names.values())
    return img, labels.astype(np.int32), (0.1, 0.061, 0.061)


__all__ = ["OPP_MODELS", "annotated_biofilm", "download_stardist_opp"]
