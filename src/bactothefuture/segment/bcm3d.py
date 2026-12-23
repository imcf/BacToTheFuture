"""BCM3D 2.0: 3D CARE network + seeded watershed for dense biofilms.

Trained models (E. coli, S. oneidensis, 100 nm isotropic voxels) come from
https://osf.io/m4637; get them with `download_bcm3d` or
`bttf download-bcm3d models`.

The network is run either by a PyTorch port (GPU, also on Windows) or by
the original CSBDeep / TensorFlow model. Post-processing is copied
(condensed) from https://github.com/GahlmannLab/BCM3D-2.0
`src/{segmentation,PostProcess}.py`, MIT licence, (c) GahlmannLab.

Contents:

- `download_bcm3d`: fetch the trained models from OSF.
- `load_bcm3d`: load a network (PyTorch or CSBDeep).
- `bcm3d_predict`: run the network, giving distance and boundary maps.
- `bcm3d_postprocess`: thresholding and seeded watershed to labels.
- `bcm3d_maps`: foreground and contour maps for Ultrack.
- `segment_bcm3d`: prediction and post-processing in one call.
- `bcm3d_net`: an untrained network, for `bactothefuture.segment.training`.
- `area_and_hull`: fast volume and convex-hull volume per label.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .._utils import log, require

BCM3D_MODELS = {  # name -> (config.json url, weights_best.h5 url)
    "bcm3d_ecoli": ("https://osf.io/download/k62ch/",
                    "https://osf.io/download/6345c6fcec7f3f2711f5f4f7/"),
    "bcm3d_shewanella": ("https://osf.io/download/kuy92/",
                         "https://osf.io/download/63459a5131d6531a9e2dd3e9/"),
}

_BCM3D_CONVS = [  # (keras layer name, in, out) of the CSBDeep 3D U-Net
    ("down_level_0_no_0", 2, 32), ("down_level_0_no_1", 32, 32),
    ("down_level_1_no_0", 32, 64), ("down_level_1_no_1", 64, 64),
    ("middle_0", 64, 128), ("middle_2", 128, 64),
    ("up_level_1_no_0", 128, 64), ("up_level_1_no_2", 64, 32),
    ("up_level_0_no_0", 64, 32), ("up_level_0_no_2", 32, 32),
]


def download_bcm3d(model_dir="models", names=None) -> Path:
    """Download BCM3D 2.0 trained models from OSF.

    Files already present are not downloaded again.

    Parameters
    ----------
    model_dir : str or Path, optional
        Destination; each model goes to `<model_dir>/<name>/`
        (default "models").
    names : list of str or None, optional
        Subset of the keys of `BCM3D_MODELS`; None = all (default None).

    Returns
    -------
    Path
        `model_dir`.

    See Also
    --------
    load_bcm3d : Load a downloaded model.

    Examples
    --------
    >>> from bactothefuture.segment.bcm3d import download_bcm3d
    >>> download_bcm3d("models", ["bcm3d_ecoli"])  # doctest: +SKIP
    """
    import urllib.request

    root = Path(model_dir)
    for name in names or BCM3D_MODELS:
        cfg, w = BCM3D_MODELS[name]
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        for url, fn in ((cfg, "config.json"), (w, "weights_best.h5")):
            if not (d / fn).exists():
                log.info("downloading %s/%s", name, fn)
                urllib.request.urlretrieve(url, d / fn)
    return root


def bcm3d_net(width: int = 32):
    """Build the BCM3D CARE network (residual 3D U-Net), untrained.

    It has no batch normalisation: a prediction never depends on the
    other images of a batch.

    Parameters
    ----------
    width : int, optional
        Channels of the first level; the published models have 32. Fewer
        make a smaller and faster network (default 32).

    Returns
    -------
    torch.nn.Module
        PyTorch network with random weights, on the CPU.

    See Also
    --------
    load_bcm3d : A trained network.
    bactothefuture.segment.training.train_bcm3d : Train it.

    Examples
    --------
    >>> from bactothefuture.segment.bcm3d import bcm3d_net
    >>> net = bcm3d_net(width=8)  # doctest: +SKIP
    """
    torch = require("torch")
    from torch import nn
    from torch.nn import functional as F

    class Net(nn.Module):
        """Residual 3D U-Net (depth 2) of the BCM3D CARE model."""

        def __init__(self):
            """Create the convolution layers."""
            super().__init__()
            self.c = nn.ModuleDict({  # the image itself has 2 channels
                n: nn.Conv3d(i if i == 2 else i * width // 32,
                             o * width // 32, 3, padding=1)
                for n, i, o in _BCM3D_CONVS})
            self.last = nn.Conv3d(width, 2, 1)
            for conv in (*self.c.values(), self.last):
                nn.init.kaiming_normal_(conv.weight, nonlinearity="relu")
                nn.init.zeros_(conv.bias)

        def forward(self, x):
            """Predict the (distance, boundary) maps.

            Parameters
            ----------
            x : torch.Tensor
                Input of shape (N, 2, Z, Y, X).

            Returns
            -------
            torch.Tensor
                Residual output of shape (N, 2, Z, Y, X).
            """
            c = self.c

            def two(h, a, b):
                """Apply conv `a` then conv `b`, each with ReLU, to `h`.

                Parameters
                ----------
                h : torch.Tensor
                    Input feature map.
                a, b : str
                    Names of the two convolutions.

                Returns
                -------
                torch.Tensor
                    Output feature map.
                """
                return F.relu(c[b](F.relu(c[a](h))))

            s0 = two(x, "down_level_0_no_0", "down_level_0_no_1")
            s1 = two(F.max_pool3d(s0, 2), "down_level_1_no_0",
                     "down_level_1_no_1")
            h = two(F.max_pool3d(s1, 2), "middle_0", "middle_2")
            h = torch.cat([F.interpolate(h, scale_factor=2), s1], 1)
            h = two(h, "up_level_1_no_0", "up_level_1_no_2")
            h = torch.cat([F.interpolate(h, scale_factor=2), s0], 1)
            h = two(h, "up_level_0_no_0", "up_level_0_no_2")
            return self.last(h) + x  # residual, linear output

    return Net()


def _bcm3d_torch(weights: str):
    """Load a Keras `.h5` file into the PyTorch copy of the BCM3D net.

    TensorFlow has no GPU support on native Windows; torch does. Weights
    are read from the Keras `.h5` file, so outputs match CSBDeep.

    Parameters
    ----------
    weights : str
        Path to `weights_best.h5`.

    Returns
    -------
    torch.nn.Module
        The network in eval mode, on the CPU.
    """
    h5py = require("h5py")
    torch = require("torch")

    with h5py.File(weights, "r") as f:
        first = _BCM3D_CONVS[0][0]
        net = bcm3d_net(f[first][first]["bias:0"].shape[0])
        layers = [(n, net.c[n]) for n, *_ in _BCM3D_CONVS]
        for name, conv in layers + [("conv3d_1", net.last)]:
            g = f[name][name]
            k = torch.from_numpy(g["kernel:0"][()])  # (z, y, x, in, out)
            conv.weight.data = k.permute(4, 3, 0, 1, 2).contiguous()
            conv.bias.data = torch.from_numpy(g["bias:0"][()])
    return net.eval()


def load_bcm3d(model_dir="models", name: str = "bcm3d_ecoli",
               device: str | None = None, download: bool = False):
    """Load a BCM3D 2.0 network.

    Parameters
    ----------
    model_dir : str or Path, optional
        Folder holding `<name>/weights_best.h5` (default "models").
    name : str, optional
        Model folder name (default "bcm3d_ecoli").
    device : str or None, optional
        "cuda" or "cpu" for the PyTorch copy, "tf" for the original
        CSBDeep / TensorFlow model (CPU only). None = "cuda" if
        available, else "cpu" (PyTorch) or "tf" when torch is missing
        (default None).
    download : bool, optional
        Fetch the model from OSF if missing (default False).

    Returns
    -------
    torch.nn.Module or csbdeep.models.CARE
        The network, to pass to `bcm3d_predict`.

    See Also
    --------
    download_bcm3d : Fetch the trained models.

    Examples
    --------
    >>> from bactothefuture.segment.bcm3d import load_bcm3d
    >>> model = load_bcm3d("models", download=True)  # doctest: +SKIP
    """
    weights = Path(model_dir) / name / "weights_best.h5"
    if not weights.exists() and download:
        download_bcm3d(model_dir, [name])
    if device is None:
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "tf"
    if device == "tf":
        care = require("csbdeep.models")
        return care.CARE(config=None, name=name, basedir=str(model_dir))
    return _bcm3d_torch(str(weights)).to(device)


def _net_input(vol: np.ndarray):
    """Normalise a volume for the network (2-99.8 percentiles to 0-1).

    Parameters
    ----------
    vol : np.ndarray
        ZYX volume.

    Returns
    -------
    tuple
        `(x, mi, ma)`: the float32 volume and the two percentiles.
    """
    mi, ma = np.percentile(vol, [2, 99.8])
    x = (np.asarray(vol, np.float32) - mi) / (ma - mi + 1e-20)
    return x.astype(np.float32), mi, ma


def bcm3d_predict(model, vol: np.ndarray, n_tiles=(1, 1, 2, 2),
                  tile: int = 128, margin: int = 32) -> np.ndarray:
    """Run the CNN and return the distance and boundary maps.

    Same pre/post steps as CSBDeep `CARE.predict`: 2-99.8 percentile
    normalisation, reflect padding to a multiple of 4, de-normalisation.
    The PyTorch model is run on YX tiles to bound GPU memory.

    Parameters
    ----------
    model : torch.nn.Module or csbdeep.models.CARE
        Output of `load_bcm3d`.
    vol : np.ndarray
        Isotropic ZYX volume (100 nm voxels for the published models).
    n_tiles : tuple of int, optional
        Number of ZCYX tiles, TensorFlow model only (default
        (1, 1, 2, 2)).
    tile : int, optional
        YX tile size in voxels, PyTorch model only; multiple of 4. GPU
        memory is about 1.6 GiB per 50 z slices at 128 (default 128).
    margin : int, optional
        Overlap per side, in voxels; larger than the receptive-field
        radius (about 23) and a multiple of 4 (default 32).

    Returns
    -------
    np.ndarray
        ZCYX float32 prediction, with C = (distance map, boundary map).

    See Also
    --------
    bcm3d_postprocess : Turn the prediction into labels.

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.segment.bcm3d import (
    ...     load_bcm3d, bcm3d_predict)
    >>> vol = np.random.default_rng(0).random((32, 64, 64))
    >>> model = load_bcm3d("models")  # doctest: +SKIP
    >>> pred = bcm3d_predict(model, vol)  # doctest: +SKIP
    """
    if not hasattr(model, "parameters"):  # CSBDeep / TensorFlow
        x = np.stack((vol, vol), axis=1)  # 2 identical input channels
        return model.predict(x, "ZCYX", n_tiles=n_tiles)

    import torch

    x, mi, ma = _net_input(vol)
    shape = x.shape
    # pad every axis to a multiple of 4, split like CSBDeep's resizer
    pads = [((4 - s % 4) % 4 // 2, (4 - s % 4) % 4 - (4 - s % 4) % 4 // 2)
            for s in shape]
    x = np.pad(x, pads, mode="reflect")
    Yp, Xp = x.shape[1:]
    out = np.empty((x.shape[0], 2, Yp, Xp), np.float32)
    dev = next(model.parameters()).device
    # YX tiles with `margin` context, clipped at the border like CSBDeep:
    # all bounds are multiples of 4, so pooling grids match an untiled run
    with torch.inference_mode():
        for y0 in range(0, Yp, tile):
            for x0 in range(0, Xp, tile):
                ya, xa = max(0, y0 - margin), max(0, x0 - margin)
                yb = min(Yp, y0 + tile + margin)
                xb = min(Xp, x0 + tile + margin)
                t = torch.from_numpy(np.ascontiguousarray(x[:, ya:yb, xa:xb]))
                t = t[None, None].expand(1, 2, *t.shape).to(dev)
                h, w = min(tile, Yp - y0), min(tile, Xp - x0)
                p = model(t)[0, :, :, y0 - ya:y0 - ya + h,
                             x0 - xa:x0 - xa + w]
                out[:, :, y0:y0 + h, x0:x0 + w] = \
                    p.permute(1, 0, 2, 3).cpu().numpy()
    (z0, _), (y0, _), (x0, _) = pads
    out = out[z0:z0 + shape[0], :, y0:y0 + shape[1], x0:x0 + shape[2]]
    return out * (ma - mi) + mi


def _upper_fence(data):
    """Return the Tukey upper fence (Q3 + 1.5 IQR) of `data`.

    Parameters
    ----------
    data : np.ndarray
        Values.

    Returns
    -------
    float
        Q3 + 1.5 * (Q3 - Q1).
    """
    q1, q3 = np.percentile(data, [25, 75])
    return q3 + 1.5 * (q3 - q1)


def _norm(img, lo=3, hi=99.5):
    """Rescale `img` to [0, 1] between its `lo` and `hi` percentiles.

    Parameters
    ----------
    img : np.ndarray
        Image.
    lo, hi : float
        Percentiles mapped to 0 and 1 (default 3 and 99.5).

    Returns
    -------
    np.ndarray
        Clipped, rescaled image.
    """
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / (b - a), 0, 1)


def _seeded_watershed(binary, represent, t, min_seed):
    """Watershed of `binary` seeded by the parts of `represent` > `t`.

    Parameters
    ----------
    binary : np.ndarray
        Boolean mask to split.
    represent : np.ndarray
        Landscape whose high parts are the seeds.
    t : float
        Seed threshold on `represent`.
    min_seed : int
        Smallest seed and smallest result object, in voxels.

    Returns
    -------
    np.ndarray
        Label image.
    """
    from skimage import measure, morphology
    from skimage.segmentation import watershed

    seeds = measure.label(represent > t, connectivity=1)
    seeds = morphology.remove_small_objects(seeds, min_size=min_seed)
    lab = watershed(-represent, seeds, mask=binary) + binary
    lab = measure.label(lab, background=0, connectivity=1)
    return morphology.remove_small_objects(lab, min_size=min_seed)


def area_and_hull(labels: np.ndarray) -> dict:
    """Measure the voxel count and convex-hull volume of every label.

    Same role as regionprops `area` / `area_convex` but much faster:
    skimage rasterises each 3D hull, here qhull returns its volume
    directly. The hull of the surface voxel centres is grown by half a
    voxel (volume + area / 2), so it is close to `area_convex`. Flat or
    tiny objects fall back to their voxel count.

    Parameters
    ----------
    labels : np.ndarray
        (Z)YX label image.

    Returns
    -------
    dict of str to np.ndarray
        Arrays `label`, `area` (voxels) and `area_convex` (voxels), one
        entry per label present (labels > 0).

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.segment.bcm3d import area_and_hull
    >>> lab = np.zeros((10, 10, 10), int)
    >>> lab[2:7, 2:7, 2:7] = 1
    >>> p = area_and_hull(lab)
    >>> print(p["label"].tolist(), p["area"].tolist())
    [1] [125.0]
    >>> print(bool(p["area_convex"][0] >= p["area"][0]))
    True
    """
    from scipy.spatial import ConvexHull, QhullError

    surface = labels != ndi.grey_erosion(labels, size=3)
    lab, area, hull = [], [], []
    for i, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is None:
            continue
        obj = labels[sl] == i
        n = int(obj.sum())
        pts = np.argwhere(obj & surface[sl]).astype(np.float32)
        try:
            h = ConvexHull(pts)
            v = h.volume + 0.5 * h.area
        except (QhullError, ValueError):  # flat / tiny object
            v = n
        lab.append(i)
        area.append(n)
        hull.append(max(v, n))
    return {"label": np.array(lab, int), "area": np.array(area, float),
            "area_convex": np.array(hull, float)}


def _cell_filter(labels, represent, v_max, upper_sol):
    """Split off oversized or non-convex labels.

    Parameters
    ----------
    labels : np.ndarray
        Label image.
    represent : np.ndarray
        Landscape to restrict to the selected objects.
    v_max : float
        Objects larger than this (voxels) are selected.
    upper_sol : float
        Objects whose hull / volume ratio exceeds this are selected.

    Returns
    -------
    to_split : np.ndarray
        Integer mask of the selected objects.
    represent : np.ndarray
        `represent` restricted to the mask.
    labels : np.ndarray
        Labels with the selected objects removed.
    """
    p = area_and_hull(labels)
    bad = p["label"][(p["area"] > v_max)
                     | (p["area_convex"] / p["area"] > upper_sol)]
    to_split = np.isin(labels, bad)
    labels = np.where(to_split, 0, labels)
    to_split = to_split.astype(int)
    return to_split, represent * to_split, labels


def _combine(remain, processed, max_label, v_min):
    """Merge kept and re-segmented labels, dropping objects below `v_min`.

    Parameters
    ----------
    remain : np.ndarray
        Labels kept as they are.
    processed : np.ndarray
        Re-segmented labels, shifted by `max_label` to stay distinct.
    max_label : int
        Largest label of `remain`.
    v_min : float
        Smallest object kept, in voxels.

    Returns
    -------
    np.ndarray
        Relabelled union.
    """
    from skimage import measure, morphology

    processed = np.where(processed > 0, processed + max_label, 0)
    lab = measure.label(remain + processed, background=0)
    return morphology.remove_small_objects(lab, min_size=v_min)


def bcm3d_postprocess(pred: np.ndarray, min_size: int = 27,
                      min_seed: int = 12, dilation: int = 2) -> np.ndarray:
    """Turn a BCM3D prediction into labels (thresholds + seeded watershed).

    Thresholds the distance map, then runs two rounds of seeded watershed
    on objects that are too large or not convex enough. Defaults are the
    authors' values for 100 nm voxels; scale `min_size` and `min_seed`
    with (0.1 / voxel_um) ** 3 for other voxel sizes.

    Parameters
    ----------
    pred : np.ndarray
        ZCYX CNN output from `bcm3d_predict`.
    min_size : int, optional
        Smallest object kept, in voxels (default 27).
    min_seed : int, optional
        Smallest watershed seed, in voxels (default 12).
    dilation : int, optional
        Final dilation radius, in voxels (default 2).

    Returns
    -------
    np.ndarray
        Label volume (int32), 0 = background.

    See Also
    --------
    bcm3d_predict : Produce `pred`.
    segment_bcm3d : Both steps with voxel-size scaling.
    """
    from skimage import filters, measure, morphology

    d, b = _norm(pred[:, 0]), _norm(pred[:, 1])
    sub = np.clip(d - b, 0, None)
    bin2 = sub > filters.threshold_otsu(sub)
    lab = morphology.binary_erosion(d > filters.threshold_otsu(d),
                                    morphology.ball(1))
    lab = measure.label(lab, connectivity=1)
    lab = morphology.dilation(lab, morphology.ball(1))
    lab = morphology.remove_small_objects(lab, min_size)
    if lab.max() == 0:
        return lab.astype(np.int32)

    p = area_and_hull(lab)
    v_max = _upper_fence(p["area"])
    v_min = v_max / 10
    upper_sol = _upper_fence(p["area_convex"] / p["area"])
    rep = bin2 * sub

    # round 1: simple seeded watershed on oversized / non-convex objects
    sb, sr, keep = _cell_filter(lab, rep, v_max, upper_sol)
    lab = _combine(keep, _seeded_watershed(sb, sr, 0, min_seed),
                   lab.max(), v_min)

    # round 2: multi-Otsu seeds on what is still oversized
    sb1, sr1, keep1 = _cell_filter(lab, rep, v_max, upper_sol)
    if sb1.sum() > 0:
        th = filters.threshold_multiotsu(sr1, classes=5)
        l1 = _seeded_watershed(sb1, sr1, th[-2], min_seed)
        sb2, sr2, keep2 = _cell_filter(l1, sr1, v_max, upper_sol)
        l2 = _seeded_watershed(sb2, sr2, th[-1], min_seed)
        post = measure.label(keep2 + l2, background=0, connectivity=1)
        lab = _combine(keep1, post, lab.max(), v_min)
    lab = morphology.dilation(lab, morphology.ball(dilation))
    return lab.astype(np.int32)


def bcm3d_maps(pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute foreground and contour maps (for Ultrack) from a prediction.

    Parameters
    ----------
    pred : np.ndarray
        ZCYX output of `bcm3d_predict`.

    Returns
    -------
    foreground : np.ndarray
        ZYX float32 map in {0, 1}, from an Otsu threshold of the distance
        map.
    contours : np.ndarray
        ZYX float32 map in [0, 1], high between cells (inverted distance
        map averaged with the boundary map).

    See Also
    --------
    bcm3d_predict : Produce `pred`.
    """
    from skimage import filters

    d, bnd = _norm(pred[:, 0]), _norm(pred[:, 1])
    fg = (d > filters.threshold_otsu(d)).astype(np.float32)
    ct = np.clip(0.5 * (1 - d) + 0.5 * bnd, 0, 1).astype(np.float32)
    return fg, ct


def segment_bcm3d(model, vol: np.ndarray, voxel_um: float = 0.1,
                  return_maps: bool = False, **predict_kw):
    """Segment a 3D volume with BCM3D: prediction and post-processing.

    `min_size` / `min_seed` of `bcm3d_postprocess` are scaled from the
    100 nm defaults to `voxel_um`.

    Parameters
    ----------
    model : torch.nn.Module or csbdeep.models.CARE
        Model from `load_bcm3d`.
    vol : np.ndarray
        Isotropic ZYX volume.
    voxel_um : float, optional
        Voxel side in um (default 0.1).
    return_maps : bool, optional
        Also return the Ultrack maps of `bcm3d_maps` (default False).
    **predict_kw
        Passed to `bcm3d_predict`.

    Returns
    -------
    np.ndarray or tuple of np.ndarray
        Labels (int32), or (labels, foreground, contours) when
        `return_maps` is True.

    See Also
    --------
    bcm3d_predict : The network step.
    bcm3d_postprocess : The watershed step.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment.bcm3d import (
    ...     load_bcm3d, segment_bcm3d)
    >>> vol, _ = bttf.synthetic_cells((48, 96, 96), n=20, kind="coccus")
    >>> model = load_bcm3d("models")  # doctest: +SKIP
    >>> labels = segment_bcm3d(model, vol, voxel_um=0.1)  # doctest: +SKIP
    """
    pred = bcm3d_predict(model, vol, **predict_kw)
    k = (0.1 / voxel_um) ** 3
    lab = bcm3d_postprocess(pred, min_size=max(1, round(27 * k)),
                            min_seed=max(1, round(12 * k)))
    if return_maps:
        return (lab, *bcm3d_maps(pred))
    return lab
