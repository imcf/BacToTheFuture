"""BCM3D 2.0: 3D CARE network + seeded watershed for dense biofilms.

Trained models (E. coli, S. oneidensis, 100 nm isotropic voxels) come from
https://osf.io/m4637; get them with :func:`download_bcm3d` or
``bttf download-bcm3d models``.

The network is run either by a PyTorch port (GPU, also on Windows) or by
the original CSBDeep / TensorFlow model. Post-processing is copied
(condensed) from https://github.com/GahlmannLab/BCM3D-2.0
src/{segmentation,PostProcess}.py, MIT licence, (c) GahlmannLab.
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

    Parameters:
        model_dir (str | Path): Destination (``<model_dir>/<name>/``).
        names (list | None): Subset of :data:`BCM3D_MODELS`; None = all.

    Returns:
        Path: ``model_dir``.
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


def _bcm3d_torch(weights: str):
    """PyTorch copy of the BCM3D CARE net (residual 3D U-Net, depth 2).

    TensorFlow has no GPU support on native Windows; torch does. Weights
    are read from the Keras ``.h5`` file, so outputs match CSBDeep.
    """
    h5py = require("h5py")
    torch = require("torch")
    from torch import nn
    from torch.nn import functional as F

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.ModuleDict({n: nn.Conv3d(i, o, 3, padding=1)
                                    for n, i, o in _BCM3D_CONVS})
            self.last = nn.Conv3d(32, 2, 1)

        def forward(self, x):
            c = self.c

            def two(h, a, b):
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

    net = Net()
    with h5py.File(weights, "r") as f:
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

    Parameters:
        model_dir (str | Path): Folder holding ``<name>/weights_best.h5``.
        name (str): Model folder name.
        device (str | None): "cuda" or "cpu" for the PyTorch copy, "tf"
            for the original CSBDeep/TensorFlow model (CPU only). None =
            "cuda" if available, else "cpu" (PyTorch) or "tf".
        download (bool): Fetch the model from OSF if missing.

    Returns:
        torch.nn.Module or csbdeep CARE model, for :func:`bcm3d_predict`.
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


def bcm3d_predict(model, vol: np.ndarray, n_tiles=(1, 1, 2, 2),
                  tile: int = 128, margin: int = 32) -> np.ndarray:
    """Run the CNN; returns ZCYX with C = (distance map, boundary map).

    Same pre/post steps as CSBDeep ``CARE.predict``: 2-99.8 percentile
    normalisation, reflect padding to a multiple of 4, de-normalisation.

    Parameters:
        model: Output of :func:`load_bcm3d`.
        vol (np.ndarray): Isotropic ZYX volume (100 nm voxels for the
            published models).
        n_tiles (tuple): ZCYX tiles, TensorFlow model only.
        tile (int): YX tile size, PyTorch model only. Multiple of 4.
            GPU memory is ~1.6 GiB per 50 z slices at 128.
        margin (int): Overlap per side, > receptive-field radius (~23).
            Multiple of 4.

    Returns:
        np.ndarray: ZCYX float32 prediction.
    """
    if not hasattr(model, "parameters"):  # CSBDeep / TensorFlow
        x = np.stack((vol, vol), axis=1)  # 2 identical input channels
        return model.predict(x, "ZCYX", n_tiles=n_tiles)

    import torch

    mi, ma = np.percentile(vol, [2, 99.8])
    x = ((np.asarray(vol, np.float32) - mi) / (ma - mi + 1e-20)).astype(
        np.float32)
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
    q1, q3 = np.percentile(data, [25, 75])
    return q3 + 1.5 * (q3 - q1)


def _norm(img, lo=3, hi=99.5):
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / (b - a), 0, 1)


def _seeded_watershed(binary, represent, t, min_seed):
    from skimage import measure, morphology
    from skimage.segmentation import watershed

    seeds = measure.label(represent > t, connectivity=1)
    seeds = morphology.remove_small_objects(seeds, min_size=min_seed)
    lab = watershed(-represent, seeds, mask=binary) + binary
    lab = measure.label(lab, background=0, connectivity=1)
    return morphology.remove_small_objects(lab, min_size=min_seed)


def area_and_hull(labels: np.ndarray) -> dict:
    """Voxel count and convex-hull volume (voxels) of every label.

    Same role as regionprops ``area`` / ``area_convex`` but much faster:
    skimage rasterises each 3D hull, here qhull returns its volume
    directly. The hull of the surface voxel centres is grown by half a
    voxel (volume + area / 2), so it is close to ``area_convex``.

    Parameters:
        labels (np.ndarray): (Z)YX label image.

    Returns:
        dict: ``label``, ``area``, ``area_convex`` arrays (labels > 0).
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
    p = area_and_hull(labels)
    bad = p["label"][(p["area"] > v_max)
                     | (p["area_convex"] / p["area"] > upper_sol)]
    to_split = np.isin(labels, bad)
    labels = np.where(to_split, 0, labels)
    to_split = to_split.astype(int)
    return to_split, represent * to_split, labels


def _combine(remain, processed, max_label, v_min):
    from skimage import measure, morphology

    processed = np.where(processed > 0, processed + max_label, 0)
    lab = measure.label(remain + processed, background=0)
    return morphology.remove_small_objects(lab, min_size=v_min)


def bcm3d_postprocess(pred: np.ndarray, min_size: int = 27,
                      min_seed: int = 12, dilation: int = 2) -> np.ndarray:
    """BCM3D 2.0 thresholding + two rounds of seeded watershed.

    Defaults are the authors' values for 100 nm voxels; scale ``min_size``
    and ``min_seed`` with (0.1 / voxel_um) ** 3 for other voxel sizes.

    Parameters:
        pred (np.ndarray): ZCYX CNN output from :func:`bcm3d_predict`.
        min_size (int): Smallest object (voxels).
        min_seed (int): Smallest watershed seed (voxels).
        dilation (int): Final dilation radius (voxels).

    Returns:
        np.ndarray: Label volume (int32).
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
    """Foreground and contour maps (for Ultrack) from a BCM3D prediction.

    Parameters:
        pred (np.ndarray): ZCYX output of :func:`bcm3d_predict`.

    Returns:
        tuple: (foreground in {0, 1}, contours in [0, 1]); contours are high
        between cells (inverted distance map + boundary map).
    """
    from skimage import filters

    d, bnd = _norm(pred[:, 0]), _norm(pred[:, 1])
    fg = (d > filters.threshold_otsu(d)).astype(np.float32)
    ct = np.clip(0.5 * (1 - d) + 0.5 * bnd, 0, 1).astype(np.float32)
    return fg, ct


def segment_bcm3d(model, vol: np.ndarray, voxel_um: float = 0.1,
                  return_maps: bool = False, **predict_kw):
    """Prediction + post-processing in one call.

    ``min_size`` / ``min_seed`` are scaled from the 100 nm defaults to
    ``voxel_um``.

    Parameters:
        model: From :func:`load_bcm3d`.
        vol (np.ndarray): Isotropic ZYX volume.
        voxel_um (float): Its voxel side (um).
        return_maps (bool): Also return the Ultrack maps.
        **predict_kw: Passed to :func:`bcm3d_predict`.

    Returns:
        np.ndarray | tuple: Labels, or (labels, foreground, contours).
    """
    pred = bcm3d_predict(model, vol, **predict_kw)
    k = (0.1 / voxel_um) ** 3
    lab = bcm3d_postprocess(pred, min_size=max(1, round(27 * k)),
                            min_seed=max(1, round(12 * k)))
    if return_maps:
        return (lab, *bcm3d_maps(pred))
    return lab
