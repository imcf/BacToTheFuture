"""nnU-Net v2: train a network that sets itself up for your images.

nnU-Net (Isensee et al. 2021) reads the size, voxels and brightness of
your annotated images and chooses the network, its settings and its
training from them. It works in 2D and 3D; volumes with thick z steps are
resampled to cubic voxels, as thin cells would have no core left. There
is no ready-made model for bacteria: you need images with true cells,
your own or simulated ones (see `bactothefuture.segment.training`), and
a GPU for the training. Install it in an environment of its own
(Python >= 3.11) with `pip install 'bactothefuture[nnunet]'`.

nnU-Net gives a class to every voxel, not a cell number. So that touching
cells come apart again, the cells are drawn in two classes: a core, and a
border one voxel thick (`nnunet_target`). After the prediction every core
becomes a cell, and every border voxel joins the nearest core
(`nnunet_instances`).

Contents:

- `nnunet_target`, `nnunet_instances`: cells to classes, and back.
- `save_nnunet_dataset`: write images and labels for nnU-Net.
- `train_nnunet`: train on this dataset.
- `load_nnunet`, `segment_nnunet`: use the trained model.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .._utils import as_spacing, log, require
from ..preprocess import to_isotropic

NNUNET_LABELS = {"background": 0, "core": 1, "border": 2}
_TRAINER, _PLANS = "nnUNetTrainer", "nnUNetPlans"


def nnunet_target(labels: np.ndarray) -> np.ndarray:
    """Draw cells as background, core and border, for nnU-Net.

    The border is the outer layer of a cell, one voxel thick, so that two
    touching cells have two voxels of border between their cores. Every
    cell keeps exactly one core: cells too thin for one get a single
    voxel, and of the pieces left in a cell with a narrow waist the
    largest is kept.

    Give cubic voxels, as `save_nnunet_dataset` does: with thick z steps
    the border of thin cells leaves no core, and neighbours merge.

    Parameters
    ----------
    labels : np.ndarray
        (Z)YX labels, 0 = background.

    Returns
    -------
    np.ndarray
        Classes (uint8): 0 background, 1 core, 2 border.

    See Also
    --------
    nnunet_instances : The way back.

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.segment.nnunet import nnunet_target
    >>> labels = np.zeros((5, 9), int)
    >>> labels[1:4, 1:4], labels[1:4, 4:8] = 1, 2
    >>> print(nnunet_target(labels))
    [[0 0 0 0 0 0 0 0 0]
     [0 2 2 2 2 2 2 2 0]
     [0 2 1 2 2 1 1 2 0]
     [0 2 2 2 2 2 2 2 0]
     [0 0 0 0 0 0 0 0 0]]
    """
    from skimage.measure import label

    lab = np.asarray(labels)
    if lab.ndim not in (2, 3) or lab.dtype.kind not in "iu":
        raise ValueError("expected a (Z)YX array of integer labels, got "
                         f"shape {lab.shape} and type {lab.dtype}")
    fp = ndi.generate_binary_structure(lab.ndim, 1)
    core = lab > 0
    for f in (ndi.minimum_filter, ndi.maximum_filter):
        core &= f(lab, footprint=fp, mode="nearest") == lab
    out = np.where(lab > 0, 2, 0).astype(np.uint8)
    # the largest piece of core of every cell
    pieces = label(np.where(core, lab, 0), connectivity=1)
    ids, first, size = np.unique(pieces, return_index=True,
                                 return_counts=True)
    ids, first, size = ids[ids > 0], first[ids > 0], size[ids > 0]
    owner = lab.ravel()[first]
    order = np.lexsort((size, owner))
    last = np.append(owner[order][1:] != owner[order][:-1],
                     True)[:len(order)]
    out[np.isin(pieces, ids[order][last])] = 1
    # cells without a core: their deepest voxel
    lost = np.setdiff1d(lab, np.append(owner, 0))
    if len(lost):
        thin = np.where(np.isin(lab, lost), lab, 0)
        cells, thin = np.unique(thin, return_inverse=True)
        thin = thin.reshape(lab.shape)
        for i, box in enumerate(ndi.find_objects(thin), 1):
            depth = ndi.distance_transform_edt(np.pad(thin[box] == i, 1))
            at = np.unravel_index(depth.argmax(), depth.shape)
            out[tuple(s.start + a - 1 for s, a in zip(box, at))] = 1
    return out


def nnunet_instances(classes: np.ndarray, voxel_um=1.0,
                     min_size: int = 0) -> np.ndarray:
    """Turn background, core and border back into separate cells.

    Every connected core becomes a cell, and every border voxel joins the
    nearest one. Border voxels not connected to any core make a cell of
    their own.

    Parameters
    ----------
    classes : np.ndarray
        (Z)YX classes: 0 background, 1 core, 2 border.
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).
    min_size : int, optional
        Smallest cell kept, in voxels (default 0, keep all).

    Returns
    -------
    np.ndarray
        Labels (int32), 0 = background.

    See Also
    --------
    nnunet_target : Cells to classes.

    Examples
    --------
    >>> import numpy as np
    >>> from bactothefuture.segment.nnunet import (
    ...     nnunet_instances, nnunet_target)
    >>> labels = np.zeros((5, 9), int)
    >>> labels[1:4, 1:4], labels[1:4, 4:8] = 1, 2
    >>> print(np.array_equal(nnunet_instances(nnunet_target(labels)),
    ...                      labels))
    True
    """
    from skimage.measure import label

    classes = np.asarray(classes)
    s = as_spacing(voxel_um, classes.ndim)
    cells = classes > 0
    core, n = label(classes == 1, connectivity=1, return_num=True)
    out = np.zeros(classes.shape, np.int32)
    if n:
        near = ndi.distance_transform_edt(
            core == 0, sampling=s, return_distances=False,
            return_indices=True)
        out[cells] = core[tuple(a[cells] for a in near)]
    clumps = label(cells, connectivity=1)
    has_core = np.zeros(clumps.max() + 1, bool)
    has_core[clumps[classes == 1]] = True
    alone = cells & ~has_core[clumps]
    out[alone] = clumps[alone] + n
    return _keep_large(out, min_size)


def _keep_large(labels: np.ndarray, min_size: int) -> np.ndarray:
    """Remove the cells below `min_size` voxels, number the others 1 to n."""
    keep = np.bincount(labels.ravel()) >= max(min_size, 1)
    keep[0] = False
    lut = np.where(keep, np.cumsum(keep), 0).astype(np.int32)
    return lut[labels]


def save_nnunet_dataset(pairs, folder, dataset_id: int = 1,
                        name: str = "bacteria", voxel_um=1.0) -> Path:
    """Write images and their true cells as an nnU-Net dataset.

    Parameters
    ----------
    pairs : iterable of tuple of np.ndarray
        `(image, labels)`, all 2D (YX) or all 3D (ZYX), your annotations
        or simulated ones. All the cells of an image must be labelled.
    folder : str or Path
        Folder for everything nnU-Net writes. The dataset goes to
        `<folder>/nnUNet_raw/Dataset<id>_<name>/`.
    dataset_id : int, optional
        Number of the dataset, 1 to 999 (default 1).
    name : str, optional
        Name of the dataset (default "bacteria").
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis (default 1.0).

    Returns
    -------
    Path
        The folder of the dataset, for `train_nnunet`.

    Raises
    ------
    ValueError
        If the images and labels do not fit together, or a dataset with
        this number exists already.

    See Also
    --------
    train_nnunet : Train on it.

    Notes
    -----
    Does not need nnU-Net itself. A 2D image is stored as a single plane,
    a volume with cubic voxels as fine as its finest axis: a border one
    voxel thick would leave no core in cells of only a few planes.

    Examples
    --------
    >>> import tempfile
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment.nnunet import save_nnunet_dataset
    >>> pairs = [bttf.synthetic_cells((64, 64), n=6, seed=i)
    ...          for i in range(2)]
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     data = save_nnunet_dataset(pairs, tmp, voxel_um=0.1)
    ...     print(data.name, len(list(data.glob("imagesTr/*.tif"))))
    Dataset001_bacteria 2
    """
    import tifffile

    if not 1 <= int(dataset_id) <= 999:
        raise ValueError("dataset_id must be between 1 and 999")
    pairs = [(np.asarray(i), np.asarray(m)) for i, m in pairs]
    if not pairs:
        raise ValueError("no pair of image and labels")
    ndim = pairs[0][0].ndim
    for img, lab in pairs:
        if img.shape != lab.shape or img.ndim != ndim or ndim not in (2, 3):
            raise ValueError(f"image {img.shape} and labels {lab.shape} "
                             "must have the same shape, all 2D or all 3D")
    vox = as_spacing(voxel_um, ndim)
    if ndim == 3:
        pairs = [(to_isotropic(i, vox), to_isotropic(m, vox, order=0))
                 for i, m in pairs]
        vox[:] = vox.min()
    spacing = vox.tolist()
    if ndim == 2:
        spacing = [999.0, *spacing]  # how nnU-Net marks single planes
    raw = Path(folder) / "nnUNet_raw"
    code = f"Dataset{int(dataset_id):03d}_"
    if any(raw.glob(code + "*")):
        raise ValueError(f"{raw} already has a dataset {int(dataset_id)}: "
                         "give another dataset_id, or delete it")
    targets = [nnunet_target(m) for _, m in pairs]  # may refuse the labels
    out = raw / (code + name)
    for d in ("imagesTr", "labelsTr"):
        (out / d).mkdir(parents=True)
    for i, ((img, _), target) in enumerate(zip(pairs, targets)):
        if ndim == 2:
            img, target = img[None], target[None]
        tifffile.imwrite(out / f"imagesTr/cells_{i:04d}_0000.tif",
                         img.astype(np.float32))
        tifffile.imwrite(out / f"labelsTr/cells_{i:04d}.tif", target)
        for d in ("imagesTr", "labelsTr"):
            (out / d / f"cells_{i:04d}.json").write_text(
                json.dumps({"spacing": spacing}))
    (out / "dataset.json").write_text(json.dumps(dict(
        channel_names={"0": "fluorescence"}, labels=NNUNET_LABELS,
        numTraining=len(pairs), file_ending=".tif",
        overwrite_image_reader_writer="Tiff3DIO"), indent=1))
    return out


def _train(dataset: str, configuration: str, epochs: int, steps: int,
           planner: str, gpu_memory_gb, device, n_jobs: int) -> None:
    """Plan, preprocess and train. Runs in the process of `train_nnunet`.

    Parameters
    ----------
    dataset : str
        Name of the dataset folder.
    configuration : str
        "2d" or "3d_fullres".
    epochs, steps, planner, gpu_memory_gb, device, n_jobs
        See `train_nnunet`.
    """
    import torch

    api = require("nnunetv2.experiment_planning.plan_and_preprocess_api")
    run = require("nnunetv2.run.run_training")
    ids = [int(dataset[7:10])]
    api.extract_fingerprints(ids, num_processes=n_jobs,
                             check_dataset_integrity=True)
    api.plan_experiments(ids, planner, gpu_memory_gb,
                         overwrite_plans_name=_PLANS)
    api.preprocess(ids, _PLANS, [configuration], [n_jobs])
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    trainer = run.get_trainer_from_args(dataset, configuration, "all",
                                        _TRAINER, _PLANS,
                                        device=torch.device(device))
    trainer.num_epochs = epochs
    trainer.num_iterations_per_epoch = steps
    trainer.num_val_iterations_per_epoch = max(1, steps // 5)
    trainer.run_training()


def train_nnunet(dataset, epochs: int = 100, steps: int = 250,
                 planner: str = "ExperimentPlanner",
                 gpu_memory_gb: float | None = None,
                 device: str | None = None, n_jobs: int = 2,
                 workers: int = 0) -> Path:
    """Train nnU-Net on a dataset of `save_nnunet_dataset`.

    nnU-Net measures the images, chooses its network, prepares the images
    and trains on all of them. It runs in a separate Python process, so
    that its settings stay out of yours. Call
    `bactothefuture.enable_logging()` first to follow it.

    Keep a few annotated images out of the dataset and score the model on
    them (`seg_scores`): the scores nnU-Net shows while it trains come
    from the images it learns from.

    Parameters
    ----------
    dataset : str or Path
        Folder returned by `save_nnunet_dataset`. The prepared images and
        the model go to `nnUNet_preprocessed` and `nnUNet_results`, next
        to `nnUNet_raw`. A model trained before on it is replaced.
    epochs : int, optional
        Rounds of training (default 100; nnU-Net's own is 1000).
    steps : int, optional
        Training steps per epoch (default 250, as nnU-Net).
    planner : str, optional
        What chooses the network: "ExperimentPlanner", or a larger one,
        "nnUNetPlannerResEncM" or "nnUNetPlannerResEncL" (default
        "ExperimentPlanner").
    gpu_memory_gb : float or None, optional
        GPU memory to plan for: less gives smaller patches and a faster
        training; None = as the planner, 8 GB by default (default None).
    device : str or None, optional
        "cuda" or "cpu"; None = the GPU if there is one (default None).
    n_jobs : int, optional
        Processes that prepare the images (default 2).
    workers : int, optional
        Processes that cut and vary the training patches; 0 = none, slower
        but safe everywhere. Try 4 to 8 with a GPU (default 0).

    Returns
    -------
    Path
        Folder of the model, for `load_nnunet`.

    Raises
    ------
    ValueError
        If `dataset` is not a folder of `save_nnunet_dataset`.
    RuntimeError
        If nnU-Net fails, with its last messages.

    See Also
    --------
    save_nnunet_dataset : Write the dataset.
    load_nnunet : Load the model.

    Examples
    --------
    >>> from bactothefuture.segment.nnunet import (
    ...     save_nnunet_dataset, train_nnunet)
    >>> data = save_nnunet_dataset(pairs, "nnunet",
    ...                            voxel_um=0.1)  # doctest: +SKIP
    >>> model_dir = train_nnunet(data, epochs=100)  # doctest: +SKIP
    """
    data = Path(dataset).resolve()
    if (not (data / "dataset.json").is_file()
            or data.parent.name != "nnUNet_raw"):
        raise ValueError(f"{data} is not a dataset folder of "
                         "save_nnunet_dataset")
    if epochs < 1 or steps < 1:
        raise ValueError("epochs and steps must be 1 or more")
    require("nnunetv2")
    spacing = json.loads(next(data.glob("imagesTr/*.json")).read_text())
    config = "2d" if spacing["spacing"][0] == 999 else "3d_fullres"
    base = data.parent.parent
    env = dict(os.environ, nnUNet_n_proc_DA=str(workers),
               nnUNet_def_n_proc=str(n_jobs), PYTHONUNBUFFERED="1",
               PYTHONIOENCODING="utf-8")
    for d in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        (base / d).mkdir(exist_ok=True)
        env[d] = str(base / d)
    code = ("import json, sys; from bactothefuture.segment.nnunet import "
            "_train; _train(**json.loads(sys.argv[1]))")
    args = json.dumps(dict(
        dataset=data.name, configuration=config, epochs=int(epochs),
        steps=int(steps), planner=planner, gpu_memory_gb=gpu_memory_gb,
        device=device, n_jobs=int(n_jobs)))
    tail: deque = deque(maxlen=30)
    with subprocess.Popen([sys.executable, "-c", code, args], env=env,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          encoding="utf-8", errors="replace") as p:
        try:
            for line in p.stdout:
                if line.strip():
                    tail.append(line.rstrip())
                    log.info("nnU-Net: %s", tail[-1])
        except BaseException:  # e.g. interrupted by the user
            p.kill()
            raise
    if p.returncode:
        raise RuntimeError("nnU-Net failed:\n" + "\n".join(tail))
    return (base / "nnUNet_results" / data.name
            / f"{_TRAINER}__{_PLANS}__{config}")


def load_nnunet(model_dir, device: str | None = None,
                mirroring: bool = False):
    """Load a trained nnU-Net model.

    Parameters
    ----------
    model_dir : str or Path
        Folder returned by `train_nnunet`, or the folder of a model you
        trained with nnU-Net itself on a dataset of
        `save_nnunet_dataset` (with several folds, their mean is used).
    device : str or None, optional
        "cuda" or "cpu"; None = the GPU if there is one (default None).
    mirroring : bool, optional
        Also predict mirrored copies of the image and average: 4 (2D) or
        8 (3D) times slower, often a little better (default False).

    Returns
    -------
    nnunetv2.inference.predict_from_raw_data.nnUNetPredictor
        The model, to pass to `segment_nnunet`.

    Raises
    ------
    FileNotFoundError
        If the folder holds no trained model.
    ValueError
        If the model does not predict cores and borders.

    See Also
    --------
    segment_nnunet : Run the model on an image.

    Examples
    --------
    >>> from bactothefuture.segment.nnunet import load_nnunet
    >>> model = load_nnunet(model_dir)  # doctest: +SKIP
    """
    d = Path(model_dir)
    if not ((d / "plans.json").is_file() and any(d.glob("fold_*"))):
        raise FileNotFoundError(f"no trained nnU-Net model in {d}")
    labels = json.loads((d / "dataset.json").read_text())["labels"]
    if labels != NNUNET_LABELS:
        raise ValueError(f"this model predicts {labels}, not "
                         f"{NNUNET_LABELS}: train it on a dataset of "
                         "save_nnunet_dataset")
    predict = require("nnunetv2.inference.predict_from_raw_data")
    import torch

    dev = torch.device(device or ("cuda" if torch.cuda.is_available()
                                  else "cpu"))
    model = predict.nnUNetPredictor(
        use_mirroring=mirroring, device=dev, allow_tqdm=False,
        perform_everything_on_device=dev.type == "cuda")
    model.initialize_from_trained_model_folder(
        str(d), "all" if (d / "fold_all").is_dir() else None)
    return model


def segment_nnunet(model, img: np.ndarray, voxel_um=1.0,
                   min_size: int = 0) -> np.ndarray:
    """Segment a 2D image or 3D volume with a trained nnU-Net.

    Parameters
    ----------
    model : nnunetv2.inference.predict_from_raw_data.nnUNetPredictor
        Model from `load_nnunet`.
    img : np.ndarray
        (Z)YX image, 2D or 3D as the training images.
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis. An image with other
        voxels than the training images, or with thick z steps, is
        resampled, and the result back (default 1.0).
    min_size : int, optional
        Smallest cell kept, in voxels (default 0, keep all).

    Returns
    -------
    np.ndarray
        Labels (int32), 0 = background.

    Raises
    ------
    ValueError
        If the image is not 2D or 3D like the training images.

    References
    ----------
    Isensee et al. (2021), Nat. Methods, doi:10.1038/s41592-020-01008-z.

    See Also
    --------
    load_nnunet : Load the model.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment.nnunet import (
    ...     load_nnunet, segment_nnunet)
    >>> image, _ = bttf.synthetic_cells((64, 64), n=6, seed=0)
    >>> model = load_nnunet(model_dir)  # doctest: +SKIP
    >>> labels = segment_nnunet(model, image, 0.1)  # doctest: +SKIP
    """
    img = np.asarray(img, np.float32)
    ndim = len(model.configuration_manager.patch_size)
    if img.ndim != ndim:
        raise ValueError(f"this model was trained on {ndim}D images, got "
                         f"an image of shape {img.shape}")
    shape, vox = img.shape, as_spacing(voxel_um, ndim)
    if ndim == 3:  # cells need more than a few planes, see nnunet_target
        img = to_isotropic(img, vox)
        vox[:] = vox.min()
    spacing = vox.tolist()
    planes = img[None] if ndim == 3 else img[None, None]
    if ndim == 2:
        spacing = [999.0, *spacing]
    classes = model.predict_single_npy_array(planes, {"spacing": spacing})
    out = nnunet_instances(np.asarray(classes).reshape(img.shape), vox)
    if out.shape != shape:
        out = ndi.zoom(out, np.divide(shape, out.shape), order=0)
    return _keep_large(out, min_size)


__all__ = ["NNUNET_LABELS", "nnunet_target", "nnunet_instances",
           "save_nnunet_dataset", "train_nnunet", "load_nnunet",
           "segment_nnunet"]
