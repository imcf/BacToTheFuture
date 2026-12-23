"""micro-SAM: segment without training, and correct masks with clicks.

micro-SAM (Archit et al. 2025) is Meta's Segment Anything model, trained
further on microscope images. It finds cells without any training of your
own, and its napari tool outlines a cell from one click. Install it in an
environment of its own (Python >= 3.11) with
`pip install 'bactothefuture[microsam]'`. The weights are downloaded on
first use.

Contents:

- `load_microsam`, `segment_microsam`: automatic segmentation, 2D or 3D.
- `correct_microsam`, `corrected_labels`: correct masks with clicks, in
  napari, and read them back.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .._utils import require


def load_microsam(model: str = "hvit_t_cells", device: str | None = None):
    """Load a micro-SAM model for automatic segmentation.

    Parameters
    ----------
    model : str, optional
        Name of a published model, "hvit_t_cells" (smallest, about 280 MB
        to download), "hvit_s_cells", "hvit_b_cells" or "hvit_l_cells"
        (largest, slowest), or the file of a model you trained with
        micro-SAM (default "hvit_t_cells").
    device : str or None, optional
        "cuda" or "cpu"; None = the GPU if there is one (default None).

    Returns
    -------
    tuple
        `(predictor, segmenter)` of micro-SAM, to pass to
        `segment_microsam`.

    See Also
    --------
    segment_microsam : Run the model on an image.

    Notes
    -----
    Open only model files from people you trust: they can hold code.

    Examples
    --------
    >>> from bactothefuture.segment.microsam import load_microsam
    >>> model = load_microsam()  # doctest: +SKIP
    """
    auto = require("micro_sam.v2.automatic_segmentation")
    kw = dict(device=device, segmentation_mode="ais")
    if Path(model).is_file():
        return auto.get_predictor_and_segmenter(checkpoint=model, **kw)
    return auto.get_predictor_and_segmenter(model, **kw)


def segment_microsam(model, img: np.ndarray, voxel_um=None,
                     min_size: int | None = None, **kwargs) -> np.ndarray:
    """Segment a 2D image or 3D volume with micro-SAM.

    Parameters
    ----------
    model : tuple
        Model from `load_microsam`.
    img : np.ndarray
        (Z)YX image, single channel.
    voxel_um : float or sequence of float or None, optional
        Voxel size in um. A (z, y, x) sequence tells the 3D
        post-processing how thick the z steps are (default None).
    min_size : int or None, optional
        Smallest cell kept, in voxels; None = the default of the model,
        e.g. 500 in 3D for the smallest one, which drops small bacteria
        (500 voxels of 0.1 um are 0.5 um^3) (default None).
    **kwargs
        Passed to `automatic_instance_segmentation` of micro-SAM, e.g.
        `foreground_threshold` or `density_threshold`.

    Returns
    -------
    np.ndarray
        Labels (int32), 0 = background.

    Notes
    -----
    Not recommended in 3D: on two crops of dense biofilms it found fewer
    than half of the cells, and it needs a lot of memory (11 GB for 16
    planes of 128 x 128 pixels, as every plane is enlarged to 1024 x 1024
    pixels).

    References
    ----------
    Archit et al. (2025), Nat. Methods, doi:10.1038/s41592-024-02580-4.

    See Also
    --------
    load_microsam : Load the model.
    correct_microsam : Correct the result.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.segment.microsam import (
    ...     load_microsam, segment_microsam)
    >>> image, _ = bttf.synthetic_cells((64, 64), n=6, seed=0)
    >>> model = load_microsam()  # doctest: +SKIP
    >>> labels = segment_microsam(model, image)  # doctest: +SKIP
    """
    img = np.asarray(img)
    if img.ndim not in (2, 3):
        raise ValueError(f"expected a (Z)YX image, got shape {img.shape}")
    auto = require("micro_sam.v2.automatic_segmentation")
    predictor, segmenter = model
    kw: dict = dict(ndim=img.ndim, verbose=False)
    if min_size is not None:
        kw["min_size"] = min_size
    if img.ndim == 3 and voxel_um is not None and np.ndim(voxel_um):
        kw["spacing"] = tuple(float(v) / float(voxel_um[-1])
                              for v in voxel_um)
    lab = auto.automatic_instance_segmentation(predictor, segmenter, img,
                                               **{**kw, **kwargs})
    return np.asarray(lab).astype(np.int32)


def correct_microsam(img: np.ndarray, masks: np.ndarray | None = None,
                     model: str = "hvit_t_cells",
                     device: str | None = None):
    """Correct the masks of one image with clicks, in napari.

    Opens the annotation tool of micro-SAM with your masks in the layer
    `committed_objects`. To add a cell, click on it (layer
    `point_prompts`), press S to outline it and C to keep it; T switches
    between clicks for "this is the cell" and "this is not". In 3D, tick
    "Apply to Volume" first, or only the current plane is outlined. To
    delete or merge cells, use the fill bucket of napari on
    `committed_objects`.
    Read the result with `corrected_labels`.

    Parameters
    ----------
    img : np.ndarray
        (Z)YX image: one frame, not a movie.
    masks : np.ndarray or None, optional
        Labels to correct, same shape as `img`; they are copied. None =
        start without cells (default None).
    model : str, optional
        See `load_microsam` (default "hvit_t_cells").
    device : str or None, optional
        "cuda" or "cpu"; None = the GPU if there is one (default None).

    Returns
    -------
    napari.Viewer
        The open window. In a script, call `napari.run()` next: it waits
        until the window is closed.

    Raises
    ------
    ValueError
        If the image is not 2D or 3D, or the masks have another shape.

    See Also
    --------
    corrected_labels : Read the corrected labels.

    Notes
    -----
    micro-SAM first looks at the whole image (every plane in 3D), which is
    slow without a GPU. It keeps one image at a time: correct the frames
    of a movie one after the other.

    Examples
    --------
    >>> import napari  # doctest: +SKIP
    >>> from bactothefuture.segment.microsam import (
    ...     correct_microsam, corrected_labels)
    >>> viewer = correct_microsam(img, masks)  # doctest: +SKIP
    >>> napari.run()  # scripts only; notebooks go on  # doctest: +SKIP
    >>> better = corrected_labels(viewer)  # doctest: +SKIP
    """
    img = np.asarray(img)
    if img.ndim not in (2, 3):
        raise ValueError(f"expected a (Z)YX image, got shape {img.shape}")
    if masks is not None:
        if np.shape(masks) != img.shape:
            raise ValueError(f"masks {np.shape(masks)} and image "
                             f"{img.shape} must have the same shape")
        masks = np.array(masks, np.uint32)  # a copy: edited in place
    tool = require("micro_sam.sam_annotator")
    # one state for the whole session: forget the image before
    require("micro_sam.sam_annotator._state").AnnotatorState().reset_state()
    kw = dict(checkpoint_path=model) if Path(model).is_file() else dict(
        model_type=model)
    return tool.annotator(img, ndim=img.ndim, segmentation_result=masks,
                          device=device, return_viewer=True, **kw)


def corrected_labels(viewer) -> np.ndarray:
    """Read the cells from the window of `correct_microsam`.

    Parameters
    ----------
    viewer : napari.Viewer
        Output of `correct_microsam`: open, or closed by the user.
        `viewer.close()` empties it, so read the labels before.

    Returns
    -------
    np.ndarray
        Labels (int32), a copy. Cells outlined but not kept (key C) are
        not in it.

    See Also
    --------
    correct_microsam : Open the window.

    Examples
    --------
    >>> from bactothefuture.segment.microsam import corrected_labels
    >>> labels = corrected_labels(viewer)  # doctest: +SKIP
    """
    return np.array(viewer.layers["committed_objects"].data, np.int32)


__all__ = ["load_microsam", "segment_microsam", "correct_microsam",
           "corrected_labels"]
