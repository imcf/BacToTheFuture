"""Fine-tune Trackastra on simulated copies of your movie.

The published Trackastra models learned on many kinds of cells, with few
dense 3D biofilms. This trains one a little further on movies that look
like yours: simulated ones, for which the true tracks are known, and
tracks you corrected by hand (`save_examples`). The result is a folder for
`track_trackastra(..., model_name=folder)`.

The model gets positions and sizes in voxels, so it takes a small
bacterium for a cell that moves little, and a stack with thick planes for
a flat one. The fine-tuned model therefore first rescales what it reads,
to cubic voxels and cells of the size it knows.

Contents:

- `finetune_on_stack`: everything in one call, from a stack to a model.
- `finetune_trackastra`: the training alone, on movies with known tracks.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .._utils import Progress, as_spacing, log, quiet_others, require

CELL_VOXELS = 16  # diameter up to which small cells are enlarged
DIVISION_WEIGHT = 4.0  # against 2 for other links and 1 for wrong ones


def _load(start):
    """Load a published Trackastra model or one of a folder, on the CPU."""
    model = require("trackastra.model").Trackastra
    with quiet_others():
        if os.path.isdir(start):
            return model.from_folder(Path(start), device="cpu")
        return model.from_pretrained(str(start), device="cpu")


def _read_example(example) -> tuple:
    """Return `(imgs, tracked, lineage)` of a tuple or of a folder."""
    if isinstance(example, (str, Path)):
        from .edit import load_examples

        example = load_examples(example)
    imgs, tracked, lineage = example[:3]
    imgs, tracked = np.asarray(imgs), np.asarray(tracked)
    if imgs.shape != tracked.shape or tracked.ndim not in (3, 4):
        raise ValueError(f"images {imgs.shape} and tracked masks "
                         f"{tracked.shape} must be T(Z)YX stacks of the "
                         "same shape")
    ids = np.unique(tracked)
    if not np.isin(ids[ids > 0], lineage["label"]).all():
        raise ValueError("the lineage does not have all the tracks of the "
                         "masks")
    return imgs, tracked, lineage


def _cell_sizes(masks: np.ndarray) -> np.ndarray:
    """Return the size in voxels of every cell of every frame."""
    sizes = [np.bincount(f.ravel())[1:] for f in masks]
    return np.concatenate([s[s > 0] for s in sizes])


def _model_zoom(sizes: np.ndarray, voxel_um, nd: int) -> np.ndarray:
    """Return the factor per axis from voxels to the scale of the model.

    Thick planes are stretched to cubic voxels, and cells smaller than
    `CELL_VOXELS` enlarged to that size.
    """
    if not len(sizes):
        raise ValueError("no cell in the examples")
    vox = as_spacing(voxel_um, nd)
    zoom = vox / vox.min()
    volume = np.median(sizes) * zoom.prod()
    diameter = (volume * (4 / np.pi if nd == 2 else 6 / np.pi)) ** (1 / nd)
    return zoom * max(1.0, CELL_VOXELS / diameter)


def _rescale(net, zoom: np.ndarray) -> None:
    """Make a network read positions and shapes multiplied by `zoom`.

    Every input goes through sines `sin(frequency * input)`: scaling the
    frequencies scales the input, and is saved with the weights.
    """
    import torch

    from trackastra.model.model_parts import PositionalEncoding
    from trackastra.model.rope import RotaryPositionalEncoding

    nd = net.config["coord_dim"]
    zoom = np.r_[[zoom.mean()] * (nd - len(zoom)), zoom]  # 2D cells in 3D
    # diameter, mean intensity, inertia tensor, closeness to the border
    shape = [zoom.prod() ** (1 / nd), 1, *np.outer(zoom, zoom).ravel(), 1]
    with torch.no_grad():
        for part in net.modules():
            if isinstance(part, (PositionalEncoding,
                                 RotaryPositionalEncoding)):
                by = shape if part is net.feat_embed else [1, *zoom]
                for freq, z in zip(part.freqs, by):
                    freq *= float(z)
    cutoff = float(net.config["spatial_pos_cutoff"] / zoom[-1])
    net.config["spatial_pos_cutoff"] = cutoff
    for layer in [*net.encoder, *net.decoder]:
        layer.attn.cutoff_spatial = cutoff


def _windows(example, net) -> list:
    """Cut a movie into what the network sees at once.

    Returns
    -------
    list of tuple
        For every few frames: position, features and frame of each cell,
        and two square tables: true links, and pairs of cells of
        consecutive frames.
    """
    from trackastra.data.wrfeat import WRFeatures, get_features
    from trackastra.utils import normalize

    imgs, tracked, lineage = example
    size = net.config["window"]
    with quiet_others():
        cells = get_features(tracked.astype(np.int32), normalize(imgs),
                             "wrfeat", net.config["coord_dim"],
                             progbar_class=lambda x, **_: x)
    mother = np.zeros(int(lineage["label"].max()) + 1, int)
    mother[lineage["label"]] = lineage["parent"]
    out = []
    for t in range(max(len(cells) - size, 0) + 1):
        w = WRFeatures.concat(list(cells[t:t + size]))
        if not len(w):
            continue
        ids, when = w.labels, w.timepoints - t
        pairs = when[None] - when[:, None] == 1
        same = ids[:, None] == ids
        links = pairs & (same | (ids[:, None] == mother[ids]))
        if links.any():
            out.append((w.coords, w.features_stacked, when, links, pairs))
    return out


def _augment(window, rng, max_cells: int) -> tuple:
    """Vary a window: a part of it, turned, flipped, stretched, brighter."""
    xyz, feat, when, links, pairs = window
    n, nd = xyz.shape
    keep = rng.random(n) > rng.uniform(0, 0.05)  # cells not segmented
    if n > max_cells:  # a square around one cell
        far = np.abs(xyz - xyz[rng.integers(n)])[:, -2:].max(1)
        keep &= far <= np.partition(far, max_cells)[max_cells]
    if not keep.any():
        keep[:] = True
    a = rng.uniform(0, 2 * np.pi)
    m = np.eye(nd)
    m[-2:, -2:] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    stretch = rng.uniform(0.87, 1.15, nd)
    m = m * stretch * rng.choice([-1, 1], nd)
    xyz = xyz[keep] @ m.T + rng.uniform(0, 512, nd)
    feat = feat[keep]
    inertia = feat[:, 2:-1].reshape(-1, nd, nd)
    feat = np.c_[feat[:, 0] * stretch.prod() ** (1 / nd),
                 feat[:, 1] * rng.uniform(0.5, 2) + rng.uniform(-0.1, 0.1),
                 (m @ inertia @ m.T).reshape(len(feat), -1), feat[:, -1]]
    return (xyz, feat, when[keep], links[keep][:, keep],
            pairs[keep][:, keep])


def _loss(net, window, device) -> tuple:
    """Return the loss on a window, and its right, given and true links."""
    import torch
    from torch.nn.functional import (binary_cross_entropy,
                                     binary_cross_entropy_with_logits)
    from trackastra.utils import blockwise_causal_norm

    xyz, feat, when, links, pairs = (torch.from_numpy(v).to(device)
                                     for v in window)
    at = torch.cat([when[:, None], xyz], 1).float()
    raw = net(at[None], feat.float()[None])[0]
    prob = blockwise_causal_norm(raw, when.long(),
                                 mode=net.config["causal_norm"],
                                 mask_invalid=torch.zeros_like(pairs))
    true = links.float()
    loss = (binary_cross_entropy(prob, true, reduction="none")
            + 0.01 * binary_cross_entropy_with_logits(raw, true,
                                                      reduction="none"))
    # as Trackastra: links count more than non-links, divisions most
    n = true * (true.sum(0, keepdim=True) + true.sum(1, keepdim=True))
    weight = 1 + (n == 2) + (DIVISION_WEIGHT - 1) * (n > 2)
    loss = (loss * weight)[pairs].sum() / true.sum().clamp(min=1)
    given = (prob > 0.5) & pairs
    return loss, np.array([int((given & links).sum()), int(given.sum()),
                           int(links.sum())])


def finetune_trackastra(examples, out_dir,
                        name: str = "trackastra_finetuned", start=None,
                        voxel_um=1.0, steps: int = 600, lr: float = 3e-5,
                        validation: float = 0.2, max_cells: int = 500,
                        val_every: int | None = None,
                        device: str | None = None, seed: int = 0) -> dict:
    """Fine-tune a Trackastra model on movies with known tracks.

    The model that does best on the movies kept aside (validation) is
    saved. The model the training starts from is only read.

    Parameters
    ----------
    examples : iterable
        Movies: `(images, tracked masks, lineage)`, as given by
        `synthetic_from_stack` or `load_examples` (what follows is
        ignored), or folders of `save_examples`. All of the same voxel
        size, and with all their links right.
    out_dir : str or Path
        Folder of the models; this one goes to `<out_dir>/<name>/` (110
        MB).
    name : str, optional
        Name of the new model (default "trackastra_finetuned").
    start : str or Path or None, optional
        Model to start from: `"ctc"`, `"general_2d"` (2D only) or the
        folder of a model; None = `"ctc"` for 3D movies, `"general_2d"`
        for 2D (default None).
    voxel_um : float or sequence of float, optional
        Voxel size in um, one value or one per axis. Only the ratio of
        the axes matters (default 1.0).
    steps : int, optional
        Number of training steps, of one short window each (default 600).
    lr : float, optional
        Learning rate, slowly reduced to 0 (default 3e-5).
    validation : float, optional
        Share of the movies kept aside, at least one; with a single
        movie, share of its last windows (default 0.2).
    max_cells : int, optional
        Largest number of cells in a window (4 frames together); a part
        of the image is taken if there are more. Memory and time grow
        with its square (default 500).
    val_every : int or None, optional
        Steps between two validations; None = 10 times in all (default
        None).
    device : str or None, optional
        "cuda" or "cpu"; None = GPU if there is one (default None).
    seed : int, optional
        Random seed (default 0).

    Returns
    -------
    dict
        `model` (the folder, for `track_trackastra(model_name=...)`),
        `best_step`, `links_before` and `links_after`, the F1 of the links
        on the movies kept aside, and `history`, a table with `step`,
        `train_loss`, `val_loss`, `val_links`.

    Raises
    ------
    ValueError
        If the examples hold no link or do not fit the model, or if the
        result would replace the model the training starts from.

    See Also
    --------
    finetune_on_stack : Also simulates the movies, from a real stack.

    Notes
    -----
    Loss and features are those of Trackastra (Gallusser & Weigert, 2024).

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.track.finetune import finetune_trackastra
    >>> movies = bttf.synthetic_from_stack(masks, 0.1)  # doctest: +SKIP
    >>> r = finetune_trackastra([*movies, "corrected_tracks"], "models",
    ...                         voxel_um=0.1)  # doctest: +SKIP
    >>> lineage, tracked = bttf.track(
    ...     masks, imgs, "trackastra",
    ...     model_name=r["model"])  # doctest: +SKIP
    """
    if isinstance(examples, (str, Path)):
        examples = [examples]
    folder, model = Path(out_dir) / name, None
    parts, sizes = [], []
    for example in examples:  # one at a time: only the features are kept
        movie = _read_example(example)
        if model is None:
            nd = movie[1].ndim - 1
            if start is None:
                start = "general_2d" if nd == 2 else "ctc"
            if (os.path.isdir(start) and folder.exists()
                    and folder.samefile(start)):
                raise ValueError(f"the training would overwrite {start}: "
                                 "choose another name or out_dir")
            torch = require("torch")
            model = _load(start)
            net, settings = model.transformer, dict(model.train_args)
            if (settings["features"] != "wrfeat"
                    or net.config["coord_dim"] < nd):
                raise ValueError(f"cannot train {start} on {nd}D movies")
        if movie[1].ndim != nd + 1:
            raise ValueError("the examples must be all 2D or all 3D")
        sizes.append(_cell_sizes(movie[1]))
        parts.append(_windows(movie, net))
    if model is None:
        raise ValueError("no example to train on")
    zoom = _model_zoom(np.concatenate(sizes), voxel_um, nd)
    # the frequencies of a model made here are already scaled
    _rescale(net, zoom / settings.get("bttf_zoom", 1.0))
    settings["bttf_zoom"] = zoom.tolist()

    rng = np.random.default_rng(seed)
    n_movies = len(parts)
    parts = [p for p in parts if p]
    if len(parts) > 1:
        order = rng.permutation(len(parts))
        k = min(max(1, round(validation * len(parts))), len(parts) - 1)
        val = [w for i in order[:k] for w in parts[i]]
        train = [parts[i] for i in order[k:]]
    else:
        only = parts[0] if parts else []
        k = max(1, round(validation * len(only)))
        train, val = [only[:-k]], only[-k:]
    if not len(train[0]):
        raise ValueError("not enough frames with links to train on and to "
                         "check the result")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    net = net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    fixed = np.random.default_rng(seed + 1)
    val = [_augment(w, fixed, max_cells) if len(w[0]) > max_cells else w
           for w in val]

    def validate():
        """Return the loss and the F1 of the links on the windows aside."""
        net.eval()
        with torch.no_grad():
            res = [_loss(net, w, device) for w in val]
        net.train()
        right, given, true = np.sum([n for _, n in res], axis=0)
        return (float(np.mean([float(v) for v, _ in res])),
                2 * right / max(given + true, 1))

    def save():
        """Write the folder of the model."""
        import yaml

        net.save(folder)
        (folder / "train_config.yaml").write_text(yaml.safe_dump(settings))

    val_every = val_every or max(1, steps // 10)
    best, links = validate()
    best_step, rows = 0, [(0, np.nan, best, links)]
    save()
    log.info("fine-tuning %s on %d movies (%s), scale %s: %.3f of the links "
             "right before", start, n_movies, device,
             np.round(zoom, 2).tolist(), links)
    progress = Progress("Trackastra fine-tuning", steps, "step", val_every)
    total, seen = 0.0, 0
    for step in range(1, steps + 1):
        rate = lr * 0.5 * (1 + np.cos(np.pi * (step - 1) / steps))
        for group in opt.param_groups:
            group["lr"] = rate * min(1, step / 20)
        movie = train[rng.integers(len(train))]
        loss, _ = _loss(net, _augment(movie[rng.integers(len(movie))], rng,
                                      max_cells), device)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        total, seen = total + float(loss.detach()), seen + 1
        if step % val_every == 0 or step == steps:
            rows.append((step, total / seen, *validate()))
            total, seen = 0.0, 0
            if rows[-1][2] < best:
                best, best_step = rows[-1][2], step
                save()
        progress(f"{rows[-1][3]:.3f} of the links right")
    history = pd.DataFrame(rows, columns=["step", "train_loss", "val_loss",
                                          "val_links"])
    if best_step == 0 and steps:
        log.warning("the training did not improve the model: the saved one "
                    "is only adapted to the size of the cells")
    after = float(history.val_links[history.step == best_step].iloc[0])
    return dict(model=str(folder), best_step=best_step, links_before=links,
                links_after=after, history=history)


def finetune_on_stack(imgs, masks, voxel_um, out_dir,
                      name: str = "trackastra_finetuned", examples=(),
                      n_movies: int = 12,
                      first_pass_params: dict | None = None,
                      seed: int = 0, **train_kw) -> dict:
    """Fine-tune Trackastra for your own movie, without annotation.

    1. tracks the masks with LAP, to estimate motion and growth;
    2. simulates movies that look alike (`synthetic_from_stack`), whose
       tracks are known;
    3. fine-tunes Trackastra on them, and on your corrected tracks if you
       give some.

    Parameters
    ----------
    imgs : np.ndarray
        T(Z)YX images.
    masks : np.ndarray
        T(Z)YX labels, e.g. those to track; they may have errors.
    voxel_um : float or sequence of float
        Voxel size in um, one value or one per axis.
    out_dir : str or Path
        Folder of the models; this one goes to `<out_dir>/<name>/`.
    name : str, optional
        Name of the new model (default "trackastra_finetuned").
    examples : sequence, optional
        Corrected tracks to learn from too, see `finetune_trackastra`
        (default none).
    n_movies : int, optional
        Simulated movies (default 12).
    first_pass_params : dict or None, optional
        Options of the LAP tracking; `max_step_um` defaults to 1.5 times
        the median cell length (default None).
    seed : int, optional
        Random seed (default 0).
    **train_kw
        Passed to `finetune_trackastra` (`steps`, `start`, `device`...).

    Returns
    -------
    dict
        Result of `finetune_trackastra`, with `params`, the settings of
        the simulation.

    See Also
    --------
    finetune_trackastra : The training alone.
    bactothefuture.synthetic_from_stack : The simulated movies.

    Notes
    -----
    `links_before` and `links_after` come from simulated movies: they tell
    if the training worked, not how good the tracks of your movie are.
    Check some of them by eye.

    Examples
    --------
    >>> import bactothefuture as bttf
    >>> from bactothefuture.track.finetune import finetune_on_stack
    >>> r = finetune_on_stack(imgs, masks, (0.3, 0.1, 0.1),
    ...                       "models")  # doctest: +SKIP
    >>> lineage, tracked = bttf.track(
    ...     masks, imgs, "trackastra",
    ...     model_name=r["model"])  # doctest: +SKIP
    """
    from ..synthetic import synthetic_from_stack, synthetic_params
    from .lap import track_lap
    from .tabulatrack import _cell_length_um

    imgs, masks = np.asarray(imgs), np.asarray(masks)
    if imgs.shape != masks.shape or masks.ndim not in (3, 4):
        raise ValueError(f"images {imgs.shape} and masks {masks.shape} must "
                         "be T(Z)YX stacks of the same shape")
    if len(masks) < 2:
        raise ValueError("a movie of 2 frames or more is needed")
    if n_movies < 2:
        raise ValueError("n_movies must be 2 or more")
    require("trackastra.model")
    options = dict(first_pass_params or {})
    options.setdefault("max_step_um",
                       _cell_length_um(masks, voxel_um) * 1.5)
    tracked = track_lap(masks, voxel_um, **options)[1]
    params = synthetic_params(masks, voxel_um, tracked, seed=seed, imgs=imgs)
    log.info("simulated movies: %s", str(params))
    if isinstance(examples, (str, Path)):
        examples = [examples]

    def movies():
        """Simulate a few movies at a time, to spare the memory."""
        for i in range(0, n_movies, 4):
            yield from synthetic_from_stack(
                masks, voxel_um, n=min(4, n_movies - i), seed=seed + i,
                params=params)
        yield from examples

    out = finetune_trackastra(movies(), out_dir, name,
                              voxel_um=voxel_um, seed=seed, **train_kw)
    return dict(out, params=params)


__all__ = ["finetune_trackastra", "finetune_on_stack"]
