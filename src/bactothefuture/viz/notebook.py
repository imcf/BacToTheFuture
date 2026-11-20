"""Jupyter widgets (no napari needed)."""

from __future__ import annotations

import numpy as np

from .._utils import require


def ortho_viewer(rows: list, alpha: float = 0.35):
    """Slider viewer with XY / XZ / ZY slices of 3D volumes.

    Parameters:
        rows (list): ``(title, image, labels_or_None)`` tuples. All volumes
            must have the same ZYX shape. Each image is scaled to its own
            99.8th percentile; labels are drawn over it.
        alpha (float): Initial label overlay opacity.

    Returns:
        ipywidgets interactive widget (z, y, x and overlay sliders).
    """
    w = require("ipywidgets")
    plt = require("matplotlib.pyplot")
    from skimage.color import label2rgb

    Z, Y, X = rows[0][1].shape
    imgs = [np.clip(im / max(np.percentile(im, 99.8), 1e-6), 0, 1)
            for _, im, _ in rows]

    def planes(a, z, y, x):  # XY at z, XZ at y, ZY at x (y stays vertical)
        return a[z], a[:, y], a[:, :, x].T

    def show(z, y, x, alpha):
        fig, ax = plt.subplots(len(rows), 3, squeeze=False,
                               figsize=(15, 4.3 * len(rows)),
                               gridspec_kw={"width_ratios": [X, X, Z]})
        titles = (f"XY z={z}", f"XZ y={y}", f"ZY x={x}")
        for r, ((name, _, lab), im) in enumerate(zip(rows, imgs)):
            labs = (planes(lab, z, y, x) if lab is not None
                    else (None,) * 3)
            for c, (img, lb, title) in enumerate(
                    zip(planes(im, z, y, x), labs, titles)):
                if lb is None:
                    ax[r, c].imshow(img, cmap="gray", vmin=0, vmax=1)
                    n = ""
                else:
                    ax[r, c].imshow(label2rgb(lb, img, alpha=alpha,
                                              bg_label=0),
                                    interpolation="nearest")
                    n = f" ({len(np.unique(lb)) - 1} labels)"
                ax[r, c].set_title(f"{name} {title}{n}", fontsize=9)
                ax[r, c].set_xticks([])
                ax[r, c].set_yticks([])
            # crosshairs showing the other two slice positions
            for c, (hy, vx) in enumerate([(y, x), (z, x), (y, z)]):
                ax[r, c].axhline(hy, c="r", lw=0.5)
                ax[r, c].axvline(vx, c="r", lw=0.5)
        plt.tight_layout()
        plt.show()

    def slider(n, name):
        return w.IntSlider(value=n // 2, min=0, max=n - 1, description=name,
                           continuous_update=False,
                           layout=w.Layout(width="60%"))

    return w.interactive(
        show, z=slider(Z, "z"), y=slider(Y, "y"), x=slider(X, "x"),
        alpha=w.FloatSlider(value=alpha, min=0, max=1, step=0.05,
                            description="overlay", continuous_update=False))
