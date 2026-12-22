"""Simulate a growing 3D E. coli biofilm with ground-truth tracks.

A test bench for trackers that owes nothing to `bttf.synthetic_movie`,
from which TabulaTrack's examples are made: judging a tracker on movies of
the simulator that taught it would flatter it.

Rod-shaped cells (~0.94 um wide, 2 to 4 um long, 0.1 um voxels) sit on a
glass surface, grow exponentially, divide at a variable length into
slightly unequal daughters and push each other into several layers. A few
leave from the surface of the biofilm, others land next to it. The stage
drifts a little. Images get a brightness per cell, blur (stronger in z),
signal loss with depth, bleaching and noise.

Used by `benchmark_tracking.py` (`--scenarios biofilm biofilm_fast`). To
save a movie as TIFF::

    python examples/simulate_biofilm.py biofilm.tif --doubling 45
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from bactothefuture.synthetic import _present_lineage, draw_capsule

VOXEL_UM = 0.1
DIVISION_LENGTH = 28.0  # straight part at division, voxels


def unit(v: np.ndarray) -> np.ndarray:
    """Scale vectors (last axis) to length 1."""
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def push_apart(center, direction, length, radius, n_iter: int = 100):
    """Move and turn overlapping rods apart, above the glass (z = 0).

    Every rod is a row of 7 spheres; overlapping spheres repel.

    Parameters
    ----------
    center, direction : np.ndarray
        Centres (voxels) and unit axes, shape (n, 3).
    length, radius : np.ndarray
        Straight length and radius of every rod, in voxels.
    n_iter : int, optional
        Largest number of steps (default 100).

    Returns
    -------
    tuple of np.ndarray
        New `(center, direction)`.
    """
    s = np.linspace(-0.5, 0.5, 7)
    own = np.arange(len(center))
    for _ in range(n_iter):
        pts = (center[:, None]
               + s[None, :, None] * length[:, None, None]
               * direction[:, None])
        gap = pts[:, None, :, None] - pts[None, :, None, :]
        dist = np.linalg.norm(gap, axis=-1) + 1e-6
        over = np.clip(radius[:, None, None, None]
                       + radius[None, :, None, None] - dist, 0, None)
        over[own, own] = 0
        if over.max() < 0.3:
            break
        push = over[..., None] * gap / dist[..., None]
        force = (push.max(3) + push.min(3)).sum(1)  # per rod and sphere
        center = center + 0.12 * force.sum(1)
        torque = (force * s[None, :, None]).sum(1)
        direction = unit(direction + 0.12 * torque
                         / np.maximum(length, 4)[:, None] * 4)
        center[:, 0] = np.maximum(center[:, 0], radius + 1)
    return center, direction


def biofilm(n_t: int = 10, n: int = 36, doubling_min: float = 45.0,
            dt_min: float = 10.0, shape=(72, 190, 190), noise: float = 0.07,
            seed: int = 0, return_poles: bool = False):
    """Simulate the biofilm.

    Parameters
    ----------
    n_t : int, optional
        Number of frames (default 10).
    n : int, optional
        Cells in the first frame (default 36).
    doubling_min : float, optional
        Doubling time, in minutes (default 45).
    dt_min : float, optional
        Time between frames, in minutes (default 10).
    shape : tuple of int, optional
        Z, Y, X in voxels of 0.1 um (default (72, 190, 190)).
    noise : float, optional
        Image noise, relative to the brightness of a cell (default 0.07).
    seed : int, optional
        Random seed (default 0).
    return_poles : bool, optional
        Also return the true cell poles (default False).

    Returns
    -------
    images : np.ndarray
        TZYX float32, in camera counts.
    labels : np.ndarray
        TZYX uint16, by track id.
    lineage : pd.DataFrame
        Columns `label`, `t1`, `t2`, `parent`.
    poles : pd.DataFrame
        Only with `return_poles`. Per cell and frame: `track_id`, `t`, the
        old and new pole in um (named as in `bttf.track_poles`) and
        `daughter`, the pole inherited from the mother. The poles of the
        cells of the first frame are arbitrary.
    """
    g = np.random.default_rng(seed)
    size = np.array(shape, float)
    rate = np.log(2) / doubling_min * dt_min
    # first cells: ages of a growing culture, on and just above the glass
    radius = g.normal(4.4, 0.2, n)
    at_division = g.normal(DIVISION_LENGTH, 3, n)
    age = -np.log2(1 - g.random(n) / 2)
    length = np.maximum((at_division + 2 * radius) * 2 ** (age - 1)
                        - 2 * radius, 4)
    center = np.c_[g.uniform(6, 22, n), g.normal(size[1] / 2, 22, n),
                   g.normal(size[2] / 2, 22, n)]
    direction = unit(g.normal(size=(n, 3)) * [0.4, 1, 1])
    growth = g.normal(rate, 0.12 * rate, n)
    bright = g.lognormal(0, 0.3, n)
    ids = list(range(1, n + 1))
    parent = dict.fromkeys(ids, 0)
    # side of the old pole along `direction`, and pole of the mother
    old_side = dict.fromkeys(ids, 1)
    daughter = dict.fromkeys(ids)
    poles = []
    drift = np.zeros(3)
    center, direction = push_apart(center, direction, length, radius, 150)

    labs = np.zeros((n_t, *shape), np.uint16)
    imgs = np.zeros((n_t, *shape), np.float32)
    for t in range(n_t):
        if t:
            length = (length + 2 * radius) * np.exp(growth) - 2 * radius
            mid = center[:, 1:].mean(0)
            center = center + g.normal(0, 1.2, center.shape)
            direction = unit(direction + g.normal(0, 0.1, direction.shape))
            height = np.linalg.norm(center - [0, *mid], axis=1)
            surface = height > np.quantile(height, 0.8)
            cells = []
            for i, cid in enumerate(ids):
                if surface[i] and g.random() < 0.02:
                    continue  # leaves the biofilm
                if length[i] < at_division[i]:
                    cells.append((cid, center[i], direction[i], radius[i],
                                  length[i], at_division[i], bright[i],
                                  growth[i]))
                    continue
                share = np.clip(g.normal(0.5, 0.04), 0.4, 0.6)
                for side, part in ((-1, share), (1, 1 - share)):
                    new = (length[i] - 2 * radius[i]) * part
                    off = side * (length[i] / 2 - new / 2) * direction[i]
                    tilt = unit(direction[i] + g.normal(0, 0.12, 3))
                    parent[len(parent) + 1] = cid
                    # cut in the middle: the outer tip is the old one
                    old_side[len(parent)] = side
                    daughter[len(parent)] = (
                        "old_pole" if side == old_side[cid] else "new_pole")
                    cells.append((len(parent), center[i] + off, tilt,
                                  radius[i], new,
                                  g.normal(DIVISION_LENGTH, 3),
                                  bright[i] * g.lognormal(0, 0.1),
                                  g.normal(rate, 0.12 * rate)))
            if g.random() < 0.5:  # a swimming cell lands next to it
                a = g.uniform(0, 2 * np.pi)
                far = 1.15 * np.linalg.norm(center[:, 1:] - mid, axis=1).max()
                parent[len(parent) + 1] = 0
                old_side[len(parent)], daughter[len(parent)] = 1, None
                cells.append((len(parent),
                              np.r_[8, mid + far * np.array([np.sin(a),
                                                             np.cos(a)])],
                              unit(g.normal(size=3) * [0.2, 1, 1]),
                              4.4, 16.0, DIVISION_LENGTH, 1.0, rate))
            ids = [c[0] for c in cells]
            (center, direction, radius, length, at_division, bright,
             growth) = (np.array(col) for col in list(zip(*cells))[1:])
            center, direction = push_apart(center, direction, length, radius)
            drift = drift + np.r_[0, g.normal(0, 1.5, 2)]
        gain = np.zeros(len(parent) + 1)
        for i, cid in enumerate(ids):
            draw_capsule(labs[t], center[i] + drift, direction[i], length[i],
                         radius[i], cid, overwrite=False)
            gain[cid] = bright[i] * g.lognormal(0, 0.06)
            half = (length[i] / 2 + radius[i]) * old_side[cid] * direction[i]
            here = center[i] + drift
            poles.append((cid, t, *(here + half) * VOXEL_UM,
                          *(here - half) * VOXEL_UM, daughter[cid]))
        depth = np.exp(-np.arange(shape[0]) / 50)[:, None, None]
        img = gain[labs[t]] * depth * 0.97 ** t
        img = ndi.gaussian_filter(img, (2.8, 1.2, 1.2)) + 0.05
        imgs[t] = img + g.normal(0, noise, shape) * np.sqrt(img + 0.1)
    lin = pd.DataFrame([(i, 0, 0, p) for i, p in parent.items()],
                       columns=["label", "t1", "t2", "parent"])
    out = imgs * 3000 + 200, labs, _present_lineage(labs, lin)
    if not return_poles:
        return out
    return *out, pd.DataFrame(poles, columns=[
        "track_id", "t", "old_pole_z", "old_pole_y", "old_pole_x",
        "new_pole_z", "new_pole_y", "new_pole_x", "daughter"])


def main():
    import bactothefuture as bttf

    ap = argparse.ArgumentParser(
        description="Simulate a 3D E. coli biofilm.")
    ap.add_argument("out", type=Path, help="TIFF to write (images); the "
                    "true tracks go to <out>_GT/, in CTC format")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--cells", type=int, default=36)
    ap.add_argument("--doubling", type=float, default=45.0, help="minutes")
    ap.add_argument("--dt", type=float, default=10.0, help="minutes")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    imgs, labs, lin = biofilm(a.frames, a.cells, a.doubling, a.dt,
                              seed=a.seed)
    bttf.save_tif(a.out, imgs, "TZYX", VOXEL_UM)
    bttf.write_ctc(labs, lin, a.out.with_name(a.out.stem + "_GT"),
                   "man_track.txt")
    n = [len(np.unique(f)) - 1 for f in labs]
    print(f"{a.out}: {n[0]} to {n[-1]} cells in {a.frames} frames")


if __name__ == "__main__":
    main()
