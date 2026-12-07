"""Stand-in for the ``dbscan`` package, backed by scikit-learn.

``dbscan`` 1.0.0 ships no Windows wheel and its sdist needs MSVC to build.
omnipose imports ``from dbscan import DBSCAN`` at module load but only
calls it with ``cluster=True``. This shim keeps the same call signature
so omnipose imports cleanly on Windows without a C++ compiler.
"""

import numpy as np
from sklearn.cluster import DBSCAN as _SkDBSCAN

__all__ = ["DBSCAN"]


def DBSCAN(X: np.ndarray, eps: float = 0.5,
           min_samples: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Cluster points with DBSCAN (same API as ``dbscan.DBSCAN``).

    Parameters:
        X (np.ndarray): (n_points, n_dims) coordinates.
        eps (float): Neighbourhood radius.
        min_samples (int): Points within ``eps`` needed for a core point.

    Returns:
        tuple[np.ndarray, np.ndarray]: Labels per point (-1 = noise) and
        a boolean mask of core points.
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    model = _SkDBSCAN(eps=eps, min_samples=min_samples).fit(X)
    core = np.zeros(len(X), dtype=bool)
    core[model.core_sample_indices_] = True
    return model.labels_.astype(np.int32), core
