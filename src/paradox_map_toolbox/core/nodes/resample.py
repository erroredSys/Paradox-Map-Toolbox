"""Fast cubic upsampling of a coarse grid onto a finer one: two sparse matrix products with
Catmull-Rom weights (4 taps per row), much faster than spline map_coordinates on big maps."""
from __future__ import annotations

import numpy as np
from scipy import sparse


def cubic_matrix(coords: np.ndarray, n_in: int, wrap: bool = False) -> sparse.csr_matrix:
    """(len(coords), n_in) matrix sampling a 1D signal at fractional positions `coords`."""
    i0 = np.floor(coords).astype(np.int64)
    t = coords - i0
    t2, t3 = t * t, t * t * t
    w = (
        0.5 * (-t3 + 2 * t2 - t),
        0.5 * (3 * t3 - 5 * t2 + 2),
        0.5 * (-3 * t3 + 4 * t2 + t),
        0.5 * (t3 - t2),
    )
    rows = np.repeat(np.arange(len(coords)), 4)
    cols = np.stack([i0 - 1, i0, i0 + 1, i0 + 2], axis=1).ravel()
    cols = np.mod(cols, n_in) if wrap else np.clip(cols, 0, n_in - 1)
    vals = np.stack(w, axis=1).ravel()
    return sparse.csr_matrix((vals, (rows, cols)), shape=(len(coords), n_in))


def upsample(a: np.ndarray, ys: np.ndarray, xs: np.ndarray, wrap_x: bool = False) -> np.ndarray:
    """a (h, w) sampled at row positions ys and column positions xs (in a's index units)."""
    my = cubic_matrix(ys, a.shape[0])
    mx = cubic_matrix(xs, a.shape[1], wrap_x)
    tmp = my @ a.astype(np.float64)          # (H, w)
    return np.asarray((mx @ tmp.T).T, dtype=np.float32)  # (H, W)
