"""Vectorised 2D noise in world (map pixel) space, so results don't depend on the crop evaluated."""
from __future__ import annotations

import numpy as np

from .parallel import by_rows

_MASK = 0xFFFFFFFF


def hash_u32(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + (seed * 2147483647)) & _MASK
    h = ((h ^ (h >> 13)) * 1274126177) & _MASK
    h = h ^ (h >> 16)
    return h


def hash01(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    return hash_u32(ix, iy, seed).astype(np.float64) / 4294967296.0


def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6 - 15) + 10)


def _lattice_gradients(ix: np.ndarray, iy: np.ndarray, seed):
    """cos/sin of each lattice point's gradient angle, looked up from a table over the bounding
    box of the lattice points (much cheaper than hashing every pixel when features are big).
    Gives exactly the same values as computing them per pixel. None if the box is too big."""
    if np.ndim(seed) or ix.size < 4096:
        return None
    x0, y0 = int(ix.min()), int(iy.min())
    w, h = int(ix.max()) - x0 + 2, int(iy.max()) - y0 + 2
    if w * h > ix.size // 4:
        return None
    gy, gx = np.mgrid[y0:y0 + h, x0:x0 + w]
    angle = hash01(gx, gy, seed) * (2 * np.pi)
    return np.cos(angle), np.sin(angle), x0, y0


def _perlin(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Gradient noise, roughly in -1..1, with features about 1 unit apart."""
    x0 = np.floor(x)
    y0 = np.floor(y)
    fx, fy = x - x0, y - y0
    ix, iy = x0.astype(np.int64), y0.astype(np.int64)
    table = _lattice_gradients(ix, iy, seed)
    if table is not None:
        cos_t, sin_t, tx, ty = table
        rx, ry = ix - tx, iy - ty

    def corner(dx: int, dy: int) -> np.ndarray:
        if table is not None:
            return cos_t[ry + dy, rx + dx] * (fx - dx) + sin_t[ry + dy, rx + dx] * (fy - dy)
        angle = hash01(ix + dx, iy + dy, seed) * (2 * np.pi)
        return np.cos(angle) * (fx - dx) + np.sin(angle) * (fy - dy)

    u, v = _fade(fx), _fade(fy)
    a = corner(0, 0) + u * (corner(1, 0) - corner(0, 0))
    b = corner(0, 1) + u * (corner(1, 1) - corner(0, 1))
    return (a + v * (b - a)) * 1.4142


def _fbm(x: np.ndarray, y: np.ndarray, seed: int, octaves: int, lacunarity: float, gain: float) -> np.ndarray:
    total = np.zeros_like(x, dtype=np.float64)
    amp, freq, norm = 1.0, 1.0, 0.0
    for i in range(max(1, octaves)):
        total += perlin(x * freq, y * freq, seed + i * 1013) * amp
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / norm if norm else total


def _value_noise(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Smoothly interpolated random values on the integer lattice, in -1..1."""
    x0, y0 = np.floor(x), np.floor(y)
    ix, iy = x0.astype(np.int64), y0.astype(np.int64)
    u, v = _fade(x - x0), _fade(y - y0)
    c = lambda dx, dy: hash01(ix + dx, iy + dy, seed)  # noqa: E731
    a = c(0, 0) + u * (c(1, 0) - c(0, 0))
    b = c(0, 1) + u * (c(1, 1) - c(0, 1))
    return (a + v * (b - a)) * 2 - 1


def _ridged(x, y, seed, octaves, lacunarity, gain) -> np.ndarray:
    total = np.zeros_like(x, dtype=np.float64)
    amp, freq, norm = 1.0, 1.0, 0.0
    for i in range(max(1, octaves)):
        r = 1 - np.abs(perlin(x * freq, y * freq, seed + i * 1013))
        total += r * r * amp
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / norm * 2 - 1


def _billow(x, y, seed, octaves, lacunarity, gain) -> np.ndarray:
    total = np.zeros_like(x, dtype=np.float64)
    amp, freq, norm = 1.0, 1.0, 0.0
    for i in range(max(1, octaves)):
        total += np.abs(perlin(x * freq, y * freq, seed + i * 1013)) * amp
        norm += amp
        amp *= gain
        freq *= lacunarity
    return np.clip(total / norm * 2 - 1, -1, 1)


def voronoi(x: np.ndarray, y: np.ndarray, seed: int, jitter: float):
    """Jittered-grid Voronoi with one point per unit cell.
    Returns (F1, F2, winning cell x, winning cell y) - cell coords identify the region."""
    cx, cy = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    f1 = np.full(x.shape, np.inf)
    f2 = np.full(x.shape, np.inf)
    best_x = np.zeros(x.shape, dtype=np.int64)
    best_y = np.zeros(x.shape, dtype=np.int64)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            nx, ny = cx + dx, cy + dy
            px = nx + 0.5 + (hash01(nx, ny, seed) - 0.5) * jitter
            py = ny + 0.5 + (hash01(nx, ny, seed + 1) - 0.5) * jitter
            d = (x - px) ** 2 + (y - py) ** 2
            closer = d < f1
            f2 = np.where(closer, f1, np.minimum(f2, d))
            f1 = np.where(closer, d, f1)
            best_x = np.where(closer, nx, best_x)
            best_y = np.where(closer, ny, best_y)
    return np.sqrt(f1), np.sqrt(f2), best_x, best_y


# Public versions: big grids are computed in row chunks on several threads (same results).
def perlin(x, y, seed):
    """Gradient noise, roughly in -1..1, with features about 1 unit apart."""
    return by_rows(_perlin, x, y, seed)


# Fractal noises run octave by octave, each octave's Perlin split into chunks (so a cancelled
# job stops within one octave chunk, not after a whole fractal).
def fbm(x, y, seed, octaves, lacunarity, gain):
    return _fbm(x, y, seed, octaves, lacunarity, gain)


def value_noise(x, y, seed):
    return by_rows(_value_noise, x, y, seed)


def ridged(x, y, seed, octaves, lacunarity, gain):
    return _ridged(x, y, seed, octaves, lacunarity, gain)


def billow(x, y, seed, octaves, lacunarity, gain):
    return _billow(x, y, seed, octaves, lacunarity, gain)
