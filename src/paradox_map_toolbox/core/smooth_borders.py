"""Display-only smoothed rendering of the map, like HoI4 drawing province shapes without the
pixel staircase. Nothing here changes the map data.

Each screen pixel takes the province that wins a gaussian-weighted vote of the 3x3 map pixels
around it. Straight runs keep their province, but staircases become diagonal lines and corners
get rounded, which is close to how the game's border rendering looks.
"""
from __future__ import annotations

import numpy as np

SIGMA = 1.25  # in map pixels; larger = rounder shapes, but thin bits (1px) fade sooner
RADIUS = 3    # neighbourhood half-width (3 -> 6x6 map pixels around each sample)


def smooth_labels(inverse: np.ndarray, x0: float, y0: float, w: int, h: int, scale: float) -> np.ndarray:
    """Labels (indices into the unique colours) for a w x h output image covering the map from
    (x0, y0) with `scale` output pixels per map pixel."""
    mh, mw = inverse.shape
    # Map coordinates of each output pixel centre, in "pixel centre" units (pixel i is centred on i).
    xs = x0 + (np.arange(w) + 0.5) / scale - 0.5
    ys = y0 + (np.arange(h) + 0.5) / scale - 0.5
    fx, fy = np.floor(xs).astype(np.int64), np.floor(ys).astype(np.int64)
    offs = range(-RADIUS + 1, RADIUS + 1)  # relative to the pixel at or left/above the sample
    # Separable weights: weight of neighbour (dy, dx) = wy[dy] * wx[dx].
    wx = {d: np.exp(-((xs - (fx + d)) ** 2) / (2 * SIGMA**2)).astype(np.float32) for d in offs}
    wy = {d: np.exp(-((ys - (fy + d)) ** 2) / (2 * SIGMA**2)).astype(np.float32) for d in offs}
    colx = {d: np.clip(fx + d, 0, mw - 1) for d in offs}
    rowy = {d: np.clip(fy + d, 0, mh - 1) for d in offs}

    near = [(dy, dx) for dy in (0, 1) for dx in (0, 1)]  # the 4 pixels around the sample: the candidates
    nearest_lab = inverse[np.ix_(rowy[0], colx[0])]
    mixed = np.zeros(nearest_lab.shape, dtype=bool)
    grid = {}
    for dy in offs:
        for dx in offs:
            grid[dy, dx] = inverse[np.ix_(rowy[dy], colx[dx])]
            mixed |= grid[dy, dx] != nearest_lab
    # Plain nearest-pixel where nothing is mixed.
    rx = np.where((xs - fx) < 0.5, 0, 1)
    ry = np.where((ys - fy) < 0.5, 0, 1)
    out = np.choose(ry[:, None] * 2 + rx[None, :], [grid[dy, dx] for dy, dx in near])
    if not mixed.any():
        return out

    # Weighted vote only where the neighbourhood has more than one province.
    yy, xx = np.nonzero(mixed)
    keys = list(grid)
    labs = np.stack([grid[k][yy, xx] for k in keys])                           # (25, n)
    wts = np.stack([wy[dy][yy] * wx[dx][xx] for dy, dx in keys])               # (25, n)
    best_score = np.full(len(yy), -1.0, dtype=np.float32)
    best = out[yy, xx].copy()
    for dy, dx in near:
        cand = grid[dy, dx][yy, xx]
        score = (wts * (labs == cand)).sum(axis=0)
        better = score > best_score + 1e-6
        best_score = np.where(better, score, best_score)
        best = np.where(better, cand, best)
    out[yy, xx] = best
    return out


TILE = 256   # map pixels per tile side
PAD = 8      # output pixels of overlap around each tile (for border lines and outlines)


def smooth_scale(w: int, h: int) -> int:
    """Output pixels per map pixel for the precomputed smooth map (memory: w*h*scale^2)."""
    return 3 if w * h <= 4_000_000 else 2


def tiles(w: int, h: int) -> list[tuple[int, int, int, int]]:
    """(x, y, width, height) of every tile covering a w x h map."""
    return [(x, y, min(TILE, w - x), min(TILE, h - y)) for y in range(0, h, TILE) for x in range(0, w, TILE)]


def tile_labels(inverse: np.ndarray, tile: tuple[int, int, int, int], scale: int) -> np.ndarray:
    """Smoothed labels of one tile, with PAD extra output pixels on every side."""
    x, y, tw, th = tile
    labels = smooth_labels(inverse, x - PAD / scale, y - PAD / scale, tw * scale + 2 * PAD, th * scale + 2 * PAD, scale)
    return labels.astype(np.uint16) if inverse.max() < 65535 else labels.astype(np.int32)


def colorize(labels: np.ndarray, color_lut: np.ndarray, group_of: np.ndarray | None = None,
             category: tuple | None = None, band_px: int = 4, border_darken: float = 0.55) -> np.ndarray:
    """RGB image of a padded label tile (padding cropped off). group_of draws dark lines between
    groups; category = (colour per label, has category per label, group per label) adds a band
    along the inside of every group border in the group's category colour."""
    lab = labels.astype(np.int64)
    image = color_lut[lab]
    if group_of is not None:
        g = group_of[lab]
        border = np.zeros(g.shape, dtype=bool)
        border[:, 1:] |= g[:, 1:] != g[:, :-1]
        border[1:, :] |= g[1:, :] != g[:-1, :]
        image[border] = (image[border] * border_darken).astype(np.uint8)
    if category is not None:
        from scipy.ndimage import maximum_filter, minimum_filter

        cat_rgb, has_cat, cgroup = category
        g = cgroup[lab]
        r = np.hypot(*np.mgrid[-band_px:band_px + 1, -band_px:band_px + 1]) <= band_px + 0.3  # round brush
        band = (maximum_filter(g, footprint=r) != minimum_filter(g, footprint=r)) & has_cat[lab]
        image[band] = cat_rgb[lab[band]]
    return image[PAD:-PAD, PAD:-PAD]


def remap_labels(labels: np.ndarray, old_colors: np.ndarray, new_colors: np.ndarray) -> np.ndarray | None:
    """Translate labels from one ProvinceIndex to another (same colours, new numbering)."""
    def pack(c):
        c = c.astype(np.int64)
        return (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]
    new_packed = pack(new_colors)
    order = np.argsort(new_packed)
    want = pack(old_colors)[labels.astype(np.int64)]
    pos = np.searchsorted(new_packed, want, sorter=order)
    pos = np.clip(pos, 0, len(order) - 1)
    found = order[pos]
    if not np.array_equal(new_packed[found], want):
        return None
    return found.astype(labels.dtype)


def render_smooth(inverse: np.ndarray, color_lut: np.ndarray, group_of: np.ndarray | None,
                  x0: float, y0: float, w: int, h: int, scale: float, border_darken: float = 0.55) -> np.ndarray:
    """(h, w, 3) uint8 image. With group_of (states/countries), borders between groups are drawn
    as thin dark lines along the smoothed shapes."""
    labels = smooth_labels(inverse, x0, y0, w, h, scale)
    image = color_lut[labels].copy()
    if group_of is not None:
        g = group_of[labels]
        border = np.zeros(g.shape, dtype=bool)
        border[:, 1:] |= g[:, 1:] != g[:, :-1]
        border[1:, :] |= g[1:, :] != g[:-1, :]
        image[border] = (image[border] * border_darken).astype(np.uint8)
    return image
