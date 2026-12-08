"""Generate terrain.bmp (visual terrain) from the gameplay terrain of the provinces, and trees.bmp.

Visual terrain: every gameplay terrain type gets a few terrain.bmp palette indices (graphical
terrains of that type in common/terrain), picked in noisy patches so a forest isn't one flat
texture, and the province edges are wobbled a few pixels so the textures don't follow the
province borders exactly. The default mix per type is what the vanilla map uses (measured on
the vanilla terrain.bmp: forest is ~65% index 1 and ~35% index 4, hills ~55% 2 and ~45% 17...);
indices a mod doesn't define, or defines with another type, are replaced by the mod's own
graphical terrains of that type.

Trees: trees.bmp is a smaller map (vanilla 1650x600 for a 5632x2048 map) of palette indices;
0 = no trees. In vanilla, trees only grow on forest (indices 6 and 5) and jungle (28, 29, and
11 = palms) provinces, and almost nowhere else; generate_trees does the same, with a density.
"""
from __future__ import annotations

import numpy as np

# gameplay terrain -> [(terrain.bmp index, share)] as on the vanilla map.
VANILLA_VISUAL = {
    "plains": [(0, 0.88), (5, 0.12)],
    "forest": [(1, 0.65), (4, 0.35)],
    "hills": [(2, 0.55), (17, 0.45)],
    "mountain": [(11, 0.4), (20, 0.3), (10, 0.3)],
    "desert": [(3, 0.5), (7, 0.5)],
    "marsh": [(9, 0.8), (12, 0.2)],
    "jungle": [(22, 0.85), (21, 0.15)],
    "urban": [(13, 1.0)],
    "ocean": [(15, 1.0)],
    "lakes": [(15, 1.0)],
}
WATER_INDEX = 15

# trees.bmp palette of the vanilla game (indices it uses), for maps without a trees.bmp.
VANILLA_TREE_COLORS = {0: (0, 0, 0), 2: (30, 139, 109), 3: (18, 100, 78), 5: (76, 156, 51), 6: (47, 120, 24),
                       11: (255, 255, 0), 28: (150, 0, 255), 29: (88, 0, 138)}
# gameplay terrain -> (tree density 0..1, [(trees.bmp index, share)]) as on the vanilla map.
VANILLA_TREES = {
    "forest": (0.86, [(6, 0.55), (5, 0.35), (28, 0.05), (29, 0.05)]),
    "jungle": (0.8, [(28, 0.52), (29, 0.29), (11, 0.14), (6, 0.05)]),
    "plains": (0.02, [(5, 0.7), (6, 0.3)]),
    "hills": (0.02, [(5, 0.5), (6, 0.5)]),
    "marsh": (0.03, [(5, 1.0)]),
    "mountain": (0.02, [(3, 0.6), (2, 0.4)]),
    "urban": (0.05, [(6, 0.5), (5, 0.5)]),
}
TREES_RATIO = 1650 / 5632  # trees.bmp size / provinces.bmp size in vanilla


def visual_mix(entries) -> dict[str, list[tuple[int, float]]]:
    """gameplay type -> [(index, share)] for this mod: the vanilla mix where the mod's
    common/terrain agrees, else the mod's own graphical terrains of that type."""
    by_index = {}
    by_type: dict[str, list[int]] = {}
    for name, kind, indices, _tex in entries or ():
        for i in indices:
            by_index.setdefault(i, kind)
            if kind:
                by_type.setdefault(kind, [])
                if i not in by_type[kind]:
                    by_type[kind].append(i)
    if not by_index:  # no common/terrain at all: trust the vanilla numbers
        return {k: list(v) for k, v in VANILLA_VISUAL.items()}
    out = {}
    for kind in set(VANILLA_VISUAL) | set(by_type):
        water = ("ocean", "lakes")
        mix = [(i, w) for i, w in VANILLA_VISUAL.get(kind, [])
               if by_index.get(i) == kind or (kind in water and by_index.get(i) in water)]
        if not mix and by_type.get(kind):
            mix = [(i, 1.0) for i in by_type[kind][:3]]
        if not mix and kind in ("ocean", "lakes"):
            mix = [(WATER_INDEX, 1.0)]
        if mix:
            out[kind] = mix
    return out


def _coarse_noise(shape, seed: int, scale: float, step: int = 4, octaves: int = 3) -> np.ndarray:
    """fBm in 0..1 at 1/step resolution, repeated up to shape (cheap; the noise is smooth anyway)."""
    from .nodes.noise import fbm
    h, w = shape
    ch, cw = -(-h // step), -(-w // step)
    ys, xs = np.mgrid[0:ch, 0:cw].astype(np.float64)
    n = fbm(xs * step / scale, ys * step / scale, seed, octaves, 2.0, 0.5)
    n = np.clip(n * 0.5 + 0.5, 0, 1)
    return np.repeat(np.repeat(n, step, axis=0), step, axis=1)[:h, :w]


def _pick(mix, value: np.ndarray) -> np.ndarray:
    """Index per pixel from a 0..1 value and cumulative shares."""
    total = sum(w for _, w in mix) or 1.0
    out = np.full(value.shape, mix[-1][0], dtype=np.uint8)
    acc = 0.0
    edges = []
    for i, w in mix:
        acc += w / total
        edges.append((i, acc))
    for i, edge in reversed(edges[:-1]):
        out[value < edge] = i
    return out


def visual_from_gameplay(model, base: np.ndarray, mix: dict, box=None, mask: np.ndarray | None = None,
                         seed: int = 1, patch: float = 48.0, wobble: float = 3.0) -> np.ndarray:
    """New terrain.bmp indices: `base` with the pixels in box (y0, y1, x0, x1; whole map if None)
    and mask (bool, same size as the box) set from the gameplay terrain under them."""
    h, w = model.index.inverse.shape
    y0, y1, x0, x1 = box or (0, h, 0, w)
    m = 8  # margin so the wobble can look outside the box
    ya, yb, xa, xb = max(y0 - m, 0), min(y1 + m, h), max(x0 - m, 0), min(x1 + m, w)
    inv = model.index.inverse[ya:yb, xa:xb]
    names = sorted({(i.get("terrain") or "unknown").strip().lower() for i in model.definitions.values()})
    code = {n: k for k, n in enumerate(names)}
    t_of_u = np.array([code[(model.definitions.get(tuple(c)) or {}).get("terrain", "unknown").strip().lower()]
                       if tuple(c) in model.definitions else -1 for c in model.index.colors.tolist()], np.int32)
    water_of_u = model.water_of
    sub_t = t_of_u[inv]
    sub_water = water_of_u[inv]
    sh = (yb - ya, xb - xa)
    # Wobble the province edges: look up the terrain a few pixels away (never across the coast).
    if wobble > 0:
        dx = ((_coarse_noise((h, w), seed + 11, 24.0, 4, 2)[ya:yb, xa:xb] - 0.5) * 2 * wobble).round().astype(np.int64)
        dy = ((_coarse_noise((h, w), seed + 23, 24.0, 4, 2)[ya:yb, xa:xb] - 0.5) * 2 * wobble).round().astype(np.int64)
        yy, xx = np.mgrid[0:sh[0], 0:sh[1]]
        sy, sx = np.clip(yy + dy, 0, sh[0] - 1), np.clip(xx + dx, 0, sh[1] - 1)
        moved = sub_t[sy, sx]
        same_side = sub_water[sy, sx] == sub_water
        sub_t = np.where(same_side, moved, sub_t)
    value = _coarse_noise((h, w), seed, patch)[ya:yb, xa:xb]
    out = np.array(base[ya:yb, xa:xb], copy=True)
    for name, k in code.items():
        sel = sub_t == k
        if not sel.any():
            continue
        kind = mix.get(name)
        if not kind:
            continue
        out[sel] = _pick(kind, value[sel]) if len(kind) > 1 else kind[0][0]
    result = np.array(base, copy=True)
    inner = out[y0 - ya:y0 - ya + (y1 - y0), x0 - xa:x0 - xa + (x1 - x0)]
    if mask is not None:
        inner = np.where(mask, inner, base[y0:y1, x0:x1])
    result[y0:y1, x0:x1] = inner
    return result


def trees_shape(model, existing: np.ndarray | None) -> tuple[int, int]:
    if existing is not None:
        return existing.shape
    h, w = model.index.inverse.shape
    return max(1, round(h * TREES_RATIO)), max(1, round(w * TREES_RATIO))


def tree_palette(existing: np.ndarray | None) -> np.ndarray:
    if existing is not None:
        return existing
    pal = np.zeros((256, 3), np.uint8)
    for i, c in VANILLA_TREE_COLORS.items():
        pal[i] = c
    return pal


def generate_trees(model, shape: tuple[int, int], density: float = 1.0, seed: int = 7,
                   rules: dict | None = None, base: np.ndarray | None = None,
                   box=None) -> np.ndarray:
    """trees.bmp indices from the gameplay terrain under each trees.bmp pixel. density scales the
    per-terrain densities (1 = like vanilla). box = (y0, y1, x0, x1) in trees.bmp pixels limits
    the change to that area (base keeps the rest)."""
    rules = rules or VANILLA_TREES
    th, tw = shape
    h, w = model.index.inverse.shape
    ys = np.minimum((np.arange(th) + 0.5) * h / th, h - 1).astype(np.int64)
    xs = np.minimum((np.arange(tw) + 0.5) * w / tw, w - 1).astype(np.int64)
    inv = model.index.inverse[np.ix_(ys, xs)]
    terrain_of_u = [((model.definitions.get(tuple(c)) or {}).get("terrain") or "").strip().lower()
                    for c in model.index.colors.tolist()]
    names = sorted(set(terrain_of_u))
    code = {n: k for k, n in enumerate(names)}
    t = np.array([code[n] for n in terrain_of_u], np.int32)[inv]
    from .nodes.noise import fbm, hash01
    yy, xx = np.mgrid[0:th, 0:tw].astype(np.float64)
    clump = np.clip(fbm(xx / 14.0, yy / 14.0, seed, 3, 2.0, 0.5) * 0.5 + 0.5, 0, 1)
    kind = np.clip(fbm(xx / 22.0, yy / 22.0, seed + 5, 2, 2.0, 0.5) * 0.5 + 0.5, 0, 1)
    rnd = hash01(xx.astype(np.int64), yy.astype(np.int64), seed + 9)
    out = np.zeros(shape, np.uint8)
    for name, (dens, mix) in rules.items():
        if name not in code:
            continue
        sel = t == code[name]
        if not sel.any():
            continue
        d = min(1.0, dens * density)
        # Clumpy: denser where the clump noise is high, thinning out towards the edges.
        p = np.clip(d * (0.35 + 1.3 * clump[sel]), 0, 1)
        grow = rnd[sel] < p
        vals = _pick(mix, kind[sel])
        cur = out[sel]
        cur[grow] = vals[grow]
        out[sel] = cur
    if base is not None and box is not None:
        y0, y1, x0, x1 = box
        res = np.array(base, copy=True)
        res[y0:y1, x0:x1] = out[y0:y1, x0:x1]
        return res
    return out
