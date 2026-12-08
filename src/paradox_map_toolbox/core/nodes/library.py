"""All node types available in the add-node menu."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..contiguity import (clean_provinces, cut_along_lines, fix_x_crossings, line_barriers, merge_small, quantize_ids,
                          side_codes, split_fragments, split_zones, x_crossings)
from .noise import billow, fbm, hash01, perlin, ridged, value_noise, voronoi
import dataclasses

from .types import PRE, EvalContext, NodeType, ParamSpec, SocketSpec, SocketType
from .terrain_nodes import TERRAIN_NODE_TYPES

# State Split Output: how a split state's manpower / state buildings are shared (core.state_split).
STATE_SHARE_MODES = ("By area", "By provinces", "Equally", "By Weight input", "All to main state")

F, V, C, IDS = SocketType.FLOAT, SocketType.VECTOR, SocketType.COLOR, SocketType.IDS

SEED = ParamSpec("seed", "Seed", "seed", 0, 0, 99999, hard_max=99999)
SCALE = ParamSpec("scale", "Scale (px)", "float", 80.0, 1.0, 100.0, "Size of the noise features in map pixels.", hard_min=0.1)
AMPLITUDE = ParamSpec("amplitude", "Amplitude", "float", 1.0, 0.0, 2.0, "Multiplier on the Value output (0..1 by default).")
WARP_STRENGTH = ParamSpec(
    "warp_strength", "Warp strength (px)", "float", 20.0, 0.0, 50.0,
    "How far this noise pushes things through its Warp output, in map pixels.",
)
OCTAVES = ParamSpec("octaves", "Detail (octaves)", "int", 4, 1, 8, hard_max=12)
LACUNARITY = ParamSpec("lacunarity", "Lacunarity", "float", 2.0, 1.0, 4.0, "How much finer each octave is.", hard_max=8.0)
ROUGHNESS = ParamSpec("gain", "Roughness", "float", 0.5, 0.0, 1.0, "How strong each finer octave is.", hard_max=1.0)

WARP_IN = SocketSpec("warp", "Warp", V)
VALUE_OUT = SocketSpec("value", "Value", F)
WARP_OUT = SocketSpec("warp", "Warp", V)
THRESHOLD = ParamSpec(
    "threshold", "Threshold", "float", 0.125, 0.01, 1.0,
    "How much the noise Value has to change before a new Cell ID starts. Where the noise changes "
    "quickly (steep gradient) cells come out narrow; where it is flat they come out big. "
    "Smaller = more, smaller cells.",
    section="Cell ID",
)
VORONOI_THRESHOLD = ParamSpec(
    "threshold", "Threshold", "float", 1.0, 0.01, 1.0,
    "Also cut each cell every time the distance to its centre (Value) changes by this much. "
    "1 = plain cells; lower = rings inside each cell.",
    section="Cell ID",
)

# Every noise node has these outputs, so any noise can feed any node.
NOISE_OUTPUTS = (
    VALUE_OUT,
    SocketSpec("edge", "Edge", F),
    SocketSpec("cell_id", "Cell ID", IDS, is_ids=True),
    SocketSpec("color", "Color", C),
    WARP_OUT,
)
SCALAR_KINDS = ("float", "int", "seed")


def _warped(ctx: EvalContext, inputs: dict) -> tuple[np.ndarray, np.ndarray]:
    warp = inputs.get("warp")
    if warp is None:
        return ctx.x, ctx.y
    return ctx.x + warp[..., 0], ctx.y + warp[..., 1]


def _chain_warp(ctx: EvalContext, inputs: dict, own: np.ndarray) -> np.ndarray:
    """Warp output = incoming warp + this node's own displacement, so warps add up along a chain."""
    incoming = inputs.get("warp")
    return own if incoming is None else incoming + own


def _resolve(params: tuple[ParamSpec, ...], p: dict, inputs: dict) -> dict:
    """Parameter values, with connected parameter inputs taking over (per pixel)."""
    out = dict(p)
    for spec in params:
        value = inputs.get(spec.name)
        if value is not None and spec.kind in SCALAR_KINDS:
            out[spec.name] = value
    return out


def _scalar_int(v) -> int:
    """Loop counts (octaves) can't vary per pixel: a connected input uses its average."""
    return int(np.round(np.mean(v)))


def _seed(v):
    return v.astype(np.int64) if isinstance(v, np.ndarray) else int(v)


def _bands(v01: np.ndarray, threshold, seed) -> dict:
    """Cell ID / Color / Edge for noises without cells: a new cell every `threshold` of Value."""
    t = np.clip(threshold, 0.005, 1.0)
    pos = np.clip(v01, 0, 0.999999) / t
    band = np.floor(pos).astype(np.int64)
    frac = pos - band
    return {
        "cell_id": band * 0.001 + 0.0005,  # distinct value per band (any distinct values work)
        "edge": np.minimum(frac, 1 - frac) * 2,
        "color": np.stack([hash01(band, band * 0, seed + 3 + i) for i in range(3)], axis=-1) * 0.75 + 0.25,
    }


SMOOTH_NOISES = {"perlin", "fractal", "ridged", "billow", "value_noise"}


def _coarse_factor(type_id: str, ctx: EvalContext, p: dict, x) -> int:
    """How sparsely a smooth noise can be sampled on the Generate tab's big grids (1 = every point).
    Only for generator graphs (they set map_size), so the Edit tab's province graphs never change."""
    if type_id not in SMOOTH_NOISES or "map_size" not in ctx.store or np.ndim(x) != 2 or min(np.shape(x)) < 128:
        return 1
    if any(np.ndim(p.get(k, 0)) for k in ("scale", "octaves", "lacunarity")):
        return 1
    finest = float(p["scale"])
    if "octaves" in p:
        finest /= max(1.0, float(p.get("lacunarity", 2.0))) ** max(0, int(p["octaves"]) - 1)
    spacing = float(np.sqrt(max(ctx.pixel_area, 1e-9)))
    return int(np.clip(finest / (4.0 * spacing), 1, 8))


def _upsample(a: np.ndarray, shape: tuple, f: int) -> np.ndarray:
    from .resample import upsample
    return upsample(a, np.arange(shape[0]) / f, np.arange(shape[1]) / f).astype(np.float64)


def _noise_node(type_id: str, label: str, fn, extra_params=(), category="Noise"):
    """A noise node. fn(x, y, seed, params) -> -1..1, with x/y already divided by Scale."""
    params = (SCALE, AMPLITUDE, WARP_STRENGTH) + tuple(extra_params) + (SEED, THRESHOLD)

    def evaluate(ctx, inputs, p):
        p = _resolve(params, p, inputs)
        x, y = _warped(ctx, inputs)
        s = np.maximum(p["scale"], 1e-3)
        seed = _seed(p["seed"])
        f = _coarse_factor(type_id, ctx, p, x)
        if f > 1:  # smooth noise on a big generator grid: sample every f-th point, interpolate the rest
            shape = np.shape(x)
            xc, yc = x[::f, ::f], y[::f, ::f]
            call = lambda sd: _upsample(fn(xc / s, yc / s, sd, p), shape, f)  # noqa: E731
        else:
            call = lambda sd: fn(x / s, y / s, sd, p)  # noqa: E731
        n = call(seed)
        v01 = n * 0.5 + 0.5
        if ctx.wanted is None or "warp" in ctx.wanted:
            own = np.stack([call(seed + 7919), call(seed + 15731)], axis=-1)
            ws = p["warp_strength"]
            own = own * (ws[..., None] if np.ndim(ws) else ws)
            warp = _chain_warp(ctx, inputs, own)
        else:  # nothing uses this node's Warp output: skip two noise evaluations
            warp = _chain_warp(ctx, inputs, np.zeros(np.shape(x) + (2,)))
        out = {"value": v01 * p["amplitude"], "warp": warp}
        if ctx.wanted is None or ctx.wanted & {"cell_id", "edge", "color"}:  # unused: skip the work
            out.update(_bands(v01, p["threshold"], seed))
        return out

    return NodeType(
        type_id, label, category,
        inputs=(WARP_IN,) + tuple(SocketSpec(sp.name, sp.label, F) for sp in params if sp.kind in SCALAR_KINDS),
        outputs=NOISE_OUTPUTS,
        params=params,
        evaluate=evaluate,
    )


FRACTAL_PARAMS = (OCTAVES, LACUNARITY, ROUGHNESS)


def _fractal_args(p):
    return _scalar_int(p["octaves"]), p["lacunarity"], p["gain"]


def _white(x, y, seed, p):
    return hash01(np.floor(x).astype(np.int64), np.floor(y).astype(np.int64), seed) * 2 - 1


def _gradient(x, y, seed, p):
    """Linear gradient that repeats every 'scale' pixels at 'angle' degrees (x/y are already / scale)."""
    a = np.radians(p["angle"])
    t = x * np.cos(a) + y * np.sin(a) - p["offset"] / np.maximum(p["scale"], 1e-3)
    return (t - np.floor(t)) * 2 - 1


# ---- Voronoi -------------------------------------------------------------------

VORONOI_PARAMS = (
    ParamSpec("cell_size", "Cell size (px)", "float", 40.0, 2.0, 100.0, "Average distance between cell centres.", hard_min=1.0),
    ParamSpec("jitter", "Jitter", "float", 1.0, 0.0, 1.0, "0 = square grid, 1 = fully random.", hard_max=1.0),
    ParamSpec("wobble", "Wobbliness", "float", 0.15, 0.0, 1.0, "How wavy the cell borders are (fraction of a cell).", hard_max=2.0),
    ParamSpec("octaves", "Wobble detail", "int", 3, 1, 8, "Octaves of the border wobble.", hard_max=12),
    LACUNARITY, ROUGHNESS, AMPLITUDE,
    ParamSpec("warp_strength", "Warp strength (px)", "float", 0.0, 0.0, 50.0,
              "Each cell pushes things by a random offset up to this many pixels."),
    SEED,
    VORONOI_THRESHOLD,
)


def _eval_voronoi(ctx, inputs, p):
    p = _resolve(VORONOI_PARAMS, p, inputs)
    x, y = _warped(ctx, inputs)
    s = np.maximum(p["cell_size"], 1.0)
    seed = _seed(p["seed"])
    wobble = p["wobble"]
    if np.any(np.asarray(wobble) > 0):
        args = _fractal_args(p)
        wx = fbm(x / s, y / s, seed + 101, *args)
        wy = fbm(x / s, y / s, seed + 202, *args)
        x, y = x + wx * wobble * s, y + wy * wobble * s
    f1, f2, cx, cy = voronoi(x / s, y / s, seed, p["jitter"])
    color = np.stack([hash01(cx, cy, seed + 3 + i) for i in range(3)], axis=-1) * 0.75 + 0.25
    own = np.stack([hash01(cx, cy, seed + 11) * 2 - 1, hash01(cx, cy, seed + 12) * 2 - 1], axis=-1)
    ws = p["warp_strength"]
    t = np.clip(p["threshold"], 0.005, 1.0)
    pos = np.clip(f1, 0, 0.999999) / t
    ring = np.floor(pos).astype(np.int64)  # 0 everywhere when threshold = 1
    frac = pos - ring
    edge = np.clip(f2 - f1, 0, 1)
    if np.any(t < 1):
        edge = np.minimum(edge, np.where(t < 1, np.minimum(frac, 1 - frac) * 2, 1.0))
    return {
        "value": np.clip(f1, 0, 1) * p["amplitude"],
        "edge": edge,
        "cell_id": hash01(cx + ring * 104729, cy, seed + 2),
        "color": color,
        "warp": _chain_warp(ctx, inputs, own * (ws[..., None] if np.ndim(ws) else ws)),
    }


# ---- Provinces -----------------------------------------------------------------

def _eval_contiguous(ctx, inputs, p):
    cells = inputs.get("cells")
    if cells is None:
        return {"cells": None}
    region = ctx.region_mask()
    ids = quantize_ids(cells, region)
    water = ctx.water if p["bridge_water"] else None
    # Sizes are in map pixels; a downsampled preview/thumbnail has fewer, bigger samples.
    step = float(np.sqrt(ctx.pixel_area))
    gap = int(p["bridge_gap"])
    ids = split_fragments(ids, water, max(1, int(round(gap / step))) if gap else 0)
    ids = merge_small(ids, int(np.ceil(int(p["min_size"]) / ctx.pixel_area)),
                      barriers=line_barriers(ctx.lines) if ctx.lines else None, zones=ctx.zones)
    if p["fix_x_crossings"]:
        ids = fix_x_crossings(ids, region, ctx.existing, zones=ctx.zones)
        ids = split_fragments(ids)  # a fix can very rarely cut a thin piece off; keep it valid
    return {"cells": ids.astype(np.float64)}


def _eval_filter_thin(ctx, inputs, p):
    cells = inputs.get("cells")
    if cells is None:
        return {"cells": None}
    if ctx.preview and p.get("skip_in_preview"):
        return {"cells": cells}  # bypassed while previewing; runs on Generate/Regenerate
    region = ctx.region_mask()
    ids = split_fragments(quantize_ids(cells, region))
    # Widths are in map pixels; a downsampled preview works on coarser samples.
    step = float(np.sqrt(ctx.pixel_area))
    k = max(1, int(round(int(p["min_width"]) / step)))
    min_size = int(np.ceil(int(p["min_size"]) / ctx.pixel_area))
    # A run of N map pixels is about N / step samples in a downsampled preview.
    bumps = int(p.get("allow_bumps", 0))
    bumps = int(round(bumps / step)) if step > 1 else bumps
    ids = clean_provinces(ids, region, ctx.existing, k, min_size, bool(p["fix_x_crossings"]), lines=ctx.lines,
                          allow_bumps=bumps, zones=ctx.zones)
    return {"cells": ids.astype(np.float64)}


def _eval_match_density(ctx, inputs, p):
    """Re-evaluate everything upstream at a different scale until the mean province size
    (pixels per province) in the region matches the reference."""
    pull = inputs.get("cells")
    if pull is None:
        return {"cells": None}
    stats = ctx.map_stats or {}
    if p["reference"] == "State":
        target = (stats.get("state_mean") or {}).get(int(p["state"]))
        if target is None:
            raise ValueError(f"State {int(p['state'])} isn't on the map (pick one with 'Pick on map').")
    else:
        target = stats.get("map_median" if p["reference"] == "Whole map (median)" else "map_mean")
        if target is None:
            raise ValueError("No map loaded to measure.")
    region = ctx.region_mask()
    area = region.sum() * ctx.pixel_area

    def mean_size(k: float):
        cells = pull(ctx.scaled(k))
        pieces = split_fragments(quantize_ids(cells, region))
        sizes = np.bincount(pieces[pieces >= 0].ravel())
        # Slivers get merged away by Make Contiguous later, so they don't count as provinces.
        n = int((sizes >= max(1.0, 12.0 / ctx.pixel_area)).sum())
        return cells, (area / n if n else float("inf"))

    k = 1.0
    cells, size = mean_size(k)
    for _ in range(int(p["iterations"])):
        ctx.check()
        if not np.isfinite(size) or abs(size / target - 1) < 0.03:
            break
        k = float(np.clip(k * np.sqrt(target / size), 0.05, 20.0))  # area grows with k squared
        cells, size = mean_size(k)
    return {"cells": cells}


# ---- Equalise Sizes -------------------------------------------------------------

SMALL_MODES = ("Fixed size (px)", "Fraction of median")
EQUALISE_METHODS = ("Border growth", "Weighted Voronoi", "Lloyd relaxation", "Merge & split")
_DIRS = ((0, 1), (0, -1), (1, 0), (-1, 0))
_DIRS8 = _DIRS + ((1, 1), (1, -1), (-1, 1), (-1, -1))


def _shift(a: np.ndarray, dy: int, dx: int, fill=-1) -> np.ndarray:
    """out[y, x] = a[y + dy, x + dx] (fill outside)."""
    out = np.full_like(a, fill)
    h, w = a.shape
    out[max(0, -dy): h - max(0, dy), max(0, -dx): w - max(0, dx)] = a[max(0, dy): h - max(0, -dy) or None, max(0, dx): w - max(0, -dx) or None][: h - abs(dy), : w - abs(dx)]
    return out


def _despeckle(lab: np.ndarray) -> np.ndarray:
    """Pixels with 3+ of their 4 neighbours in one other province join it."""
    nbs = [_shift(lab, dy, dx) for dy, dx in _DIRS]
    out = lab.copy()
    for nb in nbs:
        same = sum((o == nb).astype(np.int8) for o in nbs)
        flip = (lab >= 0) & (nb >= 0) & (nb != lab) & (same >= 3)
        out[flip] = nb[flip]
    return out


def _wobble_field(wx: np.ndarray, wy: np.ndarray, radius: float, seed: int, octaves: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Two smooth noise fields (about -1..1) at roughly the province size with finer octaves on
    top, in world coordinates (so a downsampled preview matches the full-size result)."""
    size = max(4.0, radius * 1.4)
    return (fbm(wx / size, wy / size, seed, octaves, 2.0, 0.55),
            fbm(wx / size, wy / size, seed + 977, octaves, 2.0, 0.55))


def _world(ctx, shape):
    """World x, y of every sample and the sample spacing in map pixels."""
    if ctx is not None and np.shape(ctx.x) == tuple(shape):
        return np.asarray(ctx.x, np.float64), np.asarray(ctx.y, np.float64), float(np.sqrt(ctx.pixel_area))
    wy, wx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    return wx, wy, 1.0


def _border_growth(lab: np.ndarray, target: np.ndarray, ctx=None, wobble: float = 0.4,
                   seed: int = 0, radius: float = 10.0, sides: tuple | None = None) -> np.ndarray:
    """Grow small provinces into big neighbours one pixel layer at a time, like spreading ink.

    Each pass, a border pixel moves to the neighbour furthest below its target size if the size
    difference is big enough. A smooth noise field decides where a front advances first, so
    borders bulge and wander instead of staying parallel offsets of the old ones; a compactness
    term keeps provinces from being squeezed long and thin; and pixels left mostly surrounded by
    another province join it, so no blocky steps or 1-pixel spikes are left.
    radius: typical province radius in samples. Only border pixels are looked at each pass.
    sides: (code, care) from side_codes: a pixel never moves to a province across a Bounds
    border or drawn cut line."""
    n = len(target)
    h, w = lab.shape
    valid = lab >= 0
    if not valid.any():
        return lab
    wx, wy, step = _world(ctx, lab.shape)
    nz, _ = _wobble_field(wx, wy, radius * step * 0.7, seed)
    # Where a front advances first: low = early. wobble 0 = everywhere at once (a plain offset).
    gate = np.pad(np.clip(0.5 + 1.4 * wobble * nz, 0.03, 0.97), 1).ravel()
    r_s = np.maximum(np.sqrt(np.maximum(target, 1) / np.pi), 1.0)  # radius per province, samples
    wp = w + 2
    padded = np.pad(lab, 1, constant_values=-1)
    flat = padded.ravel()  # a view: writes go to `padded`
    if sides is not None:
        code_f, care_f = (np.pad(a, 1).ravel() for a in sides)

        def same_side(fa, fb):
            """Pixels fa and fb (flat padded indices) aren't split by a bound."""
            return ((code_f[fa] ^ code_f[fb]) & care_f[fa] & care_f[fb]) == 0
    off4 = np.array([1, -1, wp, -wp])
    off8 = np.array([1, -1, wp, -wp, wp + 1, wp - 1, -wp + 1, -wp - 1])
    ys_all, xs_all = np.nonzero(valid)
    area = np.bincount(lab[valid], minlength=n).astype(np.float64)
    sx = np.bincount(lab[valid], xs_all, n)
    sy = np.bincount(lab[valid], ys_all, n)
    del ys_all, xs_all
    inner = padded[1:-1, 1:-1]

    def move(fi, new):
        old = flat[fi]
        yy, xx = fi // wp - 1, fi % wp - 1
        np.subtract.at(area, old, 1)
        np.add.at(area, new, 1)
        np.subtract.at(sx, old, xx)
        np.add.at(sx, new, xx)
        np.subtract.at(sy, old, yy)
        np.add.at(sy, new, yy)
        flat[fi] = new

    for _ in range(int(np.clip(4 * radius, 24, 160))):
        if ctx is not None:
            ctx.check()
        err = (target - area) / np.maximum(target, 1)  # > 0: wants to grow
        if np.abs(err).max() < 0.04:
            break
        edge = np.zeros((h, w), bool)
        edge[:, 1:] |= inner[:, 1:] != inner[:, :-1]
        edge[:, :-1] |= inner[:, 1:] != inner[:, :-1]
        edge[1:, :] |= inner[1:, :] != inner[:-1, :]
        edge[:-1, :] |= inner[1:, :] != inner[:-1, :]
        ey, ex = np.nonzero(edge & (inner >= 0))
        if not len(ey):
            break
        fi = (ey + 1) * wp + ex + 1
        a = flat[fi]
        nbs = flat[fi[:, None] + off4[None, :]]                        # (pixels, 4)
        can = (nbs >= 0) & (nbs != a[:, None])
        if sides is not None:
            can &= same_side(fi[:, None], fi[:, None] + off4[None, :])
        e_nb = np.where(can, err[np.maximum(nbs, 0)], -np.inf)
        k = e_nb.argmax(axis=1)
        b = nbs[np.arange(len(fi)), k]
        ok = np.isfinite(e_nb[np.arange(len(fi)), k])
        fi, a, b, ey, ex = fi[ok], a[ok], b[ok], ey[ok], ex[ok]
        cnt_a, cnt_b = np.maximum(area[a], 1), np.maximum(area[b], 1)
        # Compactness: rather give away pixels far from their own centre and near the taker's.
        da = np.hypot(ex - sx[a] / cnt_a, ey - sy[a] / cnt_a) / r_s[a]
        db = np.hypot(ex - sx[b] / cnt_b, ey - sy[b] / cnt_b) / r_s[b]
        drive = 3.0 * (err[b] - err[a]) + 0.35 * (da - db)
        # Smooth fronts: the taker must already hold 3+ of the 8 pixels around.
        support = (flat[fi[:, None] + off8[None, :]] == b[:, None]).sum(axis=1)
        flip = (drive > gate[fi]) & (support >= 3)
        if not flip.any():
            break
        move(fi[flip], b[flip])
        # Pixels left with 3+ of their 4 neighbours in one other province join it (no spikes).
        near = np.unique((fi[flip][:, None] + off8[None, :]).ravel())
        near = near[flat[near] >= 0]
        nbs = flat[near[:, None] + off4[None, :]]
        for j in range(4):
            same = (nbs == nbs[:, j:j + 1]).sum(axis=1)
            m = (same >= 3) & (nbs[:, j] >= 0) & (nbs[:, j] != flat[near])
            if sides is not None:
                m &= same_side(near, near + off4[j])
            if m.any():
                move(near[m], nbs[m, j])
                nbs = flat[near[:, None] + off4[None, :]]
    return _keep_main_pieces(padded[1:-1, 1:-1].copy(), lab)


def _organic_warp(ctx, shape, radius: float, wobble: float, seed: int):
    """warp(ys, xs) -> sample positions pushed around by smooth noise (radius in samples).
    Nearest-centre cells measured in that space get wavy, irregular borders instead of the
    straight edges of a plain Voronoi diagram."""
    if wobble <= 0:
        return None
    wx, wy, step = _world(ctx, shape)

    def warp(ys, xs):
        dx, dy = _wobble_field(wx[ys, xs], wy[ys, xs], radius * step, seed)
        return np.stack([xs + dx * wobble * radius, ys + dy * wobble * radius], axis=1)
    return warp


def _keep_main_pieces(out: np.ndarray, before: np.ndarray, pieces: np.ndarray | None = None) -> np.ndarray:
    """Pieces of a province cut off from its biggest piece go back to what they were before.
    pieces: out already cut into pieces some other way (e.g. also along Bounds)."""
    pieces = split_fragments(out) if pieces is None else pieces
    sizes = np.bincount(pieces[pieces >= 0].ravel())
    owner = np.full(len(sizes), -1, dtype=np.int64)
    owner_flat = out[pieces >= 0]
    owner[pieces[pieces >= 0]] = owner_flat
    best = {}
    for piece, (lbl, size) in enumerate(zip(owner.tolist(), sizes.tolist())):
        if lbl >= 0 and size > best.get(lbl, (-1, -1))[1]:
            best[lbl] = (piece, size)
    main = np.zeros(len(sizes), dtype=bool)
    main[[p for p, _ in best.values()]] = True
    stray = (pieces >= 0) & ~main[np.maximum(pieces, 0)]
    result = out.copy()
    result[stray] = before[stray]
    return result


def _keep_in_bounds(out: np.ndarray, before: np.ndarray, region: np.ndarray, zones=None, lines=None) -> np.ndarray:
    """Every province keeps only its biggest piece within one Bounds zone / side of a drawn line;
    the pixels it took across a bound go back to the (bound-respecting) province they had before."""
    if zones is None and not lines:
        return out
    pieces = out
    if zones is not None:
        pieces = split_zones(pieces, zones, region)
    if lines:
        pieces = cut_along_lines(pieces, lines, region)
    return _keep_main_pieces(out, before, split_fragments(pieces))


def _apart(pts: np.ndarray, zones, ys, xs, shape) -> np.ndarray:
    """pts with each Bounds zone moved far away from the others, so nearest-centre cells
    measured in this space never reach into another zone."""
    if zones is None:
        return pts
    _, z = np.unique(np.asarray(zones)[ys, xs], return_inverse=True)
    pts = pts.copy()
    pts[:, 0] += z.astype(np.float64) * 8.0 * (shape[0] + shape[1] + 1)
    return pts


def _centroids(ys, xs, labels, n):
    cnt = np.maximum(np.bincount(labels, minlength=n), 1)
    return np.stack([np.bincount(labels, xs, n) / cnt, np.bincount(labels, ys, n) / cnt], axis=1)


def _weighted_voronoi(lab: np.ndarray, target: np.ndarray, iters: int, warp=None, zones=None) -> np.ndarray:
    """Rebuild provinces as power-diagram cells whose weights are tuned to hit the target sizes.
    warp(ys, xs) -> positions to measure distances in (wavy borders); None = straight edges."""
    n = len(target)
    ys, xs = np.nonzero(lab >= 0)
    labels = lab[ys, xs]
    pts = _apart(warp(ys, xs) if warp else np.stack([xs, ys], axis=1).astype(np.float64), zones, ys, xs, lab.shape)
    w = np.zeros(n)
    k = min(10, n)
    for outer in range(3):
        cent = _centroids(pts[:, 1], pts[:, 0], labels, n)
        d, idx = cKDTree(cent).query(pts, k)
        if k == 1:
            d, idx = d[:, None], idx[:, None]
        d2 = d ** 2
        for _ in range(iters):
            labels = idx[np.arange(len(idx)), np.argmin(d2 - w[idx], axis=1)]
            area = np.bincount(labels, minlength=n)
            w += 0.5 * (target - area) / np.pi
    out = np.full(lab.shape, -1, dtype=np.int64)
    out[ys, xs] = labels
    return out


def _lloyd(lab: np.ndarray, iters: int, warp=None, zones=None) -> np.ndarray:
    """Move each province's centre to its middle and rebuild it as the pixels nearest that centre,
    measured in the warped space (see _weighted_voronoi), so borders stay wavy."""
    n = int(lab.max()) + 1
    ys, xs = np.nonzero(lab >= 0)
    labels = lab[ys, xs]
    pts = _apart(warp(ys, xs) if warp else np.stack([xs, ys], axis=1).astype(np.float64), zones, ys, xs, lab.shape)
    for _ in range(iters):
        _, labels = cKDTree(_centroids(pts[:, 1], pts[:, 0], labels, n)).query(pts)
    out = np.full(lab.shape, -1, dtype=np.int64)
    out[ys, xs] = labels
    return out


def _merge_split(lab: np.ndarray, mean: float, s: float, warp=None, barriers=None, zones=None) -> np.ndarray:
    """Merge provinces much smaller than average into a neighbour; cut much bigger ones into
    roughly average-sized parts (k-means on their pixels)."""
    lab = merge_small(lab, int(mean * 0.6 * s), barriers=barriers, zones=zones)
    limit = mean * (1 + 3 * (1 - s))
    sizes = np.bincount(lab[lab >= 0])
    nxt = int(lab.max()) + 1
    for v in np.nonzero(sizes > limit)[0].tolist():
        ys, xs = np.nonzero(lab == v)
        k = max(2, int(round(sizes[v] / mean)))
        pts = warp(ys, xs) if warp else np.stack([xs, ys], axis=1).astype(np.float64)
        # Start from points spread along the province's long axis, then a few k-means steps.
        c = pts - pts.mean(axis=0)
        axis = np.linalg.svd(c, full_matrices=False)[2][0]
        order = np.argsort(c @ axis)
        seeds = pts[order[(np.arange(k) * 2 + 1) * len(order) // (2 * k)]]
        for _ in range(6):
            _, part = cKDTree(seeds).query(pts)
            cnt = np.maximum(np.bincount(part, minlength=k), 1)
            seeds = np.stack([np.bincount(part, pts[:, 0], k) / cnt, np.bincount(part, pts[:, 1], k) / cnt], axis=1)
        _, part = cKDTree(seeds).query(pts)
        lab[ys, xs] = np.where(part == 0, v, nxt + part - 1)
        nxt += k - 1
    return lab


def _eval_equalise(ctx, inputs, p):
    cells = inputs.get("cells")
    if cells is None:
        return {"cells": None}
    s = float(np.clip(p["strength"], 0, 1))
    region = ctx.region_mask()
    lab = split_fragments(quantize_ids(cells, region))
    if s <= 0 or lab.max() < 1:
        return {"cells": lab.astype(np.float64)}
    min_px = max(1, int(np.ceil(8 / ctx.pixel_area)))  # 8 map pixels, in samples
    # Bounds: nothing merges, grows or is rebuilt across a bound region's border or a drawn line.
    zones, lines = ctx.zones, ctx.lines
    barriers = line_barriers(lines) if lines else None
    sides = side_codes(barriers, zones) if (barriers or zones is not None) else None
    lab = merge_small(lab, min_px, barriers=barriers, zones=zones)  # slivers first, so they don't drag the median down
    if p.get("remove_small"):
        # Provinces too small to be worth growing merge into the neighbour they share the most
        # border with (an enclave into the province around it). This runs before the method,
        # so the merged shapes are evened out too instead of staying long and squished.
        if p.get("small_mode") == SMALL_MODES[0]:
            cutoff = float(p["small_px"]) / ctx.pixel_area
        else:
            sizes_now = np.bincount(lab[lab >= 0])
            cutoff = float(np.median(sizes_now[sizes_now > 0])) * float(p["small_fraction"]) if sizes_now.size else 0
        # Balanced: each joins its smallest neighbour, never making one above 1.5x the median,
        # so small provinces pair up instead of piling onto one neighbour (oversized provinces).
        sizes_now = np.bincount(lab[lab >= 0])
        cap = 1.5 * float(np.median(sizes_now[sizes_now > 0])) if sizes_now.size else 0
        lab = merge_small(lab, max(min_px, int(np.ceil(cutoff))), passes=12, barriers=barriers, zones=zones,
                          max_size=max(cap, 2 * min_px))
    sizes = np.bincount(lab[lab >= 0]).astype(np.float64)
    mean = sizes.mean()
    target = sizes ** (1 - s) * mean ** s
    target *= sizes.sum() / target.sum()  # same total area
    radius = float(np.sqrt(mean / np.pi))  # typical province radius, in samples
    wobble = float(p.get("wobble", 0.4))
    seed = int(p.get("seed", 0))
    warp = _organic_warp(ctx, lab.shape, radius, wobble, seed + 4242)
    method = p["method"]
    before = lab
    if method == "Border growth":
        lab = _border_growth(lab, target, ctx, wobble, seed + 4242, radius, sides)
    elif method == "Weighted Voronoi":
        lab = _weighted_voronoi(lab, target, 12, warp, zones)
    elif method == "Lloyd relaxation":
        lab = _lloyd(lab, max(1, int(round(s * 8))), warp, zones)
    else:
        lab = _merge_split(lab, mean, s, warp, barriers, zones)
    lab = _keep_in_bounds(lab, before, region, zones, lines)
    if p.get("remove_small"):
        # Provinces the method couldn't grow (often wedged between others) and that the balanced
        # merge left alone: merge the ones still well below the median, again without oversizing.
        lab = split_fragments(lab)
        sizes_now = np.bincount(lab[lab >= 0])
        med = float(np.median(sizes_now[sizes_now > 0])) if sizes_now.size else 0
        lab = merge_small(lab, max(min_px, int(np.ceil(0.4 * med))), passes=6, barriers=barriers, zones=zones,
                          max_size=max(1.8 * med, 2 * min_px))
    # Always hand on valid provinces, wherever this node sits in the graph.
    lab = merge_small(split_fragments(lab), min_px, passes=12, barriers=barriers, zones=zones)
    for _ in range(3):
        lab = merge_small(split_fragments(fix_x_crossings(lab, region, ctx.existing, max_iter=16, zones=zones)),
                          min_px, passes=12, barriers=barriers, zones=zones)
        top = int(lab.max()) + 1
        outside = ctx.existing.astype(np.int64) + top if ctx.existing is not None else np.full(lab.shape, -1, np.int64)
        if not len(x_crossings(np.where(region, lab, outside))):
            break
    return {"cells": lab.astype(np.float64)}


def _eval_output(ctx, inputs, p):
    return dict(inputs)


# ---- Ramp ----------------------------------------------------------------------

DEFAULT_STOPS = [[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]


def eval_ramp(t: np.ndarray, stops: list, constant: bool) -> np.ndarray:
    """Stops: [[pos, r, g, b], ...] -> (..., 3) values."""
    stops = sorted(stops, key=lambda s: s[0]) or DEFAULT_STOPS
    pos = np.array([s[0] for s in stops], dtype=np.float64)
    vals = np.array([s[1:4] for s in stops], dtype=np.float64)
    t = np.clip(t, 0, 1)
    if constant:
        idx = np.clip(np.searchsorted(pos, t, side="right") - 1, 0, len(pos) - 1)
        return vals[idx]
    return np.stack([np.interp(t, pos, vals[:, i]) for i in range(3)], axis=-1)


def _eval_ramp(ctx, inputs, p):
    value = inputs.get("value")
    t = np.zeros(ctx.shape) if value is None else np.broadcast_to(value, ctx.shape)
    lo, hi = float(p["in_min"]), float(p["in_max"])
    t = (t - lo) / (hi - lo) if hi != lo else t * 0
    out = eval_ramp(t, p["stops"], p["interpolation"] == "Constant")
    return {
        "value": out[..., 0] if p["mode"] == "Float" else out @ np.array([0.2126, 0.7152, 0.0722]),
        "color": out,
        "warp": (out[..., :2] * 2 - 1) * p["vector_scale"],
    }


# ---- Math ----------------------------------------------------------------------

def _ab(ctx, inputs, p):
    a = inputs.get("a")
    b = inputs.get("b")
    a = np.full(ctx.shape, float(p.get("a_value", 0.0))) if a is None else a
    b = np.full(ctx.shape, float(p.get("b_value", 0.0))) if b is None else b
    return a, b


def _safe_div(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(b) > 1e-9, a / np.where(b == 0, 1, b), 0.0)


BINARY_OPS = {
    "add": ("Add", lambda a, b: a + b, 0.0),
    "subtract": ("Subtract", lambda a, b: a - b, 0.0),
    "multiply": ("Multiply", lambda a, b: a * b, 1.0),
    "divide": ("Divide", _safe_div, 1.0),
    "power": ("Power", lambda a, b: np.power(np.abs(a), b) * np.sign(a), 2.0),
    "minimum": ("Minimum", np.minimum, 0.5),
    "maximum": ("Maximum", np.maximum, 0.5),
}

A_IN, B_IN, RESULT = SocketSpec("a", "A", F), SocketSpec("b", "B", F), SocketSpec("result", "Result", F)
A_VALUE = ParamSpec("a_value", "A (if unconnected)", "float", 0.0, -10.0, 10.0)


def _binary(type_id, label, op, b_default) -> NodeType:
    def evaluate(ctx, inputs, p):
        a, b = _ab(ctx, inputs, p)
        return {"result": op(a, b)}

    return NodeType(
        f"math_{type_id}", label, "Math", inputs=(A_IN, B_IN), outputs=(RESULT,),
        params=(A_VALUE, ParamSpec("b_value", "B (if unconnected)", "float", b_default, -10.0, 10.0)),
        evaluate=evaluate,
    )


def _eval_abs(ctx, inputs, p):
    a, _ = _ab(ctx, inputs, p)
    return {"result": np.abs(a)}


def _eval_clamp(ctx, inputs, p):
    a, _ = _ab(ctx, inputs, p)
    return {"result": np.clip(a, p["min"], p["max"])}


def _eval_map_range(ctx, inputs, p):
    a, _ = _ab(ctx, inputs, p)
    span = p["from_max"] - p["from_min"]
    t = (a - p["from_min"]) / span if span else a * 0
    if p["clamp"]:
        t = np.clip(t, 0, 1)
    return {"result": p["to_min"] + t * (p["to_max"] - p["to_min"])}


def _eval_vec_add(ctx, inputs, p):
    a, b = inputs.get("a"), inputs.get("b")
    zero = np.zeros(ctx.shape + (2,))
    return {"result": (zero if a is None else a) + (zero if b is None else b)}


def _eval_vec_scale(ctx, inputs, p):
    v = inputs.get("vector")
    f = inputs.get("factor")
    v = np.zeros(ctx.shape + (2,)) if v is None else v
    f = np.full(ctx.shape, float(p["factor_value"])) if f is None else f
    return {"result": v * f[..., None]}


# ---- Registry ------------------------------------------------------------------

_TYPES = [
    _noise_node("perlin", "Perlin Noise", lambda x, y, s, p: perlin(x, y, s)),
    _noise_node("fractal", "Fractal Noise", lambda x, y, s, p: fbm(x, y, s, *_fractal_args(p)), FRACTAL_PARAMS),
    _noise_node("ridged", "Ridged Noise", lambda x, y, s, p: ridged(x, y, s, *_fractal_args(p)), FRACTAL_PARAMS),
    _noise_node("billow", "Billow Noise", lambda x, y, s, p: billow(x, y, s, *_fractal_args(p)), FRACTAL_PARAMS),
    _noise_node("value_noise", "Value Noise", lambda x, y, s, p: value_noise(x, y, s)),
    _noise_node("white", "White Noise", _white),
    _noise_node("gradient", "Gradient", _gradient, (
        ParamSpec("angle", "Angle (deg)", "float", 0.0, 0.0, 360.0, "0 = left to right, 90 = top to bottom. Repeats every Scale pixels."),
        ParamSpec("offset", "Offset (px)", "float", 0.0, -100.0, 100.0),
    )),
    NodeType(
        "voronoi", "Voronoi", "Noise",
        inputs=(WARP_IN,) + tuple(SocketSpec(sp.name, sp.label, F) for sp in VORONOI_PARAMS),
        outputs=NOISE_OUTPUTS,
        params=VORONOI_PARAMS,
        evaluate=_eval_voronoi,
    ),
    NodeType(
        "match_density", "Match Density", "Provinces",
        inputs=(SocketSpec("cells", "Cell ID", IDS, is_ids=True),),
        outputs=(SocketSpec("cells", "Cell ID", IDS, is_ids=True),),
        params=(
            ParamSpec("reference", "Match", "enum", "State", choices=("State", "Whole map (mean)", "Whole map (median)"),
                      help="Whose mean pixels-per-province to copy."),
            ParamSpec("state", "Reference state", "state", 1, 1, 99999, "Use 'Pick on map' to choose it.", hard_max=99999),
            ParamSpec("iterations", "Iterations", "int", 4, 1, 8, "More = closer match, slower.", hard_max=16),
        ),
        evaluate=_eval_match_density,
        lazy_inputs=True,
    ),
    NodeType(
        "equalise_sizes", "Equalise Sizes", "Provinces",
        inputs=(SocketSpec("cells", "Cell ID", IDS, is_ids=True),),
        outputs=(SocketSpec("cells", "Cell ID", IDS, is_ids=True),),
        params=(
            ParamSpec("strength", "Strength", "float", 0.5, 0.0, 1.0, hard_max=1.0, help=
                      "0 = sizes unchanged, 1 = every province as close to the average size as possible."),
            ParamSpec("method", "Algorithm", "enum", "Border growth", choices=EQUALISE_METHODS,
                      help="Border growth: small provinces grow into big neighbours pixel by pixel, with "
                           "wandering, organic fronts; keeps most of the original shapes.\n"
                           "Weighted Voronoi: rebuilds provinces as cells with tuned sizes; very even.\n"
                           "Lloyd relaxation: moves province centres to their middles; rounder, more even cells.\n"
                           "Merge & split: merges tiny provinces into a neighbour and cuts huge ones up; keeps the rest."),
            ParamSpec("wobble", "Border wobble", "float", 0.4, 0.0, 1.0, hard_max=2.0, help=
                      "How irregular the new borders are (fraction of a province's radius). 0 gives the "
                      "straight edges and even fronts of plain geometry; 0.3-0.6 looks natural."),
            ParamSpec("seed", "Wobble seed", "seed", 0, 0, 99999, hard_max=99999),
            ParamSpec("remove_small", "Remove small provinces", "bool", True, section="Small provinces", help=
                      "First, merge provinces below a size into the neighbour they share the most border "
                      "with (an enclave joins the province around it); the algorithm then evens out the "
                      "merged shapes too."),
            ParamSpec("small_mode", "Cutoff", "enum", SMALL_MODES[1], choices=SMALL_MODES,
                      enabled_if=(("remove_small", True),), help=
                      "Fixed size: below a number of map pixels.\n"
                      "Fraction of median: below this fraction of the median pixels per province in the "
                      "selection (1 = everything below the median), so it adapts to the province size."),
            ParamSpec("small_px", "Min size (px)", "int", 100, 0, 1000, hard_max=100000,
                      enabled_if=(("remove_small", True), ("small_mode", SMALL_MODES[0])),
                      help="Provinces smaller than this many map pixels are merged away."),
            ParamSpec("small_fraction", "Fraction of median", "float", 1.0, 0.0, 1.0, hard_max=2.0,
                      enabled_if=(("remove_small", True), ("small_mode", SMALL_MODES[1])),
                      help="Provinces smaller than this times the median province size are merged away."),
        ),
        evaluate=_eval_equalise,
    ),
    NodeType(
        "make_contiguous", "Make Contiguous", "Provinces",
        inputs=(SocketSpec("cells", "Cell ID", IDS, is_ids=True),),
        outputs=(SocketSpec("cells", "Cell ID", IDS, is_ids=True),),
        params=(
            ParamSpec("min_size", "Min size (px)", "int", 12, 0, 100, help=
                      "Pieces smaller than this merge into the neighbour they share most border with. 0 = keep all."),
            ParamSpec("bridge_water", "Allow across water", "bool", True,
                      help="Pieces of one province separated only by a narrow strip of water stay one province."),
            ParamSpec("bridge_gap", "Max water gap (px)", "int", 6, 1, 16, "How wide a water gap can be bridged."),
            ParamSpec("fix_x_crossings", "Fix X-crossings", "bool", True,
                      help="Move single pixels so no four provinces meet at one point, including at the region's edge."),
        ),
        evaluate=_eval_contiguous,
    ),
    NodeType(
        "filter_thin", "Filter Thin Parts", "Provinces",
        inputs=(SocketSpec("cells", "Cell ID", IDS, is_ids=True),),
        outputs=(SocketSpec("cells", "Cell ID", IDS, is_ids=True),),
        params=(
            ParamSpec("min_width", "Min width (px)", "int", 2, 2, 4, hard_max=8, help=
                      "Every part of a province must fit a block this many pixels wide and high. HoI4 "
                      "needs 2: 1-pixel strips, lone pixels and diagonal-only joins break the map. "
                      "Thin pixels join the neighbouring province around them."),
            ParamSpec("allow_bumps", "Keep bumps up to (px)", "int", 2, 0, 4, hard_max=16, help=
                      "Leave runs of up to this many directly connected 1-pixel-wide pixels that stick "
                      "out of a province (small bumps and notches on a border) instead of evening them "
                      "out, so borders stay organic rather than flat. 0 = remove every thin pixel. "
                      "Map checks still list them as thin spots."),
            ParamSpec("min_size", "Min size (px)", "int", 8, 4, 100, hard_min=4, help=
                      "Provinces left smaller than this afterwards merge into a neighbour."),
            ParamSpec("fix_x_crossings", "Fix X-crossings", "bool", True, help=
                      "Also remove X-crossings (four provinces at one point), e.g. ones an earlier "
                      "post-process node created, and re-check thinness after each fix."),
            ParamSpec("skip_in_preview", "Skip in live preview", "bool", True, help=
                      "Bypass this node while previewing (preview and thumbnails), so big areas update "
                      "faster. It still runs when you Generate/Regenerate provinces."),
        ),
        evaluate=_eval_filter_thin,
    ),
    NodeType(
        "ramp", "Ramp", "Utility",
        inputs=(SocketSpec("value", "Value", F),),
        outputs=(SocketSpec("value", "Value", F), SocketSpec("color", "Color", C), SocketSpec("warp", "Vector", V)),
        params=(
            ParamSpec("mode", "Mode", "enum", "Float", choices=("Float", "Color")),
            ParamSpec("interpolation", "Interpolation", "enum", "Linear", choices=("Linear", "Constant")),
            ParamSpec("stops", "Ramp", "ramp", DEFAULT_STOPS),
            ParamSpec("in_min", "Input min", "float", 0.0, -2.0, 2.0),
            ParamSpec("in_max", "Input max", "float", 1.0, -2.0, 2.0),
            ParamSpec("vector_scale", "Vector scale (px)", "float", 20.0, 0.0, 50.0,
                      "Vector output = (red, green) mapped to -1..1, times this."),
        ),
        evaluate=_eval_ramp,
    ),
    *[_binary(k, label, op, bd) for k, (label, op, bd) in BINARY_OPS.items()],
    NodeType("math_absolute", "Absolute", "Math", inputs=(A_IN,), outputs=(RESULT,), params=(A_VALUE,), evaluate=_eval_abs),
    NodeType(
        "math_clamp", "Clamp", "Math", inputs=(A_IN,), outputs=(RESULT,),
        params=(A_VALUE, ParamSpec("min", "Min", "float", 0.0, -2.0, 2.0), ParamSpec("max", "Max", "float", 1.0, -2.0, 2.0)),
        evaluate=_eval_clamp,
    ),
    NodeType(
        "math_map_range", "Map Range", "Math", inputs=(A_IN,), outputs=(RESULT,),
        params=(
            A_VALUE,
            ParamSpec("from_min", "From min", "float", 0.0, -2.0, 2.0),
            ParamSpec("from_max", "From max", "float", 1.0, -2.0, 2.0),
            ParamSpec("to_min", "To min", "float", 0.0, -2.0, 2.0),
            ParamSpec("to_max", "To max", "float", 1.0, -2.0, 2.0),
            ParamSpec("clamp", "Clamp", "bool", True),
        ),
        evaluate=_eval_map_range,
    ),
    NodeType(
        "vector_add", "Vector Add", "Math",
        inputs=(SocketSpec("a", "A", V), SocketSpec("b", "B", V)), outputs=(SocketSpec("result", "Result", V),),
        evaluate=_eval_vec_add,
    ),
    NodeType(
        "vector_scale", "Vector Scale", "Math",
        inputs=(SocketSpec("vector", "Vector", V), SocketSpec("factor", "Factor", F)),
        outputs=(SocketSpec("result", "Result", V),),
        params=(ParamSpec("factor_value", "Factor (if unconnected)", "float", 1.0, -10.0, 10.0),),
        evaluate=_eval_vec_scale,
    ),
    NodeType(
        "province_preview", "Province Preview", "Provinces",
        inputs=(SocketSpec("cells", "Cell ID", IDS, is_ids=True),),
        evaluate=_eval_output,
        is_viewer=True,
    ),
    NodeType(
        "province_output", "Province Output", "Output",
        inputs=(SocketSpec("cells", "Cell ID", IDS, is_ids=True),),
        evaluate=_eval_output,
        is_output=True,
    ),
    NodeType(
        "state_split_output", "State Split Output", "Output",
        # The FLOAT inputs override the settings per state (e.g. from a State Wrangle); <= 0 = use the setting.
        inputs=(SocketSpec("cells", "Cell ID", IDS, is_ids=True),
                SocketSpec("min_provinces", "Min provinces", F), SocketSpec("max_states", "Max states", F),
                SocketSpec("weight", "Weight", F)),
        params=(
            ParamSpec("min_provinces", "Min provinces per state", "int", 3, 1, 20, hard_max=1000, help=
                      "New states with fewer provinces merge into the neighbouring new state they touch most."),
            ParamSpec("max_states", "Max new states per state", "int", 0, 0, 20, hard_max=1000, help=
                      "0 = no limit. Otherwise the smallest new states merge into neighbours until each "
                      "original state is cut into at most this many."),
            ParamSpec("manpower_share", "Manpower", "enum", "By area", choices=STATE_SHARE_MODES,
                      section="Manpower and buildings", help=
                      "How a split state's manpower is shared between its new states. By area / provinces: "
                      "in proportion to their size. Equally: the same for each. By Weight input: in proportion "
                      "to the sum of the Weight input over each new state (e.g. a population or city-density "
                      "field). All to main state: the new state that keeps the original ID (the biggest) gets "
                      "everything."),
            ParamSpec("buildings_share", "State buildings", "enum", "By area", choices=STATE_SHARE_MODES, help=
                      "How state buildings (factories, dockyards, air bases...) are shared, with the same choices "
                      "as Manpower. Province buildings (naval bases, bunkers...) and victory points always stay "
                      "with their provinces."),
            ParamSpec("main_bonus", "Main state bonus %", "int", 0, 0, 100, hard_max=100, help=
                      "Extra share for the new state that keeps the original ID, taken off the top before the "
                      "rest is shared. 0 = none; 50 = it gets half plus its normal share of the other half."),
            ParamSpec("keep_infrastructure", "Copy infrastructure level", "bool", True, help=
                      "Infrastructure is a level of the whole state, not a count: when on, every new state keeps "
                      "the original level instead of a share of it."),
        ),
        evaluate=_eval_output,
        is_output=True,
    ),
]
# ---- Pre-process -----------------------------------------------------------------

def _eval_selection(ctx, inputs, p):
    # The target itself is read by the workspace (Graph.pinned_target); the output only
    # carries the link. A 1-element array keeps the "every output has a value" check happy.
    return {"selection": np.zeros(1)}


SELECTION_MODES = ("State", "Country")


def selection_keys(params: dict) -> tuple[str, list]:
    """(mode, keys) of a Selection node; also reads the first version's [kind, key] format."""
    target = list(params.get("target") or [])
    mode = params.get("mode", "State")
    if len(target) == 2 and target[0] in ("state", "country"):
        return ("Country" if target[0] == "country" else "State"), [target[1]]
    return mode, target


SELECTION_NODE = NodeType(
    "selection", "Selection", "Pre-process",
    inputs=(),
    outputs=(SocketSpec("selection", "Selection", SocketType.SELECTION),),
    params=(
        ParamSpec("mode", "Select", "enum", "State", choices=SELECTION_MODES, help=
                  "Whether map clicks pick states or countries (whatever the map view is). "
                  "Changing it clears the list."),
        ParamSpec("target", "Selected", "target", [], help=
                  "The states or countries this graph edits. While this node is selected in the graph, "
                  "click the map to add a state/country, click it again to remove it. "
                  "Connect this node to any node's Pre-process input (the small socket on its header) to pin "
                  "the selection: then switching map views or clicking elsewhere doesn't change what you're "
                  "editing. Several states: Regenerate fills them all; Split splits each of them."),
    ),
    evaluate=_eval_selection,
)
PRE_IN = SocketSpec(PRE, "Pre-process", SocketType.SELECTION)
from ..wrangle.nodes import WRANGLE_TYPES  # noqa: E402 - the wrangles build on this module's types
from ..bounds import BOUND_MODES, line_regions  # noqa: E402


def _eval_bounds(ctx, inputs, p):
    # The work happens in Graph._run: every node after this one has its Cell IDs split along the bounds.
    return {"selection": np.zeros(1)}


def _eval_draw_bounds(ctx, inputs, p):
    return {"bounds": line_regions(p.get("lines") or [], *ctx.map_xy, ctx.region)}


BOUNDS_NODE = NodeType(
    "bounds", "Bounds", "Pre-process",
    inputs=(SocketSpec("bounds", "Bounds", F, is_ids=True),),
    outputs=(SocketSpec("selection", "Pre-process", SocketType.SELECTION),),
    params=(
        ParamSpec("mode", "Bounds", "enum", "By state", choices=BOUND_MODES, help=
                  "Connect this node to a node's Pre-process input (the socket on its header): that node and "
                  "everything after it keep their cells inside these bounds, never spilling over. "
                  "By input: each distinct value of the Bounds input (e.g. a Draw Bounds node) is one region. "
                  "A Selection node can feed this node's own Pre-process input to also pin the selection."),
    ),
    evaluate=_eval_bounds,
)

DRAW_BOUNDS_NODE = NodeType(
    "draw_bounds", "Draw Bounds", "Pre-process",
    outputs=(SocketSpec("bounds", "Bounds", F, is_ids=True),),
    params=(
        ParamSpec("lines", "Cut lines", "lines", [], help=
                  "While this node is selected, draw on the map: click to place points of a line, drag to "
                  "draw freehand, drag a point to move it, Ctrl+click a point to delete it, double-click "
                  "to end the line. Every line is a barrier, even one that doesn't reach the edge: no "
                  "province ends up on both sides of it. Right/middle drag pans."),
        ParamSpec("snap_rivers", "Snap to rivers", "bool", True, help=
                  "Points snap to the nearest river pixel (rivers.bmp), and a line between two river points "
                  "follows the river."),
        ParamSpec("snap_distance", "Snap distance (px)", "float", 10.0, 1.0, 60.0, hard_min=0.0, hard_max=500.0,
                  enabled_if=(("snap_rivers", True),)),
    ),
    evaluate=_eval_draw_bounds,
)

_TYPES = _TYPES + [BOUNDS_NODE, DRAW_BOUNDS_NODE]

_TYPES = _TYPES + WRANGLE_TYPES
_TYPES = _TYPES + TERRAIN_NODE_TYPES
_TYPES = [SELECTION_NODE] + [dataclasses.replace(t, inputs=t.inputs + (PRE_IN,)) for t in _TYPES]

NODE_TYPES: dict[str, NodeType] = {t.type_id: t for t in _TYPES}

# Old socket names, so presets saved by earlier versions still load.
SOCKET_ALIASES = {
    ("perlin", "vector"): "warp",
    ("fractal", "vector"): "warp",
    ("voronoi", "distance"): "value",
}
