"""Nodes for the Generate tab's procedural heightmap and colour graphs: outputs, map layers,
masks, blur, slope, terraces and erosion. Grid nodes (blur, slope, erosion) work on the 2D grid
the graph is evaluated on; distances are given in map pixels so previews at lower resolution
look the same, just blurrier."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .types import EvalContext, NodeType, ParamSpec, SocketSpec, SocketType

F, V, C = SocketType.FLOAT, SocketType.VECTOR, SocketType.COLOR


def _spacing(ctx: EvalContext) -> float:
    """Map pixels between neighbouring samples."""
    return float(np.sqrt(max(ctx.pixel_area, 1e-9)))


def _value(inputs: dict, name: str, ctx: EvalContext, default: float = 0.0) -> np.ndarray:
    v = inputs.get(name)
    return np.full(ctx.shape, default, dtype=np.float64) if v is None else np.broadcast_to(v, ctx.shape).astype(np.float64)


def _param(inputs: dict, p: dict, name: str):
    v = inputs.get(name)
    return p[name] if v is None else v


def _grid_only(ctx: EvalContext, label: str) -> None:
    if len(ctx.shape) != 2:
        raise ValueError(f"{label} needs a 2D map grid.")


def _map_size(ctx: EvalContext) -> tuple[float, float]:
    size = ctx.store.get("map_size")
    if size:
        return float(size[0]), float(size[1])
    return float(np.max(ctx.x)) + 0.5, float(np.max(ctx.y)) + 0.5


# ---- Outputs ----------------------------------------------------------------------------

def _eval_height_out(ctx, inputs, p):
    return {"height": inputs.get("height")}


HEIGHTMAP_OUTPUT = NodeType(
    "heightmap_output", "Heightmap Output", "Output",
    inputs=(SocketSpec("height", "Height", F),),
    evaluate=_eval_height_out,
    is_output=True,
)

COLOUR_KEYS = (("deep_sea", "Deep sea", "#1b3550"), ("shallow_sea", "Shallow sea", "#3c6e8f"),
               ("lakes", "Lakes", "#4b7fa3"), ("plains", "Plains", "#8fa65a"), ("forest", "Forest", "#3f6b35"),
               ("hills", "Hills", "#9b8f5c"), ("mountain", "Mountain", "#7d7468"), ("desert", "Desert", "#d8c08a"),
               ("marsh", "Marsh", "#5f7a58"), ("jungle", "Jungle", "#2f5e2a"), ("urban", "Urban", "#9a8f86"),
               ("snow", "Snow", "#eef2f5"))
COLOUR_FLOATS = (
    ParamSpec("hillshade", "Hill shading", "float", 0.55, 0.0, 1.5, "Light and shadow on slopes.", section="Shading"),
    ParamSpec("light_angle", "Light from (deg)", "float", 315.0, 0.0, 360.0, "0 = north, 90 = east. Uses the average if connected."),
    ParamSpec("moisture_tint", "Moisture tint", "float", 0.25, 0.0, 1.0, "Wetter land greener, drier land browner."),
    ParamSpec("snow_temp", "Snow below (C)", "float", -6.0, -30.0, 10.0, "Yearly mean temperature below which land is snowy."),
    ParamSpec("blend", "Blend (px)", "float", 2.0, 0.0, 10.0, "Soften borders between terrain colours. Uses the average if connected."),
)


def hex_rgb(c: str) -> np.ndarray:
    c = str(c).lstrip("#")
    try:
        return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)
    except (ValueError, IndexError):
        return np.array([255.0, 0.0, 255.0])


def _eval_colour_out(ctx, inputs, p):
    """Every colour and setting, per pixel: connected inputs win, otherwise the parameter."""
    out = {}
    for key, _, _ in COLOUR_KEYS:
        v = inputs.get(key)
        out[key] = hex_rgb(p[key]) / 255.0 if v is None else np.clip(v, 0, 1)
    for spec in COLOUR_FLOATS:
        v = inputs.get(spec.name)
        out[spec.name] = float(p[spec.name]) if v is None else v
    return out


COLOUR_OUTPUT = NodeType(
    "colour_output", "Colour Output", "Output",
    inputs=tuple(SocketSpec(k, label, C) for k, label, _ in COLOUR_KEYS)
    + tuple(SocketSpec(s.name, s.label, F) for s in COLOUR_FLOATS),
    params=tuple(ParamSpec(k, label, "color", default, section="Colours" if i == 0 else "")
                 for i, (k, label, default) in enumerate(COLOUR_KEYS)) + COLOUR_FLOATS,
    evaluate=_eval_colour_out,
    is_output=True,
)


# ---- Map layers (colour graph only) -------------------------------------------------------

LAYER_OUTPUTS = (
    SocketSpec("height", "Height", F), SocketSpec("land", "Land", F), SocketSpec("depth", "Sea depth", F),
    SocketSpec("coast", "Coast distance", F), SocketSpec("temperature", "Temperature", F),
    SocketSpec("moisture", "Moisture", F), SocketSpec("latitude", "Latitude", F), SocketSpec("slope", "Slope", F),
)


def _fields(ctx: EvalContext, label: str) -> dict:
    f = ctx.store.get("fields")
    if not f:
        raise ValueError(f"{label} only works in the Colour graph (the map layers don't exist yet "
                         "while the heightmap is being made).")
    return f


def _eval_map_layers(ctx, inputs, p):
    f = _fields(ctx, "Map Layers")
    h = np.broadcast_to(f["height"], ctx.shape).astype(np.float64)
    land = (h >= 0.5).astype(np.float64)
    reach = max(1.0, float(p["coast_reach"]))
    coast = f.get("coast_distance")
    coast = np.zeros(ctx.shape) if coast is None else np.clip(coast / reach, 0, 1)
    gy, gx = np.gradient(h) if len(ctx.shape) == 2 and min(ctx.shape) > 1 else (np.zeros(ctx.shape),) * 2
    slope = np.sqrt(gx * gx + gy * gy) / _spacing(ctx) * 100
    return {
        "height": h, "land": land, "depth": np.clip((0.5 - h) * 2, 0, 1), "coast": coast,
        "temperature": f["temperature"].astype(np.float64), "moisture": f["moisture"].astype(np.float64),
        "latitude": f["latitude"].astype(np.float64), "slope": np.clip(slope, 0, 1),
    }


MAP_LAYERS = NodeType(
    "map_layers", "Map Layers", "Generator",
    outputs=LAYER_OUTPUTS,
    params=(ParamSpec("coast_reach", "Coast distance range (px)", "float", 60.0, 1.0, 400.0,
                      "Coast distance output goes from 0 at the coast to 1 this far away."),),
    evaluate=_eval_map_layers,
)

def sample_imported(gray: np.ndarray, x: np.ndarray, y: np.ndarray, W: float, H: float) -> np.ndarray:
    """Bilinear sample of an imported 8-bit heightmap (any size) at map pixel-centre coordinates
    (x = 0.5 is the middle of the first column), 0..1."""
    gh, gw = gray.shape
    fx = np.clip(np.asarray(x, dtype=np.float64) * gw / W - 0.5, 0, gw - 1)
    fy = np.clip(np.asarray(y, dtype=np.float64) * gh / H - 0.5, 0, gh - 1)
    x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, gw - 1), np.minimum(y0 + 1, gh - 1)
    tx, ty = fx - x0, fy - y0
    g = gray.astype(np.float32)
    top = g[y0, x0] * (1 - tx) + g[y0, x1] * tx
    bottom = g[y1, x0] * (1 - tx) + g[y1, x1] * tx
    return (top * (1 - ty) + bottom * ty) / 255.0


def _eval_imported(ctx, inputs, p):
    from ..generate.fields import imported_height  # local import: generate imports nodes
    imp = imported_height()
    if imp is None:
        raise ValueError("Imported Heightmap: no heightmap imported yet (Height step, Imported tab).")
    gray = imp[1]
    W, H = _map_size(ctx)
    h = sample_imported(gray, ctx.x, ctx.y, W, H)
    sea = 94.5 / 255
    return {"height": h, "land": (h >= sea).astype(np.float64)}


IMPORTED_HEIGHT = NodeType(
    "imported_height", "Imported Heightmap", "Generator",
    outputs=(SocketSpec("height", "Height", F), SocketSpec("land", "Land (HoI4 sea level)", F)),
    evaluate=_eval_imported,
)  # The heightmap imported in the Height step (0..1; HoI4's sea level is about 0.37), to add
#    noise, erosion or masks on top of an existing map.


TERRAIN_NAMES = ("plains", "forest", "hills", "mountain", "desert", "marsh", "jungle", "ocean", "lakes")


def _eval_terrain_mask(ctx, inputs, p):
    f = _fields(ctx, "Terrain Mask")
    from ..generate.settings import T  # local import: generate imports nodes
    ter = f["terrain"]
    mask = (ter == T[p["terrain"]]).astype(np.float64)
    if p["soften"] > 0:
        mask = ndimage.gaussian_filter(mask, p["soften"] / _spacing(ctx))
    return {"mask": mask}


TERRAIN_MASK = NodeType(
    "terrain_mask", "Terrain Mask", "Generator",
    outputs=(SocketSpec("mask", "Mask", F),),
    params=(ParamSpec("terrain", "Terrain", "enum", "forest", choices=TERRAIN_NAMES),
            ParamSpec("soften", "Soften (px)", "float", 0.0, 0.0, 20.0)),
    evaluate=_eval_terrain_mask,
)


# ---- Shapes and masks ------------------------------------------------------------------------

SHAPES = ("Circle", "Ellipse", "Distance to edges", "Top and bottom", "Left and right")


def _eval_shape(ctx, inputs, p):
    W, H = _map_size(ctx)
    x, y = ctx.x, ctx.y
    warp = inputs.get("warp")
    if warp is not None:
        x, y = x + warp[..., 0], y + warp[..., 1]
    cx, cy = float(p["center_x"]) * W, float(p["center_y"]) * H
    r = max(1e-6, float(p["radius"]))
    shape = p["shape"]
    if shape == "Circle":
        d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) / (r * min(W, H) / 2)
    elif shape == "Ellipse":
        d = np.sqrt(((x - cx) / (r * W / 2)) ** 2 + ((y - cy) / (r * H / 2)) ** 2)
    elif shape == "Distance to edges":
        e = np.minimum(np.minimum(x, W - x) / W, np.minimum(y, H - y) / H) * 2
        d = 1 - e / r
    elif shape == "Top and bottom":
        d = 1 - np.minimum(y, H - y) / H * 2 / r
    else:
        d = 1 - np.minimum(x, W - x) / W * 2 / r
    fall = max(1e-6, float(p["falloff"]))
    t = np.clip((1 - d) / fall, 0, 1)
    v = t * t * (3 - 2 * t)
    return {"value": 1 - v if p["invert"] else v}


SHAPE = NodeType(
    "shape", "Shape", "Terrain",
    inputs=(SocketSpec("warp", "Warp", V),),
    outputs=(SocketSpec("value", "Value", F),),
    params=(
        ParamSpec("shape", "Shape", "enum", "Ellipse", choices=SHAPES, help=
                  "Circle/Ellipse: 1 in the middle fading to 0 at the radius.\n"
                  "Distance to edges / Top and bottom / Left and right: 1 inside, fading to 0 at the map edges."),
        ParamSpec("center_x", "Centre X", "float", 0.5, 0.0, 1.0, "Share of the map width."),
        ParamSpec("center_y", "Centre Y", "float", 0.5, 0.0, 1.0, "Share of the map height."),
        ParamSpec("radius", "Radius / margin", "float", 0.8, 0.05, 1.5),
        ParamSpec("falloff", "Falloff", "float", 0.5, 0.01, 1.0, "How soft the edge is."),
        ParamSpec("invert", "Invert", "bool", False),
    ),
    evaluate=_eval_shape,
)


def _eval_range_mask(ctx, inputs, p):
    v = _value(inputs, "value", ctx)
    lo, hi, soft = _param(inputs, p, "min"), _param(inputs, p, "max"), max(1e-6, float(p["softness"]))
    a = np.clip((v - (lo - soft)) / soft, 0, 1)
    b = np.clip(((hi + soft) - v) / soft, 0, 1)
    m = np.minimum(a, b)
    m = m * m * (3 - 2 * m)
    return {"mask": 1 - m if p["invert"] else m}


RANGE_MASK = NodeType(
    "range_mask", "Range Mask", "Terrain",
    inputs=(SocketSpec("value", "Value", F), SocketSpec("min", "Min", F), SocketSpec("max", "Max", F)),
    outputs=(SocketSpec("mask", "Mask", F),),
    params=(
        ParamSpec("min", "Min", "float", 0.5, -1.0, 2.0),
        ParamSpec("max", "Max", "float", 1.0, -1.0, 2.0),
        ParamSpec("softness", "Softness", "float", 0.05, 0.0, 0.5, "How gradually the mask fades out past min/max."),
        ParamSpec("invert", "Invert", "bool", False),
    ),
    evaluate=_eval_range_mask,
)


# ---- Grid filters ----------------------------------------------------------------------------

def _eval_blur(ctx, inputs, p):
    _grid_only(ctx, "Blur")
    v = _value(inputs, "value", ctx)
    sigma = float(p["radius"]) / _spacing(ctx)
    return {"value": ndimage.gaussian_filter(v, sigma, mode="nearest") if sigma > 0.05 else v}


BLUR = NodeType(
    "blur", "Blur", "Terrain",
    inputs=(SocketSpec("value", "Value", F),),
    outputs=(SocketSpec("value", "Value", F),),
    params=(ParamSpec("radius", "Radius (px)", "float", 4.0, 0.0, 50.0, hard_min=0.0),),
    evaluate=_eval_blur,
)


def _eval_slope(ctx, inputs, p):
    _grid_only(ctx, "Slope")
    v = _value(inputs, "value", ctx)
    gy, gx = np.gradient(v)
    s = np.sqrt(gx * gx + gy * gy) / _spacing(ctx) * float(p["scale"])
    return {"slope": np.clip(s, 0, 1) if p["clamp"] else s}


SLOPE = NodeType(
    "slope", "Slope", "Terrain",
    inputs=(SocketSpec("value", "Value", F),),
    outputs=(SocketSpec("slope", "Slope", F),),
    params=(ParamSpec("scale", "Scale", "float", 100.0, 1.0, 1000.0, "Multiplier: steeper than 1/scale per pixel reads as 1."),
            ParamSpec("clamp", "Clamp to 0..1", "bool", True)),
    evaluate=_eval_slope,
)


def _eval_terrace(ctx, inputs, p):
    v = _value(inputs, "value", ctx)
    n = max(1, int(p["steps"]))
    s = v * n
    base = np.floor(s)
    frac = s - base
    k = float(p["sharpness"])
    shaped = frac ** (1 + k * 8)
    return {"value": (base + shaped) / n}


TERRACE = NodeType(
    "terrace", "Terrace", "Terrain",
    inputs=(SocketSpec("value", "Value", F),),
    outputs=(SocketSpec("value", "Value", F),),
    params=(ParamSpec("steps", "Steps", "int", 8, 1, 32), ParamSpec("sharpness", "Sharpness", "float", 0.5, 0.0, 1.0)),
    evaluate=_eval_terrace,
)


def _eval_mix(ctx, inputs, p):
    a = _value(inputs, "a", ctx, float(p["a_value"]))
    b = _value(inputs, "b", ctx, float(p["b_value"]))
    t = _value(inputs, "factor", ctx, float(p["factor_value"]))
    return {"result": a + (b - a) * t}


MIX = NodeType(
    "mix", "Mix", "Math",
    inputs=(SocketSpec("a", "A", F), SocketSpec("b", "B", F), SocketSpec("factor", "Factor", F)),
    outputs=(SocketSpec("result", "Result", F),),
    params=(ParamSpec("a_value", "A (if unconnected)", "float", 0.0, -2.0, 2.0),
            ParamSpec("b_value", "B (if unconnected)", "float", 1.0, -2.0, 2.0),
            ParamSpec("factor_value", "Factor (if unconnected)", "float", 0.5, 0.0, 1.0)),
    evaluate=_eval_mix,
)


def _eval_mix_colour(ctx, inputs, p):
    a = inputs.get("a")
    b = inputs.get("b")
    a = hex_rgb(p["a_color"]) / 255 if a is None else a
    b = hex_rgb(p["b_color"]) / 255 if b is None else b
    t = _value(inputs, "factor", ctx, float(p["factor_value"]))[..., None]
    return {"color": np.broadcast_to(a, ctx.shape + (3,)) * (1 - t) + np.broadcast_to(b, ctx.shape + (3,)) * t}


MIX_COLOUR = NodeType(
    "mix_colour", "Mix Colour", "Math",
    inputs=(SocketSpec("a", "A", C), SocketSpec("b", "B", C), SocketSpec("factor", "Factor", F)),
    outputs=(SocketSpec("color", "Color", C),),
    params=(ParamSpec("a_color", "A (if unconnected)", "color", "#4f7a3a"),
            ParamSpec("b_color", "B (if unconnected)", "color", "#c9b27a"),
            ParamSpec("factor_value", "Factor (if unconnected)", "float", 0.5, 0.0, 1.0)),
    evaluate=_eval_mix_colour,
)


def _eval_invert(ctx, inputs, p):
    return {"result": 1.0 - _value(inputs, "value", ctx)}


INVERT = NodeType(
    "invert", "Invert", "Math",
    inputs=(SocketSpec("value", "Value", F),),
    outputs=(SocketSpec("result", "Result", F),),
    evaluate=_eval_invert,
)


# ---- Erosion ----------------------------------------------------------------------------------

def _neighbours(h: np.ndarray):
    """(dy, dx, neighbour heights) for the 4 neighbours; outside the grid counts as equal height."""
    out = []
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        nb = np.copy(h)
        ys = slice(max(dy, 0), h.shape[0] + min(dy, 0))
        yd = slice(max(-dy, 0), h.shape[0] + min(-dy, 0))
        xs = slice(max(dx, 0), h.shape[1] + min(dx, 0))
        xd = slice(max(-dx, 0), h.shape[1] + min(-dx, 0))
        nb[yd, xd] = h[ys, xs]
        out.append((dy, dx, nb))
    return out


def thermal_erosion(h: np.ndarray, iterations: int, talus: float, rate: float = 0.5, check=None) -> np.ndarray:
    """Material slides from slopes steeper than `talus` (height per sample) to lower neighbours."""
    h = h.copy()
    for i in range(iterations):
        if check is not None and i % 8 == 0:
            check()
        moves = []
        total = np.zeros_like(h)
        for dy, dx, nb in _neighbours(h):
            excess = np.maximum(h - nb - talus, 0)
            moves.append((dy, dx, excess))
            total += excess
        scale = np.where(total > 0, rate * 0.25, 0)
        for dy, dx, excess in moves:
            amount = excess * scale
            h -= amount
            # The neighbour at (y + dy, x + dx) receives it.
            ys = slice(max(-dy, 0), h.shape[0] + min(-dy, 0))
            yd = slice(max(dy, 0), h.shape[0] + min(dy, 0))
            xs = slice(max(-dx, 0), h.shape[1] + min(-dx, 0))
            xd = slice(max(dx, 0), h.shape[1] + min(dx, 0))
            h[yd, xd] += amount[ys, xs]
    return h


def flow_accumulation(h: np.ndarray, steps: int, check=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Water routed to each cell's lowest neighbour for `steps` steps: (flow, receiver index, drop)."""
    hh, ww = h.shape
    idx = np.arange(h.size).reshape(h.shape)
    best = h.copy()
    recv = idx.copy()
    for dy, dx, nb in _neighbours(h):
        lower = nb < best
        best = np.where(lower, nb, best)
        shifted = np.roll(np.roll(idx, -dy, axis=0), -dx, axis=1)
        recv = np.where(lower, shifted, recv)
    recv = recv.ravel()
    drop = (h - best).ravel()
    acc = np.ones(h.size)
    for i in range(steps):
        if check is not None and i % 16 == 0:
            check()
        moving = recv != np.arange(h.size)
        acc = 1 + np.bincount(recv[moving], weights=acc[moving], minlength=h.size)
    return acc.reshape(h.shape), recv, drop.reshape(h.shape)


def hydraulic_erosion(h: np.ndarray, flow_steps: int, strength: float, rounds: int = 3, check=None) -> np.ndarray:
    """Carves valleys where a lot of water flows (stream-power style approximation), then lets a
    little of the removed material settle into the lowlands."""
    h = h.copy()
    span = float(h.max() - h.min()) or 1.0
    rng = np.random.default_rng(12345)
    for _ in range(max(1, rounds)):
        # A little jitter so water on even slopes doesn't run in perfectly straight parallel lines.
        jitter = ndimage.gaussian_filter(rng.random(h.shape), 1.5) * span * 0.004
        acc, recv, drop = flow_accumulation(h + jitter, flow_steps, check)
        power = np.sqrt(acc / max(flow_steps, 1))
        cut = np.minimum(strength * 0.02 * span * power * np.minimum(drop / (span * 0.01 + 1e-12), 1.0), drop * 0.9)
        cut = ndimage.gaussian_filter(np.maximum(cut, 0), 0.8)
        h -= cut
        h += ndimage.gaussian_filter(cut, 2.0) * 0.3  # deposition: a bit settles nearby
    return h


EROSION_MODES = ("Thermal", "Hydraulic", "Both")


def _eval_erosion(ctx, inputs, p):
    _grid_only(ctx, "Erosion")
    h = _value(inputs, "height", ctx)
    sp = _spacing(ctx)
    mode = p["mode"]
    # Erosion works on samples at least 2 map pixels apart (8x faster at full size; valleys are
    # wider than that anyway): the change it makes is scaled back up to the full grid.
    f = max(1, int(round(2.0 / sp))) if min(h.shape) > 64 else 1
    if min(h.shape) > 64:  # and at most about a million samples (big maps at full size)
        f = max(f, int(np.ceil(np.sqrt(h.size / 1.0e6))))
    work = ndimage.zoom(h, 1 / f, order=1) if f > 1 else h
    wsp = sp * f
    out = work
    if mode in ("Hydraulic", "Both"):
        steps = int(np.clip(float(p["flow_length"]) / wsp, 2, 400))
        out = hydraulic_erosion(out, steps, float(p["strength"]), int(p["rounds"]), ctx.check)
    if mode in ("Thermal", "Both"):
        out = thermal_erosion(out, int(p["thermal_iterations"]), float(p["talus"]) * wsp, 0.5, ctx.check)
    if f > 1:
        delta = out - work
        zoom = (h.shape[0] / delta.shape[0], h.shape[1] / delta.shape[1])
        delta = ndimage.zoom(delta, zoom, order=1)[: h.shape[0], : h.shape[1]]
        pad = ((0, h.shape[0] - delta.shape[0]), (0, h.shape[1] - delta.shape[1]))
        out = h + np.pad(delta, pad, mode="edge")
    return {"height": out}


EROSION = NodeType(
    "erosion", "Erosion", "Terrain",
    inputs=(SocketSpec("height", "Height", F),),
    outputs=(SocketSpec("height", "Height", F),),
    params=(
        ParamSpec("mode", "Type", "enum", "Both", choices=EROSION_MODES, help=
                  "Hydraulic: water carves valleys and river beds where a lot of it flows together.\n"
                  "Thermal: steep slopes crumble until they are no steeper than the talus angle."),
        ParamSpec("strength", "Hydraulic strength", "float", 0.5, 0.0, 2.0),
        ParamSpec("flow_length", "Flow length (px)", "float", 120.0, 10.0, 600.0,
                  "How far water is followed downhill. Longer = bigger river valleys (slower)."),
        ParamSpec("rounds", "Hydraulic rounds", "int", 3, 1, 10),
        ParamSpec("talus", "Talus (height per px)", "float", 0.004, 0.0, 0.05,
                  "Slopes steeper than this crumble (thermal)."),
        ParamSpec("thermal_iterations", "Thermal iterations", "int", 20, 0, 200),
    ),
    evaluate=_eval_erosion,
)


TERRAIN_NODE_TYPES = [HEIGHTMAP_OUTPUT, COLOUR_OUTPUT, MAP_LAYERS, IMPORTED_HEIGHT, TERRAIN_MASK, SHAPE, RANGE_MASK, BLUR, SLOPE,
                      TERRACE, EROSION, MIX, MIX_COLOUR, INVERT]
GENERATOR_ONLY = {"heightmap_output", "colour_output", "map_layers", "terrain_mask", "imported_height"}
