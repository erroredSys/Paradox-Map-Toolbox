"""Per-pixel layers of a generated map: height, weather (temperature and moisture), terrain,
colour and province density. Pure numpy/scipy, so it runs in a worker thread and can be tested
without Qt.

Every layer is computed on a Grid: the full map, or every 2nd/4th pixel for fast previews.
Noise is evaluated in full-map pixel coordinates, so a preview shows the same map as the
full-size result, just blurrier.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..nodes.noise import hash_u32
from ..nodes.parallel import by_rows
from ..nodes.resample import upsample as _resample
from .settings import T, TERRAINS, GeneratorSettings


@dataclass
class Grid:
    width: int   # full map size in pixels
    height: int
    step: int = 1  # 1 = full size, 2 = every 2nd pixel...

    @property
    def shape(self) -> tuple[int, int]:
        return (self.height + self.step - 1) // self.step, (self.width + self.step - 1) // self.step

    def coords(self) -> tuple[np.ndarray, np.ndarray]:
        """Pixel-centre x and y (full-map coordinates) of every grid cell."""
        h, w = self.shape
        xs = np.arange(w) * self.step + self.step / 2
        ys = np.arange(h) * self.step + self.step / 2
        return np.meshgrid(xs, ys)


# ---- Noise that can wrap around east-west ----------------------------------------------

def _fade(t: np.ndarray) -> np.ndarray:
    return t * t * t * (t * (t * 6 - 15) + 10)


_GRAD = np.stack([np.cos(np.arange(16) * np.pi / 8), np.sin(np.arange(16) * np.pi / 8)], axis=1).astype(np.float32)


def _perlin(u: np.ndarray, v: np.ndarray, seed: int, period: int | None) -> np.ndarray:
    """Gradient noise (-1..1) with features 1 unit apart; repeats every `period` units in u."""
    u0, v0 = np.floor(u), np.floor(v)
    fu, fv = (u - u0).astype(np.float32), (v - v0).astype(np.float32)
    iu, iv = u0.astype(np.int64), v0.astype(np.int64)

    def corner(du: int, dv: int) -> np.ndarray:
        cu = iu + du
        if period:
            cu = np.mod(cu, period)
        g = _GRAD[hash_u32(cu, iv + dv, seed) & 15]
        return g[..., 0] * (fu - du) + g[..., 1] * (fv - dv)

    a, b = _fade(fu), _fade(fv)
    c00, c10, c01, c11 = corner(0, 0), corner(1, 0), corner(0, 1), corner(1, 1)
    top = c00 + a * (c10 - c00)
    bottom = c01 + a * (c11 - c01)
    return (top + b * (bottom - top)) * 1.4142


def fbm(x: np.ndarray, y: np.ndarray, width: int, size: float, seed: int, octaves: int = 4,
        gain: float = 0.5, wrap: bool = False, kind: str = "fbm") -> np.ndarray:
    """Fractal noise with features about `size` pixels big, roughly -1..1.
    kind: "fbm" (smooth), "ridged" (sharp crests, for mountain chains)."""
    cells = max(1.0, width / max(size, 1.0))
    if wrap:
        cells = max(1, round(cells))
    total = np.zeros(np.shape(x), dtype=np.float32)
    amp, norm = 1.0, 0.0
    for i in range(max(1, int(octaves))):
        c = cells * 2 ** i
        period = int(c) if wrap else None
        # Each octave in row chunks on several threads (stops early if the job is cancelled).
        n = by_rows(_perlin, x * (c / width), y * (c / width), seed + i * 1013, period)
        if kind == "ridged":
            n = 1 - np.abs(n)
            n = n * n * 2 - 1
        total += n * amp
        norm += amp
        amp *= gain
    return total / norm


def coarse_factor(grid: Grid, finest_feature: float) -> int:
    """How many grid cells apart noise can be sampled and still look smooth once upsampled."""
    return int(np.clip(finest_feature / 4 / grid.step, 1, 16))


def upsample(a: np.ndarray, grid: Grid, factor: int, wrap: bool) -> np.ndarray:
    """Values computed on Grid(step * factor) interpolated back onto `grid` (cubic)."""
    if factor <= 1:
        return a
    h, w = grid.shape
    ys = (np.arange(h) + 0.5) / factor - 0.5
    xs = (np.arange(w) + 0.5) / factor - 0.5
    return _resample(a, ys, xs, wrap)  # wrap: interpolation crosses the east-west seam


def noise_field(grid: Grid, size: float, seed: int, octaves: int = 4, gain: float = 0.5,
                wrap: bool = False, kind: str = "fbm") -> np.ndarray:
    """fbm over the whole grid, sampled coarsely where the noise is smooth enough (much faster)."""
    f = coarse_factor(grid, size / 2 ** (max(1, octaves) - 1))
    coarse = Grid(grid.width, grid.height, grid.step * f)
    x, y = coarse.coords()
    return upsample(fbm(x, y, grid.width, size, seed, octaves, gain, wrap, kind), grid, f, wrap)


def _blur(a: np.ndarray, sigma: float, wrap: bool) -> np.ndarray:
    if sigma <= 0.05:
        return a
    return ndimage.gaussian_filter(a, sigma, mode=("nearest", "wrap" if wrap else "nearest"))


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


# ---- Height ----------------------------------------------------------------------------

def _raw_height(s: GeneratorSettings, grid: Grid) -> np.ndarray:
    """The noise part of the simple heightmap, roughly 0..1 (sea level not applied yet)."""
    hs, W, H, seed = s.height, grid.width, grid.height, s.map.seed
    gx, gy = grid.coords()
    size = max(8.0, hs.continent_size * W)
    if hs.shape == "Archipelago":
        size *= 0.4
    wrap = hs.wrap_x
    x, y = gx, gy
    # Domain warp: shift where the noise is read from, which twists coastlines.
    if hs.warp > 0:
        x = gx + fbm(gx, gy, W, size * 0.8, seed + 101, 2, 0.5, wrap) * hs.warp * size
        y = gy + fbm(gx, gy, W, size * 0.8, seed + 202, 2, 0.5, wrap) * hs.warp * size
    h = fbm(x, y, W, size, seed, hs.octaves, hs.roughness, wrap)
    if hs.shape == "Single continent":
        r = np.sqrt(((gx - W / 2) / (W * 0.42)) ** 2 + ((gy - H / 2) / (H * 0.42)) ** 2)
        h = h + 0.9 * (0.6 - r)
    # 0..1 with a fixed scale (not min/max), so the water level means the same on every seed.
    h = np.clip(h * 0.75 + 0.5, 0, 1)
    # Mountain chains, mostly on what will be land.
    if hs.mountains > 0:
        ridge = (fbm(x, y, W, max(4.0, hs.mountain_size * W), seed + 303, 5, 0.5, wrap, "ridged") + 1) / 2
        on_land = _smoothstep(hs.water_level - 0.03, hs.water_level + 0.15, h)
        h = h + hs.mountains * ridge ** 2 * on_land * 0.35
    return h


# The imported heightmap (8-bit greyscale), set from the GUI thread and read by background jobs:
# always swapped as a whole under a lock, never changed in place. The version goes into the
# field cache keys, so a job still running with an older import can't cache stale results.
_imported: tuple[str, np.ndarray] | None = None
_imported_version = 0
_imported_lock = threading.Lock()


def set_imported_height(key: str, gray: np.ndarray) -> None:
    global _imported, _imported_version
    gray = np.ascontiguousarray(gray, dtype=np.uint8)
    gray.flags.writeable = False
    with _imported_lock:
        _imported = (key, gray)
        _imported_version += 1


def imported_height() -> tuple[str, np.ndarray] | None:
    """(key, greyscale array) of the imported heightmap, or None."""
    with _imported_lock:
        return _imported


def imported_version() -> int:
    with _imported_lock:
        return _imported_version


def raw_height(s: GeneratorSettings, grid: Grid, cancelled=None) -> np.ndarray:
    """Height before the water level is applied: 0..1-ish, sea below s.height.water_level."""
    hs, W, H = s.height, grid.width, grid.height
    if hs.mode == "Imported":
        imp = imported_height()
        if imp is None:
            raise ValueError("no heightmap imported (Height step, Imported tab). Import one or switch to Simple.")
        from ..nodes.terrain_nodes import sample_imported
        gray = imp[1]
        x, y = grid.coords()
        h = sample_imported(gray, x, y, W, H)
        return _blur(h.astype(np.float32), hs.smoothing / grid.step, hs.wrap_x)
    if hs.mode == "Procedural":
        from .graphs import evaluate
        x, y = grid.coords()
        out = evaluate(hs.graph, "heightmap_output", x.astype(np.float64), y.astype(np.float64), grid.step,
                       (W, H), cancelled=cancelled).get("height")
        if out is None:
            raise ValueError("nothing is connected to the Height input of the Heightmap Output node.")
        return np.broadcast_to(out, grid.shape).astype(np.float32)

    size = max(8.0, hs.continent_size * W) * (0.4 if hs.shape == "Archipelago" else 1)
    finest = min(size / 2 ** (max(1, hs.octaves) - 1), max(4.0, hs.mountain_size * W) / 16)
    f = coarse_factor(grid, finest)
    h = upsample(_raw_height(s, Grid(W, H, grid.step * f)), grid, f, hs.wrap_x)

    # Push the map edges under water.
    gx, gy = grid.coords()
    # Full strength at the edge (always sea there), fading out over the given share of the map.
    if hs.polar_ocean > 0:
        m = hs.polar_ocean * H
        d = np.minimum(gy, H - gy)
        h = h - 1.0 * np.clip(1 - d / m, 0, 1) ** 1.5
    if hs.edge_ocean > 0 and not hs.wrap_x:
        m = hs.edge_ocean * W
        d = np.minimum(gx, W - gx)
        h = h - 1.0 * np.clip(1 - d / m, 0, 1) ** 1.5
    return _blur(h, hs.smoothing / grid.step, hs.wrap_x)


def heightmap(s: GeneratorSettings, grid: Grid, cancelled=None) -> np.ndarray:
    """Height 0..1 with the sea level at exactly 0.5 (land above, sea below)."""
    h = raw_height(s, grid, cancelled)
    sea = float(s.height.water_level)
    lo, hi = float(h.min()), float(h.max())
    out = np.where(
        h >= sea,
        0.5 + 0.5 * (h - sea) / max(hi - sea, 1e-6),
        0.5 * (h - min(lo, sea - 1e-6)) / max(sea - min(lo, sea - 1e-6), 1e-6) * 0.999,
    )
    return np.clip(out, 0, 1).astype(np.float32)


def land_elevation(height: np.ndarray) -> np.ndarray:
    """0 at the coast .. 1 at the highest peak (0 for water)."""
    return np.clip((height - 0.5) * 2, 0, 1)


def land_rank(height: np.ndarray) -> np.ndarray:
    """Where each land cell's height ranks among all land, 0 (lowest) .. 1 (highest); 0 for water.
    Terrain thresholds use this, so 'hills at 0.7' always means the highest 30% of the land."""
    land = height >= 0.5
    out = np.zeros(height.shape, dtype=np.float32)
    n = int(land.sum())
    if n:
        order = np.argsort(height[land], kind="stable")
        ranks = np.empty(n, dtype=np.float32)
        ranks[order] = np.arange(n, dtype=np.float32) / max(n - 1, 1)
        out[land] = ranks
    return out


def clean_water(height: np.ndarray) -> np.ndarray:
    """Water mask without 1-pixel strips of land or water (HoI4 complains about thin provinces,
    and no province split can fix a coastline that is itself 1 pixel thin)."""
    block = np.ones((2, 2), dtype=bool)
    land = ndimage.binary_opening(height >= 0.5, block)
    water = ndimage.binary_opening(~land, block)
    return water


def water_kinds(height: np.ndarray, grid: Grid, lake_max_size: int) -> np.ndarray:
    """0 = land, 1 = ocean, 2 = lake (water not touching the map edge and smaller than lake_max_size)."""
    water = clean_water(height)
    labels, n = ndimage.label(water)
    out = np.where(water, 1, 0).astype(np.uint8)
    if n == 0:
        return out
    sizes = np.bincount(labels.ravel()) * grid.step ** 2
    edge = np.zeros(n + 1, dtype=bool)
    for border in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
        edge[border] = True
    lake = (~edge) & (sizes < lake_max_size)
    lake[0] = False
    out[lake[labels]] = 2
    return out


# ---- Weather -----------------------------------------------------------------------------

def latitude(s: GeneratorSettings, grid: Grid) -> np.ndarray:
    _, y = grid.coords()
    w = s.weather
    return np.clip(w.north_latitude + (w.south_latitude - w.north_latitude) * y / grid.height, -90, 90)


def distance_to(mask: np.ndarray, grid: Grid) -> np.ndarray:
    """Distance (full-map pixels) from every cell to the nearest cell of mask (0 inside it)."""
    if not mask.any():
        return np.full(mask.shape, 1e9)
    return ndimage.distance_transform_edt(~mask) * grid.step


def weather(s: GeneratorSettings, grid: Grid, height: np.ndarray) -> dict[str, np.ndarray]:
    """Yearly mean temperature (C), moisture (0..1) and the summer/winter swing (C)."""
    w, W, seed = s.weather, grid.width, s.map.seed
    lat = latitude(s, grid)
    alat = np.abs(lat)
    land = height >= 0.5
    elev = land_elevation(height)

    temp = w.equator_temp + (w.pole_temp - w.equator_temp) * (alat / 90) ** 1.5
    temp = temp - elev * w.lapse
    temp = temp + noise_field(grid, W * 0.12, seed + 404, 3, 0.5, s.height.wrap_x) * w.temp_noise

    reach = max(1.0, w.coast_reach * W)
    to_sea = distance_to(~land, grid)
    moist = w.base_moisture + w.coast_moisture * np.exp(-to_sea / reach)
    moist = moist + noise_field(grid, W * 0.1, seed + 505, 4, 0.55, s.height.wrap_x) * w.moisture_noise
    moist = moist - w.desert_belt * np.exp(-((alat - 25) / 9) ** 2)       # subtropical dry belt
    moist = moist + 0.6 * w.desert_belt * np.exp(-(lat / 10) ** 2)          # wet equator
    if w.rain_shadow > 0:
        moist = moist - w.rain_shadow * _rain_shadow(elev, lat, reach / grid.step)
    moist = np.where(land, moist, 1.0)

    continental = 1 - np.exp(-to_sea / (reach * 2))
    swing = w.seasonality * (alat / 90) ** 0.8 * (0.4 + 0.6 * continental)
    return {
        "temperature": temp.astype(np.float32),
        "moisture": np.clip(moist, 0, 1).astype(np.float32),
        "seasonality": swing.astype(np.float32),
        "latitude": lat.astype(np.float32),
    }


def _rain_shadow(elev: np.ndarray, lat: np.ndarray, reach_cells: float) -> np.ndarray:
    """How much higher the land upwind is. Winds blow from the east in the tropics and polar
    regions and from the west between 30 and 60 degrees."""
    n = max(3, int(reach_cells))
    centred = ndimage.maximum_filter1d(elev, n, axis=1, mode="wrap")
    from_west = np.roll(centred, n // 2, axis=1)   # max over the n cells west of each cell
    from_east = np.roll(centred, -(n // 2), axis=1)
    westerly = (np.abs(lat) >= 30) & (np.abs(lat) < 60)
    upwind = np.where(westerly, from_west, from_east)
    return np.clip(upwind - elev, 0, 1)


# ---- Terrain ------------------------------------------------------------------------------

def terrain(s: GeneratorSettings, grid: Grid, height: np.ndarray, wx: dict) -> np.ndarray:
    """Terrain index per cell (see settings.TERRAINS). Urban is added later, per province."""
    t, W = s.terrain, grid.width
    elev = land_rank(height)
    temp, moist = wx["temperature"], wx["moisture"]
    n = noise_field(grid, W * 0.025, s.map.seed + 606, 4, 0.5, s.height.wrap_x) * t.border_noise
    m = moist + n
    e = elev + n * 0.6

    out = np.full(height.shape, T["plains"], dtype=np.uint8)
    out[m > t.forest_moisture] = T["forest"]
    out[(m > t.jungle_moisture) & (temp > t.jungle_temp)] = T["jungle"]
    out[(m < t.desert_moisture) & (temp > t.desert_min_temp)] = T["desert"]
    out[(m > t.marsh_moisture) & (e < t.marsh_max_height)] = T["marsh"]
    out[e > t.hills_level] = T["hills"]
    out[e > t.mountain_level] = T["mountain"]
    kinds = water_kinds(height, grid, t.lake_max_size)
    out[(kinds == 0) & (height < 0.5)] = T["plains"]  # sea pixels filled in by clean_water
    out[kinds == 1] = T["ocean"]
    out[kinds == 2] = T["lakes"]
    return out


TERRAIN_DISPLAY = {
    "ocean": (29, 43, 58), "lakes": (52, 92, 128), "plains": (166, 191, 98), "forest": (52, 122, 52),
    "hills": (176, 150, 92), "mountain": (128, 112, 104), "desert": (228, 204, 132), "marsh": (96, 140, 120),
    "jungle": (24, 92, 40), "urban": (200, 60, 60),
}


# ---- Colour --------------------------------------------------------------------------------

def _hex(c: str) -> np.ndarray:
    c = c.lstrip("#")
    try:
        return np.array([int(c[i:i + 2], 16) for i in (0, 2, 4)], dtype=np.float32)
    except (ValueError, IndexError):
        return np.array([255, 0, 255], dtype=np.float32)


def hillshade(height: np.ndarray, grid: Grid, angle: float) -> np.ndarray:
    """-1..1 lighting from the slope of the land, light from `angle` degrees (0 = north)."""
    z = land_elevation(height) * (grid.width / grid.step) * 0.04
    dy, dx = np.gradient(z)
    a = np.radians(angle)
    lx, ly = np.sin(a), -np.cos(a)
    return np.clip(-(dx * lx + dy * ly) / np.sqrt(1 + dx * dx + dy * dy), -1, 1)


def colour_params(s: GeneratorSettings, grid: Grid, height: np.ndarray, wx: dict, ter: np.ndarray,
                  cancelled=None) -> dict:
    """Every colour (RGB 0..1, constant or per pixel) and shading setting for colour()."""
    c = s.colour
    if c.mode == "Procedural":
        from .graphs import evaluate
        x, y = grid.coords()
        f = dict(wx)
        f["height"], f["terrain"] = height, ter
        f["coast_distance"] = distance_to(height < 0.5, grid)
        return evaluate(c.graph, "colour_output", x.astype(np.float64), y.astype(np.float64), grid.step,
                        (grid.width, grid.height), f, cancelled)
    out = {name: _hex(c.colours.get(name, "#ff00ff")) / 255.0 for name in list(c.colours)}
    out.update(hillshade=c.hillshade, light_angle=c.light_angle, moisture_tint=c.moisture_tint,
               snow_temp=c.snow_temp, blend=c.blend)
    return out


def _scalar(v) -> float:
    return float(np.mean(v))


def _px(v, shape) -> np.ndarray:
    """A setting as a per-pixel array (broadcast if it's constant)."""
    return np.broadcast_to(np.asarray(v, dtype=np.float32), shape)


def colour(s: GeneratorSettings, grid: Grid, height: np.ndarray, wx: dict, ter: np.ndarray, cancelled=None) -> np.ndarray:
    """A satellite-style picture of the map, RGB uint8."""
    cp = colour_params(s, grid, height, wx, ter, cancelled)
    shape = ter.shape
    land = ter >= T["plains"]
    img = np.zeros(shape + (3,), dtype=np.float32)
    for name in TERRAINS:
        key = name if name != "ocean" else "shallow_sea"
        if key not in cp:
            continue
        where = ter == T[name]
        if where.any():
            v = np.asarray(cp[key], dtype=np.float32)
            img[where] = v * 255 if v.ndim <= 1 else (np.broadcast_to(v, shape + (3,)) * 255)[where]
    blend = _scalar(cp["blend"])
    if blend > 0:  # soften land colour borders without bleeding sea into land
        sig = blend / grid.step
        wgt = ndimage.gaussian_filter(land.astype(np.float32), sig)
        for ch in range(3):
            blurred = ndimage.gaussian_filter(np.where(land, img[..., ch], 0), sig) / np.maximum(wgt, 1e-6)
            img[..., ch] = np.where(land, blurred, img[..., ch])
    tint = np.asarray(cp["moisture_tint"], dtype=np.float32)
    img += (land * (wx["moisture"] - 0.5) * tint).astype(np.float32)[..., None] * np.array([-60, 40, -25], dtype=np.float32)
    # Snow where it's cold enough.
    snow = (np.clip((np.asarray(cp["snow_temp"], dtype=np.float32) - wx["temperature"]) / 5, 0, 1) * land)
    snowy = snow > 0
    if snowy.any():
        sv = snow[snowy][:, None]
        sc = np.asarray(cp["snow"], dtype=np.float32)
        sc = sc * 255 if sc.ndim <= 1 else np.broadcast_to(sc, shape + (3,))[snowy] * 255
        img[snowy] = img[snowy] * (1 - sv) + sc * sv
    # Sea: shallow near the coast, deep far out.
    ocean = ter == T["ocean"]
    if ocean.any():
        depth = (np.clip((0.5 - height[ocean]) / 0.5, 0, 1) ** 0.6)[:, None]
        def at(v):
            v = np.asarray(v, dtype=np.float32)
            return v * 255 if v.ndim <= 1 else np.broadcast_to(v, shape + (3,))[ocean] * 255
        img[ocean] = at(cp["shallow_sea"]) * (1 - depth) + at(cp["deep_sea"]) * depth
    shade_k = _px(cp["hillshade"], shape)
    if np.any(shade_k > 0):
        shade = hillshade(height, grid, _scalar(cp["light_angle"])) * shade_k * land
        img *= (1 + shade.astype(np.float32))[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


# ---- Province density ------------------------------------------------------------------------

def density(s: GeneratorSettings, grid: Grid, height: np.ndarray, wx: dict, ter: np.ndarray) -> np.ndarray:
    """How densely provinces are packed, 0..1: land relative to the densest land, sea to the densest sea."""
    d, W = s.density, grid.width
    land = ter >= T["plains"]
    ocean = ter == T["ocean"]
    weights = np.array([d.weights.get(name, 0.0) for name in TERRAINS], dtype=np.float32)
    val = weights[ter].astype(np.float64)
    reach = max(1.0, d.coast_reach * W)
    val *= 1 + d.coast_bonus * np.exp(-distance_to(~land, grid) / reach)
    val *= 1 - d.cold_penalty * np.clip(-wx["temperature"] / 15, 0, 1)
    val *= np.exp(d.noise * noise_field(grid, max(4.0, d.noise_size * W), s.map.seed + 707, 4, 0.5, s.height.wrap_x))
    val = np.maximum(val, 1e-4) ** max(0.1, d.contrast)
    sea = 1 + d.sea_coast_bonus * np.exp(-distance_to(land, grid) / (reach * 4))
    out = np.zeros(height.shape, dtype=np.float32)
    if land.any():
        out[land] = val[land] / val[land].max()
    if ocean.any():
        out[ocean] = sea[ocean] / sea[ocean].max()
    return out


# ---- Display images --------------------------------------------------------------------------

def _ramp(v: np.ndarray, stops: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    xs = np.array([p for p, _ in stops])
    cols = np.array([c for _, c in stops], dtype=np.float32)
    out = np.stack([np.interp(v, xs, cols[:, i]) for i in range(3)], axis=-1)
    return out.astype(np.uint8)


def render_height(height: np.ndarray) -> np.ndarray:
    """Grey, like heightmap.bmp, with the sea tinted blue so the coast is easy to see."""
    g = (heightmap_bytes(height)).astype(np.float32)
    img = np.stack([g, g, g], axis=-1)
    sea = height < 0.5
    img[sea] = img[sea] * np.array([0.55, 0.7, 1.0])
    return img.astype(np.uint8)


def heightmap_bytes(height: np.ndarray) -> np.ndarray:
    """Height as heightmap.bmp values: sea floor 40..94, sea level 95, land 96..230."""
    return np.where(height >= 0.5, 96 + land_elevation(height) * 134, 40 + height / 0.5 * 54).astype(np.uint8)


def render_temperature(temp: np.ndarray) -> np.ndarray:
    return _ramp(temp, [(-30, (40, 20, 120)), (-10, (70, 110, 220)), (0, (200, 230, 255)),
                        (10, (120, 200, 120)), (20, (240, 210, 80)), (30, (220, 60, 40))])


def render_moisture(moist: np.ndarray, height: np.ndarray) -> np.ndarray:
    img = _ramp(moist, [(0, (150, 100, 50)), (0.3, (220, 200, 120)), (0.55, (110, 180, 90)), (1, (30, 90, 160))])
    img[height < 0.5] = (29, 43, 58)
    return img


def render_terrain(ter: np.ndarray) -> np.ndarray:
    pal = np.array([TERRAIN_DISPLAY[name] for name in TERRAINS], dtype=np.uint8)
    return pal[ter]


def render_density(dens: np.ndarray, ter: np.ndarray) -> np.ndarray:
    img = _ramp(dens, [(0, (12, 8, 30)), (0.25, (90, 20, 110)), (0.5, (200, 50, 80)),
                       (0.75, (250, 140, 40)), (1, (252, 250, 180))])
    sea = ter == T["ocean"]
    img[sea] = (img[sea] * 0.45 + np.array([10, 30, 60]) * 0.55).astype(np.uint8)
    img[ter == T["lakes"]] = (44, 66, 88)
    return img
