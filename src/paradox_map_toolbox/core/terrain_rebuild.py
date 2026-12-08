"""Terrain rebuild: an approximation of the in-game map surface, built from the terrain files.

For every pixel:
1. terrain.bmp's palette index picks an atlas texture (`texture = N` of the graphical terrain in
   common/terrain that lists that index in `color = { ... }`). Where terrain.bmp has no usable
   texture (or there's no terrain.bmp), the province's gameplay terrain (definition.csv) picks
   the texture of the first graphical terrain of that type.
2. Sea and lake provinces (definition.csv) are water, coloured from colormap_water_0.dds.
3. The textures are tiled over the map and blended into each other: the texture map is warped by
   a smooth noise (so edges aren't pixel steps) and each texture's weight is blurred.
4. Land is tinted by colormap_rgb_cityemissivemask_a.dds (overlay blend, like the game's terrain
   shader) and shaded by heightmap.bmp (light from the north-west).

The atlas (map/terrain/atlas0.dds) is a square grid of textures, 4x4 in HoI4, numbered left to
right, top to bottom from 0. DDS files are read with Pillow (DXT1/3/5 and uncompressed).

It is a preview: the game also uses normal maps, trees, rivers, specular and its own lighting.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .terrain import read_terrain_entries

TILE = 64            # each atlas texture is shrunk to TILE x TILE map pixels and repeated
ATLAS_GRID = 4       # textures per row/column in atlas0.dds
BLEND_SIGMA = 1.6    # blur of each texture's weight (map pixels)
WARP = 2.5           # how far (map pixels) the noise moves texture borders
OVERLAY_STRENGTH = 0.75
WATER_FALLBACK = (52, 80, 110)
BAND = 256           # rows blended at a time (keeps memory down on big maps)

_cache: dict = {}  # file-only inputs (atlas tiles, colour maps, shading), keyed by path + mtime


@dataclass
class RebuildInputs:
    terrain_bmp: Path | None
    atlas: Path | None
    colormap: Path | None
    water: Path | None
    heightmap: Path | None
    notes: list[str]


def _find(files, rel: str) -> Path | None:
    """map/terrain/... next to the chosen map first, then mod, then game (like the game)."""
    if files is None:
        return None
    if rel.startswith("map/"):
        local = files.map_dir / rel.removeprefix("map/")
        if local.is_file():
            return local
    hit = files.resolver.file(rel)
    return hit[0] if hit else None


def find_inputs(model) -> RebuildInputs:
    files = getattr(model, "files", None)
    found = getattr(files, "found", {}) if files is not None else {}
    inputs = RebuildInputs(
        terrain_bmp=found.get("terrain"),
        atlas=_find(files, "map/terrain/atlas0.dds"),
        colormap=_find(files, "map/terrain/colormap_rgb_cityemissivemask_a.dds"),
        water=_find(files, "map/terrain/colormap_water_0.dds"),
        heightmap=found.get("heightmap"),
        notes=[],
    )
    for attr, name in (("terrain_bmp", "terrain.bmp (using gameplay terrain only)"),
                       ("colormap", "the colour map (no tint)"), ("water", "the water colour map (flat water)"),
                       ("heightmap", "heightmap.bmp (no shading)")):
        if getattr(inputs, attr) is None:
            inputs.notes.append("no " + name)
    return inputs


def why_unavailable(model) -> str:
    """'' when the rebuild can be made, else why not."""
    if model is None or getattr(model, "files", None) is None:
        return "no map loaded"
    if find_inputs(model).atlas is None:
        return "no map/terrain/atlas0.dds in the mod or the game (set the game folder)"
    return ""


def _key(path: Path | None, *extra):
    return (str(path), path.stat().st_mtime_ns if path else None) + extra


def _cached(key, make):
    if key not in _cache:
        if len(_cache) > 12:
            _cache.clear()
        _cache[key] = make()
    return _cache[key]


def _open_rgb(path: Path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"))


def _atlas_tiles(path: Path) -> np.ndarray:
    """(n, TILE, TILE, 3) float32 0..1, each atlas texture shrunk to TILE pixels."""
    from PIL import Image

    def make():
        with Image.open(path) as img:
            img = img.convert("RGB")
            if img.size[0] != img.size[1]:
                raise ValueError(f"atlas0.dds is {img.size[0]}x{img.size[1]}; it must be square")
            step = img.size[0] // ATLAS_GRID
            tiles = []
            for r in range(ATLAS_GRID):
                for c in range(ATLAS_GRID):
                    tile = img.crop((c * step, r * step, (c + 1) * step, (r + 1) * step))
                    tiles.append(np.asarray(tile.resize((TILE, TILE), Image.Resampling.LANCZOS), dtype=np.float32) / 255)
        return np.stack(tiles)
    return _cached(_key(path, "atlas", TILE), make)


def _resized(path: Path, shape) -> np.ndarray:
    """An image file stretched to the map size, float32 RGB 0..1."""
    from PIL import Image

    def make():
        with Image.open(path) as img:
            img = img.convert("RGB").resize((shape[1], shape[0]), Image.Resampling.BILINEAR)
            return np.asarray(img, dtype=np.float32) / 255
    return _cached(_key(path, "resized", tuple(shape)), make)


def _shading(path: Path, shape) -> np.ndarray:
    """Hill shading from heightmap.bmp: ~1 on flat ground, darker on slopes facing away from
    a north-west light, a bit brighter facing it."""
    from PIL import Image
    from scipy.ndimage import gaussian_filter

    def make():
        with Image.open(path) as img:
            h = np.asarray(img.convert("L").resize((shape[1], shape[0]), Image.Resampling.BILINEAR), dtype=np.float32)
        h = gaussian_filter(h, 0.8)
        dy, dx = np.gradient(h)
        lit = -(dx + dy) * 0.07  # light from the top-left
        return np.clip(1.0 + lit, 0.55, 1.35).astype(np.float32)
    return _cached(_key(path, "shade", tuple(shape)), make)


def _terrain_indices(path: Path, shape) -> np.ndarray:
    from PIL import Image

    def make():
        with Image.open(path) as img:
            if img.size != (shape[1], shape[0]):
                raise ValueError("terrain.bmp isn't the same size as provinces.bmp")
            if img.mode != "P":
                raise ValueError("terrain.bmp isn't an 8-bit indexed image")
            return np.asarray(img, dtype=np.uint8)
    return _cached(_key(path, "indices", tuple(shape)), make)


def _warp_offsets(shape, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Smooth random pixel offsets (dy, dx) for the whole map."""
    from scipy.ndimage import zoom

    def make():
        h, w = shape
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(2):
            coarse = np.zeros((h // 8 + 2, w // 8 + 2), np.float32)
            for scale, amp in ((8, 1.0), (32, 1.5)):  # two octaves
                small = rng.standard_normal((h // scale + 2, w // scale + 2)).astype(np.float32)
                coarse += amp * zoom(small, (coarse.shape[0] / small.shape[0], coarse.shape[1] / small.shape[1]), order=1)
            full = zoom(coarse, (h / coarse.shape[0], w / coarse.shape[1]), order=1)[:h, :w]
            out.append(np.rint(full / full.std() * WARP).astype(np.int32))
        return out[0], out[1]
    return _cached(("warp", tuple(shape), seed, WARP), make)


def _overlay(base: np.ndarray, over: np.ndarray, strength: float) -> np.ndarray:
    low = 2 * base * over
    high = 1 - 2 * (1 - base) * (1 - over)
    res = np.where(base < 0.5, low, high)
    return base + (res - base) * strength


def texture_map(model, inputs: RebuildInputs, notes: list[str]) -> np.ndarray:
    """Atlas texture number per pixel; -1 = water."""
    shape = model.index.inverse.shape
    categories, entries = read_terrain_entries(model.files.resolver)
    n_tex = ATLAS_GRID * ATLAS_GRID
    lut = np.full(256, -2, dtype=np.int32)  # -2 = no texture from terrain.bmp
    by_type: dict[str, int] = {}
    for _name, kind, indices, texture in entries:
        ok = texture is not None and 0 <= texture < n_tex
        for i in indices:
            if lut[i] == -2 and ok:
                lut[i] = texture
        if ok and kind and kind not in by_type and kind not in ("ocean", "lakes"):
            by_type[kind] = texture
    if not entries:
        notes.append("no graphical terrain in common/terrain, so every land pixel uses texture 0")

    # Gameplay terrain per province (unique colour), as a fallback texture.
    n = len(model.index.colors)
    fallback = np.zeros(n, dtype=np.int32)
    water = np.asarray(model.water_of, dtype=bool)
    for i, rgb in enumerate(map(tuple, model.index.colors.tolist())):
        info = model.definitions.get(rgb)
        terrain = (info or {}).get("terrain", "").strip().lower()
        fallback[i] = by_type.get(terrain, by_type.get("plains", 0))
    fallback[water] = -1

    tex = fallback[model.index.inverse]
    painted = getattr(getattr(model, "extras", None), "terrain_idx", None)  # Tools tab edits
    if inputs.terrain_bmp is not None or painted is not None:
        try:
            idx = painted if painted is not None else _terrain_indices(inputs.terrain_bmp, shape)
            from_bmp = lut[idx]
            use = (from_bmp >= 0) & (tex >= 0)
            tex[use] = from_bmp[use]
            missing = int(((from_bmp < 0) & (tex >= 0)).sum())
            if missing:
                notes.append(f"{missing} land pixel(s) have a terrain.bmp index with no texture; "
                             "their gameplay terrain picked one")
        except Exception as exc:  # noqa: BLE001 - fall back to gameplay terrain
            notes.append(f"terrain.bmp not used ({exc})")
    return tex


def build_rebuild(model, progress=None) -> tuple[np.ndarray, list[str]]:
    """(RGB uint8 image at map size, notes). Raises ValueError when it can't be built."""
    from scipy.ndimage import gaussian_filter

    inputs = find_inputs(model)
    if inputs.atlas is None:
        raise ValueError("no map/terrain/atlas0.dds in the mod or the game")
    notes = list(inputs.notes)
    shape = h, w = model.index.inverse.shape
    tiles = _atlas_tiles(inputs.atlas)
    tex = texture_map(model, inputs, notes)

    # Warp the texture map so borders between textures follow a natural, wobbly line.
    dy, dx = _warp_offsets(shape)
    yy = np.clip(np.arange(h, dtype=np.int32)[:, None] + dy, 0, h - 1)
    xx = (np.arange(w, dtype=np.int32)[None, :] + dx) % w
    tex = tex[yy, xx]
    del yy, xx

    water_rgb = _resized(inputs.water, shape) if inputs.water is not None else None
    colormap = _resized(inputs.colormap, shape) if inputs.colormap is not None else None
    shade = _shading(inputs.heightmap, shape) if inputs.heightmap is not None else None

    used = [int(k) for k in np.unique(tex)]
    out = np.empty((h, w, 3), dtype=np.uint8)
    halo = int(4 * BLEND_SIGMA) + 1
    for y0 in range(0, h, BAND):
        y1 = min(h, y0 + BAND)
        a0, a1 = max(0, y0 - halo), min(h, y1 + halo)
        band = tex[a0:a1]
        acc = np.zeros((y1 - y0, w, 3), np.float32)
        wsum = np.zeros((y1 - y0, w), np.float32)
        ty = (np.arange(y0, y1) % TILE)[:, None]
        tx = (np.arange(w) % TILE)[None, :]
        land_w = np.zeros((y1 - y0, w), np.float32)
        for k in used:
            m = (band == k).astype(np.float32)
            if not m.any():
                continue
            wk = gaussian_filter(m, BLEND_SIGMA, mode=("nearest", "wrap"))[y0 - a0: y0 - a0 + (y1 - y0)]
            if k < 0:
                colour = water_rgb[y0:y1] if water_rgb is not None else np.array(WATER_FALLBACK, np.float32) / 255
            else:
                colour = tiles[k][ty, tx]
                land_w += wk
            acc += wk[..., None] * colour
            wsum += wk
        rgb = acc / np.maximum(wsum, 1e-6)[..., None]
        # Tint and shade land only (water already has its own colour map).
        lf = (land_w / np.maximum(wsum, 1e-6))[..., None]
        land = rgb
        if colormap is not None:
            land = _overlay(land, colormap[y0:y1], OVERLAY_STRENGTH)
        if shade is not None:
            land = land * shade[y0:y1, :, None]
        rgb = rgb * (1 - lf) + land * lf
        out[y0:y1] = np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8)
        if progress is not None:
            progress(y1 / h)
    return out, notes
