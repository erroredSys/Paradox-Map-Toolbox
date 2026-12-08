"""Terrain map layers.

- "terrain": gameplay terrain, the terrain column of definition.csv, one colour per terrain type.
- "terrain_bmp": visual terrain, terrain.bmp shown in its own palette colours (it's an 8-bit
  indexed image; each palette index is a graphical terrain type from common/terrain).

Both come with a legend: (label, (r, g, b), pixel count) entries, largest first, stored in
model.legends under the layer name.
"""
from __future__ import annotations

import colorsys
import zlib
from pathlib import Path

import numpy as np

from .map_layers import LAKE_COLOR, SEA_COLOR, ProvinceIndex, _render_provinces
from .pdx_script import Block, parse_file

# Gameplay terrain colours for HoI4's built-in terrain types. Types a mod adds get a colour from
# common/terrain if it defines one, else a stable colour from their name.
GAMEPLAY_COLORS = {
    "plains": (196, 208, 120),
    "forest": (46, 112, 52),
    "hills": (176, 140, 84),
    "mountain": (120, 96, 86),
    "desert": (232, 208, 140),
    "marsh": (96, 140, 128),
    "jungle": (16, 156, 84),
    "urban": (176, 176, 184),
    "ocean": SEA_COLOR,
    "lakes": LAKE_COLOR,
    "unknown": (255, 0, 255),
}
NO_DEFINITION = (60, 60, 60)  # colour in provinces.bmp that isn't in definition.csv
LEGEND_MAX = 24  # visual terrain: at most this many palette entries in the legend

_bmp_cache: dict = {}  # (path, mtime, size) -> (rgb, legend), so edits don't re-read terrain.bmp


def _hashed_color(name: str) -> tuple[int, int, int]:
    h = (zlib.crc32(name.encode()) % 1000) / 1000
    r, g, b = colorsys.hsv_to_rgb(h, 0.55, 0.85)
    return int(r * 255), int(g * 255), int(b * 255)


def _numbers(value) -> list[float]:
    if not isinstance(value, Block):
        values = getattr(value, "values", None)  # Color
        return list(values) if isinstance(values, list) else []
    try:
        return [float(v) for v in value.values()]
    except (TypeError, ValueError):
        return []


def read_terrain_defs(resolver) -> tuple[dict[str, tuple[int, int, int]], dict[int, str]]:
    """From common/terrain/*.txt: (gameplay category -> RGB colour from `categories`,
    terrain.bmp palette index -> graphical terrain name (and its category) from `terrain`)."""
    categories, entries = read_terrain_entries(resolver)
    graphical: dict[int, str] = {}
    for name, kind, indices, _texture in entries:
        for i in indices:
            if i not in graphical:
                graphical[i] = f"{name} ({kind})" if kind and kind != name else name
    return categories, graphical


def read_terrain_entries(resolver):
    """(gameplay category -> RGB colour, graphical terrain entries [(name, gameplay type,
    terrain.bmp palette indices, atlas texture number or None)]) from common/terrain/*.txt.
    In HoI4 a graphical entry looks like `name = { type = plains color = { 0 } texture = 1 }`."""
    categories: dict[str, tuple[int, int, int]] = {}
    entries: list[tuple[str, str | None, list[int], int | None]] = []
    if resolver is None:
        return categories, entries
    for path in resolver.directory_files("common/terrain"):
        try:
            root = parse_file(path)
        except OSError:
            continue
        cats = root.get("categories")
        if isinstance(cats, Block):
            for name, body in cats.items():
                if isinstance(body, Block):
                    nums = _numbers(body.get("color"))
                    if len(nums) >= 3:
                        rgb = [n * 255 if max(nums[:3]) <= 1.0 else n for n in nums[:3]]
                        categories[name] = tuple(int(max(0, min(255, round(c)))) for c in rgb)
        graph = root.get("terrain")
        if isinstance(graph, Block):
            for name, body in graph.items():
                if not isinstance(body, Block):
                    continue
                indices = [int(n) for n in _numbers(body.get("color")) if 0 <= n < 256]
                kind = body.get("type")
                try:
                    texture = int(float(body.get("texture")))
                except (TypeError, ValueError):
                    texture = None
                entries.append((str(name), kind if isinstance(kind, str) else None, indices, texture))
    return categories, entries


def gameplay_terrain(index: ProvinceIndex, definitions: dict, category_colors: dict | None = None):
    """(colour per unique colour, legend) for the gameplay terrain of each province."""
    extra = category_colors or {}
    n = len(index.colors)
    palette = np.empty((n, 3), dtype=np.uint8)
    names: list[str | None] = []
    for i, rgb in enumerate(map(tuple, index.colors.tolist())):
        info = definitions.get(rgb)
        name = (info.get("terrain") or "unknown").strip().lower() if info else None
        names.append(name)
        if name is None:
            palette[i] = NO_DEFINITION
        else:
            palette[i] = GAMEPLAY_COLORS.get(name) or extra.get(name) or _hashed_color(name)
    counts = np.bincount(index.inverse.ravel(), minlength=n)
    totals: dict[str | None, list] = {}
    for i, name in enumerate(names):
        entry = totals.setdefault(name, [0, 0, tuple(int(c) for c in palette[i])])
        entry[0] += 1
        entry[1] += int(counts[i])
    legend = []
    for name, (provinces, pixels, rgb) in sorted(totals.items(), key=lambda kv: -kv[1][1]):
        label = "not in definition.csv" if name is None else name
        legend.append((f"{label}: {provinces} province{'s' if provinces != 1 else ''}", rgb, pixels))
    return palette, legend


def load_terrain_bmp(path: Path, shape: tuple[int, int], graphical: dict[int, str] | None = None):
    """(RGB image, legend) of terrain.bmp in its palette colours. Raises ValueError with a reason
    when the file can't be used."""
    path = Path(path)
    key = (str(path), path.stat().st_mtime_ns, tuple(shape), tuple(sorted((graphical or {}).items())))
    if key in _bmp_cache:
        return _bmp_cache[key]
    from PIL import Image

    with Image.open(path) as img:
        if img.size != (shape[1], shape[0]):
            raise ValueError(f"terrain.bmp is {img.size[0]}x{img.size[1]}, provinces.bmp is {shape[1]}x{shape[0]}")
        if img.mode == "P":
            idx = np.asarray(img, dtype=np.uint8)
            pal = np.array(img.getpalette() or [], dtype=np.uint8)
            pal = np.resize(np.concatenate([pal, np.zeros(768, dtype=np.uint8)])[:768], (256, 3))
            rgb = pal[idx]
            counts = np.bincount(idx.ravel(), minlength=256)
            legend = []
            for i in np.argsort(-counts):
                if counts[i] == 0 or len(legend) >= LEGEND_MAX:
                    break
                name = (graphical or {}).get(int(i))
                label = f"{i}: {name}" if name else f"index {i}"
                legend.append((label, tuple(int(c) for c in pal[i]), int(counts[i])))
            rest = int(counts.sum() - sum(e[2] for e in legend))
            if rest:
                legend.append((f"{int((counts > 0).sum()) - len(legend)} more palette entries", None, rest))
        else:
            rgb = np.asarray(img.convert("RGB"))
            legend = [("not an indexed image: shown as is", None, 0)]
    _bmp_cache.clear()  # one map at a time
    _bmp_cache[key] = (rgb, legend)
    return rgb, legend


def add_terrain_layers(model, report=None) -> None:
    """Add the "terrain" (definition.csv) and "terrain_bmp" (terrain.bmp) layers, their legends
    and the smoothing lookup for "terrain"."""
    files = getattr(model, "files", None)
    resolver = getattr(files, "resolver", None)
    try:
        categories, graphical = read_terrain_defs(resolver)
    except Exception:  # noqa: BLE001 - names and colours are optional
        categories, graphical = {}, {}
    palette, legend = gameplay_terrain(model.index, model.definitions, categories)
    model.layers["terrain"] = _render_provinces(model.index, palette)
    model.lookups["terrain"] = (palette, None)
    model.legends["terrain"] = legend

    path = files.found.get("terrain") if files is not None else None
    if not path:
        if report is not None:
            report.warnings.append("No terrain.bmp found in the mod or the game, so there's no Visual terrain view.")
        return
    try:
        rgb, bmp_legend = load_terrain_bmp(path, model.index.inverse.shape, graphical)
    except Exception as exc:  # noqa: BLE001 - a display layer must not stop the map from loading
        if report is not None:
            report.warnings.append(f"Visual terrain view unavailable: {exc}.")
        return
    model.layers["terrain_bmp"] = rgb
    model.legends["terrain_bmp"] = bmp_legend
