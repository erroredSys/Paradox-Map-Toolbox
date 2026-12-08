"""Node graph presets, stored as JSON files in the 'presets' folder next to the program."""
from __future__ import annotations

import json
import re
from pathlib import Path

from .config import program_dir
from .nodes.graph import Graph

EXT = ".json"


def presets_dir(kind: str = "provinces") -> Path:
    """presets/ for province graphs; presets/heightmap/ and presets/colour/ for the Generate tab."""
    path = program_dir() / "presets"
    if kind != "provinces":
        path = path / kind
    path.mkdir(parents=True, exist_ok=True)
    return path


def clean_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\- ]", "_", name.strip())


def preset_path(name: str, kind: str = "provinces") -> Path:
    return presets_dir(kind) / f"{clean_name(name)}{EXT}"


def list_presets(kind: str = "provinces") -> list[str]:
    return sorted((p.stem for p in presets_dir(kind).glob(f"*{EXT}")), key=str.lower)


def load_preset(name: str, kind: str = "provinces") -> Graph:
    return Graph.from_dict(json.loads(preset_path(name, kind).read_text(encoding="utf-8")))


def save_preset(name: str, graph: Graph, kind: str = "provinces") -> Path:
    path = preset_path(name, kind)
    data = graph.to_dict()
    data["preset_format"] = PRESET_FORMAT  # marks it as saved by this version (not upgraded later)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return path


def _default_voronoi_perlin() -> Graph:
    g = Graph()
    warp = g.add_node("perlin", (-260, 0), "warp_noise", {"scale": 60.0, "warp_strength": 14.0})
    cells = g.add_node("voronoi", (0, 0), "province_cells", {"cell_size": 40.0, "wobble": 0.0})
    fix = g.add_node("make_contiguous", (260, 0), "contiguous")
    thin = g.add_node("filter_thin", (520, 0), "filter_thin")
    out = g.add_node("province_output", (780, 0), "OUT")
    g.connect(warp.id, "warp", cells.id, "warp")
    g.connect(cells.id, "cell_id", fix.id, "cells")
    g.connect(fix.id, "cells", thin.id, "cells")
    g.connect(thin.id, "cells", out.id, "cells")
    return g


def _default_plain_voronoi() -> Graph:
    g = Graph()
    cells = g.add_node("voronoi", (0, 0), "province_cells", {"cell_size": 40.0, "wobble": 0.0})
    fix = g.add_node("make_contiguous", (260, 0), "contiguous")
    thin = g.add_node("filter_thin", (520, 0), "filter_thin")
    out = g.add_node("province_output", (780, 0), "OUT")
    g.connect(cells.id, "cell_id", fix.id, "cells")
    g.connect(fix.id, "cells", thin.id, "cells")
    g.connect(thin.id, "cells", out.id, "cells")
    return g


def _default_fractal_borders() -> Graph:
    g = Graph()
    warp = g.add_node("fractal", (-260, 0), "rough_warp", {"scale": 120.0, "warp_strength": 20.0, "octaves": 5})
    cells = g.add_node("voronoi", (0, 0), "province_cells", {"cell_size": 45.0, "wobble": 0.2})
    fix = g.add_node("make_contiguous", (260, 0), "contiguous")
    thin = g.add_node("filter_thin", (520, 0), "filter_thin")
    out = g.add_node("province_output", (780, 0), "OUT")
    g.connect(warp.id, "warp", cells.id, "warp")
    g.connect(cells.id, "cell_id", fix.id, "cells")
    g.connect(fix.id, "cells", thin.id, "cells")
    g.connect(thin.id, "cells", out.id, "cells")
    return g


def _default_even_cells() -> Graph:
    """Warped Voronoi cells, evened out (Lloyd relaxation), then made valid."""
    g = Graph()
    warp = g.add_node("fractal", (-520, 0), "border_warp", {"scale": 60.0, "warp_strength": 12.0, "octaves": 3})
    cells = g.add_node("voronoi", (-260, 0), "province_cells", {"cell_size": 40.0, "wobble": 0.1})
    even = g.add_node("equalise_sizes", (0, 0), "even_sizes", {"strength": 0.6, "method": "Lloyd relaxation"})
    fix = g.add_node("make_contiguous", (260, 0), "contiguous")
    thin = g.add_node("filter_thin", (520, 0), "filter_thin")
    out = g.add_node("province_output", (780, 0), "OUT")
    g.connect(warp.id, "warp", cells.id, "warp")
    g.connect(cells.id, "cell_id", even.id, "cells")
    g.connect(even.id, "cells", fix.id, "cells")
    g.connect(fix.id, "cells", thin.id, "cells")
    g.connect(thin.id, "cells", out.id, "cells")
    return g


def _default_state_split() -> Graph:
    """Splits the selected states (not provinces) into new states along whole provinces."""
    g = Graph()
    warp = g.add_node("fractal", (-260, 0), "border_warp", {"scale": 150.0, "warp_strength": 25.0, "octaves": 3})
    cells = g.add_node("voronoi", (0, 0), "state_cells", {"cell_size": 130.0, "wobble": 0.0})
    out = g.add_node("state_split_output", (260, 0), "STATES", {"min_provinces": 3})
    g.connect(warp.id, "warp", cells.id, "warp")
    g.connect(cells.id, "cell_id", out.id, "cells")
    return g


COAST_DENSITY = """# Coast-hugging density: small provinces on the coast, bigger ones inland.
# Plain nodes only see pixels; this needs the province graph (who touches whom),
# steps-from-the-sea along it, and merging cells that grow as groups.
cells = elements()
coast = [e for e in cells if is_coastal(e)]
steps = bfs(coast)                      # cell -> steps from the nearest coastal cell
base = median_area()

# Union-find: every cell starts as its own group.
root = {e: e for e in cells}
size = {e: attr(e, "area") for e in cells}

def find(e):
    while root[e] != e:
        root[e] = root[root[e]]          # path halving keeps it fast
        e = root[e]
    return e

# Smallest cells first: grow each group until it reaches its target size,
# always taking the smallest neighbouring group (keeps sizes even).
for e in sorted(cells, key=lambda c: attr(c, "area")):
    r = find(e)
    target = base * (1 + 0.8 * steps.get(e, 3))   # 1x on the coast, ~2x one step in, ...
    if size[r] >= target:
        continue
    best = None
    for n in neighbours(e):
        q = find(n)
        if q != r and (best is None or size[q] < size[best]):
            best = q
    if best is not None:
        root[r] = best
        size[best] += size[r]

for e in cells:
    setattr(e, "id", find(e))
"""

VP_STATES = """# New states grow outward from victory-point cities, along the province graph.
# Plain nodes can't read victory points or walk neighbours; this does both.
cells = elements()
seeds = [e for e in cells if vp(attr(e, "province")) > 0]

if len(seeds) < 2:
    # No victory points here: spread seeds evenly instead (farthest-point sampling
    # in steps, so seeds never sit on two sides of a narrow strait).
    seeds = [cells[0]] if cells else []
    while len(seeds) < max(2, len(cells) // 35):
        d = bfs(seeds)
        far = max(cells, key=lambda c: d.get(c, 0))
        if d.get(far, 0) <= 1:
            break
        seeds.append(far)

# Multi-source flood fill: each cell joins the seed whose wave reaches it first;
# nearer neighbours go first so the fronts stay round.
owner = {s: s for s in seeds}
frontier = list(seeds)
while frontier:
    nxt = []
    for e in frontier:
        for n in sorted(neighbours(e), key=lambda c: distance(e, c)):
            if n not in owner:
                owner[n] = owner[e]
                nxt.append(n)
    frontier = nxt

for e in cells:
    setattr(e, "id", owner.get(e, e))
"""

STATE_RULES = """# Per-state split rules for the State Split Output.
# Coastal states may keep small coastal pieces; inland ones need bigger pieces,
# and no state is cut into more pieces than its manpower supports.
@min_provinces = 2 if @coastal else 4
@max_states = clamp(round(@manpower / 150000), 1, 8)
"""


def _default_wrangle_showcase() -> Graph:
    """Both outputs, each driven by Wrangle nodes doing graph work plain nodes can't."""
    g = Graph()
    # Province branch: fine cells -> coast-density merge -> clean-up -> Province Output
    fine = g.add_node("voronoi", (-260, 0), "fine_cells", {"cell_size": 22.0, "wobble": 0.1})
    dens = g.add_node("province_wrangle", (0, 0), "coast_density", {"run_over": "Once", "code": COAST_DENSITY})
    fix = g.add_node("make_contiguous", (260, 0), "contiguous")
    thin = g.add_node("filter_thin", (520, 0), "filter_thin")
    out = g.add_node("province_output", (780, 0), "OUT")
    g.connect(fine.id, "cell_id", dens.id, "cells")
    g.connect(dens.id, "cells", fix.id, "cells")
    g.connect(fix.id, "cells", thin.id, "cells")
    g.connect(thin.id, "cells", out.id, "cells")
    # State branch: cells -> grow states from VP cities -> State Split Output (+ per-state rules)
    scells = g.add_node("voronoi", (-260, 420), "state_seed_cells", {"cell_size": 30.0, "wobble": 0.0})
    grow = g.add_node("province_wrangle", (0, 420), "grow_from_cities", {"run_over": "Once", "code": VP_STATES})
    rules = g.add_node("state_wrangle", (260, 640), "split_rules", {"run_over": "Each element", "code": STATE_RULES})
    states = g.add_node("state_split_output", (520, 420), "STATES", {"min_provinces": 3})
    g.connect(scells.id, "cell_id", grow.id, "cells")
    g.connect(grow.id, "cells", states.id, "cells")
    g.connect(rules.id, "min_provinces", states.id, "min_provinces")
    g.connect(rules.id, "max_states", states.id, "max_states")
    return g


DEFAULTS = {
    "voronoi_perlin": _default_voronoi_perlin,
    "plain_voronoi": _default_plain_voronoi,
    "fractal_borders": _default_fractal_borders,
    "even_cells": _default_even_cells,
    "state_split": _default_state_split,
    "wrangle_showcase": _default_wrangle_showcase,
}
# Built-in presets that no longer ship (they used removed nodes). An unchanged copy is moved
# to a .bak file; one the user saved themselves (newer format) is left alone.
RETIRED = {"density_cells"}


PRESET_FORMAT = 6  # bump when the built-in presets change (5: Filter Thin Parts before the output,
# 6: new defaults: filter skips live previews, Equalise removes provinces below the median)
OLD_DEFAULTS = {"voronoi_perlin", "plain_voronoi", "fractal_borders"}  # shipped before density_cells


def ensure_default_presets() -> None:
    """Write the built-in presets if the folder has none (so deleting one by hand sticks), and
    refresh built-in presets saved by an older version, keeping a .bak of the old file."""
    existing = set(list_presets())
    for name in RETIRED & existing:
        path = preset_path(name)
        try:
            version = json.loads(path.read_text(encoding="utf-8")).get("preset_format", 1)
        except (OSError, json.JSONDecodeError):
            continue
        if version < 4:
            path.replace(path.with_name(f"{path.stem}.v{version}.json.bak"))
    for name, build in DEFAULTS.items():
        path = preset_path(name)
        if existing and name not in existing and name in OLD_DEFAULTS:
            continue  # the user deleted it on purpose
        if path.exists():
            try:
                version = json.loads(path.read_text(encoding="utf-8")).get("preset_format", 1)
            except (OSError, json.JSONDecodeError):
                continue
            if version >= PRESET_FORMAT:
                continue
            path.replace(path.with_name(f"{path.stem}.v{version}.json.bak"))
        data = build().to_dict()
        data["preset_format"] = PRESET_FORMAT
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
