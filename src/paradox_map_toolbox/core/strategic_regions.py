"""Strategic regions (map/strategicregions/*.txt): which region every province is in, a map
layer of them, and a check that every state lies in exactly one region (HoI4 logs an error
and misbehaves when a state's provinces are spread over several)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .pdx_script import Block, parse_file


@dataclass
class Region:
    id: int
    name: str
    file: Path
    provinces: list[int]


@dataclass
class Regions:
    regions: dict[int, Region] = field(default_factory=dict)
    region_of: dict[int, int] = field(default_factory=dict)        # province -> region (the last file wins)
    listed_in: dict[int, list[int]] = field(default_factory=dict)   # province -> every region listing it
    errors: list[str] = field(default_factory=list)


def load_regions(files) -> Regions:
    """Read every strategic region file (mod first, then game, as the game does). Cached on files."""
    cache = getattr(files, "_regions", None)
    if cache is not None:
        return cache
    out = Regions()
    try:
        paths = files.resolver.directory_files("map/strategicregions")
    except Exception as exc:  # noqa: BLE001
        paths = []
        out.errors.append(f"Couldn't list map/strategicregions: {exc}")
    for path in paths:
        try:
            root = parse_file(path)
        except Exception as exc:  # noqa: BLE001 - one broken file shouldn't hide the others
            out.errors.append(f"{path.name} couldn't be read: {exc}")
            continue
        for key, b in root:
            if key != "strategic_region" or not isinstance(b, Block):
                continue
            try:
                rid = int(str(b.get("id", "")))
            except ValueError:
                out.errors.append(f"{path.name}: a strategic region without a valid id.")
                continue
            provs = b.get("provinces")
            pids = [int(v) for v in provs.values() if str(v).isdigit()] if isinstance(provs, Block) else []
            out.regions[rid] = Region(rid, str(b.get("name", f"STRATEGICREGION_{rid}")).strip('"'), path, pids)
            for p in pids:
                out.region_of[p] = rid
                out.listed_in.setdefault(p, []).append(rid)
    try:
        files._regions = out
    except AttributeError:
        pass
    return out


def _majority(a: np.ndarray, b: np.ndarray) -> dict[int, int]:
    pairs, counts = np.unique(np.stack([a, b], axis=1), axis=0, return_counts=True)
    order = np.lexsort((-counts, pairs[:, 0]))
    pairs = pairs[order]
    first = np.ones(len(pairs), dtype=bool)
    first[1:] = pairs[1:, 0] != pairs[:-1, 0]
    return dict(zip(pairs[first, 0].tolist(), pairs[first, 1].tolist()))


def region_per_color(model, orig, regions: Regions) -> np.ndarray:
    """Strategic region (or -1) of each of model's unique province colours. Provinces that were
    regenerated take the region of the original province they mostly cover; a state with a
    strategic_region set (by the fix) puts all its provinces there."""
    n = len(model.index.colors)
    out = np.full(n, -1, dtype=np.int64)
    pid = model.province_of
    if orig is None or orig is model or model.index is orig.index:
        for u in range(n):
            if pid[u] >= 0:
                out[u] = regions.region_of.get(int(pid[u]), -1)
    else:
        old = orig.province_of[orig.index.inverse].astype(np.int64).ravel()
        cur = model.index.inverse.astype(np.int64).ravel()
        same = np.zeros(n, dtype=bool)
        # Provinces whose ID still exists on the map keep their own region.
        known = set(int(p) for p in orig.province_of.tolist() if p >= 0)
        for u in range(n):
            p = int(pid[u])
            if p >= 0 and p in known and p in regions.region_of:
                out[u] = regions.region_of[p]
                same[u] = True
        todo = ~same[cur]
        if todo.any():
            for u, o in _majority(cur[todo], old[todo]).items():
                out[u] = regions.region_of.get(int(o), -1)
    for u in range(n):
        sid = int(model.state_of[u])
        if sid >= 0:
            forced = getattr(model.states.get(sid), "strategic_region", None)
            if forced is not None:
                out[u] = forced
    return out


def region_colors(region_of_color: np.ndarray, water: np.ndarray) -> np.ndarray:
    """A colour per unique province colour: one per region (land bright, sea dark), grey if none."""
    rid = region_of_color
    rng = np.random.default_rng(0)
    out = np.empty((len(rid), 3), dtype=np.uint8)
    for r in np.unique(rid).tolist():
        sel = rid == r
        if r < 0:
            out[sel] = (255, 0, 255)  # in no region
            continue
        h = np.random.default_rng(int(r) * 7919 + 17).random(3)
        land = (60 + h * 170).astype(np.uint8)
        sea = (20 + h * 60).astype(np.uint8)
        sea[2] = 90 + int(h[2] * 80)
        out[sel & ~water] = land
        out[sel & water] = sea
    del rng
    return out


@dataclass
class RegionCheck:
    split_states: dict[int, dict[int, int]]   # state -> {region: provinces in it}
    fixes: dict[int, int]                     # state -> region it should all go to
    homeless: list[int]                       # land provinces in no region
    homeless_sea: list[int]
    duplicates: dict[int, list[int]]          # province -> regions listing it (in the files)

    @property
    def ok(self) -> bool:
        return not (self.split_states or self.homeless or self.homeless_sea or self.duplicates)


def check_regions(model, orig, regions: Regions) -> RegionCheck:
    rid = region_per_color(model, orig, regions)
    sizes = np.bincount(model.index.inverse.ravel(), minlength=len(rid))
    per_state: dict[int, dict[int, int]] = {}
    pixels: dict[tuple[int, int], int] = {}
    homeless, homeless_sea = [], []
    sea_types = {"sea"}
    types = {info["id"]: info["type"] for info in model.definitions.values()}
    for u in range(len(rid)):
        p = int(model.province_of[u])
        if p < 0:
            continue
        r = int(rid[u])
        sid = int(model.state_of[u])
        if r < 0:
            (homeless_sea if types.get(p) in sea_types else homeless).append(p)
        if sid < 0 or r < 0:
            continue
        per_state.setdefault(sid, {})
        per_state[sid][r] = per_state[sid].get(r, 0) + 1
        pixels[(sid, r)] = pixels.get((sid, r), 0) + int(sizes[u])
    split = {s: d for s, d in per_state.items() if len(d) > 1}
    # The region with most of the state's provinces (then most of its area) gets all of it.
    fixes = {s: max(d, key=lambda r: (d[r], pixels[(s, r)])) for s, d in split.items()}
    current = {int(p) for p in model.province_of.tolist() if p >= 0}
    dup = {p: rs for p, rs in regions.listed_in.items() if len(set(rs)) > 1 and p in current}
    return RegionCheck(split, fixes, sorted(set(homeless)), sorted(set(homeless_sea)), dup)


def add_region_layer(model, orig, regions: Regions) -> None:
    """Add the "regions" map layer (and its smoothing lookup) to model."""
    from .map_layers import _render

    rid = region_per_color(model, orig, regions)
    water = np.asarray(model.water_of, dtype=bool)
    colors = region_colors(rid, water)
    # Group = region (+ water flag), so region borders (not province borders) get darkened.
    keys = rid * 2 + water.astype(np.int64)
    _, group = np.unique(keys, return_inverse=True)
    group = group.astype(np.int32)
    palette = np.zeros((int(group.max()) + 1 if len(group) else 1, 3), dtype=np.uint8)
    palette[group] = colors
    model.layers["regions"] = _render(model.index, group, palette)
    model.lookups["regions"] = (colors, group)
    model.region_of_color = rid
