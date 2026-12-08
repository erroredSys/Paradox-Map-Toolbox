"""Map data the Tools tab edits that isn't part of provinces.bmp / definition.csv / states:
railways, supply hubs, adjacencies, terrain.bmp, trees.bmp and victory point names.

A MapExtras is never changed in place: every edit makes a new one (dataclasses.replace), so
undo snapshots can keep the old one. A field that is None means "not edited: use the mod's
(or the game's) file as it is". Province IDs in here are the IDs of the current map (the same
IDs as model.definitions), and export renumbers them like everything else.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class AdjRow:
    """One line of map/adjacencies.csv."""
    frm: int
    to: int
    kind: str = "sea"          # "" (land), "sea", "impassable", "lake"
    through: int = -1
    start_x: int = -1
    start_y: int = -1
    stop_x: int = -1
    stop_y: int = -1
    rule: str = ""
    comment: str = ""

    def line(self, rid=lambda p: p) -> str:
        def r(p: int) -> str:
            return str(rid(p)) if p >= 0 else str(p)
        return ";".join([r(self.frm), r(self.to), self.kind, r(self.through), str(self.start_x), str(self.start_y),
                         str(self.stop_x), str(self.stop_y), self.rule, self.comment])


ADJ_HEADER = "From;To;Type;Through;start_x;start_y;stop_x;stop_y;adjacency_rule_name;Comment"
# HoI4 stops reading adjacencies.csv at this line; without it the game can crash on load.
ADJ_TERMINATOR = "-1;-1;;-1;-1;-1;-1;-1;-1"
ADJ_TYPES = ("sea", "impassable", "", "lake")


@dataclass(frozen=True)
class MapExtras:
    rail_edges: dict | None = None       # (a, b) with a < b -> railway level (1..5)
    supply_nodes: tuple | None = None    # sorted province IDs with a supply hub
    adjacencies: tuple | None = None     # AdjRow, in file order
    terrain_idx: np.ndarray | None = field(default=None, compare=False)   # terrain.bmp palette indices
    terrain_palette: np.ndarray | None = field(default=None, compare=False)
    trees_idx: np.ndarray | None = field(default=None, compare=False)     # trees.bmp palette indices
    trees_palette: np.ndarray | None = field(default=None, compare=False)
    vp_names: dict = field(default_factory=dict)  # province -> victory point name (localisation)

    def replace(self, **changes) -> "MapExtras":
        return dataclasses.replace(self, **changes)

    @property
    def edited(self) -> bool:
        return any(v is not None for v in (self.rail_edges, self.supply_nodes, self.adjacencies,
                                            self.terrain_idx, self.trees_idx)) or bool(self.vp_names)


# ---- Reading the mod's files ---------------------------------------------------------------

def read_lines(files, key: str, rel: str) -> list[str] | None:
    """Lines of a map file (mod first, then game), or None when there's none."""
    path = None
    found = getattr(files, "found", {}) or {}
    if key in found and Path(found[key]).is_file():
        path = Path(found[key])
    elif files is not None:
        hit = files.resolver.file(rel)
        path = hit[0] if hit else None
    if path is None:
        return None
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc).splitlines()
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1").splitlines()


def parse_rail_edges(lines) -> dict[tuple[int, int], int]:
    edges: dict[tuple[int, int], int] = {}
    for line in lines or ():
        parts = line.split("#")[0].split()
        if len(parts) < 4 or not all(p.isdigit() for p in parts):
            continue
        level = int(parts[0])
        provs = [int(p) for p in parts[2:]]
        for a, b in zip(provs, provs[1:]):
            if a != b:
                k = (min(a, b), max(a, b))
                edges[k] = max(edges.get(k, 0), level)
    return edges


def parse_supply(lines) -> list[int]:
    out = []
    for line in lines or ():
        parts = line.split("#")[0].split()
        if len(parts) == 2 and parts[1].isdigit():
            out.append(int(parts[1]))
    return out


def _int(s: str, default: int = -1) -> int:
    try:
        return int(s.strip())
    except (ValueError, AttributeError):
        return default


def parse_adjacencies(lines) -> list[AdjRow]:
    """Rows of adjacencies.csv up to the -1 terminator (header and comment lines skipped)."""
    rows = []
    for line in lines or ():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split(";")
        if not parts[0].strip().lstrip("-").isdigit():
            continue  # header
        if parts[0].strip() == "-1":
            break
        parts += [""] * (10 - len(parts))
        rows.append(AdjRow(_int(parts[0]), _int(parts[1]), parts[2].strip(), _int(parts[3]), _int(parts[4]),
                           _int(parts[5]), _int(parts[6]), _int(parts[7]), parts[8].strip(),
                           ";".join(parts[9:]).strip()))
    return rows


def adjacencies_text(rows, rid=lambda p: p) -> str:
    """adjacencies.csv as HoI4 wants it: header, rows, the -1 line, then a comment line."""
    out = [ADJ_HEADER] + [r.line(rid) for r in rows] + [ADJ_TERMINATOR]
    return "\n".join(out) + "\n"


def read_indexed_bmp(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """(palette indices, 256x3 palette) of an 8-bit indexed BMP, or None if it isn't one."""
    from PIL import Image
    with Image.open(path) as img:
        if img.mode != "P":
            return None
        idx = np.array(img, dtype=np.uint8)
        pal = np.array(img.getpalette() or [], dtype=np.uint8)
    pal = np.resize(np.concatenate([pal, np.zeros(768, dtype=np.uint8)])[:768], (256, 3)).copy()
    return idx, pal


def write_indexed_bmp(path: Path, idx: np.ndarray, palette: np.ndarray) -> None:
    """8-bit indexed, uncompressed BMP (what HoI4 reads for terrain.bmp and trees.bmp)."""
    from PIL import Image
    img = Image.fromarray(np.ascontiguousarray(idx, dtype=np.uint8), mode="P")
    img.putpalette(np.asarray(palette, dtype=np.uint8).reshape(-1).tolist()[:768])
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="BMP")


def indexed_bmp_bytes(idx: np.ndarray, palette: np.ndarray) -> bytes:
    import io
    from PIL import Image
    img = Image.fromarray(np.ascontiguousarray(idx, dtype=np.uint8), mode="P")
    img.putpalette(np.asarray(palette, dtype=np.uint8).reshape(-1).tolist()[:768])
    buf = io.BytesIO()
    img.save(buf, format="BMP")
    return buf.getvalue()


# ---- Current values (edited, else from the files, moved onto the current provinces) ---------

def _from_files_matcher(model, orig):
    """original ID -> current ID, for files that use the loaded map's IDs. Identity when the
    provinces weren't changed since loading."""
    if orig is None or orig is model or np.array_equal(orig.layers["provinces"], model.layers["provinces"]):
        return lambda p: p
    from .export import province_match
    m = province_match(model, orig)
    back = {v: k for k, v in m.remap.items()}  # final ID -> current ID

    def ref(p: int):
        f = m.ref(p)
        return None if f is None else back.get(f, f)
    return ref


def current_rails(model, orig=None) -> dict[tuple[int, int], int]:
    ex = model.extras
    if ex.rail_edges is not None:
        return ex.rail_edges
    cache = _cache(model, "rails")
    if cache is None:
        edges = parse_rail_edges(read_lines(model.files, "railways", "map/railways.txt"))
        ref = _from_files_matcher(model, orig)
        out: dict[tuple[int, int], int] = {}
        for (a, b), lv in edges.items():
            a2, b2 = ref(a), ref(b)
            if a2 is None or b2 is None or a2 == b2:
                continue
            k = (min(a2, b2), max(a2, b2))
            out[k] = max(out.get(k, 0), lv)
        cache = _store(model, "rails", out)
    return cache


def current_supply(model, orig=None) -> tuple[int, ...]:
    ex = model.extras
    if ex.supply_nodes is not None:
        return ex.supply_nodes
    cache = _cache(model, "supply")
    if cache is None:
        ref = _from_files_matcher(model, orig)
        cache = _store(model, "supply", tuple(sorted({q for p in parse_supply(
            read_lines(model.files, "supply_nodes", "map/supply_nodes.txt")) if (q := ref(p)) is not None})))
    return cache


def current_adjacencies(model, orig=None) -> tuple[AdjRow, ...]:
    ex = model.extras
    if ex.adjacencies is not None:
        return ex.adjacencies
    cache = _cache(model, "adj")
    if cache is None:
        ref = _from_files_matcher(model, orig)
        rows = []
        for r in parse_adjacencies(read_lines(model.files, "adjacencies", "map/adjacencies.csv")):
            ids = [r.frm, r.to, r.through]
            new = [(ref(p) if p >= 0 else p) for p in ids]
            if any(n is None for n in new):
                continue
            rows.append(dataclasses.replace(r, frm=new[0], to=new[1], through=new[2]))
        cache = _store(model, "adj", tuple(rows))
    return cache


def current_terrain(model) -> tuple[np.ndarray, np.ndarray] | None:
    """terrain.bmp (indices, palette) as edited, else from the file (None if there's no usable one)."""
    ex = model.extras
    if ex.terrain_idx is not None:
        return ex.terrain_idx, ex.terrain_palette
    cache = _cache(model, "terrain")
    if cache is None:
        path = model.files.found.get("terrain") if model.files is not None else None
        got = None
        if path and Path(path).is_file():
            try:
                got = read_indexed_bmp(Path(path))
            except OSError:
                got = None
            if got is not None and got[0].shape != model.index.inverse.shape:
                got = None
        cache = _store(model, "terrain", got or False)
    return cache or None


def current_trees(model) -> tuple[np.ndarray, np.ndarray] | None:
    ex = model.extras
    if ex.trees_idx is not None:
        return ex.trees_idx, ex.trees_palette
    cache = _cache(model, "trees")
    if cache is None:
        path = model.files.found.get("tree_definition") if model.files is not None else None
        got = None
        if path and Path(path).is_file():
            try:
                got = read_indexed_bmp(Path(path))
            except OSError:
                got = None
        cache = _store(model, "trees", got or False)
    return cache or None


def _cache(model, key):
    """Values read from files are cached per provinces map (the index is shared between models
    that only differ in states/terrain/extras)."""
    store = getattr(model.index, "_extras_cache", None)
    return None if store is None else store.get(key)


def _store(model, key, value):
    store = getattr(model.index, "_extras_cache", None)
    if store is None:
        store = {}
        try:
            model.index._extras_cache = store
        except AttributeError:
            return value
    store[key] = value
    return value


# ---- Province geometry helpers (cached per provinces map) ------------------------------------

def province_labels(model) -> np.ndarray:
    """Province ID per pixel (-1 for colours not in definition.csv)."""
    cache = _cache(model, "labels")
    if cache is None:
        cache = _store(model, "labels", model.province_of[model.index.inverse])
    return cache


def province_centres(model) -> dict[int, tuple[float, float]]:
    cache = _cache(model, "centres")
    if cache is None:
        from .railways import centroids
        cache = _store(model, "centres", centroids(province_labels(model)))
    return cache


def province_adjacency(model) -> set[tuple[int, int]]:
    cache = _cache(model, "adjacent")
    if cache is None:
        from .railways import pixel_adjacency
        cache = _store(model, "adjacent", pixel_adjacency(province_labels(model)))
    return cache


def color_bboxes(model) -> list:
    """Bounding box (y0, y1, x0, x1) of every unique colour of provinces.bmp."""
    cache = _cache(model, "bboxes")
    if cache is None:
        from scipy import ndimage
        slices = ndimage.find_objects(model.index.inverse + 1, max_label=len(model.index.colors))
        boxes = [(s[0].start, s[0].stop, s[1].start, s[1].stop) if s is not None else None for s in slices]
        cache = _store(model, "bboxes", boxes)
    return cache


def province_bbox(model, pids) -> tuple[int, int, int, int] | None:
    """Union bounding box (y0, y1, x0, x1) of some provinces."""
    want = set(int(p) for p in pids)
    if not want:
        return None
    boxes = color_bboxes(model)
    hits = [boxes[u] for u, p in enumerate(model.province_of.tolist()) if p in want and boxes[u] is not None]
    if not hits:
        return None
    return (min(b[0] for b in hits), max(b[1] for b in hits), min(b[2] for b in hits), max(b[3] for b in hits))


def rail_router(model):
    from .railways import TERRAIN_COST, RailRouter
    info = model.province_info
    return RailRouter(province_adjacency(model), province_centres(model),
                      {p for p, i in info.items() if i.get("type") == "land"},
                      {p: TERRAIN_COST.get(str(i.get("terrain", "")), 1.0) for p, i in info.items()})


# ---- After Regenerate: move edited extras onto the new provinces ------------------------------

def overlap_map(old_model, new_model) -> dict[int, int]:
    """old province ID -> new province ID covering most of it."""
    k = len(new_model.index.colors)
    cell, n = np.unique(old_model.index.inverse.ravel().astype(np.int64) * k + new_model.index.inverse.ravel(),
                        return_counts=True)
    o, nn = old_model.province_of[cell // k], new_model.province_of[cell % k]
    best: dict[int, tuple[int, int]] = {}
    for a, b, c in zip(o.tolist(), nn.tolist(), n.tolist()):
        if a < 0 or b < 0:
            continue
        if a not in best or c > best[a][1]:
            best[a] = (b, c)
    return {a: b for a, (b, _) in best.items()}


def remap_extras(extras: MapExtras, old_model, new_model) -> tuple[MapExtras, list[str]]:
    """Province IDs in edited railways, hubs, adjacencies and VP names moved onto the provinces
    of new_model (after Regenerate). Railway steps that no longer touch are re-routed."""
    if extras.rail_edges is None and extras.supply_nodes is None and extras.adjacencies is None \
            and not extras.vp_names:
        return extras, []
    m = overlap_map(old_model, new_model)
    notes = []
    changes = {}
    if extras.rail_edges is not None:
        router = rail_router(new_model)
        edges: dict[tuple[int, int], int] = {}
        broken = 0
        for (a, b), lv in extras.rail_edges.items():
            a2, b2 = m.get(a), m.get(b)
            if a2 is None or b2 is None or a2 == b2:
                continue
            # Steps between provinces that kept their IDs stay as they were (even ones that never touched).
            keep = (a2, b2) == (a, b) or router.touches(a2, b2)
            path = [a2, b2] if keep else router.route(a2, b2)
            if path is None:
                broken += 1
                path = [a2, b2]
            for u, v in zip(path, path[1:]):
                kk = (min(u, v), max(u, v))
                edges[kk] = max(edges.get(kk, 0), lv)
        changes["rail_edges"] = edges
        if broken:
            notes.append(f"{broken} railway step(s) couldn't be re-routed over land after the edit.")
    if extras.supply_nodes is not None:
        land = {p for p, i in new_model.province_info.items() if i.get("type") == "land"}
        changes["supply_nodes"] = tuple(sorted({m[p] for p in extras.supply_nodes if m.get(p) in land}))
    if extras.adjacencies is not None:
        rows = []
        for r in extras.adjacencies:
            ids = [m.get(p) if p >= 0 else p for p in (r.frm, r.to, r.through)]
            if any(i is None for i in ids):
                notes.append(f"Dropped adjacency {r.frm};{r.to}: its provinces were removed.")
                continue
            rows.append(dataclasses.replace(r, frm=ids[0], to=ids[1], through=ids[2]))
        changes["adjacencies"] = tuple(rows)
    if extras.vp_names:
        changes["vp_names"] = {m[p]: n for p, n in extras.vp_names.items() if p in m}
    return extras.replace(**changes), notes
