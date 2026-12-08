"""Railways and supply nodes on a province graph.

HoI4 reads every line of map/railways.txt as `level count p1 p2 ... pn`, and each pair of
consecutive provinces has to be two land provinces that touch; map/supply_nodes.txt is
`level province`, on a land province. This module

- re-routes railways whose provinces no longer touch after provinces were regenerated
  (`RailRouter.repair`), along the shortest chain of touching land provinces, and
- builds a whole network for a generated map (`generate_network`): a supply node in every
  state, joined by railways along a minimum spanning tree per landmass.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np

# Rails avoid rough ground a little (cost per pixel of distance).
TERRAIN_COST = {"mountain": 2.0, "hills": 1.4, "marsh": 1.6, "jungle": 1.6, "forest": 1.2, "desert": 1.2}


def pixel_adjacency(labels: np.ndarray, wrap_x: bool = False) -> set[tuple[int, int]]:
    """(a, b) pairs, a < b, of labels that touch (4-neighbour). Negative labels are ignored."""
    parts = [(labels[:, 1:], labels[:, :-1]), (labels[1:, :], labels[:-1, :])]
    if wrap_x:
        parts.append((labels[:, :1], labels[:, -1:]))
    out: set[tuple[int, int]] = set()
    for a, b in parts:
        m = (a != b) & (a >= 0) & (b >= 0)
        if m.any():
            pairs = np.unique(np.sort(np.stack([a[m], b[m]], axis=1), axis=1), axis=0)
            out.update(map(tuple, pairs.tolist()))
    return out


def centroids(labels: np.ndarray) -> dict[int, tuple[float, float]]:
    """Label -> (x, y) centre of its pixels (labels >= 0 only)."""
    h, w = labels.shape
    flat = labels.ravel().astype(np.int64)
    ok = flat >= 0
    flat = flat[ok]
    if not flat.size:
        return {}
    ys, xs = np.divmod(np.flatnonzero(ok), w)
    n = int(flat.max()) + 1
    cnt = np.bincount(flat, minlength=n)
    cx = np.bincount(flat, xs, n) / np.maximum(cnt, 1)
    cy = np.bincount(flat, ys, n) / np.maximum(cnt, 1)
    return {int(i): (float(cx[i]), float(cy[i])) for i in np.flatnonzero(cnt)}


@dataclass
class RailRouter:
    """Land province graph: which provinces touch, where they are, what they cost to cross."""
    adjacent: set[tuple[int, int]]
    centre: dict[int, tuple[float, float]]
    land: set[int]
    cost: dict[int, float] = field(default_factory=dict)  # per-province multiplier (default 1)
    width: int | None = None  # map width when the map wraps east-west
    neighbours: dict[int, list[int]] = field(init=False)

    def __post_init__(self) -> None:
        nb: dict[int, list[int]] = {}
        for a, b in self.adjacent:
            if a in self.land and b in self.land:
                nb.setdefault(a, []).append(b)
                nb.setdefault(b, []).append(a)
        self.neighbours = nb

    def components(self) -> dict[int, int]:
        """Land province -> landmass number (provinces joined by touching land)."""
        comp: dict[int, int] = {}
        for start in self.land:
            if start in comp:
                continue
            k = len(comp)
            comp[start] = k
            stack = [start]
            while stack:
                u = stack.pop()
                for v in self.neighbours.get(u, ()):
                    if v not in comp:
                        comp[v] = k
                        stack.append(v)
        return comp

    def touches(self, a: int, b: int) -> bool:
        return (min(a, b), max(a, b)) in self.adjacent

    def _dist(self, a: int, b: int) -> float:
        (ax, ay), (bx, by) = self.centre.get(a, (0.0, 0.0)), self.centre.get(b, (0.0, 0.0))
        dx = abs(ax - bx)
        if self.width:
            dx = min(dx, self.width - dx)
        return math.hypot(dx, ay - by)

    def route(self, a: int, b: int, avoid: set[int] = frozenset(), max_nodes: int = 200_000) -> list[int] | None:
        """Cheapest chain of touching land provinces from a to b (both included), or None.
        Provinces in `avoid` are only used when there's no other way."""
        if a == b:
            return [a]
        if a not in self.neighbours or b not in self.neighbours:
            return None
        for penalty in ((4.0, 1.0) if avoid else (1.0,)):
            best = {a: 0.0}
            prev: dict[int, int] = {}
            heap = [(self._dist(a, b), 0.0, a)]
            seen = 0
            while heap:
                _, g, u = heapq.heappop(heap)
                if u == b:
                    path = [b]
                    while path[-1] != a:
                        path.append(prev[path[-1]])
                    return path[::-1]
                if g > best.get(u, math.inf):
                    continue
                seen += 1
                if seen > max_nodes:
                    break
                for v in self.neighbours[u]:
                    step = self._dist(u, v) * 0.5 * (self.cost.get(u, 1.0) + self.cost.get(v, 1.0))
                    if v in avoid and v != b:
                        step *= penalty
                    ng = g + step
                    if ng < best.get(v, math.inf):
                        best[v] = ng
                        prev[v] = u
                        heapq.heappush(heap, (ng + self._dist(v, b), ng, v))
        return None

    def repair(self, provs: list[int], keep: set[tuple[int, int]] = frozenset()) -> tuple[list[int], bool]:
        """Make every consecutive pair touch by routing between pairs that don't. Pairs in `keep`
        stay as they are (links that were already like that in the original map). Returns the
        new chain and whether every gap could be closed."""
        out: list[int] = []
        ok = True
        for p in provs:
            if p not in self.land:
                continue  # a railway can't run through water
            if not out:
                out.append(p)
                continue
            q = out[-1]
            if p == q:
                continue
            if self.touches(q, p) or (min(q, p), max(q, p)) in keep:
                out.append(p)
                continue
            path = self.route(q, p, avoid=set(out))
            if path is None:
                ok = False
                out.append(p)
            else:
                out.extend(path[1:])
        return remove_loops(out), ok


class RailFixer:
    """Rewrites supply_nodes.txt / railways.txt lines of the original map for the edited one.
    labels: final province ID per pixel; rid: current ID -> final ID; ref: original ID -> final
    ID (None if gone); unchanged: original IDs whose province is pixel for pixel the same."""

    def __init__(self, model, labels: np.ndarray, rid, ref, unchanged: set[int]) -> None:
        info = {rid(i["id"]): i for i in model.definitions.values()}
        self.router = RailRouter(
            pixel_adjacency(labels), centroids(labels),
            {p for p, i in info.items() if i.get("type") == "land"},
            {p: TERRAIN_COST.get(str(i.get("terrain", "")), 1.0) for p, i in info.items()},
        )
        self.ref, self.unchanged = ref, unchanged
        self.stats = {"supply_dropped": 0, "supply_merged": 0, "rail_dropped": 0, "rerouted": 0, "broken": 0}
        self._supply_seen: set[int] = set()

    def fix_supply(self, line: str):
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            p = self.ref(int(parts[1]))
            if p is None or p not in self.router.land:
                self.stats["supply_dropped"] += 1
                return None
            if p in self._supply_seen:  # two old nodes now in one province
                self.stats["supply_merged"] += 1
                return None
            self._supply_seen.add(p)
            return f"{parts[0]} {p}"
        return line

    def fix_rail(self, line: str):
        parts = line.split()
        if len(parts) < 4 or not all(p.isdigit() for p in parts):
            return line
        olds = [int(p) for p in parts[2:]]
        provs = [self.ref(o) for o in olds]
        # Links between two unchanged provinces stay as they were (even if they never touched).
        keep = {(min(a, b), max(a, b)) for (a, b), (x, y) in zip(zip(provs, provs[1:]), zip(olds, olds[1:]))
                if a is not None and b is not None and x in self.unchanged and y in self.unchanged}
        mapped = [p for p in provs if p is not None]
        fixed, ok = self.router.repair(mapped, keep)
        if len(fixed) < 2:
            self.stats["rail_dropped"] += 1
            return None
        simple = [p for i, p in enumerate(mapped) if i == 0 or p != mapped[i - 1]]
        if fixed != simple:
            self.stats["rerouted"] += 1
        if not ok:
            self.stats["broken"] += 1
        return rail_line(parts[0], fixed)

    def warnings(self) -> list[str]:
        s, out = self.stats, []
        if s["supply_dropped"]:
            out.append(f"Dropped {s['supply_dropped']} supply node(s) on removed or water provinces.")
        if s["supply_merged"]:
            out.append(f"Merged {s['supply_merged']} supply node(s) that ended up in the same province as another one.")
        if s["rail_dropped"]:
            out.append(f"Dropped {s['rail_dropped']} railway(s) that no longer had two provinces.")
        if s["rerouted"]:
            out.append(f"Re-routed {s['rerouted']} railway(s) through the new provinces, so every step joins "
                       "two land provinces that touch.")
        if s["broken"]:
            out.append(f"{s['broken']} railway(s) still have a gap no land route could close (e.g. across water); "
                       "fix them in the Nudger.")
        return out


def remove_loops(provs: list[int]) -> list[int]:
    """A railway can't visit a province twice: cut out the part between two visits."""
    out: list[int] = []
    where: dict[int, int] = {}
    for p in provs:
        if p in where:
            cut = where[p]
            for q in out[cut + 1:]:
                where.pop(q, None)
            del out[cut + 1:]
            continue
        where[p] = len(out)
        out.append(p)
    return out


def rail_line(level: int | str, provs: list[int]) -> str:
    return " ".join([str(level), str(len(provs))] + [str(p) for p in provs])


# ---- Generated maps --------------------------------------------------------------------------

@dataclass
class Network:
    supply_nodes: list[int]                      # province IDs
    railways: list[tuple[int, list[int]]]        # (level, provinces)
    notes: list[str] = field(default_factory=list)

    def supply_text(self) -> str:
        return "".join(f"1 {p}\n" for p in self.supply_nodes)

    def railways_text(self) -> str:
        return "".join(rail_line(level, provs) + "\n" for level, provs in self.railways)


def _mst(points: np.ndarray, width: int | None) -> list[tuple[int, int]]:
    """Euclidean minimum spanning tree (Prim, O(n^2): fine for a few thousand states)."""
    n = len(points)
    if n < 2:
        return []
    inside = np.zeros(n, dtype=bool)
    inside[0] = True
    best = np.full(n, np.inf)
    parent = np.zeros(n, dtype=int)

    def dist(i: int) -> np.ndarray:
        dx = np.abs(points[:, 0] - points[i, 0])
        if width:
            dx = np.minimum(dx, width - dx)
        return np.hypot(dx, points[:, 1] - points[i, 1])

    d = dist(0)
    best[:] = d
    edges = []
    for _ in range(n - 1):
        cand = np.where(inside, np.inf, best)
        j = int(np.argmin(cand))
        edges.append((int(parent[j]), j))
        inside[j] = True
        d = dist(j)
        closer = ~inside & (d < best)
        best[closer] = d[closer]
        parent[closer] = j
    return edges


def _chains(edges: dict[tuple[int, int], int], stops: set[int]) -> list[list[int]]:
    """Split touching province pairs (-> level) into railway lines that end at junctions, dead
    ends, supply nodes and level changes (so no stretch of track is listed twice)."""
    nb: dict[int, list[int]] = {}
    for a, b in edges:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    ends = {p for p, n in nb.items()
            if len(n) != 2 or p in stops or len({edges[(min(p, v), max(p, v))] for v in n}) > 1}
    used: set[tuple[int, int]] = set()
    out = []

    def walk(start: int, nxt: int) -> list[int]:
        line = [start]
        prev, cur = start, nxt
        used.add((min(prev, cur), max(prev, cur)))
        while True:
            line.append(cur)
            if cur in ends:
                return line
            step = next((v for v in nb[cur] if v != prev and (min(cur, v), max(cur, v)) not in used), None)
            if step is None:
                return line
            used.add((min(cur, step), max(cur, step)))
            prev, cur = cur, step

    for s in sorted(ends):
        for v in nb[s]:
            if (min(s, v), max(s, v)) not in used:
                out.append(walk(s, v))
    for a, b in sorted(edges):  # loops with no junction at all
        if (a, b) not in used:
            out.append(walk(a, b))
    return [remove_loops(c) for c in out if len(c) >= 2]


def generate_network(router: RailRouter, states: list[tuple[list[int], int]], capitals: set[int] = frozenset(),
                     component: dict[int, int] | None = None) -> Network:
    """states: (land provinces, main province) per state. One supply node per state on its main
    province; railways join the supply nodes of each landmass along a minimum spanning tree.
    Railways between capitals (country capital provinces) are level 3, the rest level 1."""
    nodes = sorted({main for provs, main in states if main in router.land})
    comp = component if component is not None else router.components()
    by_comp: dict[int, list[int]] = {}
    for p in nodes:
        by_comp.setdefault(comp.get(p, 0), []).append(p)
    track: dict[tuple[int, int], int] = {}
    failed = 0
    for members in by_comp.values():
        pts = np.array([router.centre[p] for p in members], dtype=float).reshape(-1, 2)
        for i, j in _mst(pts, router.width):
            a, b = members[i], members[j]
            path = router.route(a, b)
            if path is None:
                failed += 1
                continue
            level = 3 if a in capitals and b in capitals else 1
            for u, v in zip(path, path[1:]):
                k = (min(u, v), max(u, v))
                track[k] = max(track.get(k, 0), level)
    lines = []
    for chain in _chains(track, set(nodes)):
        level = min(track[(min(u, v), max(u, v))] for u, v in zip(chain, chain[1:]))
        lines.append((level, chain))
    notes = []
    if failed:
        notes.append(f"{failed} railway link(s) couldn't be routed over land and were left out.")
    return Network(nodes, sorted(lines, key=lambda t: t[1]), notes)


# ---- Map overlay -----------------------------------------------------------------------------

@dataclass
class Overlay:
    railways: list[tuple[int, list[tuple[float, float]]]]  # (level, points through province centres)
    hubs: list[tuple[float, float]]
    notes: list[str] = field(default_factory=list)


def _source_lines(files, key: str, rel: str) -> list[str] | None:
    from pathlib import Path
    path = files.found.get(key) if files is not None else None
    if not (path and Path(path).is_file()) and files is not None:
        hit = files.resolver.file(rel)
        path = hit[0] if hit else None
    if not path:
        return None
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    return text.splitlines()


def network_overlay(model, orig=None) -> Overlay:
    """Railways and supply hubs of the map as they'd be exported: on an edited map they go
    through the same re-routing as Export, so the overlay shows what HoI4 will get."""
    extras = getattr(model, "extras", None)
    if extras is not None and (extras.rail_edges is not None or extras.supply_nodes is not None):
        # Edited in the Tools tab: current province IDs, exported as they are.
        from .map_extras import current_rails, current_supply, province_centres
        centre = province_centres(model)
        rails = [(lv, [centre[a], centre[b]]) for (a, b), lv in current_rails(model, orig).items()
                 if a in centre and b in centre]
        hubs = [centre[p] for p in current_supply(model, orig) if p in centre]
        return Overlay(rails, hubs, [])
    from .export import province_match
    orig = orig if orig is not None else model
    m = province_match(model, orig)
    labels = m.fin.reshape(model.index.inverse.shape)
    fixer = RailFixer(model, labels, m.rid, m.ref, m.unchanged_old)
    centre = fixer.router.centre
    notes = []
    rails = []
    lines = _source_lines(model.files, "railways", "map/railways.txt")
    if lines is None:
        notes.append("no railways.txt found in the mod or the game")
    for line in lines or ():
        new = fixer.fix_rail(line)
        parts = (new or "").split()
        if len(parts) >= 4 and all(p.isdigit() for p in parts):
            pts = [centre[p] for p in map(int, parts[2:]) if p in centre]
            if len(pts) >= 2:
                rails.append((int(parts[0]), pts))
    hubs = []
    lines = _source_lines(model.files, "supply_nodes", "map/supply_nodes.txt")
    if lines is None:
        notes.append("no supply_nodes.txt found in the mod or the game")
    for line in lines or ():
        parts = (fixer.fix_supply(line) or "").split()
        if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) in centre:
            hubs.append(centre[int(parts[1])])
    if fixer.stats["broken"]:
        notes.append(f"{fixer.stats['broken']} railway(s) have a gap no land route could close")
    return Overlay(rails, hubs, notes)
