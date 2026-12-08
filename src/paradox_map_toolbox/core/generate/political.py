"""Quick generate: provinces from the density map, then states, countries and strategic regions
grown over the province adjacency graph. Pure numpy/scipy (runs in a worker thread)."""
from __future__ import annotations

import colorsys
import heapq
from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..contiguity import clean_provinces, merge_small, split_fragments
from ..province_colors import allocate_colors
from .fields import fbm
from .names import NameMaker, make_tags
from .settings import LAND_TERRAINS, TERRAINS, T, GeneratorSettings


@dataclass
class Province:
    id: int                 # 1..N, also the row in definition.csv
    color: tuple[int, int, int]
    kind: str               # "land" | "sea" | "lake"
    terrain: str
    coastal: bool
    continent: int          # 1.. for land, 0 for water
    pixels: int
    cx: float
    cy: float
    density: float          # mean density 0..1
    temperature: float
    moisture: float
    seasonality: float
    latitude: float


@dataclass
class GenState:
    id: int
    name: str
    provinces: list[int]
    manpower: int = 0
    category: str = "rural"
    owner: str = ""
    victory_points: dict[int, int] = field(default_factory=dict)
    city_names: dict[int, str] = field(default_factory=dict)


@dataclass
class Country:
    tag: str
    name: str
    color: tuple[int, int, int]
    states: list[int]
    capital: int  # state id


@dataclass
class Region:
    id: int
    name: str
    provinces: list[int]
    is_sea: bool
    weather: list[dict]  # one period per month


@dataclass
class Political:
    labels: np.ndarray            # (H, W) int32: province index (id - 1) per pixel
    provinces: list[Province]
    adjacency: np.ndarray         # (M, 2) province indices, a < b
    states: list[GenState] = field(default_factory=list)
    countries: list[Country] = field(default_factory=list)
    regions: list[Region] = field(default_factory=list)

    @property
    def rgb(self) -> np.ndarray:
        colors = np.array([p.color for p in self.provinces], dtype=np.uint8)
        return colors[self.labels]

    def state_of_province(self) -> np.ndarray:
        """Per province index: index into self.states, or -1."""
        out = np.full(len(self.provinces), -1, dtype=np.int32)
        for i, s in enumerate(self.states):
            out[np.array(s.provinces) - 1] = i
        return out


# ---- Provinces --------------------------------------------------------------------------

def _sample_seeds(mask: np.ndarray, weight: np.ndarray, n: int, rng) -> np.ndarray:
    idx = np.flatnonzero(mask)
    if n <= 0 or idx.size == 0:
        return np.zeros((0, 2))
    p = np.maximum(weight.ravel()[idx].astype(np.float64), 1e-6)
    pick = rng.choice(idx, size=min(n, idx.size), p=p / p.sum())
    y, x = np.divmod(pick, mask.shape[1])
    return np.stack([x + rng.random(len(x)) - 0.5, y + rng.random(len(y)) - 0.5], axis=1)


def _relax(seeds: np.ndarray, mask: np.ndarray, weight: np.ndarray, passes: int) -> np.ndarray:
    """Weighted Lloyd relaxation on every 2nd pixel: evens out spacing, keeps dense areas dense."""
    if passes <= 0 or len(seeds) < 2:
        return seeds
    ys, xs = np.nonzero(mask[::2, ::2])
    w = np.maximum(weight[::2, ::2][ys, xs].astype(np.float64), 1e-6)
    pts = np.stack([xs * 2.0, ys * 2.0], axis=1)
    for _ in range(passes):
        _, lab = cKDTree(seeds).query(pts, workers=-1)
        tot = np.bincount(lab, w, len(seeds))
        has = tot > 0
        seeds = seeds.copy()
        seeds[has, 0] = np.bincount(lab, w * pts[:, 0], len(seeds))[has] / tot[has]
        seeds[has, 1] = np.bincount(lab, w * pts[:, 1], len(seeds))[has] / tot[has]
    return seeds


def _assign(seeds: np.ndarray, mask: np.ndarray, noise: float, seed: int, width: int) -> np.ndarray:
    """Each mask pixel -> index of its nearest seed, measured in noise-warped space (wiggly borders)."""
    ids = np.full(mask.shape, -1, dtype=np.int64)
    if len(seeds) == 0 or not mask.any():
        return ids
    ys, xs = np.nonzero(mask)
    radius = np.sqrt(len(xs) / len(seeds) / np.pi)
    if noise > 0:
        size = max(4.0, radius * 1.6)
        wx = fbm(xs.astype(np.float32), ys.astype(np.float32), width, size, seed, 3, 0.5)
        wy = fbm(xs.astype(np.float32), ys.astype(np.float32), width, size, seed + 1, 3, 0.5)
        qx, qy = xs + wx * noise * radius, ys + wy * noise * radius
    else:
        qx, qy = xs, ys
    _, lab = cKDTree(seeds).query(np.stack([qx, qy], axis=1), workers=-1)
    ids[ys, xs] = lab
    return ids


def _renumber(ids: np.ndarray) -> tuple[np.ndarray, int]:
    out = np.full(ids.shape, -1, dtype=np.int64)
    valid = ids >= 0
    if not valid.any():
        return out, 0
    uniq, inv = np.unique(ids[valid], return_inverse=True)
    out[valid] = inv
    return out, len(uniq)


def adjacency_pairs(labels: np.ndarray, wrap_x: bool) -> np.ndarray:
    """Unique (a, b) label pairs, a < b, that touch (4-neighbour, plus across the east-west seam)."""
    parts = [(labels[:, :-1], labels[:, 1:]), (labels[:-1, :], labels[1:, :])]
    if wrap_x:
        parts.append((labels[:, -1:], labels[:, :1]))
    pairs = []
    for a, b in parts:
        diff = a != b
        pairs.append(np.stack([np.minimum(a[diff], b[diff]), np.maximum(a[diff], b[diff])], axis=1))
    allp = np.concatenate(pairs) if pairs else np.zeros((0, 2), dtype=np.int64)
    allp = allp[(allp >= 0).all(axis=1)]
    return np.unique(allp, axis=0) if len(allp) else allp.reshape(0, 2)


def generate_provinces(s: GeneratorSettings, f: dict, report=None, cancelled=None) -> Political:
    """f: full-size fields (height, terrain, density, temperature, moisture, seasonality, latitude)."""
    report = report or (lambda text, frac: None)
    cancelled = cancelled or (lambda: False)
    p, seed = s.political, s.map.seed
    rng = np.random.default_rng(seed)
    ter, dens = f["terrain"], f["density"]
    H, W = ter.shape
    ocean = ter == T["ocean"]
    lakes = ter == T["lakes"]
    # Lakes too small to be a province become land.
    lake_lab, n_lakes = ndimage.label(lakes)
    if n_lakes:
        small = np.bincount(lake_lab.ravel()) < max(p.min_province_size * 4, 40)
        small[0] = False
        lakes &= ~small[lake_lab]
        lake_lab, n_lakes = ndimage.label(lakes)
    land = ~ocean & ~lakes

    report("Placing land provinces", 0.05)
    land_seeds = _relax(_sample_seeds(land, dens, p.land_provinces, rng), land, dens, p.relax)
    if cancelled():
        return None
    report("Placing sea provinces", 0.15)
    sea_seeds = _relax(_sample_seeds(ocean, dens, p.sea_provinces, rng), ocean, dens, p.relax)
    if cancelled():
        return None
    report("Drawing province borders", 0.25)
    land_ids = _assign(land_seeds, land, p.border_noise, seed + 11, W)
    sea_ids = _assign(sea_seeds, ocean, p.border_noise, seed + 22, W)
    if cancelled():
        return None

    min_size = max(1, p.min_province_size)
    if p.clean:
        report("Cleaning sea provinces (thin bits, detached pieces)", 0.35)
        sea_ids = clean_provinces(sea_ids, ocean, None, 2, min_size, fix_x=False)
        if cancelled():
            return None
        report("Cleaning land provinces (thin bits, X-crossings)", 0.5)
        existing = np.where(ocean, np.maximum(sea_ids, 0), lake_lab + int(sea_ids.max()) + 1)
        land_ids = clean_provinces(land_ids, land, existing, 2, min_size, fix_x=True)
    else:
        report("Splitting detached pieces", 0.4)
        sea_ids = merge_small(split_fragments(sea_ids), min_size)
        land_ids = merge_small(split_fragments(land_ids), min_size)
    if cancelled():
        return None

    report("Numbering provinces", 0.7)
    land_ids, nl = _renumber(land_ids)
    sea_ids, ns = _renumber(sea_ids)
    labels = np.full((H, W), -1, dtype=np.int64)
    labels[land_ids >= 0] = land_ids[land_ids >= 0]
    labels[sea_ids >= 0] = sea_ids[sea_ids >= 0] + nl
    labels[lake_lab > 0] = lake_lab[lake_lab > 0] - 1 + nl + ns
    n = nl + ns + n_lakes
    kinds = ["land"] * nl + ["sea"] * ns + ["lake"] * n_lakes
    # Any pixel left without a province joins the nearest one.
    if (labels < 0).any():
        _, (iy, ix) = ndimage.distance_transform_edt(labels < 0, return_indices=True)
        labels = labels[iy, ix]
    labels = labels.astype(np.int32)

    report("Province terrain, coasts and continents", 0.8)
    flat = labels.ravel()
    pixels = np.bincount(flat, minlength=n).astype(np.float64)
    ys, xs = np.divmod(np.arange(flat.size), W)
    cx = np.bincount(flat, xs, n) / np.maximum(pixels, 1)
    cy = np.bincount(flat, ys, n) / np.maximum(pixels, 1)

    def mean(a):
        return np.bincount(flat, a.ravel().astype(np.float64), n) / np.maximum(pixels, 1)

    d_mean, t_mean, m_mean = mean(dens), mean(f["temperature"]), mean(f["moisture"])
    s_mean, lat_mean = mean(f["seasonality"]), mean(f["latitude"])
    counts = np.bincount(flat * len(TERRAINS) + ter.ravel(), minlength=n * len(TERRAINS)).reshape(n, len(TERRAINS))
    land_cols = [T[t] for t in LAND_TERRAINS if t != "urban"]
    majority = np.array(land_cols)[counts[:, land_cols].argmax(axis=1)]

    adj = adjacency_pairs(labels, s.height.wrap_x)
    is_land = np.array([k == "land" for k in kinds])
    is_sea = np.array([k == "sea" for k in kinds])
    coastal = np.zeros(n, dtype=bool)
    if len(adj):
        a, b = adj[:, 0], adj[:, 1]
        coastal[a[is_land[a] & is_sea[b]]] = True
        coastal[b[is_land[b] & is_sea[a]]] = True
    continent = np.zeros(n, dtype=int)
    land_idx = np.flatnonzero(is_land)
    if len(land_idx):
        ll = adj[is_land[adj[:, 0]] & is_land[adj[:, 1]]] if len(adj) else adj
        comp = _components(n, ll)[land_idx]
        _, inv, sizes = np.unique(comp, return_inverse=True, return_counts=True)
        rank = np.empty(len(sizes), dtype=int)
        rank[np.argsort(-sizes, kind="stable")] = np.arange(1, len(sizes) + 1)
        continent[land_idx] = rank[inv]

    # The densest land provinces become urban.
    terrain_names = [TERRAINS[majority[i]] if kinds[i] == "land" else ("ocean" if kinds[i] == "sea" else "lakes")
                     for i in range(n)]
    n_urban = int(round(len(land_idx) * s.density.urban_percent / 100))
    if n_urban:
        for i in land_idx[np.argsort(-d_mean[land_idx])[:n_urban]]:
            terrain_names[i] = "urban"

    colors = allocate_colors(n, {0}, seed)
    provinces = [
        Province(i + 1, tuple(int(c) for c in colors[i]), kinds[i], terrain_names[i], bool(coastal[i]),
                 int(continent[i]), int(pixels[i]), float(cx[i]), float(cy[i]), float(d_mean[i]),
                 float(t_mean[i]), float(m_mean[i]), float(s_mean[i]), float(lat_mean[i]))
        for i in range(n)
    ]
    report("Provinces done", 1.0)
    return Political(labels, provinces, adj.astype(np.int64))


def _components(n: int, edges: np.ndarray) -> np.ndarray:
    if len(edges) == 0:
        return np.arange(n)
    g = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


# ---- Growing regions over a graph ---------------------------------------------------------------

def grow_regions(n: int, edges: np.ndarray, centroids: np.ndarray, weights: np.ndarray, area: np.ndarray,
                 k: int, rng, compactness: float = 1.0) -> np.ndarray:
    """Split n items (provinces, states...) into about k connected, compact, similarly heavy groups.

    Seeds are spread out (farthest-point) inside each connected piece, in proportion to its weight.
    Groups then grow one neighbour at a time, the lightest group first, taking the neighbour nearest
    its seed. Pieces too small to get a seed (small islands) join the group of the nearest item."""
    out = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return out
    k = int(np.clip(k, 1, n))
    comp = _components(n, edges)
    comps = np.unique(comp)
    cw = np.array([weights[comp == c].sum() for c in comps])
    share = k * cw / cw.sum()
    alloc = np.floor(share).astype(int)
    for i in np.argsort(-(share - alloc))[: k - alloc.sum()]:
        alloc[i] += 1
    counts = np.array([(comp == c).sum() for c in comps])
    alloc = np.minimum(alloc, counts)
    if alloc.sum() == 0:
        alloc[np.argmax(cw)] = 1

    seeds: list[int] = []
    for c, a in zip(comps, alloc):
        if a == 0:
            continue
        items = np.flatnonzero(comp == c)
        chosen = [int(items[rng.integers(len(items))])]
        dist = np.linalg.norm(centroids[items] - centroids[chosen[0]], axis=1)
        for _ in range(a - 1):
            nxt = int(items[np.argmax(dist)])
            chosen.append(nxt)
            dist = np.minimum(dist, np.linalg.norm(centroids[items] - centroids[nxt], axis=1))
        seeds += chosen

    nbrs: list[list[int]] = [[] for _ in range(n)]
    for a, b in edges.tolist():
        nbrs[a].append(b)
        nbrs[b].append(a)
    radius = max(1.0, np.sqrt(area.sum() / len(seeds) / np.pi))
    target = weights.sum() / len(seeds)
    rw = np.zeros(len(seeds))
    heap: list = []
    counter = 0

    def key(item: int, r: int) -> float:
        d = np.linalg.norm(centroids[item] - centroids[seeds[r]]) / radius
        return rw[r] / target + compactness * d

    for r, sd in enumerate(seeds):
        out[sd] = r
        rw[r] += weights[sd]
    for r, sd in enumerate(seeds):
        for nb in nbrs[sd]:
            if out[nb] < 0:
                heapq.heappush(heap, (key(nb, r), counter, nb, r))
                counter += 1
    while heap:
        kv, _, item, r = heapq.heappop(heap)
        if out[item] >= 0:
            continue
        now = key(item, r)
        if now > kv + 1e-9:  # the group got heavier since this was queued
            heapq.heappush(heap, (now, counter, item, r))
            counter += 1
            continue
        out[item] = r
        rw[r] += weights[item]
        for nb in nbrs[item]:
            if out[nb] < 0:
                heapq.heappush(heap, (key(nb, r), counter, nb, r))
                counter += 1

    lost = out < 0
    if lost.any():
        done = np.flatnonzero(~lost)
        _, near = cKDTree(centroids[done]).query(centroids[lost])
        out[lost] = out[done[near]]
    _, out = np.unique(out, return_inverse=True)
    return out


# ---- States, countries, strategic regions -------------------------------------------------------

CATEGORIES = ((0.05, "pastoral"), (0.30, "rural"), (0.55, "town"), (0.75, "large_town"),
              (0.90, "city"), (0.97, "large_city"), (1.01, "metropolis"))


def generate_states(s: GeneratorSettings, pol: Political) -> Political:
    rng = np.random.default_rng(s.map.seed + 1)
    names = NameMaker(s.map.seed + 1000 + s.political.name_seed_offset)
    land = [p for p in pol.provinces if p.kind == "land"]
    if not land:
        return replace(pol, states=[], countries=[], regions=[])
    idx = np.array([p.id - 1 for p in land])
    local = np.full(len(pol.provinces), -1)
    local[idx] = np.arange(len(idx))
    adj = pol.adjacency
    ll = adj[(local[adj[:, 0]] >= 0) & (local[adj[:, 1]] >= 0)] if len(adj) else adj
    edges = local[ll] if len(ll) else np.zeros((0, 2), dtype=int)
    cents = np.array([[p.cx, p.cy] for p in land])
    area = np.array([p.pixels for p in land], dtype=float)
    group = grow_regions(len(land), edges, cents, np.ones(len(land)), area, s.political.states, rng)

    raw = np.zeros(group.max() + 1)
    for i, p in enumerate(land):
        raw[group[i]] += p.pixels * (0.2 + p.density)
    scale = 1_500_000 / max(raw.mean(), 1e-9)
    order = np.argsort(np.argsort(raw)) / max(len(raw) - 1, 1)
    states = []
    for g in range(group.max() + 1):
        members = [land[i] for i in np.flatnonzero(group == g)]
        st = GenState(g + 1, names.place(), sorted(p.id for p in members))
        st.manpower = int(max(1000, round(raw[g] * scale, -3)))
        st.category = next(name for q, name in CATEGORIES if order[g] < q)
        if len(members) == 1 and members[0].pixels < 300:
            st.category = "small_island"
        best = max(members, key=lambda p: (p.terrain == "urban", p.density))
        st.victory_points[best.id] = int(1 + round(order[g] * 9))
        st.city_names[best.id] = names.place()
        states.append(st)
    return replace(pol, states=states, countries=[], regions=[])


def _country_color(i: int, rng) -> tuple[int, int, int]:
    h = (i * 0.618033988749895 + rng.random() * 0.1) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.45 + 0.35 * rng.random(), 0.55 + 0.35 * rng.random())
    return int(r * 255), int(g * 255), int(b * 255)


def _state_graph(pol: Political) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Edges between states, plus their centroids, province counts and pixel areas."""
    sop = pol.state_of_province()
    adj = pol.adjacency
    if len(adj):
        sa, sb = sop[adj[:, 0]], sop[adj[:, 1]]
        keep = (sa >= 0) & (sb >= 0) & (sa != sb)
        edges = np.unique(np.sort(np.stack([sa[keep], sb[keep]], axis=1), axis=1), axis=0)
    else:
        edges = np.zeros((0, 2), dtype=int)
    by_id = {p.id: p for p in pol.provinces}
    cents, counts, area = [], [], []
    for st in pol.states:
        ps = [by_id[i] for i in st.provinces]
        px = np.array([p.pixels for p in ps], dtype=float)
        cents.append([np.average([p.cx for p in ps], weights=px), np.average([p.cy for p in ps], weights=px)])
        counts.append(len(ps))
        area.append(px.sum())
    return edges, np.array(cents), np.array(counts, dtype=float), np.array(area)


def generate_countries(s: GeneratorSettings, pol: Political) -> Political:
    if not pol.states:
        return replace(pol, countries=[])
    rng = np.random.default_rng(s.map.seed + 2)
    names = NameMaker(s.map.seed + 2000 + s.political.name_seed_offset)
    edges, cents, counts, area = _state_graph(pol)
    group = grow_regions(len(pol.states), edges, cents, counts, area, s.political.countries, rng, compactness=0.7)
    n = group.max() + 1
    country_names = [names.country() for _ in range(n)]
    tags = make_tags(country_names)
    states = [replace(st) for st in pol.states]
    countries = []
    for g in range(n):
        members = [states[i] for i in np.flatnonzero(group == g)]
        for st in members:
            st.owner = tags[g]
        capital = max(members, key=lambda st: st.manpower)
        countries.append(Country(tags[g], country_names[g], _country_color(g, rng), [st.id for st in members], capital.id))
    return replace(pol, states=states, countries=countries)


_DAYS = (30, 27, 30, 29, 30, 29, 30, 30, 29, 30, 29, 30)  # last day of each month, 0-based


def _weather(temp: float, swing: float, moist: float, lat: float, sea: bool, desert: float) -> list[dict]:
    periods = []
    peak = 6.5 if lat >= 0 else 0.5  # warmest month: July in the north, January in the south
    for m in range(12):
        t = float(temp + swing * np.cos(2 * np.pi * (m - peak) / 12))
        wet = float(np.clip(moist, 0, 1))
        rain_light = 0.25 * wet if t > 1 else 0.0
        rain_heavy = 0.15 * wet if t > 3 else 0.0
        snow = 0.3 * wet if -10 < t <= 1 else 0.0
        blizzard = 0.12 * wet if t <= -10 else 0.0
        sandstorm = 0.12 * desert if (not sea and t > 15) else 0.0
        mud = 0.0 if sea else round(0.6 * rain_heavy + (0.3 * wet if 0 < t < 6 else 0.0), 3)
        arctic = 0.3 if sea and t < -2 else 0.0
        total = rain_light + rain_heavy + snow + blizzard + sandstorm + arctic
        periods.append({
            "between": f"0.{m} {_DAYS[m]}.{m}",
            "temperature": (round(float(t) - 5, 1), round(float(t) + 5, 1)),
            "no_phenomenon": round(max(0.0, 1 - total), 3),
            "rain_light": round(rain_light, 3), "rain_heavy": round(rain_heavy, 3),
            "snow": round(snow, 3), "blizzard": round(blizzard, 3), "arctic_water": round(arctic, 3),
            "mud": mud, "sandstorm": round(sandstorm, 3), "min_snow_level": 0.0,
        })
    return periods


def generate_regions(s: GeneratorSettings, pol: Political) -> Political:
    rng = np.random.default_rng(s.map.seed + 3)
    names = NameMaker(s.map.seed + 3000 + s.political.name_seed_offset)
    by_id = {p.id: p for p in pol.provinces}
    regions: list[list[int]] = []
    sea_flags: list[bool] = []
    land_region_of_state: dict[int, int] = {}
    if pol.states:
        edges, cents, counts, area = _state_graph(pol)
        group = grow_regions(len(pol.states), edges, cents, counts, area, s.political.land_regions, rng, 0.8)
        for g in range(group.max() + 1):
            members = [pol.states[i] for i in np.flatnonzero(group == g)]
            for st in members:
                land_region_of_state[st.id] = len(regions)
            regions.append(sorted(pid for st in members for pid in st.provinces))
            sea_flags.append(False)
    sea = [p for p in pol.provinces if p.kind == "sea"]
    if sea:
        local = np.full(len(pol.provinces), -1)
        idx = np.array([p.id - 1 for p in sea])
        local[idx] = np.arange(len(sea))
        adj = pol.adjacency
        ss = adj[(local[adj[:, 0]] >= 0) & (local[adj[:, 1]] >= 0)] if len(adj) else adj
        edges = local[ss] if len(ss) else np.zeros((0, 2), dtype=int)
        cents = np.array([[p.cx, p.cy] for p in sea])
        area = np.array([p.pixels for p in sea], dtype=float)
        group = grow_regions(len(sea), edges, cents, np.ones(len(sea)), area, s.political.sea_regions, rng)
        for g in range(group.max() + 1):
            regions.append(sorted(sea[i].id for i in np.flatnonzero(group == g)))
            sea_flags.append(True)
    # Lakes join the region of the nearest land province (or the nearest region at all).
    lakes = [p for p in pol.provinces if p.kind == "lake"]
    if lakes and regions:
        owner = {pid: r for r, ps in enumerate(regions) for pid in ps if not sea_flags[r]} or \
                {pid: r for r, ps in enumerate(regions) for pid in ps}
        pids = np.array(list(owner))
        tree = cKDTree(np.array([[by_id[i].cx, by_id[i].cy] for i in pids]))
        for lk in lakes:
            _, j = tree.query([lk.cx, lk.cy])
            regions[owner[int(pids[j])]].append(lk.id)

    out = []
    for r, (pids, is_sea) in enumerate(zip(regions, sea_flags)):
        ps = [by_id[i] for i in pids]
        w = np.array([p.pixels for p in ps], dtype=float)
        avg = lambda attr: float(np.average([getattr(p, attr) for p in ps], weights=w))  # noqa: E731
        desert = float(np.average([p.terrain == "desert" for p in ps], weights=w))
        weather = _weather(avg("temperature"), avg("seasonality"), avg("moisture"), avg("latitude"), is_sea, desert)
        name = names.place() + (" Sea" if is_sea else "")
        out.append(Region(r + 1, name, sorted(pids), is_sea, weather))
    return replace(pol, regions=out)


# ---- Display images ----------------------------------------------------------------------------------

def _borders(labels: np.ndarray) -> np.ndarray:
    b = np.zeros(labels.shape, dtype=bool)
    b[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    b[1:, :] |= labels[1:, :] != labels[:-1, :]
    return b


def render_groups(pol: Political, group_of_province: np.ndarray, palette: np.ndarray,
                  water_color=(29, 43, 58)) -> np.ndarray:
    """Colour provinces by group (-1 = water/none), darkening group borders and lightly showing provinces."""
    pal = np.concatenate([palette.astype(np.uint8), np.array([water_color], dtype=np.uint8)])
    g = np.where(group_of_province >= 0, group_of_province, len(pal) - 1)
    per_pixel = g[pol.labels]
    img = pal[per_pixel].astype(np.float32)
    prov_b = _borders(pol.labels) & (per_pixel != len(pal) - 1)
    img[prov_b] *= 0.82
    img[_borders(per_pixel)] *= 0.4
    return img.astype(np.uint8)


def state_palette(n: int) -> np.ndarray:
    out = []
    for i in range(n):
        h = (i * 0.618033988749895) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.45 + 0.25 * ((i * 7) % 3) / 2, 0.70 + 0.20 * ((i * 13) % 2))
        out.append((int(r * 255), int(g * 255), int(b * 255)))
    return np.array(out, dtype=np.uint8).reshape(-1, 3)


def render_states(pol: Political) -> np.ndarray:
    return render_groups(pol, pol.state_of_province(), state_palette(len(pol.states)))


def render_countries(pol: Political) -> np.ndarray:
    tag_index = {c.tag: i for i, c in enumerate(pol.countries)}
    sop = pol.state_of_province()
    owner = np.array([tag_index.get(st.owner, -1) for st in pol.states] + [-1], dtype=np.int64)
    group = np.where(sop >= 0, owner[sop], -1)
    palette = np.array([c.color for c in pol.countries], dtype=np.uint8).reshape(-1, 3)
    img = render_groups(pol, group, palette)
    # State borders inside countries, faintly.
    st_pix = np.where(sop >= 0, sop, -1)[pol.labels]
    b = _borders(st_pix) & (group[pol.labels] >= 0)
    img[b] = (img[b] * 0.7).astype(np.uint8)
    return img


def render_regions(pol: Political) -> np.ndarray:
    group = np.full(len(pol.provinces), -1, dtype=np.int64)
    for i, r in enumerate(pol.regions):
        group[np.array(r.provinces) - 1] = i
    pal = state_palette(len(pol.regions) + 7)[7:]
    return render_groups(pol, group, pal)
