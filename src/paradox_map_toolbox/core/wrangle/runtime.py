"""Running Wrangle snippets: the elements (pixels, provinces, states, countries), their
attributes and the function library. Everything here is ordinary, trusted code; snippets can
only reach it through the whitelisted names in `functions`."""
from __future__ import annotations

import math
import statistics
import zlib
from collections import deque
from typing import Any

import numpy as np
from scipy import ndimage

from ..contiguity import quantize_ids
from ..nodes import noise as nz
from ..nodes.types import EvalContext
from .lang import Interpreter, WrangleError, parse

RUN_EACH = "Each element"
RUN_ONCE = "Once"


# ---- Plain functions (the same in every wrangle) ------------------------------------------

def _arr(v):
    return isinstance(v, np.ndarray) and v.ndim > 0


def _num(v):
    """numpy scalars -> Python numbers (so they print and compare like normal numbers)."""
    if isinstance(v, np.generic):
        return v.item()
    return v


def _wrap(f):
    def g(*a):
        r = f(*a)
        return _num(r) if not _arr(r) else r
    g.__name__ = getattr(f, "__name__", "f")
    return g


def _min(*a, key=None):
    if len(a) == 1:
        return min(a[0], key=key) if key else min(a[0])
    if any(_arr(x) for x in a):
        out = a[0]
        for x in a[1:]:
            out = np.minimum(out, x)
        return out
    return min(a, key=key) if key else min(a)


def _max(*a, key=None):
    if len(a) == 1:
        return max(a[0], key=key) if key else max(a[0])
    if any(_arr(x) for x in a):
        out = a[0]
        for x in a[1:]:
            out = np.maximum(out, x)
        return out
    return max(a, key=key) if key else max(a)


def clamp(v, lo, hi):
    return np.clip(v, lo, hi) if _arr(v) else min(max(v, lo), hi)


def lerp(a, b, t):
    return a + (b - a) * t


def fit(v, omin, omax, nmin, nmax):
    t = (v - omin) / (omax - omin) if omax != omin else 0 * v
    return lerp(nmin, nmax, clamp(t, 0.0, 1.0))


def fit01(v, nmin, nmax):
    return fit(v, 0.0, 1.0, nmin, nmax)


def smoothstep(e0, e1, v):
    t = clamp((v - e0) / (e1 - e0) if e1 != e0 else 0 * v, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def frac(v):
    return v - np.floor(v)


def sign(v):
    return np.sign(v) if _arr(v) else (v > 0) - (v < 0)


def _round(v, nd=None):
    if _arr(v):
        return np.round(v, nd or 0)
    return round(v, nd) if nd is not None else round(v)


def _int(v):
    return np.asarray(v).astype(np.int64) if _arr(v) else int(v)


def _float(v):
    return np.asarray(v, dtype=np.float64) if _arr(v) else float(v)


def _abs(v):
    return np.abs(v) if _arr(v) else abs(v)


def _check_len(n):
    if n > 1_000_000:
        raise WrangleError("range too big (max 1,000,000)")


def _range(*a):
    r = range(*[int(x) for x in a])
    _check_len(len(r))
    return r


def median(xs):
    xs = list(xs)
    return statistics.median(xs) if xs else 0


def mean(xs):
    xs = list(xs)
    return statistics.fmean(xs) if xs else 0


def stdev(xs):
    xs = list(xs)
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def percentile(xs, p):
    xs = list(xs)
    return float(np.percentile(xs, p)) if xs else 0.0


def histogram(xs, bins=10):
    counts, _ = np.histogram(list(xs), bins=int(bins))
    return [int(c) for c in counts]


def _hash(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


def contains(s, part):
    return part in s


def _list(x=()):
    if isinstance(x, dict):
        return list(x.keys())
    return list(x)


def _map(f, xs):
    return [f(x) for x in xs]


def _filter(f, xs):
    return [x for x in xs if f(x)]


def _sorted(xs, key=None, reverse=False):
    return sorted(xs, key=key, reverse=reverse)


BASE = {
    # maths
    "abs": _abs, "min": _min, "max": _max, "clamp": clamp, "lerp": lerp, "fit": fit, "fit01": fit01,
    "smoothstep": smoothstep, "floor": _wrap(np.floor), "ceil": _wrap(np.ceil), "round": _round,
    "sqrt": _wrap(np.sqrt), "pow": _wrap(np.power), "exp": _wrap(np.exp), "log": _wrap(np.log),
    "sin": _wrap(np.sin), "cos": _wrap(np.cos), "tan": _wrap(np.tan), "atan2": _wrap(np.arctan2),
    "sign": sign, "frac": frac, "pi": math.pi, "inf": math.inf, "hypot": _wrap(np.hypot),
    "degrees": _wrap(np.degrees), "radians": _wrap(np.radians),
    # types and containers
    "int": _int, "float": _float, "str": str, "bool": bool, "len": len, "list": _list, "dict": dict,
    "set": set, "tuple": tuple, "range": _range, "enumerate": lambda xs, start=0: list(enumerate(xs, start)),
    "zip": lambda *xs: list(zip(*xs)), "reversed": lambda xs: list(reversed(xs)), "sorted": _sorted,
    "map": _map, "filter": _filter, "sum": lambda xs, start=0: sum(xs, start), "any": any, "all": all,
    "isinstance_list": lambda v: isinstance(v, list),
    # strings
    "upper": lambda s: s.upper(), "lower": lambda s: s.lower(), "startswith": lambda s, p: s.startswith(p),
    "endswith": lambda s, p: s.endswith(p), "contains": contains, "replace": lambda s, a, b: s.replace(a, b),
    "split": lambda s, sep=None: s.split(sep), "join": lambda sep, xs: sep.join(map(str, xs)),
    "strip": lambda s: s.strip(),
    # statistics
    "median": median, "mean": mean, "stdev": stdev, "percentile": percentile, "count": lambda xs: len(list(xs)),
    "histogram": histogram,
}


# ---- Elements: geometry and topology from a label image --------------------------------------

class Elements:
    """A set of elements (provinces, states or countries) found in a label image `lab`
    (0..n-1, -1 = none), with geometry and who-touches-whom. `keys[i]` is what snippets see as the
    element's id (a number, or a country tag)."""

    def __init__(self, lab: np.ndarray, keys: list, gx: np.ndarray, gy: np.ndarray, water: np.ndarray | None,
                 side: float):
        self.lab, self.keys, self.side = lab, list(keys), side
        self.index = {k: i for i, k in enumerate(self.keys)}
        n = len(self.keys)
        inside = lab >= 0
        li = lab[inside]
        cnt = np.bincount(li, minlength=n).astype(np.float64)
        self.count = cnt
        self.area = cnt * side * side
        safe = np.maximum(cnt, 1)
        X, Y = gx[inside], gy[inside]
        self.cx = np.bincount(li, X, minlength=n) / safe
        self.cy = np.bincount(li, Y, minlength=n) / safe
        dx, dy = X - self.cx[li], Y - self.cy[li]
        self.mxx = np.bincount(li, dx * dx, minlength=n) / safe
        self.myy = np.bincount(li, dy * dy, minlength=n) / safe
        self.mxy = np.bincount(li, dx * dy, minlength=n) / safe
        self.x0 = np.full(n, np.inf)
        self.y0 = np.full(n, np.inf)
        self.x1 = np.full(n, -np.inf)
        self.y1 = np.full(n, -np.inf)
        np.minimum.at(self.x0, li, X)
        np.minimum.at(self.y0, li, Y)
        np.maximum.at(self.x1, li, X)
        np.maximum.at(self.y1, li, Y)
        # borders: between elements, to water, to anything else (edge of the selection/map)
        wat = water if water is not None else np.zeros(lab.shape, dtype=bool)
        perim = np.zeros(n)
        coast = np.zeros(n)
        edge = np.zeros(n)
        pairs = []
        padded = np.pad(lab, 1, constant_values=-1)
        pw = np.pad(wat, 1, constant_values=False)
        for a, b, wb in ((padded[1:-1, 1:-1], padded[1:-1, 2:], pw[1:-1, 2:]),
                         (padded[1:-1, 1:-1], padded[1:-1, :-2], pw[1:-1, :-2]),
                         (padded[1:-1, 1:-1], padded[2:, 1:-1], pw[2:, 1:-1]),
                         (padded[1:-1, 1:-1], padded[:-2, 1:-1], pw[:-2, 1:-1])):
            d = (a >= 0) & (a != b)
            perim += np.bincount(a[d], minlength=n)
            coast += np.bincount(a[d & wb], minlength=n)
            edge += np.bincount(a[d & (b < 0) & ~wb], minlength=n)
            e = d & (b >= 0)
            pairs.append(np.stack([a[e], b[e]], axis=1))
        self.perimeter = perim * side
        self.coast = coast * side
        self.edge = edge * side
        self.nbr: list[dict[int, float]] = [dict() for _ in range(n)]
        allp = np.concatenate(pairs) if pairs else np.zeros((0, 2), np.int64)
        if len(allp):
            uniq, c = np.unique(allp, axis=0, return_counts=True)
            for (a, b), k in zip(uniq.tolist(), c.tolist()):
                self.nbr[a][b] = k * side
        self._hull: dict[int, float] = {}

    def i(self, key) -> int:
        if key not in self.index:
            raise WrangleError(f"no element {key!r} here")
        return self.index[key]

    def neighbours(self, key) -> list:
        return [self.keys[j] for j in self.nbr[self.i(key)]]

    def hull_area(self, key) -> float:
        i = self.i(key)
        if i not in self._hull:
            ys, xs = np.nonzero(self.lab == i)
            area = self.area[i]
            if len(xs) >= 3:
                from scipy.spatial import ConvexHull, QhullError
                try:
                    pts = np.unique(np.concatenate([np.stack([xs + dx, ys + dy], 1) for dx in (0, 1) for dy in (0, 1)]), axis=0)
                    area = ConvexHull(pts).volume * self.side * self.side
                except (QhullError, ValueError):
                    pass
            self._hull[i] = max(area, 1e-9)
        return self._hull[i]


def _bfs(el: Elements, starts, allowed=None) -> dict:
    dist = {}
    q = deque()
    for s in starts:
        if s in el.index and s not in dist:
            dist[s] = 0
            q.append(s)
    while q:
        k = q.popleft()
        for j in el.nbr[el.index[k]]:
            nk = el.keys[j]
            if nk not in dist and (allowed is None or nk in allowed):
                dist[nk] = dist[k] + 1
                q.append(nk)
    return dist


def topology_functions(el: Elements, current) -> dict:
    """Functions over the elements. `current()` gives the id the snippet runs for (or None)."""

    def cur(k):
        if k is None:
            k = current()
            if k is None:
                raise WrangleError("give an id (there is no current element in 'Run once' mode)")
        return k

    def neighbours(k=None):
        return el.neighbours(cur(k))

    def border(a, b=None):
        if b is None:
            a, b = cur(None), a
        return float(el.nbr[el.i(a)].get(el.i(b), 0.0))

    def biggest_neighbour(k=None):
        i = el.i(cur(k))
        if not el.nbr[i]:
            return None
        return el.keys[max(el.nbr[i], key=el.nbr[i].get)]

    def bfs(starts):
        return _bfs(el, list(starts) if isinstance(starts, (list, tuple, set)) else [starts])

    def flood(k, cond):
        k = cur(k)
        ok = {x for x in el.keys if cond(x)} | {k}
        return sorted(_bfs(el, [k], ok), key=str)

    def components(ids):
        ids = set(ids)
        seen, out = set(), []
        for k in ids:
            if k in seen or k not in el.index:
                continue
            part = list(_bfs(el, [k], ids))
            seen.update(part)
            out.append(part)
        return out

    def path(a, b):
        prev = {a: None}
        q = deque([a])
        while q:
            k = q.popleft()
            if k == b:
                out = []
                while k is not None:
                    out.append(k)
                    k = prev[k]
                return out[::-1]
            for j in el.nbr[el.i(k)]:
                nk = el.keys[j]
                if nk not in prev:
                    prev[nk] = k
                    q.append(nk)
        return []

    def ring(k, n):
        d = _bfs(el, [k])
        return [x for x, v in d.items() if v == int(n)]

    def _dist_to_set(k, targets):
        k = cur(k)
        d = _bfs(el, list(targets))
        return d.get(k, -1)

    def dist_to(ids, k=None):
        return _dist_to_set(k, ids)

    def dist_to_coast(k=None):
        return _dist_to_set(k, [x for i, x in enumerate(el.keys) if el.coast[i] > 0])

    def dist_to_border(k=None):
        return _dist_to_set(k, [x for i, x in enumerate(el.keys) if el.edge[i] > 0])

    def bbox(k=None):
        i = el.i(cur(k))
        return (float(el.x0[i]), float(el.y0[i]), float(el.x1[i]), float(el.y1[i]))

    def centroid(k=None):
        i = el.i(cur(k))
        return (float(el.cx[i]), float(el.cy[i]))

    def compactness(k=None):
        i = el.i(cur(k))
        p = el.perimeter[i]
        return float(4 * math.pi * el.area[i] / (p * p)) if p > 0 else 0.0

    def elongation(k=None):
        i = el.i(cur(k))
        a, b, c = el.mxx[i], el.myy[i], el.mxy[i]
        root = math.sqrt(max((a - b) ** 2 + 4 * c * c, 0.0))
        l1, l2 = (a + b + root) / 2, (a + b - root) / 2
        return float(math.sqrt(l1 / l2)) if l2 > 1e-9 else float("inf") if l1 > 0 else 1.0

    def convexity(k=None):
        k = cur(k)
        return float(el.area[el.i(k)] / el.hull_area(k))

    def distance(a, b=None):
        if b is None:
            a, b = cur(None), a
        i, j = el.i(a), el.i(b)
        return float(math.hypot(el.cx[i] - el.cx[j], el.cy[i] - el.cy[j]))

    def angle(a, b=None):
        if b is None:
            a, b = cur(None), a
        i, j = el.i(a), el.i(b)
        return float(math.degrees(math.atan2(el.cy[j] - el.cy[i], el.cx[j] - el.cx[i])))

    def nearest(k, ids=None):
        if ids is None:
            k, ids = cur(None), k
        ids = [x for x in ids if x != k]
        return min(ids, key=lambda x: distance(k, x)) if ids else None

    areas = [float(a) for a in el.area if a > 0]
    return {
        "neighbours": neighbours, "border": border, "biggest_neighbour": biggest_neighbour,
        "perimeter": lambda k=None: float(el.perimeter[el.i(cur(k))]),
        "coast_length": lambda k=None: float(el.coast[el.i(cur(k))]),
        "is_coastal": lambda k=None: bool(el.coast[el.i(cur(k))] > 0),
        "touches_border": lambda k=None: bool(el.edge[el.i(cur(k))] > 0),
        "bfs": bfs, "flood": flood, "components": components, "path": path, "ring": ring,
        "dist_to": dist_to, "dist_to_coast": dist_to_coast, "dist_to_border": dist_to_border,
        "area": lambda k=None: float(el.area[el.i(cur(k))]), "bbox": bbox, "centroid": centroid,
        "compactness": compactness, "elongation": elongation, "convexity": convexity,
        "distance": distance, "angle": angle, "nearest": nearest,
        "median_area": lambda: statistics.median(areas) if areas else 0.0,
        "mean_area": lambda: statistics.fmean(areas) if areas else 0.0,
    }


# ---- Map data (read only) ------------------------------------------------------------------

def map_functions(model) -> dict:
    if model is None:
        none = lambda *a, **k: None  # noqa: E731 - no map loaded (thumbnails before loading)
        return {name: none for name in ("terrain", "continent", "ptype", "vp", "buildings", "building",
                                        "provinces_of", "state_of", "cores", "claims", "states_of", "capital",
                                        "neighbours_of", "owner_of", "manpower_of", "category_of", "resources_of")}
    info = model.province_info
    states = model.states
    prov_state = {p: s.id for s in states.values() for p in s.provinces}

    def _info(p, key, default=None):
        i = info.get(int(p))
        return i.get(key, default) if i else default

    def vp(p):
        s = states.get(prov_state.get(int(p), -1))
        return float(s.victory_points.get(int(p), 0)) if s else 0.0

    def buildings(p):
        s = states.get(prov_state.get(int(p), -1))
        return dict(s.province_buildings.get(int(p), {})) if s else {}

    def states_of(tag):
        return sorted(s.id for s in states.values() if s.owner == tag)

    def capital(tag):
        best, best_vp = None, -1.0
        for s in states.values():
            if s.owner == tag:
                v = max(s.victory_points.values(), default=0.0)
                if v > best_vp:
                    best, best_vp = s.id, v
        return best

    def neighbours_of(tag):
        adj = _country_adjacency(model)
        return sorted(adj.get(tag, ()))

    def st(sid):
        s = states.get(int(sid))
        if s is None:
            raise WrangleError(f"no state {sid}")
        return s

    return {
        "terrain": lambda p: _info(p, "terrain", ""), "continent": lambda p: _info(p, "continent", 0),
        "ptype": lambda p: _info(p, "type", ""), "vp": vp, "buildings": buildings,
        "building": lambda p, name: buildings(p).get(name, 0),
        "provinces_of": lambda sid: list(st(sid).provinces), "state_of": lambda p: prov_state.get(int(p), -1),
        "cores": lambda sid: list(st(sid).cores), "claims": lambda sid: list(st(sid).claims),
        "states_of": states_of, "capital": capital, "neighbours_of": neighbours_of,
        "owner_of": lambda sid: st(sid).owner or "", "manpower_of": lambda sid: st(sid).manpower,
        "category_of": lambda sid: st(sid).category, "resources_of": lambda sid: dict(st(sid).resources),
    }


def _model_cache(model) -> dict:
    cache = getattr(model, "_wrangle_cache", None)
    if cache is None:
        cache = {}
        try:
            model._wrangle_cache = cache
        except AttributeError:
            pass
    return cache


def map_elements(model, kind: str) -> Elements:
    """States or countries of the whole map (downsampled to ~4M pixels), cached per map."""
    cache = _model_cache(model)
    if kind in cache:
        return cache[kind]
    inv = model.index.inverse
    h, w = inv.shape
    step = max(1, int(np.ceil(np.sqrt(h * w / 4_000_000))))
    sub = inv[::step, ::step]
    gy, gx = np.meshgrid(np.arange(0, h, step) + 0.5, np.arange(0, w, step) + 0.5, indexing="ij")
    if kind == "state":
        sid = model.state_of.astype(np.int64)
        keys = sorted(int(s) for s in np.unique(sid) if s >= 0)
        lut = np.full(int(sid.max()) + 2 if len(sid) else 1, -1, dtype=np.int64)
        for i, k in enumerate(keys):
            lut[k] = i
        lab = np.where(sid[sub] >= 0, lut[np.clip(sid[sub], 0, None)], -1)
    else:
        sid = model.state_of
        owner = np.array([model.tags.index(model.states[int(s)].owner) if s >= 0 and model.states[int(s)].owner in model.tags
                          else -1 for s in sid.tolist()], dtype=np.int64)
        keys = list(model.tags)
        lab = owner[sub]
    el = Elements(lab, keys, gx, gy, model.water_of[sub], float(step))
    cache[kind] = el
    return el


def _country_adjacency(model) -> dict:
    el = map_elements(model, "country")
    return {k: {el.keys[j] for j in el.nbr[i]} for i, k in enumerate(el.keys)}


# ---- Running a snippet over elements ----------------------------------------------------

def _rand_functions(element_key):
    def rand(seed=0):
        return (_hash(element_key(), seed) & 0xFFFFFF) / float(0x1000000)

    def rand_choice(xs, seed=0):
        xs = list(xs)
        return xs[_hash(element_key(), seed, "c") % len(xs)] if xs else None

    def shuffle(xs, seed=0):
        xs = list(xs)
        rng = np.random.default_rng(_hash(element_key(), seed, "s"))
        order = rng.permutation(len(xs))
        return [xs[i] for i in order]

    def weighted_choice(weights, seed=0):
        items = [(k, float(v)) for k, v in dict(weights).items() if float(v) > 0]
        if not items:
            return None
        total = sum(v for _, v in items)
        r = rand(seed) * total
        for k, v in items:
            r -= v
            if r <= 0:
                return k
        return items[-1][0]

    return {"rand": rand, "rand_choice": rand_choice, "shuffle": shuffle, "weighted_choice": weighted_choice}


def _noise_functions():
    def a(v):
        return np.asarray(v, dtype=np.float64)

    def out(v):
        return float(v) if np.ndim(v) == 0 else v

    return {
        "noise": lambda x, y, scale=100.0, seed=0: out(nz.perlin(a(x) / scale, a(y) / scale, int(seed))),
        "fbm": lambda x, y, scale=100.0, octaves=4, seed=0: out(nz.fbm(a(x) / scale, a(y) / scale, int(seed), int(octaves), 2.0, 0.5)),
        "ridged": lambda x, y, scale=100.0, octaves=4, seed=0: out(nz.ridged(a(x) / scale, a(y) / scale, int(seed), int(octaves), 2.0, 0.5)),
        "worley": lambda x, y, scale=100.0, seed=0: out(nz.voronoi(a(x) / scale, a(y) / scale, int(seed), 1.0)[0]),
    }


class ElementRun:
    """Runs a snippet once per element (or once in total) with deferred writes."""

    def __init__(self, el: Elements, kind: str, base_attrs, ctx: EvalContext, extra_functions: dict,
                 writable: set[str], members: list | None = None):
        self.el, self.kind, self.base_attrs, self.ctx = el, kind, base_attrs, ctx
        self.members = list(el.keys) if members is None else list(members)  # the ones the snippet runs for
        self.writable = writable
        self.current = None
        self.writes: dict[Any, dict[str, Any]] = {}
        self.store = ctx.store.setdefault(kind, {})  # custom attributes from upstream wrangles
        f = dict(BASE)
        f.update(_noise_functions())
        f.update(topology_functions(el, lambda: self.current))
        f.update(map_functions(ctx.model))
        f.update(_rand_functions(lambda: (self.kind, self.current)))
        f.update(extra_functions)
        f.update({
            "elements": lambda: list(self.members),
            "attr": self.attr, "setattr": self.set_other, "where": self.where,
            "group_by": self.group_by, "rank": self.rank, "current": lambda: self.current,
        })
        self.functions = f

    # attributes
    def attr(self, key, name):
        w = self.writes.get(key, {})
        if name in w:
            return w[name]
        base = self.base_attrs(key)
        if name in base:
            return base[name]
        custom = self.store.get(key, {})
        if name in custom:
            return custom[name]
        raise WrangleError(f"unknown attribute @{name}")

    def set_other(self, key, name, value):
        self.el.i(key)
        self.writes.setdefault(key, {})[name] = value

    def where(self, name, op, value):
        ops = {"<": lambda a: a < value, "<=": lambda a: a <= value, ">": lambda a: a > value,
               ">=": lambda a: a >= value, "==": lambda a: a == value, "!=": lambda a: a != value,
               "in": lambda a: a in value, "contains": lambda a: value in a}
        if op not in ops:
            raise WrangleError(f"where(): unknown operator {op!r}")
        return [k for k in self.members if ops[op](self.attr(k, name))]

    def group_by(self, ids, name):
        out: dict = {}
        for k in ids:
            out.setdefault(self.attr(k, name), []).append(k)
        return out

    def rank(self, key, name):
        vals = sorted(self.attr(k, name) for k in self.members)
        v = self.attr(key, name)
        if len(vals) < 2:
            return 0.0
        return float(np.searchsorted(vals, v, side="left")) / (len(vals) - 1)

    def run(self, code: str, mode: str) -> dict:
        tree = parse(code)

        def get(name):
            if self.current is None:
                raise WrangleError(f"@{name}: there is no current element in 'Run once' mode; use attr(id, \"{name}\")")
            return self.attr(self.current, name)

        def put(name, value, mask):
            if self.current is None:
                raise WrangleError(f"@{name}: there is no current element in 'Run once' mode; use setattr(id, \"{name}\", value)")
            self.writes.setdefault(self.current, {})[name] = value

        interp = Interpreter(self.functions, get, put, vector=False, check=self.ctx.check)
        if mode == RUN_ONCE:
            self.current = None
            interp.run(tree, {})
        else:
            total = 0
            for n, key in enumerate(self.members):
                if n % 64 == 0:
                    self.ctx.check()
                self.current = key
                interp.run(tree, {})
                total += interp.steps
                if total > 40_000_000:
                    raise WrangleError("the snippet took too many steps over all elements")
            self.current = None
        # custom attributes go downstream
        for key, w in self.writes.items():
            custom = {k: v for k, v in w.items() if k not in self.writable}
            if custom:
                self.store.setdefault(key, {}).update(custom)
        return self.writes


# ---- Grid helpers (sampling) ---------------------------------------------------------------

class Grid:
    """Map coordinates <-> sample indices of an EvalContext (a regular grid)."""

    def __init__(self, ctx: EvalContext):
        self.ctx = ctx
        x, y = ctx.x, ctx.y
        self.h, self.w = x.shape
        self.x0, self.y0 = float(x[0, 0]), float(y[0, 0])
        self.sx = float(x[0, 1] - x[0, 0]) if self.w > 1 else 1.0
        self.sy = float(y[1, 0] - y[0, 0]) if self.h > 1 else 1.0
        self.sx = self.sx or 1.0
        self.sy = self.sy or 1.0

    def index(self, x, y):
        j = np.clip(np.round((np.asarray(x, dtype=np.float64) - self.x0) / self.sx), 0, self.w - 1).astype(np.int64)
        i = np.clip(np.round((np.asarray(y, dtype=np.float64) - self.y0) / self.sy), 0, self.h - 1).astype(np.int64)
        return i, j

    def sample(self, field, x, y):
        i, j = self.index(x, y)
        v = np.broadcast_to(field, (self.h, self.w) + np.shape(field)[2:])[i, j]
        return _num(v) if np.ndim(v) == 0 else v


def sampling_functions(grid: Grid, inputs: dict, ctx: EvalContext, labels: np.ndarray | None = None,
                       keys: list | None = None) -> dict:
    """sample/blur/grad over named inputs, plus cell_at/province_at/state_at. With `labels`
    (element index per sample), mean_in/min_in/max_in summarise an input over one element."""
    model = ctx.model

    def field(name):
        if name not in inputs or inputs[name] is None:
            raise WrangleError(f"no input called {name!r} (use 'a', 'b', 'c' or 'cells')")
        return np.broadcast_to(np.asarray(inputs[name], dtype=np.float64), (grid.h, grid.w))

    def sample(name, x, y):
        return grid.sample(field(name), x, y)

    def blur(name, r):
        size = max(1, int(round(2 * float(r) / abs(grid.sx)))) | 1
        return ndimage.uniform_filter(field(name), size=size, mode="nearest")

    def grad(name):
        gy, gx = np.gradient(field(name))
        return gx / grid.sx, gy / grid.sy

    def existing_lookup(table, x, y, default=-1):
        if ctx.existing is None or model is None:
            return default
        i, j = grid.index(x, y)
        v = table[np.broadcast_to(ctx.existing, (grid.h, grid.w))[i, j]]
        return _num(v) if np.ndim(v) == 0 else v

    f = {
        "sample": sample, "blur": blur, "grad": grad,
        "cell_at": lambda x, y: sample("cells", x, y),
        "province_at": lambda x, y: existing_lookup(model.province_of, x, y) if model is not None else -1,
        "state_at": lambda x, y: existing_lookup(model.state_of, x, y) if model is not None else -1,
    }
    if labels is not None:
        inside = labels >= 0
        n = len(keys)
        index = {k: i for i, k in enumerate(keys)}
        cache: dict = {}

        def stat(kind, name, key):
            if (kind, name) not in cache:
                v = field(name)[inside]
                li = labels[inside]
                if kind == "mean":
                    cache[(kind, name)] = np.bincount(li, v, minlength=n) / np.maximum(np.bincount(li, minlength=n), 1)
                else:
                    fn = ndimage.minimum if kind == "min" else ndimage.maximum
                    cache[(kind, name)] = np.asarray(fn(v, li, np.arange(n)))
            if key not in index:
                raise WrangleError(f"no element {key!r} here")
            return float(cache[(kind, name)][index[key]])

        f.update({"mean_in": lambda name, k: stat("mean", name, k), "min_in": lambda name, k: stat("min", name, k),
                  "max_in": lambda name, k: stat("max", name, k)})
    return f


__all__ = ["BASE", "Elements", "ElementRun", "Grid", "RUN_EACH", "RUN_ONCE", "map_elements", "map_functions",
           "quantize_ids", "sampling_functions", "topology_functions", "_noise_functions", "_rand_functions"]
