"""The four Wrangle nodes: Pixel, Province, State and Country."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..contiguity import quantize_ids
from ..nodes.noise import hash01
from ..nodes.types import EvalContext, NodeType, ParamSpec, SocketSpec, SocketType
from .lang import Interpreter, WrangleError, parse
from .runtime import (BASE, RUN_EACH, RUN_ONCE, ElementRun, Elements, Grid, _noise_functions, map_elements,
                      map_functions, sampling_functions)

FLOAT, VECTOR, COLOR, IDS = SocketType.FLOAT, SocketType.VECTOR, SocketType.COLOR, SocketType.IDS
RUN_MODES = (RUN_EACH, RUN_ONCE)


def _code_error(exc: WrangleError) -> Exception:
    from ..nodes.graph import GraphError
    return GraphError(f"Wrangle: {exc}")


def _zeros(ctx):
    return np.zeros(ctx.shape, dtype=np.float64)


def _field(v, ctx):
    return np.broadcast_to(np.asarray(v, dtype=np.float64), ctx.shape) if v is not None else _zeros(ctx)


def _existing_tables(ctx):
    """Per sample: existing province id and state id (-1 without a map)."""
    m = ctx.model
    if m is None or ctx.existing is None:
        neg = np.full(ctx.shape, -1, dtype=np.int64)
        return neg, neg
    ex = np.broadcast_to(ctx.existing, ctx.shape)
    return m.province_of[ex].astype(np.int64), m.state_of[ex].astype(np.int64)


# ---- Pixel Wrangle --------------------------------------------------------------------

PIXEL_READ_ONLY = {"x", "y", "a", "b", "c", "v", "vx", "vy", "water", "coastal", "state", "province", "inside",
                   "pixel_area", "cells"}


def _eval_pixel(ctx: EvalContext, inputs, p):
    shape = ctx.shape
    grid = Grid(ctx)
    a, b, c = (_field(inputs.get(k), ctx) for k in "abc")
    v = inputs.get("v")
    v = np.broadcast_to(v, shape + (2,)) if v is not None else np.zeros(shape + (2,))
    cells = inputs.get("cells")
    cells = np.broadcast_to(np.asarray(cells, dtype=np.float64), shape) if cells is not None else None
    water = ctx.water if ctx.water is not None else np.zeros(shape, dtype=bool)
    province, state = _existing_tables(ctx)
    attrs = {
        "x": ctx.x, "y": ctx.y, "a": a, "b": b, "c": c, "v": (v[..., 0], v[..., 1]), "vx": v[..., 0], "vy": v[..., 1],
        "water": water, "coastal": ndimage.binary_dilation(water) & ~water, "state": state, "province": province,
        "inside": ctx.region_mask(), "pixel_area": ctx.pixel_area,
        "cells": cells if cells is not None else np.full(shape, -1.0),
    }
    out = {"value": a.copy(), "cell_id": (cells.copy() if cells is not None else np.zeros(shape))}
    out["warp"] = (np.zeros(shape), np.zeros(shape))
    out["color"] = None  # defaults to grey of @value

    def get(name):
        if name in out and out[name] is not None:
            return out[name]
        if name == "color":
            return (out["value"],) * 3
        if name in attrs:
            return attrs[name]
        raise WrangleError(f"unknown attribute @{name}")

    def put(name, value, mask):
        if name in PIXEL_READ_ONLY:
            raise WrangleError(f"@{name} is read only")
        if name in ("warp", "color"):
            k = 2 if name == "warp" else 3
            parts = list(value) if isinstance(value, (tuple, list)) else [value] * k
            if len(parts) != k:
                raise WrangleError(f"@{name} needs {k} values")
            new = tuple(np.broadcast_to(np.asarray(x, dtype=np.float64), shape) for x in parts)
            if mask is not None:
                old = get(name)
                new = tuple(np.where(mask, n, o) for n, o in zip(new, old))
            out[name] = new
            return
        if isinstance(value, (str, list, dict, tuple)):
            raise WrangleError(f"@{name} must be a number (per pixel)")
        new = np.broadcast_to(np.asarray(value, dtype=np.float64), shape)
        if mask is not None and name in out and out[name] is not None:
            new = np.where(mask, new, out[name])
        out[name] = np.array(new, dtype=np.float64)

    ix, iy = np.floor(ctx.x).astype(np.int64), np.floor(ctx.y).astype(np.int64)
    f = dict(BASE)
    f.update(_noise_functions())
    f.update(sampling_functions(grid, {"a": a, "b": b, "c": c, "cells": cells}, ctx))
    f.update(map_functions(ctx.model))
    f["rand"] = lambda seed=0: hash01(ix, iy, int(seed) * 7919 + 17)
    f["_offset"] = lambda name, dx=0.0, dy=0.0: grid.sample(
        get(name) if name not in ("a", "b", "c", "cells") else attrs[name], ctx.x + dx, ctx.y + dy)
    try:
        Interpreter(f, get, put, vector=True, check=ctx.check).run(parse(p["code"]), {})
    except WrangleError as exc:
        raise _code_error(exc) from None
    color = out["color"] if out["color"] is not None else (out["value"],) * 3
    region = ctx.region_mask()
    cell_out = np.where(region, out["cell_id"], -1.0)
    return {
        "value": out["value"], "cell_id": cell_out,
        "warp": np.stack(out["warp"], axis=-1), "color": np.clip(np.stack(color, axis=-1), 0, 1),
    }


# ---- Element wrangles ----------------------------------------------------------------------

def _majority(lab: np.ndarray, other: np.ndarray, n: int) -> np.ndarray:
    """For each label 0..n-1 the most common value of `other` under it (-1 if none)."""
    out = np.full(n, -1, dtype=np.int64)
    ok = lab >= 0
    if not ok.any():
        return out
    pairs, counts = np.unique(np.stack([lab[ok], other[ok]], 1), axis=0, return_counts=True)
    order = np.lexsort((-counts, pairs[:, 0]))
    first = np.ones(len(order), dtype=bool)
    first[1:] = pairs[order[1:], 0] != pairs[order[:-1], 0]
    best = pairs[order[first]]
    out[best[:, 0]] = best[:, 1]
    return out


def _number(v, what):
    if isinstance(v, (bool, int, float, np.integer, np.floating)):
        return float(v)
    raise WrangleError(f"@{what} must be a number, not {type(v).__name__}")


def _paint(lab, keys, writes, name, default):
    vals = np.array([_number(writes.get(k, {}).get(name, default), name) for k in keys] + [default], dtype=np.float64)
    return vals[np.where(lab >= 0, lab, len(keys))]


def _eval_province(ctx: EvalContext, inputs, p):
    cells = inputs.get("cells")
    if cells is None:
        return {"cells": None, "value": None}
    region = ctx.region_mask()
    lab = quantize_ids(cells, region)
    n = int(lab.max()) + 1 if (lab >= 0).any() else 0
    keys = list(range(n))
    side = float(np.sqrt(ctx.pixel_area))
    el = Elements(lab, keys, ctx.x, ctx.y, ctx.water, side)
    pid, sid = _existing_tables(ctx)
    maj_p = _majority(lab, pid, n)
    maj_s = _majority(lab, sid, n)
    model = ctx.model
    info = model.province_info if model is not None else {}
    fields = {k: (_field(inputs.get(k), ctx) if inputs.get(k) is not None else None) for k in "abc"}
    fields["cells"] = np.asarray(cells, dtype=np.float64)
    sampling = sampling_functions(Grid(ctx), fields, ctx, lab, keys)

    def base(k):
        i = el.i(k)
        state = int(maj_s[i])
        owner = model.states[state].owner if model is not None and state in model.states else ""
        pinfo = info.get(int(maj_p[i]), {}) if maj_p[i] >= 0 else {}
        d = {
            "id": k, "area": float(el.area[i]), "cx": float(el.cx[i]), "cy": float(el.cy[i]),
            "perimeter": float(el.perimeter[i]), "coast_length": float(el.coast[i]), "coastal": bool(el.coast[i] > 0),
            "touches_border": bool(el.edge[i] > 0), "neighbours": len(el.nbr[i]), "state": state, "owner": owner or "",
            "province": int(maj_p[i]), "terrain": pinfo.get("terrain", ""), "continent": pinfo.get("continent", 0),
            "value": 0.0,
        }
        for name in "abc":
            if fields[name] is not None:
                d["mean_" + name] = sampling["mean_in"](name, k)
        return d

    try:
        run = ElementRun(el, "province", base, ctx, sampling, {"id", "value"})
        writes = run.run(p["code"], p["run_over"])
    except WrangleError as exc:
        raise _code_error(exc) from None
    new_id = np.array([int(_number(writes.get(k, {}).get("id", k), "id")) for k in keys] + [-1], dtype=np.float64)
    out_cells = new_id[np.where(lab >= 0, lab, n)]
    return {"cells": out_cells, "value": _paint(lab, keys, writes, "value", 0.0)}


def _state_base(model, el):
    states = model.states

    def base(k):
        s = states.get(int(k))
        i = el.i(k)
        d = {
            "id": int(k), "area": float(el.area[i]), "cx": float(el.cx[i]), "cy": float(el.cy[i]),
            "perimeter": float(el.perimeter[i]), "coast_length": float(el.coast[i]), "coastal": bool(el.coast[i] > 0),
            "neighbours": len(el.nbr[i]), "value": 0.0, "max_states": 0, "min_provinces": 0,
        }
        if s is not None:
            d.update({
                "name": s.name, "manpower": s.manpower, "category": s.category, "owner": s.owner or "",
                "controller": s.controller or s.owner or "", "provinces": len(s.provinces),
                "vp_total": float(sum(s.victory_points.values())), "cores": list(s.cores), "claims": list(s.claims),
                "resources": dict(s.resources), "state_buildings": dict(s.buildings),
            })
        return d
    return base


def _country_base(model, el):
    def base(k):
        i = el.i(k)
        owned = [s for s in model.states.values() if s.owner == k]
        return {
            "id": k, "tag": k, "states": sorted(s.id for s in owned), "manpower": sum(s.manpower for s in owned),
            "provinces": sum(len(s.provinces) for s in owned), "area": float(el.area[i]), "cx": float(el.cx[i]),
            "cy": float(el.cy[i]), "coastal": bool(el.coast[i] > 0), "neighbours": len(el.nbr[i]),
            "value": 0.0, "max_states": 0, "min_provinces": 0,
        }
    return base


def _eval_map_elements(kind: str):
    def evaluate(ctx: EvalContext, inputs, p):
        model = ctx.model
        if model is None or ctx.existing is None:
            raise _code_error(WrangleError(f"the {kind.capitalize()} Wrangle needs a loaded map"))
        el = map_elements(model, kind)
        ex = np.broadcast_to(ctx.existing, ctx.shape)
        sid = model.state_of[ex].astype(np.int64)
        if kind == "state":
            keys = np.array(el.keys, dtype=np.int64)
            lut = np.full(int(max(keys.max(initial=0), sid.max(initial=0))) + 2, -1, dtype=np.int64)
            lut[keys] = np.arange(len(keys))
            lab = np.where(sid >= 0, lut[np.clip(sid, 0, None)], -1)
        else:
            tag_index = {t: i for i, t in enumerate(el.keys)}
            per_state = np.array([tag_index.get(model.states[int(s)].owner, -1) if s >= 0 else -1
                                  for s in model.state_of.tolist()], dtype=np.int64)
            lab = per_state[ex]
        region = ctx.region_mask()
        lab = np.where(region, lab, -1)
        members = [el.keys[i] for i in np.unique(lab[lab >= 0]).tolist()]
        base = _state_base(model, el) if kind == "state" else _country_base(model, el)
        fields = {k: (_field(inputs.get(k), ctx) if inputs.get(k) is not None else None) for k in "ab"}
        extra = sampling_functions(Grid(ctx), fields, ctx, lab, list(el.keys))
        try:
            run = ElementRun(el, kind, base, ctx, extra, {"value", "max_states", "min_provinces"}, members)
            writes = run.run(p["code"], p["run_over"])
        except WrangleError as exc:
            raise _code_error(exc) from None
        return {name: _paint(lab, el.keys, writes, name, 0.0) for name in ("value", "max_states", "min_provinces")}
    return evaluate


# ---- Node types ------------------------------------------------------------------------------

PIXEL_DEFAULT = "# Runs for every pixel at once. @a, @b, @c are the inputs.\n@value = @a\n"
PROVINCE_DEFAULT = ("# Runs once per cell of the Cell ID input.\n"
                    "# Example: merge cells under half the median size into their biggest neighbour.\n"
                    "if @area < median_area() * 0.5 and biggest_neighbour() is not None:\n"
                    "    @id = biggest_neighbour()\n")
STATE_DEFAULT = ("# Runs once per state in the selection.\n"
                 "# @max_states / @min_provinces feed a State Split Output (0 = use its own setting).\n"
                 "@value = @manpower / 1000000\n"
                 "@max_states = clamp(round(@manpower / 400000), 1, 6)\n")
COUNTRY_DEFAULT = ("# Runs once per country in the selection.\n"
                   "@value = len(@states)\n")


def _code(default):
    return ParamSpec("code", "Snippet", "code", default, help="Python-like code. Press 'Functions' for the list.")


RUN_PARAM = ParamSpec("run_over", "Run over", "enum", RUN_EACH, choices=RUN_MODES, help=
                      "Each element: the snippet runs once per element, @attributes are that element's. "
                      "Once: it runs one time; loop over elements() and use attr()/setattr().")

WRANGLE_TYPES = [
    NodeType(
        "pixel_wrangle", "Pixel Wrangle", "Wrangle",
        inputs=(SocketSpec("a", "A", FLOAT), SocketSpec("b", "B", FLOAT), SocketSpec("c", "C", FLOAT),
                SocketSpec("v", "V", VECTOR), SocketSpec("cells", "Cell ID", IDS, is_ids=True)),
        outputs=(SocketSpec("value", "Value", FLOAT), SocketSpec("cell_id", "Cell ID", IDS, is_ids=True),
                 SocketSpec("warp", "Warp", VECTOR), SocketSpec("color", "Color", COLOR)),
        params=(_code(PIXEL_DEFAULT),),
        evaluate=_eval_pixel,
    ),
    NodeType(
        "province_wrangle", "Province Wrangle", "Wrangle",
        inputs=(SocketSpec("cells", "Cell ID", IDS, is_ids=True), SocketSpec("a", "A", FLOAT),
                SocketSpec("b", "B", FLOAT), SocketSpec("c", "C", FLOAT)),
        outputs=(SocketSpec("cells", "Cell ID", IDS, is_ids=True), SocketSpec("value", "Value", FLOAT)),
        params=(RUN_PARAM, _code(PROVINCE_DEFAULT)),
        evaluate=_eval_province,
    ),
    NodeType(
        "state_wrangle", "State Wrangle", "Wrangle",
        inputs=(SocketSpec("a", "A", FLOAT), SocketSpec("b", "B", FLOAT)),
        outputs=(SocketSpec("value", "Value", FLOAT), SocketSpec("max_states", "Max states", FLOAT),
                 SocketSpec("min_provinces", "Min provinces", FLOAT)),
        params=(RUN_PARAM, _code(STATE_DEFAULT)),
        evaluate=_eval_map_elements("state"),
    ),
    NodeType(
        "country_wrangle", "Country Wrangle", "Wrangle",
        inputs=(SocketSpec("a", "A", FLOAT), SocketSpec("b", "B", FLOAT)),
        outputs=(SocketSpec("value", "Value", FLOAT), SocketSpec("max_states", "Max states", FLOAT),
                 SocketSpec("min_provinces", "Min provinces", FLOAT)),
        params=(RUN_PARAM, _code(COUNTRY_DEFAULT)),
        evaluate=_eval_map_elements("country"),
    ),
]

HELP = """
<h3>Wrangle snippets</h3>
<p>Python-like code, run by the program's own interpreter (never by Python itself): no imports,
no files, no Python internals. Loops, recursion, list sizes and run time are capped.</p>
<p><b>Language:</b> variables, <code>= += -= *= /=</code>, <code>if/elif/else</code>, <code>for x in ...</code>,
<code>while</code> (capped), <code>break/continue</code>, <code>def</code> functions (recursion capped), <code>lambda</code>,
lists, dicts, sets, tuples, indexing and slices, list/dict comprehensions, f-strings,
<code>x if c else y</code>, <code>and/or/not</code>, <code>in</code>. Methods: list <code>append pop insert remove extend index count sort reverse</code>,
dict <code>keys values items get pop update setdefault</code>, str <code>upper lower startswith endswith replace split join strip find</code>.</p>
<p><b>@attributes</b> belong to the current element. Writing a name that isn't an output makes a custom attribute
that later wrangles of the same kind can read with <code>@name</code> or <code>attr(id, "name")</code>.</p>

<h4>Pixel Wrangle (runs on all pixels at once)</h4>
<p>Read: <code>@x @y @a @b @c @v @vx @vy @cells @water @coastal @state @province @inside @pixel_area</code>.
Write: <code>@value @cell_id @warp</code> (2 values) <code>@color</code> (3 values, 0..1).
<code>@a(dx, dy)</code> reads input a at an offset in map pixels. An <code>if</code> on a per-pixel condition works per pixel;
<code>break/return</code> can't depend on one. <code>rand(seed)</code> is per pixel.</p>

<h4>Province Wrangle (per cell of the Cell ID input)</h4>
<p>Read: <code>@id @area @cx @cy @perimeter @coast_length @coastal @touches_border @neighbours @state @owner @province
@terrain @continent @mean_a @mean_b @mean_c</code>. Write: <code>@id</code> (another cell's id merges them), <code>@value</code>.</p>

<h4>State Wrangle / Country Wrangle (per state / country in the selection)</h4>
<p>State: <code>@id @name @manpower @category @owner @controller @provinces @area @cx @cy @perimeter @coastal @coast_length
@neighbours @vp_total @cores @claims @resources @state_buildings</code>.
Country: <code>@id @tag @states @manpower @provinces @area @cx @cy @coastal @neighbours</code>.
Write: <code>@value</code> (painted over it), <code>@max_states @min_provinces</code> (connect to a State Split Output;
0 = use its own setting). Topology and geometry use the whole map.</p>

<h4>Elements (Province, State, Country)</h4>
<p><code>elements() current() attr(id, name) setattr(id, name, value) where(name, op, value)</code>
(op: <code>&lt; &lt;= &gt; &gt;= == != in contains</code>) <code>group_by(ids, name) rank(id, name)</code>.
Writes are applied after the run, so the order of elements doesn't matter.</p>

<h4>Topology</h4>
<p><code>neighbours(id) border(a, b) biggest_neighbour(id) perimeter(id) coast_length(id) is_coastal(id) touches_border(id)
bfs(ids)</code> (id -&gt; steps) <code>flood(id, cond) components(ids) path(a, b) ring(id, n) dist_to(ids, id)
dist_to_coast(id) dist_to_border(id)</code>. The id can be left out for the current element.</p>

<h4>Geometry</h4>
<p><code>area(id) centroid(id) bbox(id) compactness(id)</code> (1 = circle) <code>elongation(id) convexity(id)
distance(a, b) angle(a, b) nearest(id, ids) median_area() mean_area()</code>.</p>

<h4>Sampling</h4>
<p><code>sample(name, x, y) blur(name, r) grad(name) cell_at(x, y) province_at(x, y) state_at(x, y)</code>;
in element wrangles also <code>mean_in(name, id) min_in(name, id) max_in(name, id)</code>. Names: "a", "b", "c", "cells".</p>

<h4>Map data (read only)</h4>
<p>Provinces: <code>terrain(p) continent(p) ptype(p) vp(p) buildings(p) building(p, name) state_of(p)</code>.
States: <code>provinces_of(s) cores(s) claims(s) owner_of(s) manpower_of(s) category_of(s) resources_of(s)</code>.
Countries: <code>states_of(tag) capital(tag)</code> (the state with the biggest victory point) <code>neighbours_of(tag)</code>.</p>

<h4>Strings, statistics, maths, random, noise</h4>
<p><code>upper lower startswith endswith contains replace split join strip str int float len</code><br>
<code>median mean stdev percentile count histogram sum min max any all sorted filter map enumerate zip reversed range</code><br>
<code>abs clamp lerp fit fit01 smoothstep floor ceil round sqrt pow exp log sin cos tan atan2 hypot sign frac degrees radians pi</code><br>
<code>rand(seed) rand_choice(list, seed) shuffle(list, seed) weighted_choice(dict, seed)</code> (stable per element)<br>
<code>noise(x, y, scale, seed) fbm(x, y, scale, octaves, seed) ridged(...) worley(x, y, scale, seed)</code></p>
"""
