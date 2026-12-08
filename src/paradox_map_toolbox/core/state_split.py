"""Procedural state splitting: a node graph's State Split Output cuts the selected states.

New states are always made of whole, existing provinces: each province goes to the Cell ID
that covers most of it, pieces that aren't connected become separate states, and tiny ones are
merged into a neighbour. provinces.bmp and definition.csv are never touched, so this is fully
independent of province generation (Province Output)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .contiguity import quantize_ids
from .map_data import State
from .map_model import LEVEL_BUILDINGS, MapModel, Selection, split_building, split_shares
from .nodes.graph import Graph
from .nodes.library import STATE_SHARE_MODES
from .nodes.types import EvalContext

DIM = 0.3
PALETTE = np.array(
    [(230, 159, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66), (0, 114, 178),
     (213, 94, 0), (204, 121, 167), (150, 220, 120), (180, 140, 255), (255, 120, 120)],
    dtype=np.float64,
)

# How a split state's manpower / state buildings are shared between its new states.
SHARE_MODES = STATE_SHARE_MODES


@dataclass
class StateSplitPlan:
    groups: dict[int, list[list[int]]]   # state id -> new states (province id lists), biggest first
    area: dict[int, int]                 # province id -> pixels (for sharing manpower/buildings)
    image: np.ndarray | None = None      # preview (RGB) over the selection's crop
    issues: list[str] = field(default_factory=list)
    weight: dict[int, float] = field(default_factory=dict)  # province id -> sum of the Weight input
    settings: dict = field(default_factory=dict)              # the output node's share settings

    @property
    def new_state_count(self) -> int:
        return sum(len(g) for g in self.groups.values())

    @property
    def split_count(self) -> int:
        return sum(1 for g in self.groups.values() if len(g) > 1)


def share_weights(plan: StateSplitPlan, lists: list[list[int]], mode: str, main_bonus: float = 0.0) -> list[float]:
    """Normalised shares of the new states (the first is the main one, which keeps the state's ID).
    `main_bonus` (0..1) is given to the main state first; the rest is shared by `mode`."""
    n = len(lists)
    if n == 0:
        return []
    if mode == "All to main state":
        return [1.0] + [0.0] * (n - 1)
    if mode == "By provinces":
        w = [float(len(c)) for c in lists]
    elif mode == "Equally":
        w = [1.0] * n
    elif mode == "By Weight input" and plan.weight:
        w = [float(sum(plan.weight.get(p, 0.0) for p in c)) for c in lists]
    else:  # By area (also the fallback when the Weight input isn't connected)
        w = [float(sum(plan.area.get(p, 0) for p in c)) for c in lists]
    total = sum(w)
    if total <= 0:
        w, total = [1.0] * n, float(n)
    b = min(1.0, max(0.0, float(main_bonus)))
    return [(b if i == 0 else 0.0) + (1.0 - b) * x / total for i, x in enumerate(w)]


def state_shares(plan: StateSplitPlan, state: State, lists: list[list[int]] | None = None
                 ) -> tuple[list[int], dict[str, list[int]]]:
    """(manpower per new state, {state building: level per new state}) for one split state."""
    lists = plan.groups[state.id] if lists is None else lists
    cfg = plan.settings
    bonus = float(cfg.get("main_bonus", 0)) / 100.0
    wm = share_weights(plan, lists, cfg.get("manpower_share", SHARE_MODES[0]), bonus)
    wb = share_weights(plan, lists, cfg.get("buildings_share", SHARE_MODES[0]), bonus)
    keep_levels = bool(cfg.get("keep_infrastructure", True))
    manpower = split_shares(int(state.manpower), wm)
    buildings = {name: split_building(name, v, wb, keep_levels) for name, v in state.buildings.items()}
    return manpower, buildings


class _DSU:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, a):
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _adjacency(pid: np.ndarray) -> dict[tuple[int, int], int]:
    """(province a, province b) with a < b -> shared border length in pixels."""
    pairs = []
    for a, b in ((pid[:, :-1], pid[:, 1:]), (pid[:-1, :], pid[1:, :])):
        d = (a != b) & (a >= 0) & (b >= 0)
        lo, hi = np.minimum(a[d], b[d]), np.maximum(a[d], b[d])
        pairs.append(np.stack([lo, hi], axis=1))
    allp = np.concatenate(pairs) if pairs else np.zeros((0, 2), np.int64)
    if not len(allp):
        return {}
    uniq, counts = np.unique(allp, axis=0, return_counts=True)
    return {(int(a), int(b)): int(c) for (a, b), c in zip(uniq.tolist(), counts.tolist())}


def plan_state_split(model: MapModel, selection: Selection, graph: Graph, max_pixels: float = 4_000_000,
                     on_node=None, cancelled=None, preview: bool = False) -> StateSplitPlan | None:
    cropped = model.mask(selection, pad=2)
    if cropped is None:
        return None
    mask, x0, y0 = cropped
    h, w = mask.shape
    out_node = graph.output_node("state_split_output")
    params = out_node.params if out_node is not None else {}
    min_prov = max(1, int(params.get("min_provinces", 3)))
    max_states = int(params.get("max_states", 0))
    settings = {k: params.get(k, d) for k, d in (("manpower_share", SHARE_MODES[0]), ("buildings_share", SHARE_MODES[0]),
                                                  ("main_bonus", 0), ("keep_infrastructure", True))}

    # 1. Evaluate the graph (downsampled if big: it only has to vote per province).
    step = max(1, int(np.ceil(np.sqrt(h * w / max_pixels))))
    region = mask[::step, ::step]
    inv = model.index.inverse[y0 : y0 + h : step, x0 : x0 + w : step]
    gy, gx = np.meshgrid(np.arange(0, h, step) + y0 + 0.5, np.arange(0, w, step) + x0 + 0.5, indexing="ij")
    ctx = EvalContext(gx, gy, region, model.water_of[inv], inv, float(step * step), model.density_stats(),
                      on_node, cancelled, preview, model=model)
    result = graph.evaluate(ctx, "state_split_output")
    cells = result["cells"]
    if on_node is not None:
        on_node("assigning provinces")
    ctx.check()
    lab = quantize_ids(cells, region)
    # Bounds before the output (By state / country / input zones, drawn lines): pieces on two
    # sides of a bound are never merged, like the province clean-up nodes.
    bounds_zones, bounds_lines = graph.output_bounds(ctx, "state_split_output")
    # Per-state settings from the output's Min provinces / Max states inputs (e.g. a State
    # Wrangle): the median of the field over the state; <= 0 or unconnected = the node's setting.
    st_grid = np.where(region, model.state_of[inv], -1).astype(np.int64)

    def per_state(name: str, default: int) -> dict[int, int]:
        field = result.get(name)
        if field is None:
            return {}
        f = np.broadcast_to(np.asarray(field, dtype=np.float64), region.shape)
        ok = (st_grid >= 0) & np.isfinite(f) & (f > 0)
        out: dict[int, int] = {}
        for sid in np.unique(st_grid[ok]).tolist():
            out[int(sid)] = max(1, int(round(float(np.median(f[ok & (st_grid == sid)])))))
        return out

    min_by_state = per_state("min_provinces", min_prov)
    max_by_state = per_state("max_states", max_states)
    pid_s = np.where(region, model.province_of[inv], -1).astype(np.int64)
    separated = _bound_separation(pid_s, st_grid, bounds_zones, bounds_lines)

    # Weight input (for sharing manpower / buildings): its sum over each province.
    weight: dict[int, float] = {}
    wfield = result.get("weight")
    if wfield is not None:
        f = np.broadcast_to(np.asarray(wfield, dtype=np.float64), region.shape)
        f = np.where(np.isfinite(f), np.clip(f, 0.0, None), 0.0)
        inside = pid_s >= 0
        if inside.any():
            ids_w, inv_w = np.unique(pid_s[inside], return_inverse=True)
            sums = np.bincount(inv_w, weights=f[inside]) * float(step * step)
            weight = dict(zip(ids_w.tolist(), sums.tolist()))

    # 2. Each province votes for the Cell ID covering most of it.
    ok = (pid_s >= 0) & (lab >= 0)
    label_of: dict[int, int] = {}
    if ok.any():
        pairs, counts = np.unique(np.stack([pid_s[ok], lab[ok]], axis=1), axis=0, return_counts=True)
        order = np.lexsort((-counts, pairs[:, 0]))
        seen = set()
        for p, l in pairs[order].tolist():
            if p not in seen:
                seen.add(p)
                label_of[p] = l

    # 3. Full-resolution provinces of the selection: areas and who touches whom.
    pid_full = np.where(mask, model.province_of[model.index.inverse[y0 : y0 + h, x0 : x0 + w]], -1).astype(np.int64)
    ids, areas = np.unique(pid_full[pid_full >= 0], return_counts=True)
    area = dict(zip(ids.tolist(), areas.tolist()))
    border = _adjacency(pid_full)
    neighbours: dict[int, dict[int, int]] = {p: {} for p in area}
    for (a, b), c in border.items():
        neighbours[a][b] = c
        neighbours[b][a] = c
    sid_full = np.where(mask, model.state_of[model.index.inverse[y0 : y0 + h, x0 : x0 + w]], -1).astype(np.int64)
    sp = np.unique(np.stack([pid_full[pid_full >= 0], sid_full[pid_full >= 0]], axis=1), axis=0)
    state_of = {int(p): int(s) for p, s in sp.tolist()}

    # Provinces too small to get a sample (downsampled cook) follow their neighbours.
    for _ in range(64):
        missing = [p for p in area if p not in label_of]
        if not missing:
            break
        progress = False
        for p in missing:
            votes: dict[int, int] = {}
            for q, c in neighbours[p].items():
                if q in label_of and state_of.get(q) == state_of.get(p):
                    votes[label_of[q]] = votes.get(label_of[q], 0) + c
            if votes:
                label_of[p] = max(votes, key=votes.get)
                progress = True
        if not progress:
            for p in missing:
                label_of[p] = -1 - p  # isolated: its own group
            break

    # 4. Per state: connected pieces of the same Cell ID, then merge tiny / surplus pieces.
    groups: dict[int, list[list[int]]] = {}
    issues: list[str] = []
    by_state: dict[int, list[int]] = {}
    for p, s in state_of.items():
        if s >= 0:
            by_state.setdefault(s, []).append(p)
    bound_kept = bound_over = 0
    for sid, provs in sorted(by_state.items()):
        ctx.check()
        min_p = min_by_state.get(sid, min_prov)
        max_s = max_by_state.get(sid, max_states)
        pset = set(provs)
        dsu = _DSU(provs)
        for p in provs:
            for q in neighbours[p]:
                if q in pset and label_of[p] == label_of[q] and not separated(p, q):
                    dsu.union(p, q)
        comps: dict[int, list[int]] = {}
        for p in provs:
            comps.setdefault(dsu.find(p), []).append(p)
        comps_l = list(comps.values())

        def size(c):
            return sum(area[p] for p in c)

        def borders(i) -> dict[int, int]:
            """Border shared with each other piece, not counting edges across a Bounds line/zone."""
            owner = {p: k for k, c in enumerate(comps_l) for p in c}
            shared: dict[int, int] = {}
            for p in comps_l[i]:
                for q, c in neighbours[p].items():
                    j = owner.get(q)
                    if j is not None and j != i and not separated(p, q):
                        shared[j] = shared.get(j, 0) + c
            return shared

        def touches(i) -> bool:
            owner = {p: k for k, c in enumerate(comps_l) for p in c}
            return any(owner.get(q, i) != i for p in comps_l[i] for q in neighbours[p])

        def same_side(i, k) -> bool:
            return not any(separated(p, q) for p in comps_l[i][:1] for q in comps_l[k][:1])

        def merge_piece(i, shared=None) -> bool:
            """Merge piece i into the piece it shares the most border with. A piece that touches
            no other piece of its state (an island or exclave) joins a piece with the same Cell ID,
            else the state's biggest piece. Never across a Bounds line or zone: False if it can't."""
            shared = borders(i) if shared is None else shared
            if shared:
                j = max(shared, key=shared.get)
            else:
                lab_i = label_of[comps_l[i][0]]
                others = [k for k in range(len(comps_l)) if k != i and same_side(i, k)]
                if not others:
                    return False
                j = max(others, key=lambda k: (label_of[comps_l[k][0]] == lab_i, size(comps_l[k])))
            comps_l[j].extend(comps_l[i])
            del comps_l[i]
            return True

        # Islands and exclaves never become states of their own: they follow the mainland.
        i = 0
        while len(comps_l) > 1 and i < len(comps_l):
            if not touches(i) and merge_piece(i, {}):
                i = 0
            else:
                i += 1
        # Only the small pieces themselves are merged (smallest first), never a big one; a piece
        # boxed in by Bounds stays as it is.
        stuck: set[int] = set()  # (by first province)
        while len(comps_l) > 1:
            small = [i for i, c in enumerate(comps_l) if len(c) < min_p and c[0] not in stuck]
            if not small:
                break
            i = min(small, key=lambda i: size(comps_l[i]))
            first = comps_l[i][0]
            if not borders(i) and touches(i) or not merge_piece(i):
                stuck.add(first)
        if stuck:
            bound_kept += len(stuck)
        stuck = set()
        while max_s > 0 and len(comps_l) > max_s:
            cand = [i for i, c in enumerate(comps_l) if c[0] not in stuck]
            if not cand:
                break
            i = min(cand, key=lambda i: size(comps_l[i]))
            first = comps_l[i][0]
            if not borders(i) and touches(i) or not merge_piece(i):
                stuck.add(first)
        if max_s > 0 and len(comps_l) > max_s:
            bound_over += 1
        comps_l.sort(key=lambda c: -sum(area[p] for p in c))  # biggest keeps the state's ID
        groups[sid] = [sorted(c) for c in comps_l]

    if bound_kept:
        issues.append(f"{bound_kept} new state(s) are smaller than Min provinces but were kept: merging them "
                      "would cross a Bounds line or zone.")
    if bound_over:
        issues.append(f"{bound_over} state(s) are cut into more than Max new states: merging further would "
                      "cross a Bounds line or zone.")
    plan = StateSplitPlan(groups, area, None, issues, weight, settings)
    uses_weight = "By Weight input" in (settings["manpower_share"], settings["buildings_share"])
    if uses_weight and wfield is None:
        issues.append("Manpower or buildings are shared 'By Weight input', but nothing is connected to the "
                      "Weight input of the State Split Output: they are shared by area instead.")
    unsplit = [sid for sid, g in groups.items() if len(g) == 1]
    if unsplit and len(unsplit) == len(groups):
        issues.append("No state gets split: the Cell IDs are bigger than the states (try a smaller cell size / scale), "
                      "or Min provinces per state is too high, or Max new states (per state, e.g. from a State Wrangle) is 1.")

    # 5. Preview: each new state its own colour (touching ones differ), dark outlines.
    plan.image = _preview(model, pid_s, inv, groups, x0, y0, step, h, w)
    return plan


def _bound_separation(pid_s: np.ndarray, st_grid: np.ndarray, zones, lines):
    """separated(p, q): whether provinces p and q lie on two sides of a Bounds zone border or
    drawn line (sampled on the cooked grid; a province without samples is never separated).
    Like a cell, a state a line touches is divided along the whole line, extended straight on
    past its ends (so a line that stops inside the state still splits all of it)."""
    inside = pid_s >= 0
    if (zones is None and not lines) or not inside.any():
        return lambda p, q: False
    ids, inv = np.unique(pid_s[inside], return_inverse=True)
    n = np.bincount(inv).astype(np.float64)
    zone_of: dict[int, int] = {}
    if zones is not None:
        z = np.broadcast_to(np.asarray(zones), pid_s.shape)[inside].astype(np.int64)
        pairs, counts = np.unique(np.stack([inv, z], axis=1), axis=0, return_counts=True)
        order = np.lexsort((-counts, pairs[:, 0]))
        for k, zz in pairs[order].tolist():
            zone_of.setdefault(int(ids[k]), int(zz))
    sides: list[tuple[set[int], dict[int, bool]]] = []
    for near, side in lines or []:
        touched = np.unique(st_grid[np.asarray(near, dtype=bool) & inside])
        in_touched = np.isin(st_grid[inside], touched)
        cut = np.bincount(inv, weights=in_touched.astype(np.float64)) > 0   # provinces of states it touches
        frac = np.bincount(inv, weights=np.asarray(side)[inside].astype(np.float64)) / n
        sides.append(({int(p) for p in ids[cut].tolist()}, dict(zip(ids.tolist(), (frac > 0.5).tolist()))))

    def separated(p: int, q: int) -> bool:
        zp, zq = zone_of.get(p), zone_of.get(q)
        if zp is not None and zq is not None and zp != zq:
            return True
        for near_set, side_of in sides:
            if p in near_set and q in near_set and side_of.get(p) != side_of.get(q):
                return True
        return False

    return separated


def _preview(model, pid_s, inv, groups, x0, y0, step, h, w) -> np.ndarray:
    new_of: dict[int, int] = {}
    n = 0
    for sid in sorted(groups):
        for c in groups[sid]:
            for p in c:
                new_of[p] = n
            n += 1
    keys = np.array(sorted(new_of), dtype=np.int64)
    vals = np.array([new_of[k] for k in keys.tolist()], dtype=np.int64)
    g = np.full(pid_s.shape, -1, dtype=np.int64)
    inside = pid_s >= 0
    if len(keys):
        pos = np.clip(np.searchsorted(keys, pid_s[inside]), 0, len(keys) - 1)
        hit = keys[pos] == pid_s[inside]
        g[inside] = np.where(hit, vals[pos], -1)
    adj: list[set[int]] = [set() for _ in range(n)]
    for a, b in ((g[:, :-1], g[:, 1:]), (g[:-1, :], g[1:, :])):
        d = (a != b) & (a >= 0) & (b >= 0)
        for p, q in set(zip(a[d].tolist(), b[d].tolist())):
            adj[p].add(q)
            adj[q].add(p)
    color_of = np.zeros(max(n, 1), dtype=np.int64)
    for i in range(n):
        taken = {int(color_of[j]) for j in adj[i] if j < i}
        color_of[i] = next(c for c in range(len(PALETTE) + n) if c not in taken) % len(PALETTE)
    img = PALETTE[color_of[np.clip(g, 0, None)]]

    def edges(a):
        e = np.zeros(a.shape, dtype=bool)
        e[:, 1:] |= a[:, 1:] != a[:, :-1]
        e[1:, :] |= a[1:, :] != a[:-1, :]
        return e

    inside = g >= 0
    img[edges(pid_s) & inside] *= 0.75
    img[edges(g) & inside] = (25, 25, 25)
    background = model.layers["states"][y0 : y0 + h : step, x0 : x0 + w : step][: g.shape[0], : g.shape[1]]
    out = np.where(inside[..., None], img, background.astype(np.float64) * DIM)
    return out.astype(np.uint8)
