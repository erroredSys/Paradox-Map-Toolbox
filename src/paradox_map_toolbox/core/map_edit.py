"""Apply Regenerate / Split to the in-memory map. Nothing here writes files."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .map_data import State
from .map_model import MapModel, split_building, split_shares
from .preview import GeneratedRegion
from .split import split_state


@dataclass
class MapSnapshot:
    """Everything that defines the editable map: provinces.bmp pixels, definition.csv, states."""
    rgb: np.ndarray
    definitions: dict
    states: dict[int, State]
    notes: list[str] = field(default_factory=list)
    # Tools tab data (core.map_extras.MapExtras). None = keep the current map's.
    extras: object = None


def snapshot(model: MapModel) -> MapSnapshot:
    return MapSnapshot(model.layers["provinces"], model.definitions, model.states, extras=model.extras)


def _majority(keys_a: np.ndarray, keys_b: np.ndarray) -> dict[int, int]:
    """For each value in keys_a, the most common paired value in keys_b."""
    if keys_a.size == 0:
        return {}
    pairs, counts = np.unique(np.stack([keys_a, keys_b], axis=1), axis=0, return_counts=True)
    best: dict[int, tuple[int, int]] = {}
    for (a, b), c in zip(pairs.tolist(), counts.tolist()):
        if a not in best or c > best[a][1]:
            best[a] = (b, c)
    return {a: b for a, (b, _) in best.items()}


def _match_ids(new_k: np.ndarray, old_pid: np.ndarray, count: int, removed: list[int], max_id: int,
               important: set[int] = frozenset()) -> list[int]:
    """new province index -> province ID, preferring the ID of the old province it overlaps most.
    Old provinces in `important` (with victory points or buildings) are matched first, so their
    references stay put whenever possible."""
    ok = old_pid >= 0
    pairs, counts = np.unique(np.stack([new_k[ok], old_pid[ok]], axis=1), axis=0, return_counts=True)
    ids: list[int | None] = [None] * count
    taken: set[int] = set()
    priority = np.array([p in important for p in pairs[:, 1].tolist()], dtype=np.int64)
    for i in np.lexsort((-counts, -priority)).tolist():
        k, old = int(pairs[i, 0]), int(pairs[i, 1])
        if ids[k] is None and old not in taken:
            ids[k] = old
            taken.add(old)
    spare = [p for p in removed if p not in taken]
    nxt = max_id + 1
    for k in range(count):
        if ids[k] is None:
            if spare:
                ids[k] = spare.pop(0)
            else:
                ids[k] = nxt
                nxt += 1
    return ids


def apply_regenerate(model: MapModel, region: GeneratedRegion) -> MapSnapshot:
    if region.step != 1:
        raise ValueError("This selection is too large to apply at full resolution yet.")
    ids, x0, y0 = region.ids, region.x0, region.y0
    h, w = ids.shape
    inside = ids >= 0
    old_u = model.index.inverse[y0 : y0 + h, x0 : x0 + w]
    old_pid = model.province_of[old_u].astype(np.int64)
    removed = sorted(set(old_pid[inside].tolist()) - {-1})

    # IDs: each new province takes the ID of the old province it overlaps most (one to one),
    # so victory points, buildings, supply nodes etc. keep their province IDs wherever the
    # shapes roughly line up. Leftover new provinces take the other removed IDs, then IDs after
    # the highest one.
    count = region.count
    max_id = max((info["id"] for info in model.definitions.values()), default=0)
    important = {p for st in model.states.values() for p in (*st.victory_points, *st.province_buildings)}
    new_ids = _match_ids(ids[inside], old_pid[inside], count, removed, max_id, important)
    freed = sorted(set(removed) - set(new_ids))

    rgb = model.layers["provinces"].copy()
    crop = rgb[y0 : y0 + h, x0 : x0 + w]
    crop[inside] = region.colors[ids[inside]]

    # Terrain/continent from the old province each new one mostly covers; coastal if it touches
    # the sea (lakes don't count: HoI4 compares the flag with sea adjacency on the bitmap).
    flat_new, flat_old = ids[inside], old_pid[inside]
    source = _majority(flat_new, flat_old)
    sea_of = np.array([(model.definitions.get(tuple(c)) or {}).get("type") == "sea"
                       for c in model.index.colors.tolist()], dtype=bool)
    water = sea_of[old_u]
    coastal = set()
    for a, b in ((ids[:, 1:], water[:, :-1]), (ids[:, :-1], water[:, 1:]), (ids[1:, :], water[:-1, :]), (ids[:-1, :], water[1:, :])):
        coastal.update(np.unique(a[(a >= 0) & b]).tolist())

    removed_set = set(removed)
    definitions = {rgb_: info for rgb_, info in model.definitions.items() if info["id"] not in removed_set}
    for k in range(count):
        old = model.province_info.get(source.get(k, -1), {})
        definitions[tuple(int(c) for c in region.colors[k])] = {
            "id": new_ids[k], "type": "land", "coastal": k in coastal,
            "terrain": old.get("terrain", "plains"), "continent": old.get("continent", 1),
        }

    # Each old province's references (victory points, naval bases...) go to the new province
    # that covers most of it.
    old_to_new = {o: new_ids[n] for o, n in _majority(flat_old, flat_new).items()}
    new_state = _majority(flat_new, model.state_of[old_u][inside].astype(np.int64))

    states = copy.deepcopy(model.states)
    by_state: dict[int, list[int]] = {}
    for k in range(count):
        by_state.setdefault(new_state.get(k, -1), []).append(new_ids[k])
    for sid, st in states.items():
        st.provinces = [p for p in st.provinces if p not in removed_set] + by_state.get(sid, [])
        st.victory_points = {old_to_new.get(p, p): v for p, v in st.victory_points.items()}
        remapped: dict[int, dict[str, int]] = {}
        for p, blds in st.province_buildings.items():
            target = remapped.setdefault(old_to_new.get(p, p), {})
            for name, level in blds.items():
                target[name] = max(target.get(name, 0), level)
        st.province_buildings = remapped

    notes = [f"Replaced {len(removed)} province(s) with {count} new one(s)."]
    if freed:
        notes.append(
            f"{len(freed)} province ID(s) are now unused ({', '.join(map(str, freed[:10]))}"
            f"{'...' if len(freed) > 10 else ''}). HoI4 needs IDs without gaps, so these will be compacted on export."
        )
    moved = [o for o, n in old_to_new.items() if o != n and any(o in st.victory_points or o in st.province_buildings for st in model.states.values())]
    if moved:
        notes.append(f"Moved victory points / province buildings of {len(moved)} old province(s) to the new provinces covering them.")
    return MapSnapshot(rgb, definitions, states, notes)


def apply_split(model: MapModel, state: State, weights: list[float], ref_update: list[str] | None = None) -> MapSnapshot:
    return apply_split_many(model, [state], weights, ref_update)


def apply_split_many(model: MapModel, to_split: list[State], weights: list[float],
                     ref_update: list[str] | None = None) -> MapSnapshot:
    """Split each state into len(weights) new states with the same shares (4 states x 2 = 8)."""
    states = copy.deepcopy(model.states)
    notes = []
    for state in to_split:
        result = split_state(model, state, weights)
        if result is None:
            raise ValueError(f"State {state.id} isn't on the map.")
        groups = result[0]
        k = max(groups.values()) + 1
        provs = list(states[state.id].provinces)
        lists = [[p for p in provs if groups.get(p) == g] for g in range(k)]
        ids = _split_into(states, states[state.id], lists, list(weights[:k]), ref_update=ref_update)
        notes.append(f"Split state {state.id} into states {', '.join(map(str, ids))}.")
    if ref_update:
        notes.append(_REF_NOTE)
    return MapSnapshot(model.layers["provinces"], model.definitions, states, notes)


_REF_NOTE = ("Update all References is on: the mod's references to the split states get the new states "
             "when you export (check the export preview).")


def _split_into(states: dict[int, State], original: State, lists: list[list[int]], w: list[float],
                shares: tuple[list[int], dict[str, list[int]]] | None = None,
                ref_update: list[str] | None = None) -> list[int]:
    """Split `original` into states made of the province lists; the first keeps its ID.
    Manpower and state buildings are shared by the weights `w`, unless `shares` gives
    (manpower per new state, {building: level per new state}) directly."""
    next_id = max(states) + 1
    ids = [original.id] + list(range(next_id, next_id + len(lists) - 1))
    if shares is not None:
        manpower, buildings = shares
    else:
        manpower = split_shares(original.manpower, w)
        buildings = {name: split_building(name, v, w) for name, v in original.buildings.items()}
    all_vps = dict(original.victory_points)
    all_pb = dict(original.province_buildings)
    for g, sid in enumerate(ids):
        provs = lists[g]
        st = original if g == 0 else State(
            sid, f"STATE_{sid}", original.owner, [], Path(original.file).with_name(f"{sid}-STATE_{sid}.txt"),
            category=original.category, source_id=original.source_id or original.id,
            cores=list(original.cores), claims=list(original.claims), controller=original.controller,
            strategic_region=original.strategic_region,
        )
        st.provinces = provs
        st.manpower = manpower[g]
        st.buildings = {name: parts[g] for name, parts in buildings.items()}
        st.victory_points = {p: v for p, v in all_vps.items() if p in provs}
        st.province_buildings = {p: b for p, b in all_pb.items() if p in provs}
        if g > 0:
            st.ref_update = list(ref_update or [])
        states[sid] = st
    return ids


def apply_state_plan(model: MapModel, plan, ref_update: list[str] | None = None) -> MapSnapshot:
    """Apply a node-graph state split (core.state_split.StateSplitPlan). Provinces are untouched.
    Manpower and state buildings are shared as the State Split Output's settings say."""
    from .state_split import state_shares

    states = copy.deepcopy(model.states)
    notes = []
    for sid, lists in sorted(plan.groups.items()):
        if len(lists) < 2 or sid not in states:
            continue
        original = states[sid]
        on_map = set(p for c in lists for p in c)
        lists = [list(c) for c in lists]
        # provinces of the state that weren't in the plan (e.g. off-map) stay with the biggest piece
        lists[0].extend(p for p in original.provinces if p not in on_map)
        shares = state_shares(plan, original, plan.groups[sid])
        ids = _split_into(states, original, lists, [], shares, ref_update)
        notes.append(f"Split state {sid} into states {', '.join(map(str, ids))}.")
    if not notes:
        notes.append("No state was split.")
    elif ref_update:
        notes.append(_REF_NOTE)
    return MapSnapshot(model.layers["provinces"], model.definitions, states, notes)
