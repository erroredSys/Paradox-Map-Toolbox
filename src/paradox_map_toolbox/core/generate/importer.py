"""Bring an existing map (as loaded in the Edit tab) into the Generate tab: its heightmap becomes
the Imported height source, and its provinces, states and countries become the generator's
political layers, so the climate, colours, regions and export can be redone on top of them."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .fields import set_imported_height
from .political import Country, GenState, Political, Province, _components, adjacency_pairs
from .settings import TERRAINS

HOI4_SEA_LEVEL = 94.5 / 255  # heightmap.bmp: below 95 is under water


def register_height(key: str, gray: np.ndarray) -> None:
    """Make an 8-bit greyscale heightmap available to the Imported height mode under `key`."""
    set_imported_height(key, gray)  # only one imported map at a time; they can be big


def height_from_provinces(inverse: np.ndarray, water_of: np.ndarray) -> np.ndarray:
    """A stand-in heightmap when the map has none: land a bit above sea level, sea below,
    rising slowly away from the coast."""
    water = water_of[inverse]
    d_land = ndimage.distance_transform_edt(~water)
    d_sea = ndimage.distance_transform_edt(water)
    scale = max(inverse.shape) / 40
    h = np.where(water, 94 - 40 * (1 - np.exp(-d_sea / scale)), 96 + 90 * (1 - np.exp(-d_land / (scale * 3))))
    return np.clip(h, 0, 255).astype(np.uint8)


def political_from_map(inverse: np.ndarray, colors: np.ndarray, definitions: dict, states: dict,
                       country_colors: dict, f: dict, wrap_x: bool, report=None, cancelled=None) -> Political:
    """Provinces, states and countries of a loaded map, in the generator's form.

    Provinces are renumbered 1..N in the order of their old ids (colours missing from
    definition.csv go last), so the export is a consistent new set of files."""
    report = report or (lambda text, frac: None)
    cancelled = cancelled or (lambda: False)
    K = len(colors)
    H, W = inverse.shape
    infos = [definitions.get(tuple(int(v) for v in c)) for c in colors]
    order = sorted(range(K), key=lambda k: (infos[k] is None, infos[k]["id"] if infos[k] else 0, k))
    new_index = np.empty(K, dtype=np.int32)
    new_index[order] = np.arange(K)
    labels = new_index[inverse]
    if cancelled():
        return None

    report("Measuring provinces", 0.2)
    flat = labels.ravel()
    pixels = np.bincount(flat, minlength=K).astype(np.float64)
    ys, xs = np.divmod(np.arange(flat.size), W)
    cx = np.bincount(flat, xs, K) / np.maximum(pixels, 1)
    cy = np.bincount(flat, ys, K) / np.maximum(pixels, 1)

    def mean(a):
        return np.bincount(flat, a.ravel().astype(np.float64), K) / np.maximum(pixels, 1)

    d_mean = mean(f["density"]) if "density" in f else np.zeros(K)
    t_mean, m_mean = mean(f["temperature"]), mean(f["moisture"])
    s_mean, lat_mean = mean(f["seasonality"]), mean(f["latitude"])
    land_share = mean(f["height"] >= 0.5)
    if cancelled():
        return None

    report("Province types, terrain and coasts", 0.5)
    ter = f.get("terrain")
    n_ter = len(TERRAINS)
    majority = None
    if ter is not None:
        counts = np.bincount(flat * n_ter + ter.ravel(), minlength=K * n_ter).reshape(K, n_ter)
        majority = counts[:, 2:].argmax(axis=1) + 2
    adj = adjacency_pairs(labels, wrap_x)
    kinds, terrains, coastal_def, continents, old_ids = [], [], [], [], []
    for new in range(K):
        info = infos[order[new]]
        if info is not None:
            kind = info.get("type", "land")
            kind = kind if kind in ("land", "sea", "lake") else "land"
            terrain = info.get("terrain") or ("ocean" if kind == "sea" else "lakes" if kind == "lake" else "plains")
            kinds.append(kind)
            terrains.append(terrain)
            coastal_def.append(bool(info.get("coastal")))
            continents.append(int(info.get("continent") or 0))
            old_ids.append(int(info["id"]))
        else:  # not in definition.csv: guess from the heightmap
            kind = "land" if land_share[new] >= 0.5 else "sea"
            kinds.append(kind)
            terrains.append(TERRAINS[int(majority[new])] if kind == "land" and majority is not None
                            else "ocean" if kind == "sea" else "plains")
            coastal_def.append(False)
            continents.append(0)
            old_ids.append(-1)

    is_land = np.array([k == "land" for k in kinds])
    is_sea = np.array([k == "sea" for k in kinds])
    coastal = np.zeros(K, dtype=bool)
    if len(adj):
        a, b = adj[:, 0], adj[:, 1]
        coastal[a[is_land[a] & is_sea[b]]] = True
        coastal[b[is_land[b] & is_sea[a]]] = True
    # Continents: keep the map's own numbers; give unnumbered land the number of its land mass.
    if any(c == 0 and k == "land" for c, k in zip(continents, kinds)):
        ll = adj[is_land[adj[:, 0]] & is_land[adj[:, 1]]] if len(adj) else adj
        comp = _components(K, ll)
        top = max(continents + [0])
        extra: dict[int, int] = {}
        for i in range(K):
            if kinds[i] == "land" and continents[i] == 0:
                continents[i] = extra.setdefault(int(comp[i]), top + 1 + len(extra))

    provinces = [
        Province(i + 1, tuple(int(v) for v in colors[order[i]]), kinds[i], terrains[i], bool(coastal[i]),
                 continents[i] if kinds[i] == "land" else 0, int(pixels[i]), float(cx[i]), float(cy[i]),
                 float(d_mean[i]), float(t_mean[i]), float(m_mean[i]), float(s_mean[i]), float(lat_mean[i]))
        for i in range(K)
    ]
    if cancelled():
        return None

    report("States and countries", 0.8)
    new_id_of_old = {old: i + 1 for i, old in enumerate(old_ids) if old >= 0}
    gen_states: list[GenState] = []
    for sid in sorted(states):
        st = states[sid]
        pids = sorted({new_id_of_old[p] for p in st.provinces if p in new_id_of_old
                       and kinds[new_id_of_old[p] - 1] == "land"})
        if not pids:
            continue
        gs = GenState(len(gen_states) + 1, str(st.name or f"State {sid}"), pids,
                      manpower=int(st.manpower or 0), category=st.category or "rural", owner=st.owner or "")
        for p, vp in (st.victory_points or {}).items():
            if p in new_id_of_old:
                gs.victory_points[new_id_of_old[p]] = int(round(float(vp)))
        gen_states.append(gs)
    # Land provinces in no state stay stateless (HoI4 warns about them, as it would for the original).
    countries: list[Country] = []
    by_owner: dict[str, list[GenState]] = {}
    for gs in gen_states:
        if gs.owner:
            by_owner.setdefault(gs.owner, []).append(gs)
    for tag in sorted(by_owner):
        members = by_owner[tag]
        capital = max(members, key=lambda s: s.manpower)
        color = tuple(int(v) for v in country_colors.get(tag, (128, 128, 128)))
        countries.append(Country(tag, tag, color, [s.id for s in members], capital.id))
    report("Imported", 1.0)
    return Political(labels.astype(np.int32), provinces, adj.astype(np.int64), gen_states, countries, [])
