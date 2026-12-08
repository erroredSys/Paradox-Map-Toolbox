"""Fast map updates for the Tools tab.

Rebuilding a MapModel from scratch takes a couple of seconds on the vanilla map, too slow for a
click or a brush stroke. derive_model() makes a new MapModel that shares everything that didn't
change (the province index, untouched layers) and re-renders the changed layers only inside the
bounding box of what was edited. The result is the same as a full rebuild.
"""
from __future__ import annotations

import numpy as np

from .map_layers import (BORDER_DARKEN, LAKE_COLOR, NO_OWNER_COLOR, NO_STATE_COLOR, SEA_COLOR, UNKNOWN_COLOR,
                         _state_color)
from .map_model import MapModel

STATE_LAYERS = ("countries", "states_country")


def state_groups(model: MapModel, states: dict, country_colors: dict, category_colors: dict | None):
    """Per unique colour: state group, country group and their palettes, the same colours
    build_layers uses (see map_layers.build_layers)."""
    n = len(model.index.colors)
    fixed = [SEA_COLOR, LAKE_COLOR, NO_STATE_COLOR, UNKNOWN_COLOR]
    state_group = np.empty(n, dtype=np.int32)
    country_group = np.empty(n, dtype=np.int32)
    state_palette, country_palette = list(fixed), list(fixed)
    country_palette[2] = NO_OWNER_COLOR
    state_slot: dict[int, int] = {}
    country_slot: dict[str, int] = {}
    province_state = {p: s.id for s in states.values() for p in s.provinces}
    defs = model.definitions
    for i, rgb in enumerate(map(tuple, model.index.colors.tolist())):
        info = defs.get(rgb)
        if info is None:
            state_group[i] = country_group[i] = 3
            continue
        if info["type"] == "sea":
            state_group[i] = country_group[i] = 0
            continue
        if info["type"] == "lake":
            state_group[i] = country_group[i] = 1
            continue
        sid = province_state.get(info["id"])
        if sid is None:
            state_group[i] = country_group[i] = 2
            continue
        if sid not in state_slot:
            state_slot[sid] = len(state_palette)
            state_palette.append(_state_color(sid))
        state_group[i] = state_slot[sid]
        owner = states[sid].owner
        if owner is None:
            country_group[i] = 2
            continue
        if owner not in country_slot:
            country_slot[owner] = len(country_palette)
            country_palette.append(country_colors.get(owner, UNKNOWN_COLOR))
        country_group[i] = country_slot[owner]
    slot_state = {slot: sid for sid, slot in state_slot.items()}
    owner_palette = list(state_palette[:4])
    category_palette = [(0, 0, 0)] * 4
    has_category = [False] * 4
    cats = category_colors or {}
    for slot in range(4, len(state_palette)):
        st = states[slot_state[slot]]
        owner_palette.append(country_colors.get(st.owner, UNKNOWN_COLOR) if st.owner else NO_OWNER_COLOR)
        category_palette.append(cats.get(st.category, (200, 200, 200)))
        has_category.append(bool(st.category))
    return (state_group, np.array(state_palette, np.uint8), country_group, np.array(country_palette, np.uint8),
            np.array(owner_palette, np.uint8), np.array(category_palette, np.uint8), np.array(has_category, bool))


def render_box(layer: np.ndarray, inverse: np.ndarray, colour_of_u: np.ndarray, group_of_u: np.ndarray | None,
               box, darken: float) -> None:
    """Re-render layer (in place) inside box = (y0, y1, x0, x1): colour per unique colour, pixels
    on a group border (left or upper neighbour in another group) darkened, like _render does."""
    y0, y1, x0, x1 = box
    h, w = inverse.shape
    ya, xa = max(y0 - 1, 0), max(x0 - 1, 0)
    sub = inverse[ya:y1, xa:x1]
    groups = group_of_u[sub] if group_of_u is not None else sub
    image = colour_of_u[sub].copy()
    border = np.zeros(groups.shape, dtype=bool)
    border[:, 1:] |= groups[:, 1:] != groups[:, :-1]
    border[1:, :] |= groups[1:, :] != groups[:-1, :]
    image[border] = (image[border] * darken).astype(np.uint8)
    layer[y0:y1, x0:x1] = image[y0 - ya:, x0 - xa:]


def category_colours(model: MapModel, category_colors: dict | None):
    """'State development' view: (colour, group) per unique colour, each state in its state
    category colour."""
    sg, _, _, _, _, cat_pal, has_cat = model.tools_groups(category_colors)
    colour = cat_pal[sg].copy()
    colour[~has_cat[sg]] = (90, 90, 90)
    colour[sg == 0] = SEA_COLOR
    colour[sg == 1] = LAKE_COLOR
    colour[sg == 2] = NO_STATE_COLOR
    return colour, sg


def full_box(model: MapModel):
    h, w = model.index.inverse.shape
    return (0, h, 0, w)


def render_layer(model: MapModel, colour: np.ndarray, group: np.ndarray | None, darken: float = BORDER_DARKEN,
                 base: np.ndarray | None = None, box=None) -> np.ndarray:
    """A whole layer (box None), or `base` re-rendered inside box (a new array)."""
    if base is None or box is None:
        image = np.empty(model.index.inverse.shape + (3,), np.uint8)
        render_box(image, model.index.inverse, colour, group, full_box(model), darken)
        return image
    image = base.copy()
    render_box(image, model.index.inverse, colour, group, box, darken)
    return image


def derive_model(model: MapModel, *, states: dict | None = None, definitions: dict | None = None,
                 extras=None, country_colors: dict | None = None, category_colors: dict | None = None,
                 changed_states=(), changed_provinces=(), terrain_box=None) -> tuple[MapModel, set[str]]:
    """A new MapModel with some parts replaced. Returns it and the names of the layers that
    changed. changed_states / changed_provinces say where to re-render (bounding boxes)."""
    from .map_extras import province_bbox

    states = model.states if states is None else states
    definitions = model.definitions if definitions is None else definitions
    country_colors = model.country_colors if country_colors is None else country_colors
    extras = model.extras if extras is None else extras
    layers = dict(model.layers)
    lookups = dict(model.lookups or {})
    legends = dict(model.legends)
    new = MapModel(model.files, definitions, states, country_colors, model.index, layers, model.province_of,
                   model.state_of, lookups, legends, extras)
    changed: set[str] = set()
    inv = model.index.inverse

    if states is not model.states or country_colors is not model.country_colors:
        sg, s_pal, cg, c_pal, o_pal, cat_pal, has_cat = new.tools_groups(category_colors)
        lookups["countries"] = (c_pal[cg], cg)
        lookups["states_country"] = (o_pal[sg], sg)
        lookups["category"] = (cat_pal[sg], has_cat[sg], sg)
        provs = {p for sid in changed_states for st in (states.get(sid), model.states.get(sid)) if st
                 for p in st.provinces}
        box = province_bbox(model, provs)
        if box is not None:
            for key, (colour, group) in (("countries", (c_pal[cg], cg)), ("states_country", (o_pal[sg], sg))):
                if key in layers:
                    layers[key] = layers[key].copy()
                    render_box(layers[key], inv, colour, group, box, BORDER_DARKEN)
                    changed.add(key)
    if definitions is not model.definitions:
        from .terrain import gameplay_terrain
        cats = _terrain_categories(model)
        palette, legend = gameplay_terrain(model.index, definitions, cats)
        lookups["terrain"] = (palette, None)
        legends["terrain"] = legend
        box = province_bbox(model, changed_provinces)
        if box is not None and "terrain" in layers:
            layers["terrain"] = layers["terrain"].copy()
            render_box(layers["terrain"], inv, palette, None, box, 0.7)
            changed.add("terrain")

    if extras.terrain_idx is not None and extras.terrain_idx is not model.extras.terrain_idx:
        idx, pal = extras.terrain_idx, extras.terrain_palette
        box = terrain_box or (0, idx.shape[0], 0, idx.shape[1])
        y0, y1, x0, x1 = box
        if "terrain_bmp" in layers and layers["terrain_bmp"].shape[:2] == idx.shape and terrain_box is not None:
            layers["terrain_bmp"] = layers["terrain_bmp"].copy()
            layers["terrain_bmp"][y0:y1, x0:x1] = pal[idx[y0:y1, x0:x1]]
        else:
            layers["terrain_bmp"] = pal[idx]
        legends["terrain_bmp"] = terrain_legend(model, idx, pal)
        changed.add("terrain_bmp")
    elif extras.terrain_idx is None and model.extras.terrain_idx is not None:
        # Back to the mod's own terrain.bmp (undo of the first terrain edit).
        from .map_extras import current_terrain
        got = current_terrain(new)
        if got is not None:
            layers["terrain_bmp"] = got[1][got[0]]
            legends["terrain_bmp"] = terrain_legend(model, got[0], got[1])
        else:
            layers.pop("terrain_bmp", None)
            legends.pop("terrain_bmp", None)
        changed.add("terrain_bmp")
    if changed:
        new._extras_layers_changed = changed
    return new, changed


def terrain_legend(model, idx: np.ndarray, pal: np.ndarray):
    from .terrain import LEGEND_MAX
    try:
        graphical = _graphical_names(model)
    except Exception:  # noqa: BLE001
        graphical = {}
    counts = np.bincount(idx.ravel(), minlength=256)
    legend = []
    for i in np.argsort(-counts):
        if counts[i] == 0 or len(legend) >= LEGEND_MAX:
            break
        name = graphical.get(int(i))
        legend.append((f"{i}: {name}" if name else f"index {i}", tuple(int(c) for c in pal[i]), int(counts[i])))
    rest = int(counts.sum() - sum(e[2] for e in legend))
    if rest:
        legend.append((f"{int((counts > 0).sum()) - len(legend)} more palette entries", None, rest))
    return legend


def _terrain_categories(model):
    store = _defs_cache(model)
    if "cats" not in store:
        from .terrain import read_terrain_defs
        try:
            store["cats"], store["graphical"] = read_terrain_defs(model.files.resolver if model.files else None)
        except Exception:  # noqa: BLE001
            store["cats"], store["graphical"] = {}, {}
    return store["cats"]


def _graphical_names(model):
    _terrain_categories(model)
    return _defs_cache(model)["graphical"]


def _defs_cache(model) -> dict:
    files = model.files
    store = getattr(files, "_tools_defs", None)
    if store is None:
        store = {}
        try:
            files._tools_defs = store
        except AttributeError:
            pass
    return store
