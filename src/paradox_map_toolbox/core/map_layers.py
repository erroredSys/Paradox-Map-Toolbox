"""Build the Provinces / States / Countries view images from provinces.bmp (numpy)."""
from __future__ import annotations

import colorsys
from dataclasses import dataclass

import numpy as np

from .map_data import LoadReport, State

SEA_COLOR = (29, 43, 58)
LAKE_COLOR = (44, 66, 88)
NO_STATE_COLOR = (90, 90, 90)
NO_OWNER_COLOR = (120, 120, 120)
UNKNOWN_COLOR = (255, 0, 255)  # colour in provinces.bmp that isn't in definition.csv
BORDER_DARKEN = 0.45


@dataclass
class ProvinceIndex:
    """Each pixel's index into `colors`, the list of unique colours in provinces.bmp."""
    inverse: np.ndarray  # (H, W) int32
    colors: np.ndarray   # (N, 3) uint8

    @classmethod
    def from_rgb(cls, rgb: np.ndarray) -> "ProvinceIndex":
        keys = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) | rgb[..., 2]
        uniq, inverse = np.unique(keys.ravel(), return_inverse=True)
        colors = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], axis=1).astype(np.uint8)
        return cls(inverse.reshape(keys.shape).astype(np.int32), colors)


def _state_color(state_id: int) -> tuple[int, int, int]:
    """Stable, well-spread colour per state (golden-ratio hue steps)."""
    h = (state_id * 0.618033988749895) % 1.0
    s = 0.45 + 0.25 * ((state_id * 7) % 3) / 2
    v = 0.70 + 0.20 * ((state_id * 13) % 2)
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return int(r * 255), int(g * 255), int(b * 255)


def _render(index: ProvinceIndex, group_of: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Colour pixels by group and darken pixels on a group border."""
    groups = group_of[index.inverse]
    image = palette[groups].copy()
    border = np.zeros(groups.shape, dtype=bool)
    border[:, 1:] |= groups[:, 1:] != groups[:, :-1]
    border[1:, :] |= groups[1:, :] != groups[:-1, :]
    image[border] = (image[border] * BORDER_DARKEN).astype(np.uint8)
    return image


def build_layers(
    index: ProvinceIndex,
    definitions: dict[tuple[int, int, int], dict],
    states: dict[int, State],
    country_colors: dict[str, tuple[int, int, int]],
    report: LoadReport,
    category_colors: dict[str, tuple[int, int, int]] | None = None,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict]:
    """Returns (layer images, province id per unique colour, state id per unique colour (-1 = none),
    lookups). lookups maps a layer name to (colour per unique colour, group per unique colour or None),
    which the smoothed display uses to colour its own rendering."""
    province_state: dict[int, int] = {}
    for state in states.values():
        for pid in state.provinces:
            if pid in province_state:
                report.errors.append(f"Province {pid} is in both state {province_state[pid]} and state {state.id}.")
            province_state[pid] = state.id

    known_ids = {info["id"] for info in definitions.values()}
    for pid, sid in province_state.items():
        if pid not in known_ids:
            report.errors.append(f"State {sid} lists province {pid}, which isn't in definition.csv.")

    n = len(index.colors)
    # Group 0 = sea, 1 = lake, 2 = land without state/owner, 3 = unknown colour, then one group per state/owner.
    fixed = [SEA_COLOR, LAKE_COLOR, NO_STATE_COLOR, UNKNOWN_COLOR]
    state_group = np.empty(n, dtype=np.int32)
    country_group = np.empty(n, dtype=np.int32)
    state_palette = list(fixed)
    country_palette = list(fixed)
    country_palette[2] = NO_OWNER_COLOR
    state_slot: dict[int, int] = {}
    country_slot: dict[str, int] = {}
    unknown_colors = 0
    land_without_state = []
    province_of = np.full(n, -1, dtype=np.int32)
    state_of = np.full(n, -1, dtype=np.int32)

    for i, rgb in enumerate(map(tuple, index.colors.tolist())):
        info = definitions.get(rgb)
        if info is None:
            state_group[i] = country_group[i] = 3
            unknown_colors += 1
            continue
        province_of[i] = info["id"]
        if info["type"] == "sea":
            state_group[i] = country_group[i] = 0
            continue
        if info["type"] == "lake":
            state_group[i] = country_group[i] = 1
            continue
        sid = province_state.get(info["id"])
        if sid is None:
            state_group[i] = country_group[i] = 2
            land_without_state.append(info["id"])
            continue
        state_of[i] = sid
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

    if unknown_colors:
        report.errors.append(f"{unknown_colors} colour(s) in provinces.bmp aren't in definition.csv (shown in magenta).")
    if land_without_state:
        sample = ", ".join(map(str, sorted(land_without_state)[:10]))
        more = "..." if len(land_without_state) > 10 else ""
        report.warnings.append(f"{len(land_without_state)} land province(s) aren't in any state: {sample}{more}")

    # States view variants: each state in its owner's colour; each state's category colour.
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
    state_palette = np.array(state_palette, dtype=np.uint8)
    country_palette = np.array(country_palette, dtype=np.uint8)
    owner_palette = np.array(owner_palette, dtype=np.uint8)
    category_palette = np.array(category_palette, dtype=np.uint8)
    layers = {
        "provinces": index.colors[index.inverse],
        "states": _render(index, state_group, state_palette),
        "countries": _render(index, country_group, country_palette),
        "states_country": _render(index, state_group, owner_palette),
    }
    lookups = {
        "provinces": (index.colors, None),
        "states": (state_palette[state_group], state_group),
        "countries": (country_palette[country_group], country_group),
        "states_country": (owner_palette[state_group], state_group),
        # Category outline: colour per unique colour, and whether its state has a category.
        "category": (category_palette[state_group], np.array(has_category, dtype=bool)[state_group], state_group),
    }
    coastal_colors, missing, extra = coastal_palette(index, definitions)
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"{len(missing)} land province(s) touch the sea but aren't marked coastal "
                         f"({', '.join(map(str, missing[:10]))}{'...' if len(missing) > 10 else ''})")
        if extra:
            parts.append(f"{len(extra)} are marked coastal but don't touch the sea "
                         f"({', '.join(map(str, extra[:10]))}{'...' if len(extra) > 10 else ''})")
        report.warnings.append("definition.csv coastal flags: " + "; ".join(parts)
                               + " (see the Coastal view; Edit > Validate coastal flags fixes them).")
    layers["coastal"] = _render_provinces(index, coastal_colors)
    lookups["coastal"] = (coastal_colors, None)
    return layers, province_of, state_of, lookups


# Coastal view colours.
COASTAL_COLORS = {
    "coastal": (240, 150, 40),        # land, coastal in definition.csv and touching the sea
    "inland": (150, 150, 140),        # land, not coastal and not touching the sea
    "missing": (230, 40, 40),         # touches the sea but isn't marked coastal
    "extra": (190, 90, 230),          # marked coastal but doesn't touch the sea
}


def coastal_check(index: ProvinceIndex, definitions: dict):
    """What HoI4 checks at startup: a land province is coastal exactly when it touches a sea
    province on the bitmap (4-neighbours, wrapping round left/right; lakes don't count).
    Returns (kind per unique colour: 0 unknown, 1 sea, 2 lake, 3 land; coastal flag in
    definition.csv; province id; touches the sea)."""
    n = len(index.colors)
    kind = np.zeros(n, dtype=np.int8)
    flagged = np.zeros(n, dtype=bool)
    pid = np.full(n, -1, dtype=np.int64)
    for i, rgb in enumerate(map(tuple, index.colors.tolist())):
        info = definitions.get(rgb)
        if info is None:
            continue
        pid[i] = info["id"]
        kind[i] = {"sea": 1, "lake": 2}.get(info["type"], 3)
        flagged[i] = bool(info.get("coastal"))
    inv = index.inverse
    sea = kind == 1
    touches = np.zeros(n, dtype=bool)
    for a, b in ((inv[:, :-1], inv[:, 1:]), (inv[:-1, :], inv[1:, :]), (inv[:, -1], inv[:, 0])):
        diff = a != b
        aa, bb = a[diff], b[diff]
        touches[aa[sea[bb]]] = True
        touches[bb[sea[aa]]] = True
    return kind, flagged, pid, touches


def coastal_mismatches(index: ProvinceIndex, definitions: dict) -> tuple[list[int], list[int]]:
    """(land provinces touching the sea but not marked coastal, marked coastal but not touching it)."""
    kind, flagged, pid, touches = coastal_check(index, definitions)
    land = kind == 3
    return (sorted(int(p) for p in pid[land & touches & ~flagged]),
            sorted(int(p) for p in pid[land & flagged & ~touches]))


def coastal_palette(index: ProvinceIndex, definitions: dict) -> tuple[np.ndarray, list[int], list[int]]:
    """Coastal view colour per unique colour, plus the province ids whose coastal flag in
    definition.csv disagrees with the map (touches the sea but not coastal; coastal but doesn't)."""
    kind, flagged, pid, touches = coastal_check(index, definitions)
    n = len(kind)
    land = kind == 3
    palette = np.empty((n, 3), dtype=np.uint8)
    palette[:] = UNKNOWN_COLOR
    palette[kind == 1] = SEA_COLOR
    palette[kind == 2] = (70, 110, 150)
    palette[land] = COASTAL_COLORS["inland"]
    palette[land & flagged & touches] = COASTAL_COLORS["coastal"]
    palette[land & touches & ~flagged] = COASTAL_COLORS["missing"]
    palette[land & flagged & ~touches] = COASTAL_COLORS["extra"]
    missing = sorted(int(p) for p in pid[land & touches & ~flagged])
    extra = sorted(int(p) for p in pid[land & flagged & ~touches])
    return palette, missing, extra


def _render_provinces(index: ProvinceIndex, palette: np.ndarray) -> np.ndarray:
    """Colour each province by palette (per unique colour), darkening every province border."""
    inv = index.inverse
    image = palette[inv].copy()
    border = np.zeros(inv.shape, dtype=bool)
    border[:, 1:] |= inv[:, 1:] != inv[:, :-1]
    border[1:, :] |= inv[1:, :] != inv[:-1, :]
    image[border] = (image[border] * 0.7).astype(np.uint8)
    return image


def category_outline(index: ProvinceIndex, category: tuple, width: int = 2) -> np.ndarray:
    """RGBA image: a band `width` pixels wide along the inside of every state border, in the
    state's category colour (transparent elsewhere)."""
    from scipy.ndimage import maximum_filter, minimum_filter

    cat_rgb, has_cat, group = category
    g = group[index.inverse]
    r = np.hypot(*np.mgrid[-width:width + 1, -width:width + 1]) <= width + 0.3  # round brush
    band = (maximum_filter(g, footprint=r) != minimum_filter(g, footprint=r)) & has_cat[index.inverse]
    out = np.zeros(g.shape + (4,), dtype=np.uint8)
    out[band, :3] = cat_rgb[index.inverse[band]]
    out[band, 3] = 255
    return out

