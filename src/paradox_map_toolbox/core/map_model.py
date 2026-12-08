"""Everything loaded for one map, plus picking (what's under a pixel) and selection masks."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .map_data import State
from .map_files import MapFiles
from .map_layers import ProvinceIndex


@dataclass(frozen=True)
class Selection:
    kind: str  # "province", "state", "country", or "states"/"countries" (several, from a Selection node)
    key: int | str | tuple  # province id, state id, country tag, or a tuple of state ids / tags


@dataclass
class MapModel:
    files: MapFiles
    definitions: dict[tuple[int, int, int], dict]
    states: dict[int, State]
    country_colors: dict[str, tuple[int, int, int]]
    index: ProvinceIndex
    layers: dict[str, np.ndarray]
    province_of: np.ndarray  # unique colour -> province id (-1 unknown)
    state_of: np.ndarray     # unique colour -> state id (-1 none)
    lookups: dict | None = None  # layer -> (colour per unique colour, group per unique colour) for smoothing
    legends: dict = field(default_factory=dict)  # layer -> [(label, rgb or None, pixels)] (terrain views)
    # Tools tab edits outside provinces/definitions/states (railways, terrain.bmp...): core.map_extras.
    extras: object = None

    def __post_init__(self) -> None:
        if self.extras is None:
            from .map_extras import MapExtras
            self.extras = MapExtras()
        self.province_info = {info["id"]: info for info in self.definitions.values()}
        tags = sorted({s.owner for s in self.states.values() if s.owner})
        self.tags = tags
        tag_index = {t: i for i, t in enumerate(tags)}
        self.owner_of = np.array(
            [tag_index.get(self.states[sid].owner, -1) if sid >= 0 else -1 for sid in self.state_of.tolist()],
            dtype=np.int32,
        )
        self._tag_index = tag_index
        self.water_of = np.array(
            [(self.definitions.get(tuple(c)) or {}).get("type") in ("sea", "lake") for c in self.index.colors.tolist()],
            dtype=bool,
        )
        self._used_colors: set[int] | None = None
        self._density_stats: dict | None = None

    def density_stats(self) -> dict:
        """Mean pixels per land province, per state and for the whole map (for Match Density)."""
        if self._density_stats is None:
            sizes = np.bincount(self.index.inverse.ravel(), minlength=len(self.index.colors)).astype(np.float64)
            land = ~self.water_of
            land_sizes = sizes[land]
            state_mean: dict[int, float] = {}
            st = self.state_of
            for sid in np.unique(st[land & (st >= 0)]).tolist():
                state_mean[int(sid)] = float(sizes[land & (st == sid)].mean())
            self._density_stats = {
                "state_mean": state_mean,
                "map_mean": float(land_sizes.mean()) if len(land_sizes) else None,
                "map_median": float(np.median(land_sizes)) if len(land_sizes) else None,
            }
        return self._density_stats

    def tools_groups(self, category_colors: dict | None = None):
        """State/country groups and palettes per unique colour (core.map_update.state_groups), cached."""
        cached = getattr(self, "_tools_groups", None)
        if cached is None or cached[0] is not category_colors:
            from .map_update import state_groups
            cached = (category_colors, state_groups(self, self.states, self.country_colors, category_colors))
            self._tools_groups = cached
        return cached[1]

    def used_colors(self) -> set[int]:
        if self._used_colors is None:
            from .province_colors import used_colors
            self._used_colors = used_colors(self)
        return self._used_colors

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.index.inverse.shape
        return w, h

    def pick(self, x: int, y: int, kind: str) -> Selection | None:
        w, h = self.size
        if not (0 <= x < w and 0 <= y < h):
            return None
        u = self.index.inverse[y, x]
        if kind == "province":
            pid = int(self.province_of[u])
            return Selection("province", pid) if pid >= 0 else None
        if kind == "state":
            sid = int(self.state_of[u])
            return Selection("state", sid) if sid >= 0 else None
        if kind == "country":
            t = int(self.owner_of[u])
            return Selection("country", self.tags[t]) if t >= 0 else None
        return None

    def _lut(self, sel: Selection) -> np.ndarray:
        if sel.kind == "province":
            return self.province_of == sel.key
        if sel.kind == "state":
            return self.state_of == sel.key
        if sel.kind == "states":  # several states (key = tuple of state ids), from a Selection node
            return np.isin(self.state_of, np.array(list(sel.key), dtype=np.int64))
        if sel.kind == "countries":
            return np.isin(self.owner_of, np.array([self._tag_index.get(str(t), -2) for t in sel.key], dtype=np.int64))
        return self.owner_of == self._tag_index.get(str(sel.key), -2)

    def mask(self, sel: Selection, pad: int = 4) -> tuple[np.ndarray, int, int] | None:
        """Boolean mask of the selection cropped to its bounding box (+pad), with the crop's x/y offset."""
        full = self._lut(sel)[self.index.inverse]
        rows = np.flatnonzero(full.any(axis=1))
        if rows.size == 0:
            return None
        cols = np.flatnonzero(full.any(axis=0))
        h, w = full.shape
        y0, y1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, h)
        x0, x1 = max(cols[0] - pad, 0), min(cols[-1] + pad + 1, w)
        return full[y0:y1, x0:x1], int(x0), int(y0)

    def states_of_country(self, tag: str) -> list[State]:
        return [s for s in self.states.values() if s.owner == tag]

    def selected_states(self, sel: Selection) -> list[State]:
        """The states a selection covers: the state(s) themselves, or every state the country owns."""
        if sel.kind == "state":
            keys = (sel.key,)
        elif sel.kind == "states":
            keys = sel.key
        elif sel.kind in ("country", "countries"):
            tags = {str(t) for t in (sel.key if sel.kind == "countries" else (sel.key,))}
            return sorted((s for s in self.states.values() if s.owner in tags), key=lambda s: s.id)
        else:
            return []
        return [self.states[int(k)] for k in keys if int(k) in self.states]


def selection_overlay(mask: np.ndarray, color=(242, 194, 0), fill_alpha=50, border=3) -> np.ndarray:
    """RGBA image: translucent fill inside the mask and a solid outline around it."""
    # Pad with False so pixels on the map edge still get an outline.
    inner = np.pad(mask, 1)
    for _ in range(border):
        shrunk = inner.copy()
        shrunk[1:, :] &= inner[:-1, :]
        shrunk[:-1, :] &= inner[1:, :]
        shrunk[:, 1:] &= inner[:, :-1]
        shrunk[:, :-1] &= inner[:, 1:]
        inner = shrunk
    inner = inner[1:-1, 1:-1]
    rgba = np.zeros(mask.shape + (4,), dtype=np.uint8)
    rgba[..., :3] = color
    rgba[..., 3] = np.where(mask & ~inner, 255, np.where(mask, fill_alpha, 0))
    return rgba


def selection_preview(layer: np.ndarray, mask: np.ndarray, x0: int, y0: int) -> np.ndarray:
    """Crop of a layer around the selection, with everything outside it dimmed."""
    h, w = mask.shape
    crop = layer[y0 : y0 + h, x0 : x0 + w].copy()
    crop[~mask] = (crop[~mask] * 0.3).astype(np.uint8)
    return crop


# State buildings that are a level of the whole state, not a count: a split copies them to
# every new state instead of sharing them out.
LEVEL_BUILDINGS = ("infrastructure",)


def split_building(name: str, level: int, weights: list[float], copy_levels: bool = True) -> list[int]:
    """One state building's level per new state when a state is split by `weights`."""
    if copy_levels and name in LEVEL_BUILDINGS:
        return [int(level)] * len(weights)
    return split_shares(int(level), weights)


def split_shares(total: int, weights: list[float]) -> list[int]:
    """Divide an integer amount by weights using largest remainders, so the parts add up to total."""
    s = sum(weights)
    if s <= 0 or not weights:
        weights, s = [1.0] * max(len(weights), 1), float(max(len(weights), 1))
    exact = [total * w / s for w in weights]
    parts = [int(e) for e in exact]
    order = sorted(range(len(exact)), key=lambda i: exact[i] - parts[i], reverse=True)
    for i in order[: total - sum(parts)]:
        parts[i] += 1
    return parts
