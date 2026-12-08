"""Runs the generator steps in order and remembers results, so changing a colour doesn't recompute
the heightmap. Each step's result is cached by the settings it depends on and the grid step."""
from __future__ import annotations

import threading

import numpy as np

from ..nodes.types import Cancelled
from . import fields as F
from .settings import GeneratorSettings

# Step -> settings groups its result depends on (its own and everything upstream).
FIELD_STEPS = ("height", "weather", "terrain", "colour", "density")
DEPENDS = {
    "height": ("map", "height"),
    "weather": ("map", "height", "weather"),
    "terrain": ("map", "height", "weather", "terrain"),
    "colour": ("map", "height", "weather", "terrain", "colour"),
    "density": ("map", "height", "weather", "terrain", "density"),
}
# What the province/state/country steps depend on (colour only changes the picture).
POLITICAL_DEPENDS = ("map", "height", "weather", "terrain", "density")


class FieldCache:
    """Thread-safe cache of field results: (step, grid step, settings key) -> arrays."""

    def __init__(self, keep: int = 6) -> None:
        self._data: dict[tuple, object] = {}
        self._order: list[tuple] = []
        self._keep = keep * len(FIELD_STEPS)
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            return self._data.get(key)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self._order.clear()

    def put(self, key, value) -> None:
        with self._lock:
            if key not in self._data:
                self._order.append(key)
            self._data[key] = value
            while len(self._order) > self._keep:
                self._data.pop(self._order.pop(0), None)


def compute_fields(s: GeneratorSettings, step: int, cache: FieldCache, report=None, cancelled=None,
                   upto: tuple[str, ...] = FIELD_STEPS, on_step=None) -> dict[str, np.ndarray]:
    """All per-pixel layers on Grid(step). Returns a dict with height, temperature, moisture,
    seasonality, latitude, terrain, colour, density (only the steps in `upto` and what they need)."""
    report = report or (lambda text, frac: None)
    cancelled = cancelled or (lambda: False)
    grid = F.Grid(s.map.width, s.map.height, step)
    out: dict[str, np.ndarray] = {}
    needed = set(upto)
    if needed & {"colour", "density"}:
        needed |= {"terrain"}
    if needed & {"terrain"}:
        needed |= {"weather"}
    needed |= {"height"}
    plan = [st for st in FIELD_STEPS if st in needed]
    labels = {"height": "Heightmap", "weather": "Weather", "terrain": "Terrain", "colour": "Colour", "density": "Density"}

    for i, name in enumerate(plan):
        if cancelled():
            raise Cancelled()
        key = (name, step, s.key(*DEPENDS[name]), F.imported_version())
        hit = cache.get(key)
        if hit is None:
            report(f"{labels[name]} ({grid.shape[1]} x {grid.shape[0]})", i / len(plan))
            if name == "height":
                hit = {"height": F.heightmap(s, grid, cancelled)}
            elif name == "weather":
                hit = F.weather(s, grid, out["height"])
            elif name == "terrain":
                hit = {"terrain": F.terrain(s, grid, out["height"], out)}
            elif name == "colour":
                hit = {"colour": F.colour(s, grid, out["height"], out, out["terrain"], cancelled)}
            else:
                hit = {"density": F.density(s, grid, out["height"], out, out["terrain"])}
            for arr in hit.values():  # shared between threads and the UI: nobody may change them
                if isinstance(arr, np.ndarray):
                    arr.flags.writeable = False
            cache.put(key, hit)
        out.update(hit)
        if on_step is not None:  # e.g. show the height as soon as it's done, before the colours
            on_step(name, out)
    report("Done", 1.0)
    return out
