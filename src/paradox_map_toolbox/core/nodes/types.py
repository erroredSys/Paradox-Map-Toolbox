"""Socket types and the parameter/socket specs nodes are declared with."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

import numpy as np


class SocketType(str, Enum):
    FLOAT = "float"
    VECTOR = "vector"  # (..., 2) array: x/y offset in map pixels
    COLOR = "color"    # (..., 3) array: 0..1 RGB
    IDS = "ids"        # Cell IDs: each distinct value is one region/province; connects only to IDs
    SELECTION = "selection"  # pre-process: what the graph works on; connects only to Pre-process inputs


PRE = "pre"  # name of the Pre-process input every node has (only one node may use it)


def can_connect(src: SocketType, dst: SocketType) -> bool:
    """Same type, or a float promoted to a vector/colour (like Houdini's auto-conversion).
    Cell IDs only connect to Cell IDs."""
    if src in (SocketType.IDS, SocketType.SELECTION) or dst in (SocketType.IDS, SocketType.SELECTION):
        return src == dst
    return src == dst or src == SocketType.FLOAT


def convert(value: np.ndarray, src: SocketType, dst: SocketType) -> np.ndarray:
    if src == dst:
        return value
    if src == SocketType.FLOAT and dst == SocketType.VECTOR:
        return np.stack([value, value], axis=-1)
    if src == SocketType.FLOAT and dst == SocketType.COLOR:
        return np.stack([value, value, value], axis=-1)
    raise TypeError(f"Can't convert {src.value} to {dst.value}")


@dataclass(frozen=True)
class SocketSpec:
    name: str
    label: str
    type: SocketType
    is_ids: bool = False  # values are region IDs (thumbnail shows random colours, not a gradient)


@dataclass(frozen=True)
class ParamSpec:
    name: str
    label: str
    kind: str  # "float", "int", "seed", "bool" or "enum"
    default: float | int | bool | str
    min: float = 0.0
    max: float = 1.0
    help: str = ""
    choices: tuple[str, ...] = ()  # for "enum"
    # min/max are the slider range. Typing a value may go beyond it (like Houdini), within
    # hard_min/hard_max. None = no limit above, and no limit below unless min >= 0.
    hard_min: float | None = None
    hard_max: float | None = None
    section: str = ""  # parameters after a section name are grouped under a header
    # Only used when other parameters have these values, e.g. (("remove_small", True),);
    # the editor greys it out otherwise.
    enabled_if: tuple = ()

    @property
    def typed_range(self) -> tuple[float, float]:
        lo = self.hard_min if self.hard_min is not None else (self.min if self.min >= 0 else -1e6)
        hi = self.hard_max if self.hard_max is not None else 1e6
        return lo, hi


class Cancelled(Exception):
    """A cook was cancelled because its result is no longer wanted."""


@dataclass
class EvalContext:
    """Where the graph is evaluated: world (map pixel) coordinates of every sample, the region
    being generated (True = new provinces go here) and water around it (sea/lake pixels)."""
    x: np.ndarray
    y: np.ndarray
    region: np.ndarray | None = None
    water: np.ndarray | None = None
    existing: np.ndarray | None = None  # existing province index per sample (to check borders with them)
    pixel_area: float = 1.0             # map pixels per sample (> 1 when evaluated downsampled)
    map_stats: dict | None = None       # province size statistics of the loaded map (Match Density)
    on_node: Callable[[str], None] | None = None   # called before each node cooks (progress)
    cancelled: Callable[[], bool] | None = None    # returns True when the cook should stop
    preview: bool = False               # a live preview/thumbnail cook, not Generate/Regenerate
    model: Any = None                   # the loaded MapModel (Wrangle nodes read map data from it)
    store: dict = field(default_factory=dict)  # custom attributes Wrangle nodes hand downstream
    lines: list | None = None           # drawn cut lines (line_sides) that apply to the node cooking now
    zones: np.ndarray | None = None     # Bounds regions (By state/country/input) of the node cooking now: one
                                        # int per sample; cells must never merge or grow across a change in it
    wanted: set | None = None           # output sockets of the node cooking now that are used (None = all)
    map_x: np.ndarray | None = None     # real map coordinates when x/y are scaled (see scaled()); None = x/y
    map_y: np.ndarray | None = None

    def check(self) -> None:
        """Raise Cancelled if the cook was cancelled (long nodes call this between steps)."""
        if self.cancelled is not None and self.cancelled():
            raise Cancelled()

    def scaled(self, k: float) -> "EvalContext":
        """Same samples, but world coordinates scaled by 1/k around the centre: every noise
        feature evaluated through it comes out k times larger."""
        cx, cy = float(np.mean(self.x)), float(np.mean(self.y))
        mx, my = self.map_xy
        return EvalContext(cx + (self.x - cx) / k, cy + (self.y - cy) / k, self.region, self.water,
                           self.existing, self.pixel_area, self.map_stats, self.on_node, self.cancelled,
                           self.preview, self.model, self.store, map_x=mx, map_y=my)

    @property
    def map_xy(self) -> tuple[np.ndarray, np.ndarray]:
        """Real map coordinates of every sample (Bounds and drawn lines live there, whatever the
        scale noise is evaluated at)."""
        return (self.x if self.map_x is None else self.map_x), (self.y if self.map_y is None else self.map_y)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.x.shape

    def region_mask(self) -> np.ndarray:
        return self.region if self.region is not None else np.ones(self.shape, dtype=bool)


@dataclass(frozen=True)
class NodeType:
    type_id: str
    label: str
    category: str
    inputs: tuple[SocketSpec, ...] = ()
    outputs: tuple[SocketSpec, ...] = ()
    params: tuple[ParamSpec, ...] = ()
    evaluate: Callable[[EvalContext, dict[str, Any], dict[str, Any]], dict[str, np.ndarray]] = field(
        default=lambda ctx, inputs, params: {}, compare=False
    )
    is_output: bool = False
    is_viewer: bool = False    # only shows its input (thumbnail); not part of the result
    lazy_inputs: bool = False  # inputs arrive as callables f(ctx) -> value (re-evaluate upstream)

    def input(self, name: str) -> SocketSpec:
        return next(s for s in self.inputs if s.name == name)

    def output(self, name: str) -> SocketSpec:
        return next(s for s in self.outputs if s.name == name)

    def default_params(self) -> dict[str, Any]:
        return {p.name: copy.deepcopy(p.default) for p in self.params}
