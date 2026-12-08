"""Default node graphs for the Generate tab's procedural heightmap and colours, and evaluating them."""
from __future__ import annotations

import copy

import numpy as np

from ..nodes.graph import Graph, GraphError
from ..nodes.types import EvalContext

PRESET_FORMAT = 6  # same as core.presets.PRESET_FORMAT: graphs saved now need no old-format upgrades


def graph_dict(graph: Graph) -> dict:
    """A snapshot of the graph. Deep-copied: Graph.to_dict() hands out the live nodes' parameter
    dicts, which the editors change in place, so a shallow copy would change along with them
    (and every edit after the first would compare equal to the 'old' settings)."""
    data = copy.deepcopy(graph.to_dict())
    data["preset_format"] = PRESET_FORMAT
    return data


def default_height_graph() -> dict:
    """Continents from warped fractal noise, ridged mountains on the land, an ellipse that keeps
    the poles and edges watery, then erosion."""
    g = Graph()
    warp = g.add_node("perlin", (-760, -160), "coast_warp", {"scale": 500.0, "warp_strength": 160.0, "seed": 1})
    base = g.add_node("fractal", (-500, -160), "continents", {"scale": 650.0, "octaves": 6, "gain": 0.5, "seed": 2})
    ridge = g.add_node("ridged", (-500, 140), "mountains", {"scale": 260.0, "octaves": 5, "seed": 3})
    land = g.add_node("range_mask", (-240, 60), "on_land", {"min": 0.55, "max": 2.0, "softness": 0.12})
    ridges = g.add_node("math_multiply", (-20, 140), "ridges_on_land")
    tall = g.add_node("math_multiply", (200, 140), "ridge_height", {"b_value": 0.35})
    add = g.add_node("math_add", (420, -40), "height")
    shape = g.add_node("shape", (420, -300), "keep_edges_wet", {"shape": "Top and bottom", "radius": 0.9, "falloff": 0.25})
    masked = g.add_node("math_multiply", (640, -120), "masked")
    erode = g.add_node("erosion", (860, -120), "erosion", {"mode": "Both", "strength": 0.4})
    out = g.add_node("heightmap_output", (1080, -120), "OUT")
    g.connect(warp.id, "warp", base.id, "warp")
    g.connect(base.id, "value", land.id, "value")
    g.connect(ridge.id, "value", ridges.id, "a")
    g.connect(land.id, "mask", ridges.id, "b")
    g.connect(ridges.id, "result", tall.id, "a")
    g.connect(base.id, "value", add.id, "a")
    g.connect(tall.id, "result", add.id, "b")
    g.connect(add.id, "result", masked.id, "a")
    g.connect(shape.id, "value", masked.id, "b")
    g.connect(masked.id, "result", erode.id, "height")
    g.connect(erode.id, "height", out.id, "height")
    return graph_dict(g)


def default_colour_graph() -> dict:
    """The Colour Output node with a little noise variation in the plains and forest colours."""
    g = Graph()
    noise = g.add_node("fractal", (-520, 0), "variation", {"scale": 120.0, "octaves": 4})
    plains = g.add_node("mix_colour", (-260, -80), "plains_variation",
                        {"a_color": "#8fa65a", "b_color": "#b3b06a"})
    forest = g.add_node("mix_colour", (-260, 140), "forest_variation",
                        {"a_color": "#3f6b35", "b_color": "#2f5a32"})
    out = g.add_node("colour_output", (40, 0), "OUT")
    g.connect(noise.id, "value", plains.id, "factor")
    g.connect(noise.id, "value", forest.id, "factor")
    g.connect(plains.id, "color", out.id, "plains")
    g.connect(forest.id, "color", out.id, "forest")
    return graph_dict(g)


def evaluate(graph_data: dict, output: str, x: np.ndarray, y: np.ndarray, step: int, map_size, fields=None,
             cancelled=None) -> dict:
    """Cook a saved graph on a grid of map coordinates; returns the output node's values."""
    try:
        graph = Graph.from_dict(graph_data)
    except (KeyError, ValueError, TypeError) as exc:
        raise GraphError(f"the saved node graph couldn't be read ({exc}).") from exc
    ctx = EvalContext(x, y, pixel_area=float(step * step), cancelled=cancelled)
    ctx.store["map_size"] = map_size
    if fields is not None:
        ctx.store["fields"] = fields
    return graph.evaluate_output(ctx, output)
