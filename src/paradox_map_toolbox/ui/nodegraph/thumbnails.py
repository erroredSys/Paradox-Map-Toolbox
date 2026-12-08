"""Small texture previews drawn above each node (the boxes on top of nodes in the mockup)."""
from __future__ import annotations

import numpy as np
from PyQt6.QtGui import QImage

from ...core.nodes.graph import Graph
from ...core.nodes.noise import hash01
from ...core.nodes.types import EvalContext, SocketType
from ..qt_numpy import rgb_to_qimage

OUTSIDE = np.array([27, 30, 35], dtype=np.float64)


def _to_rgb(value: np.ndarray, kind: SocketType, is_ids: bool, shape) -> np.ndarray:
    if kind == SocketType.SELECTION:  # the selected area itself (outside is drawn dark below)
        return np.broadcast_to(np.array([63.0, 200.0, 255.0]) * 0.7, tuple(shape) + (3,))
    value = np.broadcast_to(value, tuple(shape) + ((2,) if kind == SocketType.VECTOR else (3,) if kind == SocketType.COLOR else ()))
    if is_ids or kind == SocketType.IDS:
        return _ids_rgb(value, shape, None)[0]
    if kind == SocketType.COLOR:
        return np.clip(value, 0, 1) * 255
    if kind == SocketType.VECTOR:
        out = np.zeros(shape + (3,))
        for i in range(2):
            ch = value[..., i]
            lo, hi = float(ch.min()), float(ch.max())
            out[..., i] = (ch - lo) / (hi - lo) * 255 if hi > lo else 128
        out[..., 2] = 64
        return out
    lo, hi = float(value.min()), float(value.max())
    grey = (value - lo) / (hi - lo) * 255 if hi > lo else np.full(shape, 128.0)
    return np.repeat(grey[..., None], 3, axis=-1)


def _ids_rgb(value: np.ndarray, shape, prev):
    """Random colours for Cell IDs. With `prev` (labels, colours) from the last thumbnail of
    this node over the same area, each cell keeps the colour of the old cell it overlaps most
    (one to one), so small graph edits don't reshuffle every colour."""
    uniq, inv = np.unique(np.round(np.broadcast_to(value, shape), 6), return_inverse=True)
    inv = inv.reshape(shape)
    q = ((np.abs(uniq) * 1_000_003).astype(np.int64) * 2_654_435_761) % 2_147_483_629  # colour from the ID value itself
    cols = np.stack([hash01(q, q * 0, 31 + i) for i in range(3)], axis=-1) * 200 + 40
    if prev is not None and prev[0].shape == inv.shape:
        old_inv, old_cols = prev
        pairs, counts = np.unique(np.stack([inv.ravel(), old_inv.ravel()], axis=1), axis=0, return_counts=True)
        done, taken = np.zeros(len(uniq), dtype=bool), set()
        for i in np.argsort(-counts, kind="stable").tolist():
            k, j = int(pairs[i, 0]), int(pairs[i, 1])
            if not done[k] and j not in taken:
                cols[k] = old_cols[j]
                done[k] = True
                taken.add(j)
    return cols[inv], (inv, cols)


def snap_to_provinces(value: np.ndarray, existing, shape) -> np.ndarray:
    """State Split Output thumbnails: each existing province takes the Cell ID covering most of
    it, so the thumbnail shows the new states made of whole provinces."""
    if existing is None:
        return value
    ex = np.broadcast_to(existing, shape).ravel()
    _, lab = np.unique(np.round(np.broadcast_to(value, shape), 6), return_inverse=True)
    lab = lab.ravel()
    pairs, counts = np.unique(np.stack([ex, lab], axis=1), axis=0, return_counts=True)
    order = np.lexsort((-counts, pairs[:, 0]))
    first = np.ones(len(order), dtype=bool)
    first[1:] = pairs[order[1:], 0] != pairs[order[:-1], 0]
    best = pairs[order[first]]  # (province, majority label), sorted by province
    pos = np.searchsorted(best[:, 0], ex)
    return best[pos, 1].reshape(shape).astype(np.float64)


def render_thumbnails(graph: Graph, ctx: EvalContext, memory: dict | None = None) -> dict[str, QImage | str]:
    """Node id -> thumbnail image, or an error message for nodes that failed. `memory` keeps
    each node's last Cell ID colouring (updated in place) so colours stay put between edits."""
    area = (ctx.shape, float(ctx.x.flat[0]), float(ctx.y.flat[0]))
    results = graph.evaluate_nodes(ctx)
    region = ctx.region_mask()
    thumbs: dict[str, QImage | str] = {}
    for node_id, outputs in results.items():
        node = graph.nodes[node_id]
        if isinstance(outputs, Exception):
            thumbs[node_id] = str(outputs)
            continue
        # Output nodes show what they receive; others show their first output.
        specs = node.type.inputs if (node.type.is_output or node.type.is_viewer) else node.type.outputs
        spec = next((sp for sp in specs if outputs.get(sp.name) is not None), None)
        if spec is None:
            thumbs[node_id] = "Not connected"
            continue
        value = outputs[spec.name]
        if node.type.type_id == "state_split_output":
            value = snap_to_provinces(value, ctx.existing, ctx.shape)
        if memory is not None and (spec.is_ids or spec.type == SocketType.IDS):
            last = memory.get(node_id)
            rgb, memory[node_id] = _ids_rgb(value, ctx.shape, last[1] if last and last[0] == area else None)
            memory[node_id] = (area, memory[node_id])
        else:
            rgb = _to_rgb(value, spec.type, spec.is_ids, ctx.shape)
        rgb = np.where(region[..., None], rgb, OUTSIDE)
        thumbs[node_id] = rgb_to_qimage(np.clip(rgb, 0, 255).astype(np.uint8))
    return thumbs
