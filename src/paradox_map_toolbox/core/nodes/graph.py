"""Node graph model (no Qt): nodes, links, evaluation and JSON (de)serialisation."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .library import NODE_TYPES, SOCKET_ALIASES
from ..bounds import bound_labels, line_sides, split_by, split_by_lines
from .types import PRE, Cancelled, EvalContext, NodeType, SocketType, can_connect, convert

FORMAT_VERSION = 1


class GraphError(Exception):
    pass


def combine_zones(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """One region number per distinct (a, b) pair: the overlap of two sets of bounds."""
    _, inv = np.unique(np.stack([np.ravel(a), np.ravel(b)], axis=1), axis=0, return_inverse=True)
    return inv.reshape(np.shape(a)).astype(np.int64)


def _cut(value, socket_type, zones, lines, shape):
    """Cell IDs cut along the bounds (zones and drawn lines); anything else unchanged."""
    if value is None or socket_type != SocketType.IDS:
        return value
    if zones is not None:
        value = split_by(value, zones, shape)
    if lines:
        value = split_by_lines(value, lines, shape)
    return value


@dataclass
class NodeInstance:
    id: str
    type_id: str
    name: str
    pos: tuple[float, float]
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def type(self) -> NodeType:
        return NODE_TYPES[self.type_id]


@dataclass(frozen=True)
class Link:
    src_node: str
    src_socket: str
    dst_node: str
    dst_socket: str


class Graph:
    def __init__(self) -> None:
        self.nodes: dict[str, NodeInstance] = {}
        self.links: list[Link] = []
        self._next_id = 1
        self.load_warnings: list[str] = []

    # ---- Editing -------------------------------------------------------------

    def _unique_name(self, base: str) -> str:
        names = {n.name for n in self.nodes.values()}
        i = 1
        while f"{base}{i}" in names:
            i += 1
        return f"{base}{i}"

    def add_node(self, type_id: str, pos: tuple[float, float] = (0, 0), name: str | None = None,
                 params: dict | None = None, node_id: str | None = None) -> NodeInstance:
        node_type = NODE_TYPES[type_id]
        if node_id is None:
            node_id = f"n{self._next_id}"
        self._next_id = max(self._next_id, int(re.sub(r"\D", "", node_id) or 0) + 1)
        merged = node_type.default_params()
        merged.update({k: v for k, v in (params or {}).items() if k in merged})
        node = NodeInstance(node_id, type_id, name or self._unique_name(type_id), (float(pos[0]), float(pos[1])), merged)
        self.nodes[node_id] = node
        return node

    def remove_node(self, node_id: str) -> None:
        self.nodes.pop(node_id, None)
        self.links = [l for l in self.links if l.src_node != node_id and l.dst_node != node_id]

    def rename(self, node_id: str, name: str) -> str:
        name = re.sub(r"[^A-Za-z0-9_]", "_", name.strip()) or self.nodes[node_id].type_id
        if any(n.name == name and n.id != node_id for n in self.nodes.values()):
            name = self._unique_name(name)
        self.nodes[node_id].name = name
        return name

    def link_into(self, dst_node: str, dst_socket: str) -> Link | None:
        return next((l for l in self.links if l.dst_node == dst_node and l.dst_socket == dst_socket), None)

    def _upstream(self, node_id: str) -> set[str]:
        seen, stack = set(), [node_id]
        while stack:
            n = stack.pop()
            for l in self.links:
                if l.dst_node == n and l.src_node not in seen:
                    seen.add(l.src_node)
                    stack.append(l.src_node)
        return seen

    def connect(self, src_node: str, src_socket: str, dst_node: str, dst_socket: str) -> Link:
        if src_node == dst_node or dst_node in self._upstream(src_node):
            raise GraphError("That connection would create a loop.")
        src_t = self.nodes[src_node].type.output(src_socket).type
        dst_t = self.nodes[dst_node].type.input(dst_socket).type
        if not can_connect(src_t, dst_t):
            raise GraphError(f"Can't connect {src_t.value} to {dst_t.value}.")
        if dst_socket == PRE:
            other = self.pre_conflict(dst_node)
            if other is not None:
                raise GraphError(f"Only one node per node tree can take a Pre-process input; "
                                 f"'{self.nodes[other.dst_node].name}' in the same tree already has one. "
                                 "Disconnect it first.")
        before = list(self.links)
        self.disconnect(dst_node, dst_socket)  # an input takes one link
        link = Link(src_node, src_socket, dst_node, dst_socket)
        self.links.append(link)
        clash = next((l for l in self.pre_links() if self.pre_conflict(l.dst_node) is not None), None)
        if clash is not None:  # this link would join two trees that each have a Pre-process input
            other = self.pre_conflict(clash.dst_node)
            self.links = before
            raise GraphError(f"That would put two Pre-process inputs ('{self.nodes[clash.dst_node].name}' and "
                             f"'{self.nodes[other.dst_node].name}') in one node tree. Disconnect one first.")
        return link

    def disconnect(self, dst_node: str, dst_socket: str) -> None:
        self.links = [l for l in self.links if not (l.dst_node == dst_node and l.dst_socket == dst_socket)]

    def remove_link(self, link: Link) -> None:
        if link in self.links:
            self.links.remove(link)

    # ---- Evaluation ----------------------------------------------------------

    def output_node(self, type_id: str = "province_output") -> NodeInstance | None:
        """The Province Output (or, with type_id, the State Split Output). Each output only
        cooks what is connected to it, so province generation and state splitting never mix."""
        return next((n for n in self.nodes.values() if n.type.type_id == type_id), None)

    def has_province_output(self) -> bool:
        return self.output_node("province_output") is not None

    def has_state_split(self) -> bool:
        return self.output_node("state_split_output") is not None

    def _run(self, node: NodeInstance, ctx: EvalContext, cache: dict, strict: bool):
        """Evaluate one node (and what it depends on) for ctx, memoised in cache."""
        if node.id in cache:
            hit = cache[node.id]
            if isinstance(hit, Exception):
                raise hit
            return hit
        ctx.check()
        try:
            # The Bounds that apply here: drawn cut lines and regions (By state / country / input).
            zones, lines = self._bound_info(node, ctx, cache, strict)
            inputs: dict[str, Any] = {}
            for spec in node.type.inputs:
                link = self.link_into(node.id, spec.name)
                if link is None:
                    inputs[spec.name] = None
                    continue
                src = self.nodes[link.src_node]
                src_type = src.type.output(link.src_socket).type
                if node.type.lazy_inputs:
                    def pull(c, src=src, sock=link.src_socket, st=src_type, dt=spec.type):
                        value = self._run(src, c, {}, strict)[sock]
                        value = None if value is None else convert(value, st, dt)
                        return _cut(value, dt, zones, lines, c.shape)
                    inputs[spec.name] = pull
                    continue
                value = self._run(src, ctx, cache, strict).get(link.src_socket)
                value = None if value is None else convert(value, src_type, spec.type)
                # Cells coming in from before the Bounds are cut along them first, so this node
                # never sees (and so never grows or merges) a cell that crosses a bound.
                inputs[spec.name] = _cut(value, spec.type, zones, lines, ctx.shape)
            if ctx.on_node is not None:
                ctx.on_node(node.name)
            # Outputs something uses (linked, or the first one, which thumbnails show): nodes may
            # skip computing the rest (e.g. a noise's Warp output costs two extra noise evaluations).
            ctx.wanted = {l.src_socket for l in self.links if l.src_node == node.id}
            if node.type.outputs:
                ctx.wanted.add(node.type.outputs[0].name)
            # Province nodes (Make Contiguous, Filter Thin, Equalise...) must not merge or grow
            # cells across drawn cut lines (ctx.lines) or bound regions (ctx.zones).
            ctx.lines, ctx.zones = lines, zones
            try:
                outputs = node.type.evaluate(ctx, inputs, node.params)
            finally:
                ctx.lines, ctx.zones = None, None
            if strict and not node.type.is_output and any(v is None for v in outputs.values()):
                missing = ", ".join(s.label for s in node.type.inputs if inputs.get(s.name) is None)
                raise GraphError(f"'{node.name}' needs its {missing} input connected.")
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            cache[node.id] = exc
            raise
        if zones is not None or lines:
            # Whatever the node did, no cell it hands on crosses a bound.
            types = {spec.name: spec.type for spec in node.type.outputs}
            outputs = {k: _cut(v, types.get(k), zones, lines, ctx.shape) for k, v in outputs.items()}
        cache[node.id] = outputs
        return outputs

    def _bounds_for(self, node_id: str) -> list[NodeInstance]:
        """Bounds nodes that apply to node_id: linked (directly or through a chain of Pre-process
        nodes) into the Pre-process input of node_id or of anything upstream of it."""
        ids = self._upstream(node_id) | {node_id}
        found: list[NodeInstance] = []
        for l in self.links:
            if l.dst_socket != PRE or l.dst_node not in ids:
                continue
            src, seen = self.nodes.get(l.src_node), set()
            while src is not None and src.id not in seen:
                seen.add(src.id)
                if src.type.type_id == "bounds" and src not in found:
                    found.append(src)
                up = self.link_into(src.id, PRE)
                src = self.nodes.get(up.src_node) if up is not None else None
        return found

    def _bound_info(self, node: NodeInstance, ctx: EvalContext, cache: dict, strict: bool):
        """(zones, lines) that bound node: zones = one region number per sample from its Bounds
        set to By state / By country / By input (several combined; None without any), lines =
        the drawn cut lines (line_sides) of Bounds fed by a Draw Bounds node (None without)."""
        if node.type.type_id in ("bounds", "draw_bounds", "selection"):
            return None, None
        zones, lines = None, []
        for b in self._bounds_for(node.id):
            labels = self._bound_labels(b, ctx, cache, strict)
            if labels is None:
                continue
            if isinstance(labels, list):
                lines += labels
            else:
                labels = np.broadcast_to(np.asarray(labels, dtype=np.int64), ctx.shape)
                zones = labels if zones is None else combine_zones(zones, labels)
        return zones, (lines or None)

    def _lines_for(self, node: NodeInstance, ctx: EvalContext, cache: dict, strict: bool) -> list | None:
        """The drawn cut lines (line_sides) that bound node, or None."""
        return self._bound_info(node, ctx, cache, strict)[1]

    def output_lines(self, ctx: EvalContext, output: str = "province_output") -> list | None:
        """The drawn cut lines that bound an output, so generation can keep honouring them."""
        out = self.output_node(output)
        return self._lines_for(out, ctx, {}, False) if out is not None else None

    def output_bounds(self, ctx: EvalContext, output: str = "province_output"):
        """(zones, lines) that bound an output (see _bound_info), so generation's own clean-up
        after the graph keeps honouring them too."""
        out = self.output_node(output)
        return self._bound_info(out, ctx, {}, False) if out is not None else (None, None)

    def has_bounds(self, output: str = "province_output") -> bool:
        """Whether a Bounds node applies to the output (linked before it, directly or upstream)."""
        out = self.output_node(output)
        return out is not None and bool(self._bounds_for(out.id))

    def _bound_labels(self, b: NodeInstance, ctx: EvalContext, cache: dict, strict: bool):
        key = ("bounds", b.id)
        if key not in cache:
            mode = b.params.get("mode", "By state")
            field = None
            if mode == "By input":
                link = self.link_into(b.id, "bounds")
                if link is None:
                    raise GraphError(f"'{b.name}' is set to By input: connect a Draw Bounds node (or any field) "
                                     "to its Bounds input.")
                src = self.nodes[link.src_node]
                if src.type.type_id == "draw_bounds":
                    # Lines are barriers by themselves: any cell they touch is cut along them,
                    # even where a line ends inside the area.
                    cache[key] = line_sides(src.params.get("lines") or [], *ctx.map_xy)
                    return cache[key]
                field = self._run(src, ctx, cache, strict).get(link.src_socket)
            cache[key] = bound_labels(mode, ctx, field)
        return cache[key]

    def evaluate(self, ctx: EvalContext, output: str = "province_output") -> dict[str, np.ndarray]:
        out = self.output_node(output)
        if out is None:
            raise GraphError("The graph has no " + ("Province Output" if output == "province_output" else "State Split Output") + " node.")
        result = self._run(out, ctx, {}, strict=True)
        if result.get("cells") is None:
            raise GraphError(f"Nothing is connected to the Cell ID input of '{out.name}'.")
        return result

    def evaluate_output(self, ctx: EvalContext, type_id: str) -> dict[str, Any]:
        """Cook the first node of type `type_id` (e.g. heightmap_output) and what feeds it."""
        out = self.output_node(type_id)
        if out is None:
            raise GraphError(f"The graph has no {NODE_TYPES[type_id].label} node.")
        return self._run(out, ctx, {}, strict=True)

    def evaluate_nodes(self, ctx: EvalContext) -> dict[str, dict[str, np.ndarray] | Exception]:
        """Outputs of every node (for thumbnails). A node that fails maps to its exception."""
        cache: dict = {}
        for node in self.nodes.values():
            try:
                self._run(node, ctx, cache, strict=False)
            except Cancelled:
                raise
            except Exception:  # noqa: BLE001 - stored in cache, shown on the node
                pass
        return {k: v for k, v in cache.items() if k in self.nodes}

    # ---- Serialisation -------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "version": FORMAT_VERSION,
            "nodes": [
                {"id": n.id, "type": n.type_id, "name": n.name, "pos": list(n.pos), "params": n.params}
                for n in self.nodes.values()
            ],
            "links": [[l.src_node, l.src_socket, l.dst_node, l.dst_socket] for l in self.links],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Graph":
        graph = cls()
        old_format = data.get("preset_format", 1) < 3
        for nd in data.get("nodes", []):
            if nd.get("type") not in NODE_TYPES:
                # e.g. Noise to Provinces, which was removed; its links are dropped below.
                graph.load_warnings.append(f"Removed node '{nd.get('name')}': type '{nd.get('type')}' no longer exists.")
                continue
            params = dict(nd.get("params") or {})
            if old_format and nd["type"] in ("perlin", "fractal") and "warp_strength" not in params:
                # Before warp in/out, "amplitude" doubled as the warp distance in pixels.
                params["warp_strength"] = params.get("amplitude", 1.0)
                params["amplitude"] = 1.0
            if "levels" in params and "threshold" not in params:
                # "Cell levels" (N equal bands) became Threshold (band width = 1 / N).
                try:
                    params["threshold"] = round(1.0 / max(float(params.pop("levels")), 1.0), 4)
                except (TypeError, ValueError):
                    params.pop("levels", None)
            graph.add_node(nd["type"], tuple(nd.get("pos", (0, 0))), nd.get("name"), params, nd.get("id"))
        for src, ss, dst, ds in data.get("links", []):
            if src not in graph.nodes or dst not in graph.nodes:
                continue
            ss = SOCKET_ALIASES.get((graph.nodes[src].type_id, ss), ss)
            src_t, dst_t = graph.nodes[src].type, graph.nodes[dst].type
            if not any(o.name == ss for o in src_t.outputs) or not any(i.name == ds for i in dst_t.inputs):
                # Socket no longer exists (e.g. the old Color input on Province Output).
                graph.load_warnings.append(f"Dropped link {graph.nodes[src].name}.{ss} -> {graph.nodes[dst].name}.{ds}")
                continue
            try:
                graph.connect(src, ss, dst, ds)
            except GraphError as exc:
                graph.load_warnings.append(str(exc))
        return graph

    def copy(self) -> "Graph":
        return Graph.from_dict(self.to_dict())


    def count_upstream(self, output: str = "province_output") -> int:
        """Nodes the output depends on (for cook progress)."""
        out = self.output_node(output)
        return len(self._upstream(out.id)) + 1 if out is not None else len(self.nodes)

    def nodes_feeding(self, output: str = "province_output") -> list:
        """The nodes an output depends on, so province generation and state splitting stay independent."""
        out = self.output_node(output)
        return [self.nodes[n] for n in self._upstream(out.id)] if out is not None else []

    def output_warnings(self) -> list[str]:
        """Things that make the output likely to break HoI4, even if this preview looks fine."""
        out = self.output_node()
        if out is None or self.link_into(out.id, "cells") is None:
            return []
        ups = [self.nodes[n].type for n in self._upstream(out.id)]
        types = {t.type_id for t in ups}
        post = [t for t in ups if t.category == "Provinces" and not t.is_viewer]
        if not post:
            return ["No post-process (teal) node before the Province Output: provinces will be split into "
                    "pieces, have X-crossings and 1-pixel-thin parts. Add Make Contiguous and Filter Thin Parts."]
        if "filter_thin" not in types:
            return ["No Filter Thin Parts node before the Province Output: 1-pixel-thin parts and lone pixels "
                    "can be left at borders, which HoI4 can't handle."]
        return []

    def pre_links(self) -> list[Link]:
        return [l for l in self.links if l.dst_socket == PRE]

    def pre_link(self) -> Link | None:
        """The first link into a Pre-process input, if any."""
        return next(iter(self.pre_links()), None)

    def _downstream(self, node_id: str) -> set[str]:
        """node_id and the nodes its results flow into (links into Pre-process inputs don't count:
        a Selection -> Bounds -> node chain feeds one tree, it isn't part of it)."""
        seen, stack = {node_id}, [node_id]
        while stack:
            n = stack.pop()
            for l in self.links:
                if l.src_node == n and l.dst_socket != PRE and l.dst_node not in seen:
                    seen.add(l.dst_node)
                    stack.append(l.dst_node)
        return seen

    def pre_conflict(self, node_id: str) -> Link | None:
        """A Pre-process link that stops node_id taking one: one per node tree, meaning a link into
        a node whose results meet node_id's somewhere (upstream, downstream, or both feeding the
        same node). Separate branches, like a province branch and a state-split branch, can each
        take their own, even if they share a noise node further up."""
        reach = self._downstream(node_id)
        for l in self.pre_links():
            if l.dst_node != node_id and reach & self._downstream(l.dst_node):
                return l
        return None

    def pinned_target(self) -> tuple[str, object] | None:
        """(kind, key) the graph is pinned to by a connected Selection node, or None. One item
        gives ("state", id) / ("country", tag); several give ("states"/"countries", tuple)."""
        from .library import selection_keys
        links = self.pre_links()
        if not links:
            return None
        # With several trees, the one feeding an output decides (Province Output first).
        for out_type in ("province_output", "state_split_output"):
            out = self.output_node(out_type)
            feeding = [l for l in links if out is not None and (l.dst_node == out.id or l.dst_node in self._upstream(out.id))]
            if feeding:
                link = feeding[0]
                break
        else:
            link = links[0]
        node = self.nodes.get(link.src_node)
        seen = set()
        while node is not None and node.type.type_id != "selection" and node.id not in seen:
            seen.add(node.id)  # e.g. Selection -> Bounds -> node: follow the chain back
            up = self.link_into(node.id, PRE)
            node = self.nodes.get(up.src_node) if up is not None else None
        if node is None or node.type.type_id != "selection":
            return None
        mode, keys = selection_keys(node.params)
        if not keys:
            return None
        kind = "country" if mode == "Country" else "state"
        if len(keys) == 1:
            return kind, keys[0]
        return ("countries" if kind == "country" else "states"), tuple(keys)
