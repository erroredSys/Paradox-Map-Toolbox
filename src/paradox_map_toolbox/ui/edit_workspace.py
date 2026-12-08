"""Edit mode: map (top-left), console (bottom-left), node graph (top-right), properties (bottom-right)."""
from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QRectF, Qt, QTimer
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import QHBoxLayout, QSplitter, QWidget

from ..core.map_model import MapModel, Selection, selection_overlay, selection_preview
from ..core.nodes.graph import GraphError
from ..core.nodes.types import EvalContext
from ..core.nodes.library import selection_keys
from ..core.state_split import plan_state_split, state_shares
from ..core.preview import generate_region, regenerate_preview, split_preview, split_preview_many
from .nodegraph.panel import NodeGraphPanel
from .nodegraph.params_editor import NodeParamsEditor
from .panels.console_panel import ConsolePanel
from .panels.map_view import MapView
from .panels.properties_panel import (GRAPH_MODES, MODE_REGEN_COUNTRY, MODE_REGEN_STATE, MODE_SPLIT_GRAPH,
                                      MODE_SPLIT_STATE, PropertiesPanel)
from .panels.properties_panel import building_label, share_table
from .cook import Cooker, node_counter
from .qt_numpy import rgb_to_qimage, rgba_to_qimage

PREVIEW_MAX_PIXELS = 1_500_000  # previews of bigger selections are cooked downsampled

# Map view mode -> what a click selects.
SELECT_KIND = {"provinces": "province", "states": "state", "countries": "country", "coastal": "province",
               "regions": "state", "terrain": "province", "terrain_bmp": "province",
               "terrain_rebuild": "province"}


MAX_SHARE_TABLES = 6  # Split States by Node Graph: tables for at most this many split states


def split_shares_html(model: MapModel, plan) -> str:
    """What each new state of a node-graph split gets: provinces, manpower and state buildings."""
    split = [(sid, lists) for sid, lists in sorted(plan.groups.items()) if len(lists) > 1 and sid in model.states]
    if not split:
        return ""
    cfg = plan.settings
    parts = [f"<b>Manpower</b> {cfg.get('manpower_share', 'By area').lower()}, <b>state buildings</b> "
             f"{cfg.get('buildings_share', 'By area').lower()}"
             + (f", main state bonus {int(cfg.get('main_bonus', 0))}%" if cfg.get("main_bonus") else "")
             + " (set on the State Split Output node)."]
    for sid, lists in split[:MAX_SHARE_TABLES]:
        state = model.states[sid]
        manpower, buildings = state_shares(plan, state, lists)
        rows = [("Provinces", [len(c) for c in lists]), ("Manpower", manpower)]
        rows += [(building_label(name), buildings[name]) for name in sorted(buildings)]
        heads = [str(sid)] + ["new"] * (len(lists) - 1)
        parts.append(share_table(heads, rows, f"State {sid}"))
    if len(split) > MAX_SHARE_TABLES:
        parts.append(f"...and {len(split) - MAX_SHARE_TABLES} more split state(s).")
    return "<br>".join(parts)


class EditWorkspace(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.map_view = MapView()
        self.console = ConsolePanel()
        self.node_graph = NodeGraphPanel()
        self.properties = PropertiesPanel()
        self.model: MapModel | None = None
        self.selection: Selection | None = None
        self._selection_rect: QRectF | None = None  # the selection's bounding box in map pixels

        left = QSplitter(Qt.Orientation.Vertical)
        left.addWidget(self.map_view)
        left.addWidget(self.console)
        left.setStretchFactor(0, 3)
        left.setStretchFactor(1, 1)

        right = QSplitter(Qt.Orientation.Vertical)
        right.addWidget(self.node_graph)
        right.addWidget(self.properties)
        right.setStretchFactor(0, 1)
        right.setStretchFactor(1, 1)

        main = QSplitter(Qt.Orientation.Horizontal)
        main.addWidget(left)
        main.addWidget(right)
        main.setStretchFactor(0, 3)
        main.setStretchFactor(1, 2)
        main.setSizes([960, 640])

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.addWidget(main)

        self.properties.add_node_tab(NodeParamsEditor(self.node_graph))

        # Keep the pattern dropdowns in the node graph and properties panel in sync.
        self.node_graph.presets_changed.connect(self.properties.set_preset_list)
        self.properties.preset_changed.connect(self.node_graph.set_pattern)
        self.node_graph.message.connect(self.console.warn)
        self.node_graph.info.connect(self.console.info)
        self.map_view.map_clicked.connect(self._on_map_clicked)
        self.map_view.mode_changed.connect(self._on_view_mode_changed)

        # Live preview, debounced so dragging a slider doesn't recompute on every step.
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(120)
        self._preview_timer.timeout.connect(self._update_preview)
        self.properties.options_changed.connect(self._preview_timer.start)
        self.node_graph.graph_changed.connect(self._on_graph_changed)
        self._last_graph_error = ""
        self._last_issues: tuple = ()
        self.cooker = Cooker(self)
        self.cooker.done.connect(self._on_cook_done)
        self.cooker.failed.connect(self._on_cook_failed)
        self.cooker.progress.connect(self._on_cook_progress)
        self.node_graph.set_cooker(self.cooker)
        self.node_graph.set_context_provider(self._thumbnail_context)
        self.node_graph.state_namer = self._state_name
        self.node_graph.request_state_pick.connect(self._start_state_pick)
        self.node_graph.target_namer = self._target_name
        self._state_pick: tuple[str, str] | None = None
        # A Selection node connected to a Pre-process input pins what the graph edits.
        self._pinned: Selection | None = None
        self.node_graph.graph_changed.connect(self._sync_pin)
        self.node_graph.selected_node_changed.connect(self._on_graph_node_selected)
        # Draw Bounds: while that node is selected, left-drag on the map paints its regions.
        self._paint: dict | None = None
        self.map_view.map_painted.connect(self._on_map_painted)
        self.map_view.layer_note.connect(lambda text, warn: (self.console.warn if warn else self.console.info)(text))
        self.node_graph.node_params_changed.connect(self._on_node_params_for_paint)

        # F: zoom the map and the preview to the selection (the whole map when nothing is selected).
        # Text fields keep the F key for typing.
        frame = QShortcut(QKeySequence(Qt.Key.Key_F), self)
        frame.setContext(Qt.ShortcutContext.WindowShortcut)
        frame.activated.connect(self.frame_selection)

        self.node_graph.init_presets()

    def frame_selection(self) -> None:
        """Zoom and fit the selection in the map view and in the preview."""
        if self.model is None:
            return
        self.map_view.frame(self._selection_rect if self.selection is not None else None)
        self.properties.preview.fit()

    def _thumbnail_context(self, w: int, h: int) -> EvalContext:
        """Where node thumbnails are evaluated: the selection if there is one, else a fixed window."""
        model, sel = self.model, self.selection
        cropped = model.mask(sel, pad=2) if model is not None and sel is not None else None
        if cropped is None:
            gy, gx = np.meshgrid(np.linspace(0, 400, h), np.linspace(0, 640, w), indexing="ij")
            stats = model.density_stats() if model is not None else None
            return EvalContext(gx, gy, pixel_area=(640 / w) * (400 / h), map_stats=stats, preview=True, model=model)
        mask, x0, y0 = cropped
        if self.node_graph.fit_thumbs.isChecked():
            mask, x0, y0 = self._thumbnail_window(mask, x0, y0, w, h)
        mh, mw = mask.shape
        scale = max(mw / w, mh / h)
        # Match the selection's aspect ratio so the thumbnail has no empty band.
        w, h = max(1, min(w, int(np.ceil(mw / scale)))), max(1, min(h, int(np.ceil(mh / scale))))
        ys = np.minimum((np.arange(h) * scale).astype(int), mh - 1)
        xs = np.minimum((np.arange(w) * scale).astype(int), mw - 1)
        rows = np.arange(h) * scale < mh
        cols = np.arange(w) * scale < mw
        region = mask[np.ix_(ys, xs)] & rows[:, None] & cols[None, :]
        inv = model.index.inverse[y0 + ys[:, None], x0 + xs[None, :]]
        gy, gx = np.meshgrid(ys + y0 + 0.5, xs + x0 + 0.5, indexing="ij")
        return EvalContext(gx, gy, region, model.water_of[inv], inv, scale * scale, model.density_stats(),
                           preview=True, model=model)

    THUMB_PROVINCES = 30  # roughly how many provinces a fitted thumbnail shows

    def _thumbnail_window(self, mask: np.ndarray, x0: int, y0: int, w: int, h: int):
        """A window of the selection about THUMB_PROVINCES provinces big (thumbnail aspect),
        where the selection covers the most of it (inland rather than at a coast), nearest
        the middle among equally good spots, so it doesn't jump around between edits."""
        stats = self.model.density_stats() or {}
        size = stats.get("map_median") or 400.0
        mh, mw = mask.shape
        win_h = max(h, int(round(np.sqrt(self.THUMB_PROVINCES * size * h / w))))
        win_w = max(w, int(round(win_h * w / h)))
        if win_w >= mw and win_h >= mh:
            return mask, x0, y0  # the whole selection already fits
        win_w, win_h = min(win_w, mw), min(win_h, mh)
        # Coverage of every window position, on a coarse grid (summed-area table).
        d = max(1, min(win_w, win_h) // 16)
        small = mask[::d, ::d].astype(np.float64)
        sat = np.pad(small.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        bh, bw = max(1, win_h // d), max(1, win_w // d)
        cover = sat[bh:, bw:] - sat[:-bh, bw:] - sat[bh:, :-bw] + sat[:-bh, :-bw]
        if cover.size == 0:
            return mask, x0, y0
        good = cover >= cover.max() * 0.97
        ys, xs = np.nonzero(good)
        cy, cx = np.argwhere(mask).mean(axis=0) / d
        i = int(np.argmin((ys + bh / 2 - cy) ** 2 + (xs + bw / 2 - cx) ** 2))
        wy, wx = int(ys[i]) * d, int(xs[i]) * d
        wy, wx = min(wy, mh - win_h), min(wx, mw - win_w)
        return mask[wy : wy + win_h, wx : wx + win_w], x0 + wx, y0 + wy

    def _on_graph_changed(self) -> None:
        graph = self.node_graph.graph
        self.properties.set_graph_outputs(graph.has_province_output(), graph.has_state_split())
        self.properties.set_bounds_missing(not graph.has_bounds("province_output"),
                                           not graph.has_bounds("state_split_output"))
        if self.properties.current_mode() in GRAPH_MODES:
            self._preview_timer.start()

    def set_model(self, model: MapModel | None, keep_selection: Selection | None = None) -> None:
        self.model = model
        self.map_view.set_source(model.index if model is not None else None,
                                 model.lookups if model is not None else None)
        self.map_view.set_layer_sources(model)
        if keep_selection is not None and model is not None and model.mask(keep_selection) is not None:
            self.select(keep_selection)
        else:
            self.select(None)
        self._pinned = None
        self._sync_pin()
        self._paint = None
        self._sync_paint(self.node_graph.selected_node_id())  # the overlay belongs to the map

    def _state_name(self, sid: int) -> str:
        state = self.model.states.get(sid) if self.model is not None else None
        if state is None:
            return "not on the map" if self.model is not None else ""
        return f"{state.name} ({state.owner})" if state.owner else state.name

    def _target_name(self, kind, key=None) -> str:
        """Text for a selection: (kind, key) of a Selection, or a Selection node's params."""
        if isinstance(kind, dict):
            mode, keys = selection_keys(kind)
            if not keys:
                return "Nothing selected yet."
            if len(keys) == 1:
                kind, key = ("country" if mode == "Country" else "state"), keys[0]
            else:
                kind, key = ("countries" if mode == "Country" else "states"), tuple(keys)
        if kind == "state":
            return f"State {key}: {self._state_name(int(key))}"
        if kind == "country":
            return f"Country {key}"
        if kind == "states":
            names = ", ".join(str(k) for k in key[:12]) + ("..." if len(key) > 12 else "")
            return f"{len(key)} states: {names}"
        if kind == "countries":
            return f"{len(key)} countries: {', '.join(map(str, key))}"
        return f"{kind} {key}"

    def _start_state_pick(self, node_id: str, param: str) -> None:
        if self.model is None:
            self.console.warn("Load a map first to pick a state.")
            return
        self._state_pick = (node_id, param)
        self.map_view.view.viewport().setCursor(Qt.CursorShape.CrossCursor)
        if self._selection_node(node_id) is not None:
            self.console.info("Click states (or countries) on the map to add or remove them.")
        else:
            self.console.info("Click a state on the map to use as the reference.")

    def _end_state_pick(self) -> None:
        self._state_pick = None
        if self._selection_node(self.node_graph.selected_node_id()) is None:
            self.map_view.view.viewport().unsetCursor()

    # ---- Selection node (pinning what the graph edits) ---------------------------

    def _selection_node(self, node_id):
        node = self.node_graph.graph.nodes.get(node_id or "")
        return node if node is not None and node.type.type_id == "selection" else None

    def _on_graph_node_selected(self, node_id) -> None:
        self._sync_paint(node_id)
        if self._paint is not None:
            return
        # While a Selection node is selected, map clicks set its target (crosshair cursor).
        if self._selection_node(node_id) is not None:
            self.map_view.view.viewport().setCursor(Qt.CursorShape.CrossCursor)
        elif self._state_pick is None:
            self.map_view.view.viewport().unsetCursor()

    # ---- Draw Bounds (cut lines drawn in the viewport) --------------------------------

    BOUNDS_OVERLAY_PIXELS = 2_000_000  # the region preview is drawn at most this big (then scaled up)
    REGION_COLORS = np.array([(230, 159, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66), (0, 114, 178),
                              (213, 94, 0), (204, 121, 167), (150, 220, 120), (180, 140, 255), (255, 120, 120)])

    def _draw_bounds_node(self, node_id):
        node = self.node_graph.graph.nodes.get(node_id or "")
        return node if node is not None and node.type.type_id == "draw_bounds" else None

    def _sync_paint(self, node_id) -> None:
        node = self._draw_bounds_node(node_id)
        if node is None or self.model is None:
            if self._paint is not None:
                self._paint = None
                self.map_view.set_paint_mode(False)
            return
        if self._paint is None or self._paint["node"] != node.id:
            self._paint = {"node": node.id, "active": None, "drag": None}
            self.map_view.set_paint_mode(True)
            if not node.params.get("lines"):
                self.console.info(f"Draw Bounds '{node.name}': click on the map to place line points (drag = "
                                  "freehand), double-click to finish a line. Right/middle drag pans.")
        self._paint["lines"] = [dict(points=[list(p) for p in l.get("points", [])]) for l in node.params.get("lines") or []]
        if self._paint["active"] is not None and self._paint["active"] >= len(self._paint["lines"]):
            self._paint["active"] = None
        self._redraw_lines()
        self._redraw_bound_regions()

    def _redraw_lines(self) -> None:
        if self._paint is not None:
            self.map_view.set_bound_lines(self._paint["lines"], self._paint["active"])

    def _redraw_bound_regions(self) -> None:
        """Grey out everything but the current selection. Every drawn line is a cut on its own
        (closed or not), so the lines themselves are what matter, drawn on top by set_bound_lines."""
        p, model = self._paint, self.model
        if p is None or model is None:
            return
        h, w = model.index.inverse.shape
        cropped = model.mask(self.selection, pad=2) if self.selection is not None else None
        if cropped is None:  # nothing selected: the whole map greys out
            mask, x0, y0 = np.zeros((h, w), dtype=bool), 0, 0
        else:
            mask, x0, y0 = cropped
        mh, mw = mask.shape
        d = max(1, int(np.ceil(np.sqrt(mh * mw / self.BOUNDS_OVERLAY_PIXELS))))
        sub = mask[::d, ::d]
        rgba = np.zeros(sub.shape + (4,), dtype=np.uint8)
        rgba[...] = (20, 22, 26, 185)  # outside the selection: greyed out
        rgba[sub, 3] = 0
        self.map_view.set_bounds_overlay(rgba_to_qimage(rgba), float(d), float(x0), float(y0))

    def _river_mask(self):
        """River pixels of rivers.bmp (by HoI4's river colours), or None if there's no usable one."""
        from ..core.rivers import load_rivers
        model = self.model
        mask, _, why = load_rivers(model)
        if mask is None and not getattr(model, "_river_warned", False):
            self.console.warn(f"Draw Bounds: snapping to rivers is off: {why}.")
            model._river_warned = True
        return mask

    def _snap(self, node, x: float, y: float):
        if not node.params.get("snap_rivers", True):
            return [round(x, 1), round(y, 1)], False
        river = self._river_mask()
        if river is None:
            return [round(x, 1), round(y, 1)], False
        from ..core.bounds import snap_to_river
        try:
            hit = snap_to_river(river, x, y, float(node.params.get("snap_distance", 10.0)))
        except Exception:  # noqa: BLE001 - no snap is always a safe answer
            hit = None
        return ([hit[0], hit[1]], True) if hit is not None else ([round(x, 1), round(y, 1)], False)

    def _add_point(self, node, line: dict, pt, on_river: bool) -> None:
        pts = line["points"]
        if pts and on_river and line.get("_last_on_river"):
            river = self._river_mask()
            from ..core.bounds import trace_river
            try:
                path = trace_river(river, pts[-1], pt) if river is not None else None
            except Exception:  # noqa: BLE001 - then the line just goes straight
                path = None
            if path:
                pts.extend(path[1:-1])
        pts.append(pt)
        line["_last_on_river"] = on_river

    def _hit_point(self, x: float, y: float):
        """(line, point) under the cursor, or None."""
        tol = 7.0 / max(self.map_view.view.zoom(), 1e-6)
        best, best_d = None, tol * tol
        for li, line in enumerate(self._paint["lines"]):
            for pi, (px, py) in enumerate(line["points"]):
                d = (px - x) ** 2 + (py - y) ** 2
                if d <= best_d:
                    best, best_d = (li, pi), d
        return best

    def _commit_lines(self) -> None:
        p = self._paint
        node = self._draw_bounds_node(p["node"]) if p is not None else None
        if node is None:
            return
        p["lines"] = [l for l in p["lines"] if len(l["points"]) >= 1]
        clean = [{"points": [list(map(float, q)) for q in l["points"]]} for l in p["lines"] if len(l["points"]) >= 2]
        self.node_graph.set_param(node.id, "lines", clean, source=self)
        self._redraw_lines()
        self._redraw_bound_regions()

    def _on_map_painted(self, kind: str, x: float, y: float, mods: int) -> None:
        try:
            self._handle_paint(kind, x, y, mods)
        except Exception as exc:  # noqa: BLE001 - an error in a mouse handler would close the program
            if self._paint is not None:
                self._paint["drag"] = None
            self.console.error(f"Draw Bounds: {type(exc).__name__}: {exc}")

    def _handle_paint(self, kind: str, x: float, y: float, mods: int) -> None:
        p = self._paint
        node = self._draw_bounds_node(p["node"]) if p is not None else None
        if node is None:
            return
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier.value)
        if kind == "double":
            p["active"], p["drag"] = None, None
            self._redraw_lines()
            return
        if kind == "press":
            hit = self._hit_point(x, y)
            if hit is not None and ctrl:  # delete the point
                li, pi = hit
                del p["lines"][li]["points"][pi]
                if len(p["lines"][li]["points"]) < 2:
                    del p["lines"][li]
                    p["active"] = None
                self._commit_lines()
                p["drag"] = None
            elif hit is not None:
                p["drag"] = ("move", hit[0], hit[1])
            else:
                p["drag"] = ("pending", x, y)
            return
        drag = p.get("drag")
        if drag is None:
            return
        slop = 4.0 / max(self.map_view.view.zoom(), 1e-6)
        if kind == "move":
            if drag[0] == "move":
                pt, _ = self._snap(node, x, y)
                p["lines"][drag[1]]["points"][drag[2]] = pt
                self._redraw_lines()
            elif drag[0] == "pending" and (x - drag[1]) ** 2 + (y - drag[2]) ** 2 > slop * slop:
                start, on = self._snap(node, drag[1], drag[2])
                line = {"points": []}
                self._add_point(node, line, start, on)
                p["lines"].append(line)
                p["active"] = None
                p["drag"] = ("free", len(p["lines"]) - 1)
            elif drag[0] == "free":
                line = p["lines"][drag[1]]
                lx, ly = line["points"][-1]
                if (x - lx) ** 2 + (y - ly) ** 2 > (3 * slop / 4) ** 2:
                    pt, on = self._snap(node, x, y)
                    self._add_point(node, line, pt, on)
                    self._redraw_lines()
            return
        # release
        p["drag"] = None
        if drag[0] == "pending":  # a click: add a point to the line being drawn
            pt, on = self._snap(node, x, y)
            if p["active"] is None or p["active"] >= len(p["lines"]):
                p["lines"].append({"points": []})
                p["active"] = len(p["lines"]) - 1
            self._add_point(node, p["lines"][p["active"]], pt, on)
        self._commit_lines()

    def _on_node_params_for_paint(self, node_id: str, source) -> None:
        if self._paint is not None and node_id == self._paint["node"] and source is not self:
            self._sync_paint(node_id)  # undo / delete / clear from the editor

    def _key_from_click(self, node, x: int, y: int):
        """The state id or country tag under (x, y), whichever the Selection node's mode picks."""
        w, h = self.model.size
        if not (0 <= x < w and 0 <= y < h):
            return None
        mode, _ = selection_keys(node.params)
        if mode == "Country":
            sel = self.model.pick(x, y, "country")
            return sel.key if sel is not None else None
        sid = int(self.model.state_of[self.model.index.inverse[y, x]])
        return sid if sid >= 0 else None

    def _set_selection_target(self, node_id: str, x: int, y: int) -> None:
        """Toggle the clicked state/country in the Selection node's list."""
        node = self.node_graph.graph.nodes[node_id]
        key = self._key_from_click(node, x, y)
        mode, keys = selection_keys(node.params)
        if key is None:
            self.console.warn("Nothing to select there: " + ("no country owns it." if mode == "Country"
                                                              else "that province isn't in a state."))
            return
        keys = [k for k in keys if k != key] if key in keys else keys + [key]
        if node.params.get("mode") != mode:
            self.node_graph.set_param(node_id, "mode", mode)  # (converts the old one-item format)
        self.node_graph.set_param(node_id, "target", keys)
        self.console.info(f"Selection node '{node.name}': {self._target_name(node.params)}")
        if self.node_graph.graph.pinned_target() is None and keys:
            kind = "country" if mode == "Country" else "state"
            self.select(Selection(kind, keys[0]) if len(keys) == 1 else
                        Selection("countries" if kind == "country" else "states", tuple(keys)))

    def _sync_pin(self) -> None:
        """Follow the pinned target when the Selection node or its link changes."""
        target = self.node_graph.graph.pinned_target()
        pinned = Selection(*target) if target is not None else None
        if pinned is not None and self.model is not None and self.model.mask(pinned) is None:
            pinned = None  # e.g. a state that's no longer on the map
        if pinned == self._pinned:
            return
        self._pinned = pinned
        if pinned is not None:
            self.select(pinned)

    def _on_map_clicked(self, x: int, y: int) -> None:
        if self.model is None or self._paint is not None:
            return
        if self._state_pick is not None and self._selection_node(self._state_pick[0]) is not None:
            node_id = self._state_pick[0]
            self._end_state_pick()
            self._set_selection_target(node_id, x, y)
            return
        selected = self._selection_node(self.node_graph.selected_node_id())
        if selected is not None:
            self._set_selection_target(selected.id, x, y)
            return
        if self._state_pick is not None:
            node_id, param = self._state_pick
            self._end_state_pick()
            w, h = self.model.size
            if 0 <= x < w and 0 <= y < h:
                sid = int(self.model.state_of[self.model.index.inverse[y, x]])
                if sid < 0:
                    self.console.warn("That province isn't in a state.")
                    return
                self.node_graph.set_param(node_id, param, sid)
                self.console.info(f"Reference state: {sid} {self._state_name(sid)}.")
            return
        if self._pinned is not None:
            self.console.info("The node graph is pinned to " + self._target_name(self._pinned.kind, self._pinned.key)
                              + " by a Selection node. Select that node and click the map to change it.")
            return
        self.select(self.model.pick(x, y, SELECT_KIND[self.map_view.mode]))

    def _on_view_mode_changed(self, mode: str) -> None:
        if self._pinned is not None:  # pinned: switching views keeps what you're editing
            self.select(self._pinned)
            return
        # Selections only make sense in their own view; preview colours follow the view.
        if self.selection is not None and self.selection.kind != SELECT_KIND[mode]:
            self.select(None)
        elif self.selection is not None:
            self.select(self.selection)

    def select(self, selection: Selection | None) -> None:
        if selection != self.selection:
            self.properties.preview.fit_next()  # a new selection starts fitted; live updates keep the zoom
        self.selection = selection
        self.node_graph.refresh_thumbnails()
        if self._paint is not None:
            self._redraw_bound_regions()
        model = self.model
        self._selection_rect = None
        if model is None or selection is None:
            self.map_view.set_overlay(None)
            self.properties.show_nothing()
            return

        if selection.kind == "province":
            info = model.province_info.get(int(selection.key))
            state = next((s for s in model.states.values() if selection.key in s.provinces), None)
            if info:
                self.properties.show_province(info, state)
        elif selection.kind == "state":
            self.properties.show_state(model.states[int(selection.key)])
        elif selection.kind == "states":
            self.properties.show_states([model.states[int(k)] for k in selection.key if int(k) in model.states])
        elif selection.kind == "countries":
            self.properties.show_countries([str(t) for t in selection.key],
                                           [s for t in selection.key for s in model.states_of_country(str(t))])
        else:
            self.properties.show_country(str(selection.key), model.states_of_country(str(selection.key)))

        cropped = model.mask(selection)
        if cropped is None:
            self.map_view.set_overlay(None)
            self.properties.set_preview(None)
            return
        mask, x0, y0 = cropped
        self._selection_rect = QRectF(x0, y0, mask.shape[1], mask.shape[0])
        self.map_view.set_overlay(rgba_to_qimage(selection_overlay(mask)), x0, y0)
        self._update_preview()

    def _update_preview(self) -> None:
        model, selection = self.model, self.selection
        if model is None or selection is None:
            self.cooker.cancel("preview")
            return
        mode = self.properties.current_mode()
        layer = model.layers.get(self.map_view.mode, model.layers["provinces"])
        if mode not in GRAPH_MODES:
            self.cooker.cancel("preview")
        try:
            if mode == MODE_SPLIT_STATE:
                states = model.selected_states(selection)
                weights = self.properties.split_options.weights()
                result = split_preview_many(model, states, weights)
                if result is not None:
                    image, counts, per_state = result
                    self.properties.split_options.set_province_counts(counts)
                    if len(states) > 1:
                        caption = (f"{len(per_state)} new states from {len(states)} states, "
                                   f"{min(per_state)} to {max(per_state)} provinces each.")
                    else:
                        caption = "Provinces per new state: " + ", ".join(str(c) for c in counts)
                    self.properties.set_preview(rgb_to_qimage(image), caption)
                    return
            elif mode == MODE_SPLIT_GRAPH:
                self._start_split_cook(model, selection)
                return
            elif mode in (MODE_REGEN_STATE, MODE_REGEN_COUNTRY):
                self._start_preview_cook(model, selection)
                return
        except GraphError as exc:
            if str(exc) != self._last_graph_error:
                self.console.warn(f"Node graph: {exc}")
                self._last_graph_error = str(exc)
            self.properties.set_preview(None, f"Node graph: {exc}")
            return

        cropped = model.mask(selection)
        if cropped is not None:
            mask, x0, y0 = cropped
            self.properties.set_preview(rgb_to_qimage(selection_preview(layer, mask, x0, y0)))

    # ---- Background cooking ------------------------------------------------------

    def _start_preview_cook(self, model: MapModel, selection: Selection) -> None:
        graph = self.node_graph.graph.copy()  # the user can keep editing while this cooks
        preset = self.node_graph.current_preset
        total = graph.count_upstream() + 1
        previous = self.last_region(model, selection)

        def work(report, cancelled):
            report("Cooking", 0.0)
            region = generate_region(model, selection, graph, PREVIEW_MAX_PIXELS,
                                     node_counter(report, total), cancelled, preview=True, previous=previous)
            if region is None:
                return None
            report("Drawing preview", 0.99)
            image = regenerate_preview(model, region, model.layers["provinces"])
            return region, rgb_to_qimage(image), preset, selection, model

        self.properties.set_preview_busy(True, "Cooking...")
        self.cooker.start("preview", work)

    def _start_split_cook(self, model: MapModel, selection: Selection) -> None:
        """Preview of a State Split Output: the selection's states cut along whole provinces."""
        graph = self.node_graph.graph.copy()
        preset = self.node_graph.current_preset
        total = graph.count_upstream("state_split_output") + 1

        def work(report, cancelled):
            report("Cooking", 0.0)
            plan = plan_state_split(model, selection, graph, PREVIEW_MAX_PIXELS,
                                    node_counter(report, total), cancelled, preview=True)
            if plan is None:
                return None
            return "split", plan, rgb_to_qimage(plan.image), preset, selection, model

        self.properties.set_graph_split_result("")
        self.properties.set_preview_busy(True, "Cooking...")
        self.cooker.start("preview", work)

    def last_region(self, model: MapModel, selection: Selection):
        """The last preview result for this map and selection (to keep colours stable)."""
        last = getattr(self, "_last_region", None)
        if last is not None and last[0] is model and last[1] == selection:
            return last[2]
        return None

    def _on_cook_progress(self, channel: str, job: int, text: str, frac: float) -> None:
        if channel == "preview":
            self.properties.set_preview_busy(True, text)

    def _on_cook_done(self, channel: str, job: int, result) -> None:
        if channel != "preview":
            return
        if result is None:
            self.properties.set_preview(None)
            return
        if result[0] == "split":
            _, plan, image, preset, selection, cooked_on = result
            if selection != self.selection or cooked_on is not self.model:
                return
            self._last_graph_error = ""
            before = len(plan.groups)
            self.properties.set_preview(
                image,
                f"{before} state(s) become {plan.new_state_count} with pattern '{preset or 'unsaved graph'}' "
                f"({plan.split_count} split). Provinces are kept as they are; each new state has its own colour.",
            )
            key = (selection, tuple(plan.issues), ("split",))
            if key != self._last_issues:
                self._last_issues = key
                for issue in plan.issues:
                    self.console.warn(f"State split: {issue}")
            self.properties.set_graph_split_result(split_shares_html(cooked_on, plan))
            return
        region, image, preset, selection, cooked_on = result
        if selection != self.selection or cooked_on is not self.model:
            return
        self._last_region = (cooked_on, selection, region)
        self._last_graph_error = ""
        problems = [i for i in region.issues if "downsampled" not in i]
        status = f"{len(problems)} issue(s), see console" if problems else "no issues"
        note = f" (preview downsampled {region.step}x)" if region.step > 1 else ""
        self.properties.set_preview(
            image,
            f"{region.count} new provinces with pattern '{preset or 'unsaved graph'}', "
            f"each with a unique colour{note}. Checks: {status}.",
        )
        self._log_issues(selection, region.issues, region.warnings)

    def _on_cook_failed(self, channel: str, job: int, exc) -> None:
        if channel != "preview":
            return
        self.properties.set_graph_split_result("")
        msg = str(exc) if isinstance(exc, GraphError) else f"{type(exc).__name__}: {exc}"
        if msg != self._last_graph_error:
            self.console.warn(f"Node graph: {msg}")
            self._last_graph_error = msg
        self.properties.set_preview(None, f"Node graph: {msg}")

    def _log_issues(self, selection: Selection, issues: list[str], warnings: list[str] = ()) -> None:
        """Log check results to the console, but only when they change (previews update live)."""
        key = (selection, tuple(issues), tuple(warnings))
        if key == self._last_issues:
            return
        self._last_issues = key
        where = f"{selection.kind} {selection.key}"
        for warning in warnings:
            self.console.warn(f"Node graph: {warning}")
        if not issues:
            self.console.info(f"Generated provinces for {where}: no contiguity, X-crossing or thin-part issues.")
        for issue in issues:
            (self.console.info if "downsampled" in issue else self.console.error)(f"Generated provinces for {where}: {issue}")
