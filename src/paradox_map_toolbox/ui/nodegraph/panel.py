"""Node graph panel: preset bar, the graph editor and the P parameter overlay."""
from __future__ import annotations

import json

from PyQt6.QtCore import QPointF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QCursor, QKeyEvent, QKeySequence, QPainter, QShortcut
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QGraphicsView, QHBoxLayout, QInputDialog, QLabel, QMessageBox, QPushButton, QScrollArea,
    QVBoxLayout, QWidget,
)

from ...core.nodes.graph import Graph, GraphError
from ...core.presets import clean_name, ensure_default_presets, list_presets, load_preset, preset_path, save_preset
from ..widgets.zoom_pan_view import ZoomPanView
from .add_menu import AddNodeMenu
from .items import NodeItem
from .params_editor import NodeParamsEditor
from .scene import NodeScene
from ...core.nodes.library import NODE_TYPES
from .thumbnails import render_thumbnails
from .. import theme

THUMB_W, THUMB_H = 192, 96  # samples per thumbnail

HELP_TEXT = "Tab / right-click: add node · P: parameters · Del: delete · H: frame all · middle-drag: pan"


class NodeGraphView(ZoomPanView):
    def __init__(self, panel: "NodeGraphPanel") -> None:
        super().__init__(panel.scene, pan_buttons=(Qt.MouseButton.MiddleButton,), min_zoom=0.2, max_zoom=3.0)
        self.panel = panel
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def focusNextPrevChild(self, next: bool) -> bool:
        return False  # keep Tab for the add-node menu

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key == Qt.Key.Key_Tab:
            self.panel.open_add_menu(QCursor.pos())
        elif key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.panel.scene.delete_selected()
        elif key == Qt.Key.Key_P:
            self.panel.toggle_overlay()
        elif key == Qt.Key.Key_H:
            self.frame_all()
        else:
            super().keyPressEvent(event)

    def contextMenuEvent(self, event) -> None:
        self.panel.open_add_menu(event.globalPos())

    def frame_all(self) -> None:
        rect = self.scene().itemsBoundingRect()
        if rect.isNull():
            return
        self.resetTransform()
        self.fitInView(rect.adjusted(-60, -60, 60, 60), Qt.AspectRatioMode.KeepAspectRatio)
        # Keep text readable: never zoom in past 100% or out past 60% when framing.
        if not 0.6 <= self.zoom() <= 1.0:
            target = 1.0 if self.zoom() > 1.0 else 0.6
            self.resetTransform()
            self.scale(target, target)
            self.centerOn(rect.center())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.panel.place_overlay()


class _OverlayGrip(QWidget):
    """Drag handle in the parameter pane's bottom-left corner (the pane is anchored top-right)."""

    def __init__(self, panel: "NodeGraphPanel") -> None:
        super().__init__(panel.overlay)
        self.panel = panel
        self.setFixedSize(16, 16)
        self.setCursor(Qt.CursorShape.SizeBDiagCursor)
        self.setToolTip("Drag to resize")
        self._start = None

    def paintEvent(self, event) -> None:
        p = QPainter(self)
        p.setPen(QColor(theme.TEXT_DIM))
        for i in (4, 8, 12):
            p.drawLine(0, 16 - i, i, 16)
        p.end()

    def mousePressEvent(self, event) -> None:
        self._start = (event.globalPosition(), self.panel.overlay_size)

    def mouseMoveEvent(self, event) -> None:
        if self._start is None:
            return
        pos, (w, h) = self._start
        d = event.globalPosition() - pos
        self.panel.overlay_size = (max(220, int(w - d.x())), max(120, int(h + d.y())))
        self.panel.place_overlay()

    def mouseReleaseEvent(self, event) -> None:
        self._start = None


def allowed_node_types(kind: str):
    """Which node types the add-node menu offers for a graph kind (None = all)."""
    from ...core.nodes.terrain_nodes import GENERATOR_ONLY
    if kind == "provinces":
        return lambda t: t.type_id not in GENERATOR_ONLY
    own = NodeGraphPanel.OUTPUTS[kind]
    def allow(t) -> bool:
        if t.is_output:
            return t.type_id == own
        if t.category in ("Provinces", "Pre-process"):
            return False
        if t.category == "Wrangle":
            return t.type_id == "pixel_wrangle"
        if t.type_id in ("map_layers", "terrain_mask"):
            return kind == "colour"
        return True
    return allow


class NodeGraphPanel(QFrame):
    graph_changed = pyqtSignal()                  # anything that affects the result
    pattern_changed = pyqtSignal(str)             # a preset was loaded
    presets_changed = pyqtSignal(list, str)       # (names, current)
    selected_node_changed = pyqtSignal(object)    # node id or None
    node_params_changed = pyqtSignal(str, object) # (node id, editor that made the change)
    message = pyqtSignal(str)                     # warnings
    info = pyqtSignal(str)                        # plain status messages
    request_state_pick = pyqtSignal(str, str)     # (node id, param): next map click picks a state

    # kind -> (output node type, allowed in the add menu)
    OUTPUTS = {"provinces": "province_output", "heightmap": "heightmap_output", "colour": "colour_output"}

    def __init__(self, parent: QWidget | None = None, kind: str = "provinces") -> None:
        super().__init__(parent)
        self.setObjectName("Panel")
        self.kind = kind
        self.thumb_channel = "thumbnails" if kind == "provinces" else f"thumbnails-{kind}"
        self.current_preset = ""
        self.dirty = False
        self._context_provider = None
        self._cooker = None
        self.state_namer = None  # state id -> display name, set by the workspace
        self.target_namer = None  # (kind, key) -> display text for Selection nodes, set by the workspace
        self._thumb_timer = QTimer(self)
        self._thumb_timer.setSingleShot(True)
        self._thumb_timer.setInterval(150)
        self._thumb_timer.timeout.connect(self._update_thumbnails)
        self.graph_changed.connect(self._thumb_timer.start)

        self.scene = NodeScene(self)
        self.scene.graph_edited.connect(self._on_graph_edited)
        self.scene.layout_edited.connect(lambda: self._set_dirty(True))
        self.scene.message.connect(self.message)
        self.scene.selectionChanged.connect(self._on_selection_changed)

        self.pattern_combo = QComboBox()
        self.pattern_combo.activated.connect(lambda i: self.load_preset(self.pattern_combo.itemText(i)))
        self.dirty_label = QLabel()
        self.dirty_label.setObjectName("Dim")
        new_btn = QPushButton("New")
        new_btn.setToolTip(f"Start a blank node graph (only a {NODE_TYPES[self.OUTPUTS[kind]].label} node)")
        new_btn.clicked.connect(self.new_graph)
        save_btn = QPushButton("Save")
        save_btn.setToolTip("Overwrite the current preset (Ctrl+S)")
        save_btn.clicked.connect(self.save)
        save_as_btn = QPushButton("Save As...")
        save_as_btn.clicked.connect(self.save_as)
        self.fit_thumbs = QCheckBox("Fit provinces to thumbnails")
        self.fit_thumbs.setChecked(True)
        self.fit_thumbs.setToolTip(
            "On: thumbnails zoom into a window of the selection about 30 provinces big, placed where it's\n"
            "most covered by the selection (inland, away from water), so you can see individual provinces.\n"
            "Off: thumbnails show the whole selection (provinces get tiny on big selections).")
        self.fit_thumbs.toggled.connect(lambda _: self.refresh_thumbnails())
        params_btn = QPushButton("Parameters (P)")
        params_btn.clicked.connect(self.toggle_overlay)
        header = QHBoxLayout()
        header.addWidget(QLabel("Pattern:" if kind == "provinces" else "Preset:"))
        header.addWidget(self.pattern_combo)
        header.addWidget(self.dirty_label)
        header.addWidget(new_btn)
        header.addWidget(save_btn)
        header.addWidget(save_as_btn)
        header.addWidget(self.fit_thumbs)
        header.addStretch()
        header.addWidget(params_btn)

        self.view = NodeGraphView(self)
        self.help = QLabel(HELP_TEXT)
        self.help.setObjectName("Dim")

        self.fit_thumbs.setVisible(kind == "provinces")
        self.add_menu = AddNodeMenu(self, allowed_node_types(kind))
        self.add_menu.node_chosen.connect(self._add_node_at_menu)
        self._menu_scene_pos = QPointF()

        # P overlay: a floating parameter pane inside the graph view.
        self.overlay = QFrame(self.view)
        self.overlay.setObjectName("Overlay")
        self.overlay.setStyleSheet(f"QFrame#Overlay {{ background: {theme.rgba(theme.HEADER, 240)}; "
                                   f"border: 1px solid {theme.BORDER_DARK}; border-radius: 2px; }}")
        scroll = QScrollArea(self.overlay)
        scroll.setWidgetResizable(True)
        scroll.setWidget(NodeParamsEditor(self))
        ol = QVBoxLayout(self.overlay)
        ol.setContentsMargins(4, 4, 4, 4)
        ol.addWidget(scroll)
        self.overlay_size = (320, 420)
        self.overlay_grip = _OverlayGrip(self)
        self.overlay.hide()

        save_shortcut = QShortcut(QKeySequence.StandardKey.Save, self)
        save_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        save_shortcut.activated.connect(self.save)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addLayout(header)
        layout.addWidget(self.view)
        layout.addWidget(self.help)

    # ---- Presets -------------------------------------------------------------

    @property
    def graph(self) -> Graph:
        return self.scene.graph

    def init_presets(self) -> None:
        ensure_default_presets()
        names = list_presets(self.kind)
        first = "voronoi_perlin" if "voronoi_perlin" in names else (names[0] if names else "")
        self._refresh_preset_list(first)
        if first:
            self.load_preset(first, ask=False)
        else:
            self.scene.set_graph(Graph())

    def _refresh_preset_list(self, current: str) -> None:
        names = list_presets(self.kind)
        self.pattern_combo.blockSignals(True)
        self.pattern_combo.clear()
        self.pattern_combo.addItems(names)
        if current in names:
            self.pattern_combo.setCurrentText(current)
        self.pattern_combo.blockSignals(False)
        self.presets_changed.emit(names, current)

    def _confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        answer = QMessageBox.question(
            self, "Unsaved changes",
            f"Save changes to '{self.current_preset}' before switching?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Cancel:
            return False
        if answer == QMessageBox.StandardButton.Save:
            self.save()
        return True

    def load_preset(self, name: str, ask: bool = True) -> None:
        if name == self.current_preset and not self.dirty:
            return
        if ask and not self._confirm_discard():
            self.pattern_combo.setCurrentText(self.current_preset)
            self.presets_changed.emit(list_presets(self.kind), self.current_preset)
            return
        try:
            graph = load_preset(name, self.kind)
        except (OSError, json.JSONDecodeError, GraphError, KeyError) as exc:
            self.message.emit(f"Could not load preset '{name}': {exc}")
            self.pattern_combo.setCurrentText(self.current_preset)
            return
        self.scene.set_graph(graph)
        for warning in graph.load_warnings:
            self.message.emit(f"Preset '{name}': {warning}")
        self.current_preset = name
        self.pattern_combo.setCurrentText(name)
        self._set_dirty(False)
        self.view.frame_all()
        self.selected_node_changed.emit(None)
        self.pattern_changed.emit(name)
        self.presets_changed.emit(list_presets(self.kind), name)
        self.graph_changed.emit()

    def new_graph(self) -> None:
        """A blank graph: just a Province Output, unsaved until Save As."""
        if not self._confirm_discard():
            return
        graph = Graph()
        graph.add_node(self.OUTPUTS[self.kind], (0, 0), "OUT")
        self.scene.set_graph(graph)
        self.current_preset = ""
        self.pattern_combo.setCurrentIndex(-1)
        self._set_dirty(True)
        self.view.frame_all()
        self.selected_node_changed.emit(None)
        self.presets_changed.emit(list_presets(self.kind), "")
        self.graph_changed.emit()
        self.info.emit("New blank node graph. Tab or right-click to add nodes; Save As to keep it as a preset.")

    def set_project_graph(self, data: dict, preset: str, dirty: bool) -> None:
        """Show the graph saved in a project (it may differ from the preset file)."""
        try:
            graph = Graph.from_dict(data)
        except (GraphError, KeyError) as exc:
            self.message.emit(f"Could not load the project's node graph: {exc}")
            return
        self.scene.set_graph(graph)
        self.current_preset = preset if preset in list_presets(self.kind) else ""
        if self.current_preset:
            self.pattern_combo.setCurrentText(self.current_preset)
        self._set_dirty(dirty or not self.current_preset)
        self.view.frame_all()
        self.selected_node_changed.emit(None)
        self.presets_changed.emit(list_presets(self.kind), self.current_preset)
        self.graph_changed.emit()

    def set_graph_data(self, data: dict, preset: str = "") -> None:
        """Show a graph stored elsewhere (the Generate tab's settings), without marking it unsaved."""
        try:
            graph = Graph.from_dict(data)
        except (GraphError, KeyError, ValueError, TypeError) as exc:
            self.message.emit(f"Could not load the {self.kind} node graph: {exc}")
            return
        self.scene.set_graph(graph)
        self.current_preset = preset if preset in list_presets(self.kind) else ""
        self._refresh_preset_list(self.current_preset)
        if not self.current_preset:
            self.pattern_combo.setCurrentIndex(-1)
        self._set_dirty(False)
        self.view.frame_all()
        self.selected_node_changed.emit(None)
        self.refresh_thumbnails()

    # Kept for the properties panel's preset dropdown.
    def set_pattern(self, name: str) -> None:
        self.load_preset(name)

    def save(self) -> None:
        if not self.current_preset:
            self.save_as()
            return
        save_preset(self.current_preset, self.graph, self.kind)
        self._set_dirty(False)
        self.info.emit(f"Saved preset '{self.current_preset}' to {preset_path(self.current_preset, self.kind)}")

    def save_as(self) -> None:
        name, ok = QInputDialog.getText(self, "Save preset as", "Preset name:", text=self.current_preset)
        name = clean_name(name) if ok else ""
        if not name:
            return
        if preset_path(name, self.kind).exists() and name != self.current_preset:
            answer = QMessageBox.question(self, "Overwrite preset", f"A preset called '{name}' already exists. Overwrite it?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        save_preset(name, self.graph, self.kind)
        self.current_preset = name
        self._set_dirty(False)
        self._refresh_preset_list(name)
        self.pattern_changed.emit(name)
        self.info.emit(f"Saved preset '{name}' to {preset_path(name, self.kind)}")

    def _set_dirty(self, dirty: bool) -> None:
        self.dirty = dirty
        self.dirty_label.setText("● unsaved" if dirty else "")

    # ---- Editing -------------------------------------------------------------

    def open_add_menu(self, global_pos) -> None:
        self._menu_scene_pos = self.view.mapToScene(self.view.mapFromGlobal(global_pos))
        self.add_menu.search.clear()
        self.add_menu.popup(global_pos)

    def _add_node_at_menu(self, type_id: str) -> None:
        if NODE_TYPES[type_id].is_output and self.scene.graph.output_node(type_id) is not None:
            self.message.emit(f"The graph already has a {NODE_TYPES[type_id].label}; only the first one is used.")
        self.scene.add_node(type_id, self._menu_scene_pos)
        self.view.setFocus()

    def _on_graph_edited(self) -> None:
        self._set_dirty(True)
        self.graph_changed.emit()

    def selected_node_id(self) -> str | None:
        try:
            nodes = [i for i in self.scene.selectedItems() if isinstance(i, NodeItem)]
        except RuntimeError:  # scene being cleared
            return None
        return nodes[0].node.id if len(nodes) == 1 else None

    def _on_selection_changed(self) -> None:
        try:
            self.scene.selectedItems()
        except RuntimeError:  # scene being cleared
            return
        self.selected_node_changed.emit(self.selected_node_id())

    def set_param(self, node_id: str | None, name: str, value, source=None) -> None:
        node = self.graph.nodes.get(node_id or "")
        if node is None or node.params.get(name) == value:
            return
        node.params[name] = value
        self.node_params_changed.emit(node.id, source)
        self._on_graph_edited()

    def rename_node(self, node_id: str, name: str, source=None) -> None:
        if node_id not in self.graph.nodes or self.graph.nodes[node_id].name == name:
            return
        self.graph.rename(node_id, name)
        self.scene.refresh_node(node_id)
        self.node_params_changed.emit(node_id, source)
        self._set_dirty(True)

    # ---- Thumbnails ----------------------------------------------------------

    def set_context_provider(self, provider) -> None:
        """provider(w, h) -> EvalContext describing where thumbnails are evaluated."""
        self._context_provider = provider
        self.refresh_thumbnails()

    def refresh_thumbnails(self) -> None:
        self._thumb_timer.start()

    def set_cooker(self, cooker) -> None:
        """Thumbnails cook in the background on the cooker's 'thumbnails' channel."""
        self._cooker = cooker
        cooker.done.connect(self._on_thumbs_done)

    def set_paused(self, paused: bool) -> None:
        """Paused: no thumbnails are cooked (Generate tab with Auto-generate off)."""
        self.paused = paused
        if not paused:
            self.refresh_thumbnails()

    def _update_thumbnails(self) -> None:
        if self._context_provider is None or getattr(self, "paused", False):
            return
        ctx = self._context_provider(THUMB_W, THUMB_H)
        graph = self.graph.copy()
        memory = dict(getattr(self, "_thumb_memory", {}))  # last Cell ID colours, to keep them stable
        if self._cooker is None:
            self._thumb_memory = memory
            self._apply_thumbnails(render_thumbnails(graph, ctx, memory))
            return

        def work(report, cancelled):
            ctx.cancelled = cancelled
            return render_thumbnails(graph, ctx, memory), memory

        self._cooker.start(self.thumb_channel, work)

    def _on_thumbs_done(self, channel: str, job: int, result) -> None:
        if channel == self.thumb_channel and self._cooker.is_current(channel, job):
            thumbs, self._thumb_memory = result
            self._apply_thumbnails(thumbs)

    def _apply_thumbnails(self, thumbs: dict) -> None:
        for node_id, item in self.scene.node_items.items():
            if node_id in thumbs:
                item.set_thumbnail(thumbs[node_id])

    # ---- P overlay -----------------------------------------------------------

    def toggle_overlay(self) -> None:
        self.overlay.setVisible(not self.overlay.isVisible())
        self.place_overlay()
        self.view.setFocus()

    def place_overlay(self) -> None:
        if not self.overlay.isVisible():
            return
        vp = self.view.viewport().rect()
        w = max(120, min(self.overlay_size[0], vp.width() - 20))
        h = max(100, min(self.overlay_size[1], vp.height() - 20))
        self.overlay.setGeometry(vp.right() - w - 10, 10, w, h)
        self.overlay_grip.move(1, h - 17)
        self.overlay_grip.raise_()
        self.overlay.raise_()
