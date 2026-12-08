"""Map viewer: wheel zoom, middle/right-drag pan, Provinces / States / Countries view modes,
State view options and the precomputed "Smooth borders" display."""
import os
import queue
import threading
import time

import numpy as np
from PyQt6.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QImage, QPen, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox, QFrame, QGraphicsPixmapItem, QGraphicsScene, QHBoxLayout, QLabel, QPushButton,
    QVBoxLayout, QWidget,
)

from ...core.map_layers import category_outline
from ...core.smooth_borders import RADIUS, colorize, remap_labels, smooth_scale, tile_labels, tiles
from ..qt_numpy import rgb_to_qimage, rgba_to_qimage
from ..widgets.layer_dropdown import LayerDropdown, ViewportOverlay
from ..widgets.zoom_pan_view import ZoomPanView
from .. import theme

MODES = (("provinces", "Provinces"), ("states", "States"), ("countries", "Countries"), ("coastal", "Coastal"),
         ("regions", "Strategic regions"), ("terrain", "Gameplay terrain"), ("terrain_bmp", "Visual terrain"),
         ("terrain_rebuild", "Terrain rebuild"))
MODE_TIPS = {
    "regions": "Strategic regions (map/strategicregions): one colour per region, darker over sea,\n"
               "magenta = in no region. Clicking selects states.",
    "coastal": "Provinces by their coastal flag in definition.csv: orange = coastal, grey = inland,\n"
               "red = touches the sea but isn't marked coastal, purple = marked coastal but doesn't touch it\n"
               "(lakes don't count, as in HoI4).\n"
               "Clicking selects provinces.",
    "terrain": "Each province in the colour of its terrain type (terrain column of definition.csv),\n"
               "with a legend. Clicking selects provinces.",
    "terrain_bmp": "terrain.bmp in its own palette colours (the graphical terrain the game paints),\n"
                   "with a legend of the palette entries used. Clicking selects provinces.",
    "terrain_rebuild": "An approximation of the in-game map: each pixel gets the atlas texture (map/terrain/atlas0.dds)\n"
                       "of its terrain.bmp index (or of its province's gameplay terrain), blended into its neighbours,\n"
                       "tinted by the colour map and shaded by heightmap.bmp; sea and lakes use the water colour map.\n"
                       "Built in the background the first time you pick it (and after edits). Clicking selects provinces.",
}
SMOOTH_TIP = (
    "Display only: draws province shapes smoothed like HoI4 does in game, instead of as pixels.\n"
    "The smoothed map is computed once in the background, so it takes a moment to appear after\n"
    "turning this on, loading a map or making an edit. Zooming and panning stay instant.\n"
    "The map data itself is never changed."
)


class MapView(QFrame):
    mode_changed = pyqtSignal(str)
    map_clicked = pyqtSignal(int, int)  # pixel x, y in provinces.bmp
    map_painted = pyqtSignal(str, float, float, int)  # paint mode: (event, x, y, modifiers)
    layer_note = pyqtSignal(str, bool)  # a message about the Rivers layer (text, is_warning)
    validate_regions = pyqtSignal()
    validate_coastal = pyqtSignal()
    open_map_requested = pyqtSignal()      # the empty map area's "Open provinces.bmp..." button
    open_project_requested = pyqtSignal()  # ... and its "Open project..." button
    _rails_ready = pyqtSignal(int, object)  # (build number, Overlay or Exception) from the worker thread
    _rebuild_ready = pyqtSignal(int, object, object)  # (build number, model, (rgb, notes) or Exception)
    _rebuild_progress = pyqtSignal(int, float)

    def __init__(self, parent: QWidget | None = None, modes=MODES, mode_tips=None) -> None:
        super().__init__(parent)
        self.setObjectName("Panel")
        self.scene = QGraphicsScene(self)
        self.view = ZoomPanView(
            self.scene,
            pan_buttons=(Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton),
            min_zoom=0.02,
        )
        self.map_item: QGraphicsPixmapItem | None = None
        self.overlay_item: QGraphicsPixmapItem | None = None
        self.category_item: QGraphicsPixmapItem | None = None
        self.view.clicked.connect(self._on_clicked)
        self.view.painted.connect(lambda kind, pos, mods: self.map_painted.emit(kind, pos.x(), pos.y(), mods))
        self.bounds_item: QGraphicsPixmapItem | None = None
        self._line_items: list = []
        self.layers: dict[str, QPixmap] = {}
        self.mode = "provinces"

        # Which map to show: a dropdown floating over the top-left of the map.
        self.layer_box = LayerDropdown(self.view, modes)
        self.layer_box.set_items(modes, mode_tips if mode_tips is not None else MODE_TIPS)
        self.layer_box.set_available(())
        self.layer_box.changed.connect(self.set_mode)
        # Legend for the terrain views, floating over the bottom-left of the map.
        self.legend_box = ViewportOverlay(self.view, "bottom-left")
        self.legend_label = QLabel()
        self.legend_label.setTextFormat(Qt.TextFormat.RichText)
        self.legend_box.add_widget(self.legend_label)
        self.legend_box.hide()
        bar = QHBoxLayout()
        bar.setContentsMargins(6, 6, 6, 0)
        bar.setSpacing(0)

        # Overlay layers, on top of any view.
        self._model = None
        self._extra_items: dict[str, QGraphicsPixmapItem] = {}
        self.rivers_check = QCheckBox("Rivers")
        self.rivers_check.setToolTip("Show the rivers from rivers.bmp on top of the map, in their river colours\n"
                                     "(green = source, red = flow in, yellow = flow out, blues = river width).")
        self.rivers_check.setEnabled(False)
        self.rivers_check.toggled.connect(self._update_extra_layers)
        bar.addWidget(self.rivers_check)
        bar.addSpacing(10)
        self.rails_check = QCheckBox("Railways")
        self.rails_check.setToolTip(
            "Show railways.txt (lines through province centres; thicker = higher level)\n"
            "and supply_nodes.txt (yellow dots) on top of the map. On an edited map they are shown the way\n"
            "Export will write them: moved to the new provinces and re-routed where provinces changed.")
        self.rails_check.setEnabled(False)
        self.rails_check.toggled.connect(self._update_rails)
        bar.addWidget(self.rails_check)
        bar.addSpacing(14)
        self.original_provider = lambda: None  # the map as loaded (set by the main window)
        self._rail_items: list = []
        self._rail_build = 0
        self._rails_shown_for = None
        self._rails_ready.connect(self._on_rails_ready)
        # Terrain rebuild: built on demand in a worker thread, for one model at a time.
        self._rebuild_build = 0
        self._rebuild_for = None       # the model the shown rebuild was made from
        self._rebuild_pending = None   # the model being built now
        self._rebuild_wanted = False   # switch to it when it's ready
        self._rebuild_pix: QPixmap | None = None
        self._rebuild_ready.connect(self._on_rebuild_ready)
        self._rebuild_progress.connect(self._on_rebuild_progress)
        self.validate_button = QPushButton("Validate strategic regions")
        self.validate_button.setToolTip("Find states whose provinces are spread over several strategic regions,\n"
                                        "provinces in no region and provinces listed in two, and fix them.")
        self.validate_button.setEnabled(False)
        self.validate_button.clicked.connect(self.validate_regions)
        bar.addWidget(self.validate_button)
        bar.addSpacing(6)
        self.coastal_button = QPushButton("Validate coastal flags")
        self.coastal_button.setToolTip("Find land provinces whose coastal flag in definition.csv disagrees with\n"
                                       "the map (HoI4: \"Bitmap and province definition disagree...\"), and fix them.")
        self.coastal_button.setEnabled(False)
        self.coastal_button.clicked.connect(self.validate_coastal)
        bar.addWidget(self.coastal_button)
        bar.addSpacing(14)

        # States view only.
        self.country_check = QCheckBox("Country colours")
        self.country_check.setToolTip("Colour each state in its owner's colour, with an outline around every state (display only).")
        self.category_check = QCheckBox("Category outline")
        self.category_check.setToolTip(
            "Outline every state in the colour of its state category (wasteland, rural, town, city...).\n"
            "Colours come from common/state_category if they define one."
        )
        for check in (self.country_check, self.category_check):
            check.toggled.connect(self._state_options_changed)
            bar.addWidget(check)
            bar.addSpacing(10)
        self.bar = bar
        self._bar_insert_at = bar.count()  # add_bar_widget() puts widgets here, before the stretch
        bar.addStretch()

        self.rebuild_status = QLabel()
        self.rebuild_status.setObjectName("Dim")
        bar.addWidget(self.rebuild_status)
        bar.addSpacing(8)
        self.smooth_status = QLabel()
        self.smooth_status.setObjectName("Dim")
        bar.addWidget(self.smooth_status)
        bar.addSpacing(8)
        self.smooth_check = QCheckBox("Smooth borders")
        self.smooth_check.setToolTip(SMOOTH_TIP)
        self.smooth_check.toggled.connect(self._smooth_toggled)
        bar.addWidget(self.smooth_check)

        # Smooth borders: labels per tile (kept while the map doesn't change there), items per tile.
        self._index = None
        self._lookups: dict | None = None
        self._scale = 2
        self._tile_labels: dict[tuple, np.ndarray] = {}
        self._tile_items: dict[tuple, QGraphicsPixmapItem] = {}
        self._dirty: set[tuple] = set()
        self._all_tiles: list[tuple] = []
        self._results: queue.Queue = queue.Queue()
        self._gen = 0
        self._poll = QTimer(self)
        self._poll.setInterval(40)
        self._poll.timeout.connect(self._poll_tiles)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.addLayout(bar)
        layout.addWidget(self.view)
        self.empty = self._build_empty_state()
        layout.addWidget(self.empty, 1)
        self.view.hide()  # until a map is loaded
        self._update_state_options()

    def _build_empty_state(self) -> QWidget:
        """Shown instead of the map until one is loaded: buttons to open a map or a project."""
        box = QWidget()
        title = QLabel("No map loaded")
        title.setObjectName("PanelTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        text = QLabel("Open a mod's map/provinces.bmp to start editing, or open a saved project.\n"
                      "The mod's states, strategic regions and other map files are found next to it.")
        text.setObjectName("Dim")
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        open_map = QPushButton("Open provinces.bmp...")
        open_map.setObjectName("Primary")
        open_map.setToolTip("Same as File > Open provinces.bmp... (Ctrl+O).")
        open_map.clicked.connect(self.open_map_requested)
        open_project = QPushButton("Open project...")
        open_project.setToolTip("Same as File > Open project... (Ctrl+Shift+O): a map with your saved edits and node graph.")
        open_project.clicked.connect(self.open_project_requested)
        for b in (open_map, open_project):
            b.setMinimumWidth(170)
            b.setStyleSheet("padding: 6px 16px;")
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(open_map)
        buttons.addSpacing(8)
        buttons.addWidget(open_project)
        buttons.addStretch()
        col = QVBoxLayout(box)
        col.addStretch()
        col.addWidget(title)
        col.addSpacing(4)
        col.addWidget(text)
        col.addSpacing(14)
        col.addLayout(buttons)
        col.addStretch()
        return box

    def set_layers(self, layers: dict[str, QImage], keep_view: bool = False) -> None:
        """Show a map. `layers` maps a layer name to its image. keep_view keeps zoom/position (after an edit)."""
        self.layers = {k: QPixmap.fromImage(img) for k, img in layers.items()}
        if self._rebuild_pix is not None and self._rebuild_pix.size() == next(iter(self.layers.values())).size():
            self.layers["terrain_rebuild"] = self._rebuild_pix  # until it's rebuilt for the new map
        self.layer_box.set_available(self._available())
        self.validate_button.setEnabled("regions" in self.layers)
        self.coastal_button.setEnabled("coastal" in self.layers)
        first = self.layers.get("provinces") or next(iter(self.layers.values()))
        first_map = self.view.isHidden()
        self.empty.hide()
        self.view.show()
        self.scene.clear()
        self.overlay_item = None
        self.category_item = None
        self._extra_items = {}
        self._rail_items = []  # (deleted by scene.clear; rebuilt for the new model)
        self._rails_shown_for = None
        self._tile_items = {}
        self._dirty = set(self._tile_labels)
        self.map_item = self.scene.addPixmap(first)
        # Nearest-neighbour scaling so province borders stay crisp when zoomed in.
        self.map_item.setTransformationMode(Qt.TransformationMode.FastTransformation)
        w, h = first.width(), first.height()
        margin = max(w, h) * 0.25
        self.scene.setSceneRect(QRectF(-margin, -margin, w + 2 * margin, h + 2 * margin))
        if not keep_view:
            self.view.fit_scene()
            if first_map:  # the view only gets its real size once the layout has run
                QTimer.singleShot(0, self.view.fit_scene)
        self.set_mode(self.mode if self.mode in self.layers else "provinces")
        self._update_extra_layers()
        self._update_rails()

    def add_bar_widget(self, widget: QWidget, spacing: int = 10) -> None:
        """Add a widget (e.g. an overlay checkbox) to the bar above the map, before the stretch."""
        self.bar.insertWidget(self._bar_insert_at, widget)
        self.bar.insertSpacing(self._bar_insert_at + 1, spacing)
        self._bar_insert_at += 2

    def update_layers(self, images: dict) -> None:
        """Replace some layers (key -> QImage, or None to remove it) without resetting the view,
        the overlays or the smoothing (used after small edits in the Tools tab)."""
        for key, img in images.items():
            if img is None:
                self.layers.pop(key, None)
            else:
                self.layers[key] = QPixmap.fromImage(img)
        self.layer_box.set_available(self._available())
        if self.map_item is not None and self._layer_key() in self.layers:
            self.map_item.setPixmap(self.layers[self._layer_key()])
        elif self.map_item is not None and "provinces" in self.layers:
            self.set_mode("provinces")

    def swap_model(self, model, terrain_changed: bool = False) -> None:
        """A new model with the same provinces (an edit that didn't change provinces.bmp): keep
        the view, overlays and smoothed tiles, only take the new colour lookups and legends."""
        self._model = model
        if model is not None and model.lookups:
            self._lookups = model.lookups
        if terrain_changed and self._rebuild_pix is not None:
            if self.mode == "terrain_rebuild":
                self._rebuild_wanted = True
                self._start_rebuild()
            else:
                self._drop_rebuild()
        if self.category_item is not None:
            self.scene.removeItem(self.category_item)
            self.category_item = None
        self._update_category_overlay()
        self._update_legend()
        self._recolor_all()

    def _layer_key(self) -> str:
        if self.mode == "states" and self.country_check.isChecked() and "states_country" in self.layers:
            return "states_country"
        return self.mode

    def _available(self) -> list[str]:
        keys = list(self.layers)
        if self._model is not None and "terrain_rebuild" not in keys:
            from ...core.terrain_rebuild import why_unavailable
            if not why_unavailable(self._model):
                keys.append("terrain_rebuild")
        return keys

    def set_mode(self, mode: str) -> None:
        if mode == "terrain_rebuild" and self._model is not None and self._rebuild_for is not self._model:
            self._rebuild_wanted = True
            self._start_rebuild()
            if mode not in self.layers:
                self.layer_box.set_current(self.mode)  # stay on the current view until it's ready
                return
        elif mode != "terrain_rebuild" and mode in self.layers:
            self._rebuild_wanted = False
        if mode not in self.layers or self.map_item is None:
            return
        self.mode = mode
        self.map_item.setPixmap(self.layers[self._layer_key()])  # keeps the current zoom and position
        self.layer_box.set_current(mode)
        self._update_state_options()
        self._update_legend()
        self._recolor_all()
        self.mode_changed.emit(mode)

    def _update_legend(self) -> None:
        legend = (getattr(self._model, "legends", None) or {}).get(self.mode) if self._model is not None else None
        if not legend:
            self.legend_box.hide()
            return
        total = sum(px for _, _, px in legend) or 1
        rows = []
        for label, rgb, px in legend:
            swatch = (f'<td bgcolor="#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}" width="14">&nbsp;</td>' if rgb
                      else '<td width="14"></td>')
            share = f"{100 * px / total:.1f}%" if px else ""
            rows.append(f'<tr>{swatch}<td>&nbsp;{label}</td><td align="right">&nbsp;&nbsp;{share}</td></tr>')
        self.legend_label.setText('<table cellspacing="2" cellpadding="0">' + "".join(rows) + "</table>")
        self.legend_box.show()
        self.legend_box._place()

    def frame(self, rect: QRectF | None = None) -> None:
        """Zoom to fit `rect` (map pixels), or the whole map when it's None."""
        if self.map_item is None:
            return
        self.view.frame_rect(rect if rect is not None else self.map_item.sceneBoundingRect(),
                             margin=0.1 if rect is not None else 0.02)

    def _on_clicked(self, pos) -> None:
        if self.map_item is not None:
            self.map_clicked.emit(int(pos.x() // 1), int(pos.y() // 1))

    def set_overlay(self, image: QImage | None, x: int = 0, y: int = 0) -> None:
        """Show a selection highlight image at pixel offset (x, y); None clears it."""
        if self.overlay_item is not None:
            self.scene.removeItem(self.overlay_item)
            self.overlay_item = None
        if image is None:
            return
        self.overlay_item = self.scene.addPixmap(QPixmap.fromImage(image))
        self.overlay_item.setTransformationMode(Qt.TransformationMode.FastTransformation)
        self.overlay_item.setPos(x, y)
        self.overlay_item.setZValue(1)

    # ---- Rivers overlay layer ----------------------------------------

    def set_layer_sources(self, model) -> None:
        """The loaded map, for the Rivers layer (rebuilt when it's next shown)."""
        self._model = model
        self._update_legend()
        self.layer_box.set_available(self._available())
        if model is None:
            self._drop_rebuild()
        elif self._rebuild_for is not model and self._rebuild_pix is not None:
            if self.mode == "terrain_rebuild":
                self._rebuild_wanted = True
                self._start_rebuild()  # an edit: show the old one until the new one is ready
            else:
                self._drop_rebuild()
        for item in self._extra_items.values():
            if item.scene() is self.scene:
                self.scene.removeItem(item)
        self._extra_items = {}
        self.rivers_check.setEnabled(model is not None)
        self._update_extra_layers()
        self.rails_check.setEnabled(model is not None)
        self._clear_rails()
        self._update_rails()

    # ---- Terrain rebuild (textured map, built in the background) -------------

    def _drop_rebuild(self) -> None:
        self._rebuild_pix, self._rebuild_for = None, None
        self.layers.pop("terrain_rebuild", None)
        if self.mode == "terrain_rebuild" and self.map_item is not None and "provinces" in self.layers:
            self.set_mode("provinces")
        self.layer_box.set_available(self._available())

    def _start_rebuild(self) -> None:
        model = self._model
        if model is None or self._rebuild_pending is model:
            return
        self._rebuild_build += 1
        build = self._rebuild_build
        self._rebuild_pending = model
        self.rebuild_status.setText("Building terrain rebuild... 0%")

        def work() -> None:
            try:
                from ...core.terrain_rebuild import build_rebuild
                result = build_rebuild(model, lambda f: self._rebuild_progress.emit(build, f))
            except Exception as exc:  # noqa: BLE001 - a display layer must never take the program down
                result = exc
            self._rebuild_ready.emit(build, model, result)

        threading.Thread(target=work, daemon=True).start()

    def _on_rebuild_progress(self, build: int, fraction: float) -> None:
        if build == self._rebuild_build:
            self.rebuild_status.setText(f"Building terrain rebuild... {int(100 * fraction)}%")

    def _on_rebuild_ready(self, build: int, model, result) -> None:
        if build != self._rebuild_build:
            return  # a newer build was started meanwhile
        self._rebuild_pending = None
        self.rebuild_status.setText("")
        if isinstance(result, Exception):
            self.layer_note.emit(f"Terrain rebuild couldn't be built: {result}", True)
            return
        if model is not self._model:
            return
        rgb, notes = result
        self._rebuild_pix = QPixmap.fromImage(rgb_to_qimage(rgb))
        self._rebuild_for = model
        try:
            model.layers["terrain_rebuild"] = rgb  # for the selection preview
        except (AttributeError, TypeError):
            pass
        self.layers["terrain_rebuild"] = self._rebuild_pix
        self.layer_box.set_available(self._available())
        if notes:
            self.layer_note.emit("Terrain rebuild: " + "; ".join(notes) + ".", False)
        if self.mode == "terrain_rebuild":
            self.map_item.setPixmap(self._rebuild_pix)
        elif self._rebuild_wanted:
            self.set_mode("terrain_rebuild")

    # ---- Railways / supply hubs overlay -------------------------------------

    def _clear_rails(self) -> None:
        for item in self._rail_items:
            if item.scene() is self.scene:
                self.scene.removeItem(item)
        self._rail_items = []
        self._rails_shown_for = None

    def _update_rails(self) -> None:
        model = self._model
        want = self.rails_check.isChecked() and model is not None
        for item in self._rail_items:
            item.setVisible(want)
        if not want or self._rails_shown_for is model:
            return
        self._rail_build += 1
        build, orig = self._rail_build, self.original_provider()
        if orig is not None and orig.index.inverse.shape != model.index.inverse.shape:
            orig = None
        self.layer_note.emit("Railways layer: building (moving railways onto the edited provinces)...", False)

        def work() -> None:
            try:
                from ...core.railways import network_overlay
                result = network_overlay(model, orig)
            except Exception as exc:  # noqa: BLE001 - a display layer must never take the program down
                result = exc
            self._rails_ready.emit(build, result)

        threading.Thread(target=work, daemon=True).start()

    def _on_rails_ready(self, build: int, result) -> None:
        if build != self._rail_build:
            return  # a newer map came in meanwhile
        if isinstance(result, Exception):
            self.layer_note.emit(f"Railways layer couldn't be shown: {result}", True)
            return
        from PyQt6.QtGui import QPainterPath
        from PyQt6.QtWidgets import QGraphicsEllipseItem, QGraphicsItem
        self._clear_rails()
        width = self._model.index.inverse.shape[1] if self._model is not None else 0
        by_level: dict[int, QPainterPath] = {}
        for level, pts in result.railways:
            path = by_level.setdefault(max(1, min(level, 5)), QPainterPath())
            path.moveTo(pts[0][0] + 0.5, pts[0][1] + 0.5)
            for (ax, _), (bx, by) in zip(pts, pts[1:]):
                if abs(ax - bx) > width / 2:  # across the east-west seam: don't draw over the whole map
                    path.moveTo(bx + 0.5, by + 0.5)
                else:
                    path.lineTo(bx + 0.5, by + 0.5)
        for level, path in sorted(by_level.items()):
            for colour, extra in ((QColor(255, 255, 255, 170), 2.0), (QColor(25, 25, 25), 0.0)):
                pen = QPen(colour, 1.4 + 0.7 * level + extra)
                pen.setCosmetic(True)  # same thickness at any zoom
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                item = self.scene.addPath(path, pen)
                item.setZValue(0.95)
                self._rail_items.append(item)
        for x, y in result.hubs:
            dot = QGraphicsEllipseItem(-3.5, -3.5, 7, 7)
            dot.setPos(x + 0.5, y + 0.5)
            dot.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)  # same size at any zoom
            dot.setBrush(QBrush(QColor(255, 210, 0)))
            dot.setPen(QPen(QColor(20, 20, 20), 1))
            dot.setZValue(0.96)
            self.scene.addItem(dot)
            self._rail_items.append(dot)
        self._rails_shown_for = self._model
        visible = self.rails_check.isChecked()
        for item in self._rail_items:
            item.setVisible(visible)
        note = f"Railways layer: {len(result.railways)} railway(s), {len(result.hubs)} supply hub(s)"
        self.layer_note.emit(note + (f" ({'; '.join(result.notes)})." if result.notes else "."), bool(result.notes))

    def _update_extra_layers(self) -> None:
        for key, check, z in (("rivers", self.rivers_check, 0.9),):
            want = check.isChecked() and self._model is not None and self.map_item is not None
            item = self._extra_items.get(key)
            if want and item is None:
                rgba = self._build_extra(key)
                if rgba is None:
                    check.blockSignals(True)
                    check.setChecked(False)
                    check.blockSignals(False)
                    continue
                item = self.scene.addPixmap(QPixmap.fromImage(rgba_to_qimage(rgba)))
                item.setTransformationMode(Qt.TransformationMode.FastTransformation)
                item.setZValue(z)  # above the map and smooth borders, below the selection overlay
                self._extra_items[key] = item
            if item is not None:
                item.setVisible(want)

    def _build_extra(self, key: str):
        model = self._model
        try:
            if key == "rivers":
                from ...core.rivers import river_overlay
                rgba, why = river_overlay(model)
                if rgba is None:
                    self.layer_note.emit(f"Rivers layer: {why}.", True)
                return rgba
            return None
        except Exception as exc:  # noqa: BLE001 - a display layer must never take the program down
            self.layer_note.emit(f"{key.capitalize()} layer couldn't be shown: {exc}", True)
            return None

    # ---- Painting bounds (Draw Bounds node) -------------------------------------

    def set_paint_mode(self, on: bool) -> None:
        """Draw Bounds: left clicks/drags draw lines instead of selecting."""
        self.view.paint_mode = on
        if on:
            self.view.viewport().setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.view.viewport().unsetCursor()
            self.set_bounds_overlay(None)
            self.set_bound_lines([])

    def set_bounds_overlay(self, image: QImage | None, scale: float = 1.0, x: float = 0.0, y: float = 0.0) -> None:
        """The bound regions (the rest of the map greyed out); None removes it."""
        if image is None:
            if self.bounds_item is not None:
                self.scene.removeItem(self.bounds_item)
                self.bounds_item = None
            return
        pix = QPixmap.fromImage(image)
        if self.bounds_item is None:
            self.bounds_item = self.scene.addPixmap(pix)
            self.bounds_item.setTransformationMode(Qt.TransformationMode.FastTransformation)
            self.bounds_item.setZValue(3)
        else:
            self.bounds_item.setPixmap(pix)
        self.bounds_item.setScale(scale)
        self.bounds_item.setPos(x, y)

    def set_bound_lines(self, lines: list, active: int | None = None) -> None:
        """Cut lines with a handle on each point (handles keep their size when zooming)."""
        from PyQt6.QtGui import QPainterPath
        from PyQt6.QtWidgets import QGraphicsItem
        for item in self._line_items:
            self.scene.removeItem(item)
        self._line_items = []
        for i, line in enumerate(lines):
            pts = line.get("points", [])
            if not pts:
                continue
            color = QColor(theme.HIGHLIGHT) if i == active else QColor(255, 255, 255)
            if len(pts) > 1:
                path = QPainterPath()
                path.moveTo(*pts[0])
                for x, y in pts[1:]:
                    path.lineTo(x, y)
                for width, col in ((5, QColor(0, 0, 0, 160)), (2, color)):
                    pen = QPen(col)
                    pen.setCosmetic(True)
                    pen.setWidth(width)
                    item = self.scene.addPath(path, pen)
                    item.setZValue(4)
                    self._line_items.append(item)
            step = max(1, len(pts) // 12)  # traced/freehand lines: don't draw hundreds of handles
            for j, (x, y) in enumerate(pts):
                if j % step and j != len(pts) - 1:
                    continue
                pen = QPen(QColor(0, 0, 0))
                pen.setCosmetic(True)
                dot = self.scene.addRect(-3, -3, 6, 6, pen, QBrush(color))
                dot.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
                dot.setPos(x, y)
                dot.setZValue(5)
                self._line_items.append(dot)

    # ---- States view options ---------------------------------------------------

    def _update_state_options(self) -> None:
        in_states = self.mode == "states" and self._lookups is not None
        for check in (self.country_check, self.category_check):
            check.setVisible(in_states)
        self._update_category_overlay()

    def _state_options_changed(self) -> None:
        if self.map_item is not None and self.mode in self.layers:
            self.map_item.setPixmap(self.layers[self._layer_key()])
        self._update_category_overlay()
        self._recolor_all()

    def _category_on(self) -> bool:
        return self.mode == "states" and self.category_check.isChecked() and self._lookups is not None

    def _update_category_overlay(self) -> None:
        """Pixel version of the category outline (the smooth tiles draw their own)."""
        want = self._category_on() and not self.smooth_check.isChecked()
        if not want:
            if self.category_item is not None:
                self.category_item.setVisible(False)
            return
        if self.category_item is None and self._index is not None and self.map_item is not None:
            rgba = category_outline(self._index, self._lookups["category"])
            self.category_item = self.scene.addPixmap(QPixmap.fromImage(rgba_to_qimage(rgba)))
            self.category_item.setTransformationMode(Qt.TransformationMode.FastTransformation)
            self.category_item.setZValue(0.8)
        if self.category_item is not None:
            self.category_item.setVisible(True)

    # ---- Smooth borders (display only, precomputed per tile) -------------------

    def set_source(self, index, lookups: dict | None) -> None:
        """The loaded map (ProvinceIndex + per-layer colour lookups) for smoothing and state options.
        Tiles whose pixels didn't change keep their smoothed result."""
        old = self._index
        self._index, self._lookups = (index, lookups) if index is not None and lookups else (None, None)
        if self.category_item is not None:
            self.scene.removeItem(self.category_item)
            self.category_item = None
        self._gen += 1  # stop any running computation
        if self._index is None:
            self._tile_labels.clear()
        else:
            h, w = self._index.inverse.shape
            scale = smooth_scale(w, h)
            self._all_tiles = tiles(w, h)
            if old is None or old.inverse.shape != self._index.inverse.shape or scale != self._scale:
                self._tile_labels.clear()
            else:
                self._keep_unchanged_tiles(old)
            self._scale = scale
        for item in self._tile_items.values():
            self.scene.removeItem(item)
        self._tile_items = {}
        self._dirty = set(self._tile_labels)
        self._update_state_options()
        if self.smooth_check.isChecked():
            self._start_smoothing()

    def _keep_unchanged_tiles(self, old) -> None:
        new = self._index
        m = RADIUS + 2
        for key in list(self._tile_labels):
            x, y, tw, th = key
            sl = np.s_[max(0, y - m): y + th + m, max(0, x - m): x + tw + m]
            if not np.array_equal(old.colors[old.inverse[sl]], new.colors[new.inverse[sl]]):
                del self._tile_labels[key]
                continue
            labels = remap_labels(self._tile_labels[key], old.colors, new.colors)
            if labels is None:
                del self._tile_labels[key]
            else:
                self._tile_labels[key] = labels

    def _smooth_toggled(self, on: bool) -> None:
        on_here = on and self._lookups is not None and self._layer_key() in self._lookups
        for item in self._tile_items.values():
            item.setVisible(on_here)
        self._update_category_overlay()
        if on:
            self._start_smoothing()
        else:
            self._gen += 1
            self._poll.stop()
            self.smooth_status.setText("")

    def _start_smoothing(self) -> None:
        if self._index is None:
            return
        self._gen += 1
        gen = self._gen
        todo = [t for t in self._all_tiles if t not in self._tile_labels]
        if todo:
            todo.sort(key=self._distance_to_view)  # visible tiles first
            inverse, scale, results = self._index.inverse, self._scale, self._results

            def work(part) -> None:
                for t in part:
                    if self._gen != gen:
                        return
                    results.put((gen, t, tile_labels(inverse, t, scale)))

            # A few threads: numpy releases the GIL for most of the work, so they run in parallel.
            n = max(1, min(4, (os.cpu_count() or 2) - 1))
            for i in range(n):
                threading.Thread(target=work, args=(todo[i::n],), daemon=True).start()
        self._poll.start()
        self._poll_tiles()

    def _recolor_all(self) -> None:
        if self._lookups is not None and self._layer_key() not in self._lookups:
            for item in self._tile_items.values():  # a per-pixel layer (terrain.bmp): no smoothed version
                item.setVisible(False)
        self._dirty = set(self._tile_labels)
        if self.smooth_check.isChecked() and self._tile_labels:
            self._poll.start()

    def _poll_tiles(self) -> None:
        start = time.perf_counter()
        while True:
            try:
                gen, key, labels = self._results.get_nowait()
            except queue.Empty:
                break
            if gen == self._gen:
                self._tile_labels[key] = labels
                self._dirty.add(key)
        if not self.smooth_check.isChecked() or self._lookups is None or self.map_item is None:
            return
        for key in sorted(self._dirty, key=self._distance_to_view):
            if time.perf_counter() - start > 0.03:
                break
            self._dirty.discard(key)
            self._draw_tile(key)
        done = sum(1 for t in self._all_tiles if t in self._tile_labels)
        total = len(self._all_tiles) or 1
        if done < total or self._dirty:
            self.smooth_status.setText(f"Smoothing borders... {100 * done // total}%")
        else:
            self.smooth_status.setText("")
            self._poll.stop()

    def _distance_to_view(self, t) -> float:
        c = self.view.mapToScene(self.view.viewport().rect().center())
        return (t[0] + t[2] / 2 - c.x()) ** 2 + (t[1] + t[3] / 2 - c.y()) ** 2

    def _draw_tile(self, key) -> None:
        layer = self._layer_key()
        if layer not in self._lookups:
            return
        colors, groups = self._lookups[layer]
        category = self._lookups["category"] if self._category_on() else None
        rgb = colorize(self._tile_labels[key], colors, groups, category, band_px=2 * self._scale)
        pixmap = QPixmap.fromImage(rgb_to_qimage(rgb))
        item = self._tile_items.get(key)
        if item is None:
            item = self.scene.addPixmap(pixmap)
            item.setZValue(0.5)  # above the pixel map, below the selection overlay
            item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
            item.setPos(key[0], key[1])
            item.setScale(1 / self._scale)
            self._tile_items[key] = item
        else:
            item.setPixmap(pixmap)
        item.setVisible(True)
