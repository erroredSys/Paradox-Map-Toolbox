"""The Generate tab's viewport: one map layer at a time (height, weather, terrain, colour, density,
provinces, states, countries, strategic regions), zoom/pan, a hover read-out and a legend."""
from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QEvent, QObject, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QCheckBox, QFrame, QGraphicsPixmapItem, QGraphicsScene, QHBoxLayout, QLabel, QPushButton,
    QVBoxLayout, QWidget,
)

from ..qt_numpy import rgb_to_qimage, rgba_to_qimage
from ..widgets.layer_dropdown import LayerDropdown, ViewportOverlay
from ..widgets.zoom_pan_view import ZoomPanView

LAYERS = (
    ("height", "Height"), ("temperature", "Temperature"), ("moisture", "Moisture"), ("terrain", "Terrain"),
    ("colour", "Colour"), ("density", "Density"), ("provinces", "Provinces"), ("states", "States"),
    ("countries", "Countries"), ("regions", "Strat. regions"),
)
LAYER_TIPS = {
    "height": "The heightmap as HoI4 sees it (grey), with the sea tinted blue.",
    "temperature": "Yearly mean temperature: blue is cold, red is hot.",
    "moisture": "How wet the land is: brown is dry, green is wet, blue is very wet.",
    "terrain": "Terrain type per pixel; provinces take the most common one.",
    "colour": "A satellite-style picture of the map.",
    "density": "Where provinces are packed tightly (bright) or spread out (dark).",
    "provinces": "provinces.bmp: every colour is one province.",
    "states": "States, with province borders inside.",
    "countries": "Countries, with state borders inside.",
    "regions": "Strategic regions (they carry the weather in HoI4).",
}


class _HoverFilter(QObject):
    def __init__(self, view: ZoomPanView, callback) -> None:
        super().__init__(view)
        self.view, self.callback = view, callback

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.Type.MouseMove:
            pos = self.view.mapToScene(event.position().toPoint())
            self.callback(pos.x(), pos.y())
        elif event.type() == QEvent.Type.Leave:
            self.callback(None, None)
        return False


class GenMapView(QFrame):
    layer_changed = pyqtSignal(str)
    clicked = pyqtSignal(int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Panel")
        self.scene = QGraphicsScene(self)
        self.view = ZoomPanView(self.scene, pan_buttons=(Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton),
                                min_zoom=0.02)
        self.view.setMouseTracking(True)
        self.view.viewport().setMouseTracking(True)
        self.view.viewport().installEventFilter(_HoverFilter(self.view, self._on_hover))
        self.view.clicked.connect(lambda p: self.clicked.emit(int(p.x()), int(p.y())))
        self.map_item: QGraphicsPixmapItem | None = None
        self.border_item: QGraphicsPixmapItem | None = None
        self.layers: dict[str, tuple[QPixmap, int]] = {}  # name -> (pixmap, grid step)
        self.current = "colour"
        self.map_size: tuple[int, int] | None = None
        self.probe = None  # callable(x, y) -> str for the hover read-out
        self._borders: QPixmap | None = None

        # Layer picker and view options float over the map instead of taking a toolbar row.
        self.layer_box = LayerDropdown(self.view, LAYERS)
        self.layer_box.set_items(LAYERS, LAYER_TIPS)
        self.layer_box.set_available(())
        self.layer_box.changed.connect(self.show_layer)
        options = ViewportOverlay(self.view, corner="top-right")
        self.borders_check = QCheckBox("Province borders")
        self.borders_check.setToolTip("Draw province borders on top of the height, weather, terrain, colour and density layers.")
        self.borders_check.setEnabled(False)
        self.borders_check.toggled.connect(self._update_borders)
        options.add_widget(self.borders_check)
        fit = QPushButton("Fit")
        fit.setToolTip("Zoom to show the whole map.")
        fit.setStyleSheet("padding: 3px 10px;")
        fit.clicked.connect(self.view.fit_scene)
        options.add_widget(fit)

        bottom = QHBoxLayout()
        bottom.setContentsMargins(8, 2, 8, 4)
        self.hover_label = QLabel(" ")
        self.hover_label.setObjectName("Dim")
        self.legend = QLabel("")
        self.legend.setObjectName("Dim")
        self.detail_label = QLabel("")
        self.detail_label.setObjectName("Dim")
        self.detail_label.setToolTip("Big maps are previewed coarse first and refined step by step.")
        bottom.addWidget(self.hover_label, 1)
        bottom.addWidget(self.legend)
        bottom.addSpacing(12)
        bottom.addWidget(self.detail_label)

        self.empty = QLabel("Nothing generated yet.\nPress Update preview or Generate map, or change a setting\n(with Auto-generate on, top left).")
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setObjectName("Dim")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 1, 1)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.empty, 1)
        layout.addLayout(bottom)
        self.view.hide()

    # ---- Layers -----------------------------------------------------------------------

    def set_map_size(self, width: int, height: int) -> None:
        """A new map size: forget all layers (they no longer line up)."""
        if self.map_size == (width, height):
            return
        self.map_size = (width, height)
        self.layers.clear()
        self._borders = None
        self.layer_box.set_available(())
        self.scene.clear()
        self.map_item = self.border_item = None

    def set_layer(self, name: str, rgb: np.ndarray, step: int = 1) -> None:
        self.layers[name] = (QPixmap.fromImage(rgb_to_qimage(rgb)), step)
        self.layer_box.set_available(self.layers)
        first = self.map_item is None
        if first:
            self.view.show()
            self.empty.hide()
            w, h = self.map_size or (rgb.shape[1] * step, rgb.shape[0] * step)
            margin = max(w, h) * 0.15
            self.map_item = self.scene.addPixmap(self.layers[name][0])
            self.map_item.setTransformationMode(Qt.TransformationMode.FastTransformation)
            self.scene.setSceneRect(QRectF(-margin, -margin, w + 2 * margin, h + 2 * margin))
        if name == self.current or first:
            self.show_layer(name if first and self.current not in self.layers else self.current)
        if first:
            QTimer.singleShot(0, self.view.fit_scene)  # once the view has its real size

    def remove_layers(self, names) -> None:
        for name in names:
            self.layers.pop(name, None)
        self.layer_box.set_available(self.layers)
        if self.current not in self.layers and self.layers:
            self.show_layer(next(k for k, _ in LAYERS if k in self.layers))

    def show_layer(self, name: str) -> None:
        self.layer_box.set_current(name)
        if name not in self.layers:
            self.current = name  # shown as soon as it exists
            return
        self.current = name
        pix, step = self.layers[name]
        if self.map_item is not None:
            self.map_item.setPixmap(pix)
            self.map_item.setScale(step)
            # Coarse (progressive) previews are smoothed; full detail stays crisp pixels.
            self.map_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation if step > 2
                                                else Qt.TransformationMode.FastTransformation)
        self._update_borders()
        self.legend.setText(_LEGENDS.get(name, ""))
        self.layer_changed.emit(name)

    def set_borders(self, labels: np.ndarray | None) -> None:
        """Province labels for the border overlay (None removes it)."""
        self.borders_check.setEnabled(labels is not None)
        if labels is None:
            self._borders = None
        else:
            b = np.zeros(labels.shape, dtype=bool)
            b[:, 1:] |= labels[:, 1:] != labels[:, :-1]
            b[1:, :] |= labels[1:, :] != labels[:-1, :]
            rgba = np.zeros(labels.shape + (4,), dtype=np.uint8)
            rgba[b] = (20, 20, 20, 150)
            self._borders = QPixmap.fromImage(rgba_to_qimage(rgba))
        self._update_borders()

    def _update_borders(self) -> None:
        show = (self.borders_check.isChecked() and self._borders is not None
                and self.current not in ("provinces", "states", "countries", "regions"))
        if self.border_item is not None and self.border_item.scene() is self.scene:
            self.scene.removeItem(self.border_item)
        self.border_item = None
        if show:
            self.border_item = self.scene.addPixmap(self._borders)
            self.border_item.setTransformationMode(Qt.TransformationMode.FastTransformation)
            self.border_item.setZValue(1)

    def _on_hover(self, x, y) -> None:
        if x is None or self.map_size is None or self.probe is None:
            self.hover_label.setText(" ")
            return
        w, h = self.map_size
        if not (0 <= x < w and 0 <= y < h):
            self.hover_label.setText(" ")
            return
        self.hover_label.setText(self.probe(int(x), int(y)))


def _swatches(items) -> str:
    return "&nbsp;&nbsp;".join(
        f'<span style="color:rgb{c}">&#9632;</span> {name}' for name, c in items)


from ...core.generate.fields import TERRAIN_DISPLAY  # noqa: E402

_LEGENDS = {
    "terrain": _swatches([(k, TERRAIN_DISPLAY[k]) for k in ("plains", "forest", "hills", "mountain", "desert",
                                                            "marsh", "jungle", "lakes")]),
    "temperature": _swatches([("-30 C", (40, 20, 120)), ("0 C", (200, 230, 255)), ("15 C", (180, 205, 100)),
                              ("30 C", (220, 60, 40))]),
    "moisture": _swatches([("dry", (150, 100, 50)), ("", (220, 200, 120)), ("", (110, 180, 90)), ("wet", (30, 90, 160))]),
    "density": _swatches([("sparse", (90, 20, 110)), ("", (200, 50, 80)), ("", (250, 140, 40)), ("dense", (252, 250, 180))]),
}
