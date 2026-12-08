"""Properties: what's selected, the action mode and its options, a preview and the action button."""
from __future__ import annotations

from PyQt6.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy,
    QGraphicsPixmapItem, QGraphicsScene, QSlider, QTabWidget, QVBoxLayout, QWidget,
)

from ...core.map_data import State
from ...core.references import KINDS, WHERE
from ..widgets.fine_controls import FineSlider
from ..widgets.zoom_pan_view import ZoomPanView
from ...core.map_model import split_building, split_shares
from .. import theme

MODE_REGEN_STATE = "Regenerate in State"
MODE_SPLIT_STATE = "Split State"
MODE_REGEN_COUNTRY = "Regenerate in Country"
MODE_SPLIT_GRAPH = "Split States by Node Graph"
REGEN_MODES = (MODE_REGEN_STATE, MODE_REGEN_COUNTRY)
GRAPH_MODES = (MODE_REGEN_STATE, MODE_REGEN_COUNTRY, MODE_SPLIT_GRAPH)  # these cook the node graph
MODES_BY_KIND = {
    "state": [MODE_REGEN_STATE, MODE_SPLIT_STATE],
    "country": [MODE_REGEN_COUNTRY, MODE_SPLIT_STATE],
    "states": [MODE_REGEN_STATE, MODE_SPLIT_STATE],
    "countries": [MODE_REGEN_COUNTRY, MODE_SPLIT_STATE],
}
MODE_TIPS = {
    MODE_REGEN_STATE: "Regenerate the provinces inside the selection with the node graph.",
    MODE_REGEN_COUNTRY: "Regenerate the provinces inside the selection with the node graph.",
    MODE_SPLIT_STATE: "Split each selected state (or every state of the country) into N new states,\n"
                      "with the share of manpower and buildings each one gets set by the sliders.",
    MODE_SPLIT_GRAPH: "Split the selected states along the Cell IDs of the graph's State Split Output.",
}
BUTTON_TEXT = {MODE_REGEN_STATE: "Regenerate", MODE_SPLIT_STATE: "Split", MODE_REGEN_COUNTRY: "Regenerate",
               MODE_SPLIT_GRAPH: "Split States"}
MAX_SPLIT = 10


class PreviewView(ZoomPanView):
    """The preview image in a zoomable view. Only while Alt is held: wheel zooms, any mouse
    button drags to pan, double-click fits it again. Without Alt the wheel scrolls the panel.
    Pixels stay crisp at any zoom."""
    PLACEHOLDER = "Select something on the map"
    MIN_H, MAX_H = 160, 280

    def __init__(self) -> None:
        self._scene = QGraphicsScene()
        super().__init__(
            self._scene,
            pan_buttons=(Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton),
            min_zoom=0.005,
            max_zoom=64.0,
        )
        self._scene.setParent(self)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(self.MIN_H)
        self.setStyleSheet(f"background:{theme.INPUT}; border:1px solid {theme.BORDER};")
        self.setToolTip("Hold Alt to zoom and pan the preview:\n"
                        "Alt + wheel: zoom · Alt + drag: pan · Alt + double-click or F: fit the selection.\n"
                        "Without Alt the wheel scrolls the panel as usual.")
        self._item: QGraphicsPixmapItem | None = None
        self._fitted = True  # follow the widget's size until the user zooms or pans
        self._text = self.PLACEHOLDER
        # Loading animation while the preview cooks in the background.
        self._busy = False
        self._busy_text = ""
        self._angle = 0
        self._spin = QTimer(self)
        self._spin.setInterval(30)
        self._spin.timeout.connect(self._tick)

    def set_busy(self, busy: bool, text: str = "") -> None:
        self._busy, self._busy_text = busy, text
        if self._item is None:
            self._text = "" if busy else self.PLACEHOLDER
        if busy and not self._spin.isActive():
            self._spin.start()
        elif not busy:
            self._spin.stop()
        self.viewport().update()

    def _tick(self) -> None:
        self._angle = (self._angle + 12) % 360
        self.viewport().update()

    def set_image(self, image: QImage | None) -> None:
        """Show a new image. A same-sized image (a live update of the same selection) keeps the
        zoom and position the user picked; anything else is fitted."""
        old = self._item.pixmap().size() if self._item is not None else None
        if image is None:
            self._scene.clear()
            self._item = None
            self._text = self.PLACEHOLDER
            self._fitted = True
            self.setFixedHeight(self.MIN_H)
            self.viewport().update()
            return
        pixmap = QPixmap.fromImage(image)
        self._text = ""
        if self._item is None:
            self._item = self._scene.addPixmap(pixmap)
            self._item.setTransformationMode(Qt.TransformationMode.FastTransformation)
        else:
            self._item.setPixmap(pixmap)
        w, h = pixmap.width(), pixmap.height()
        margin = max(w, h) * 0.5  # room to pan an edge into the middle
        self._scene.setSceneRect(QRectF(-margin, -margin, w + 2 * margin, h + 2 * margin))
        self._update_height()
        if old != pixmap.size() or self._fitted:
            self.fit()

    def fit_next(self) -> None:
        """Fit the next image even if it has the same size (a new selection)."""
        self._fitted = True

    def fit(self) -> None:
        """Fit the whole preview (the selection) in view."""
        if self._item is None:
            return
        self.frame_rect(self._item.sceneBoundingRect(), margin=0.01)
        self._fitted = True

    def _update_height(self) -> None:
        if self._item is None:
            return
        pm = self._item.pixmap()
        if pm.width() <= 0:
            return
        want = round(max(self.width() - 4, 50) * pm.height() / pm.width()) + 4
        self.setFixedHeight(min(max(want, self.MIN_H), self.MAX_H))

    @staticmethod
    def _alt(event) -> bool:
        return bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)

    def wheelEvent(self, event) -> None:
        if not self._alt(event):
            event.ignore()  # plain scrolling goes to the properties panel
            return
        # Qt turns Alt + wheel into a horizontal scroll on some platforms, so read either axis.
        d = event.angleDelta()
        delta = d.y() or d.x()
        if delta:
            factor = 1.25 if delta > 0 else 0.8
            if self.min_zoom <= self.zoom() * factor <= self.max_zoom:
                self.scale(factor, factor)
                self.view_changed.emit()
            self._fitted = False
        event.accept()

    def mousePressEvent(self, event) -> None:
        if not self._alt(event):
            event.ignore()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._pan_start is not None:
            self._fitted = False
        super().mouseMoveEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if not self._alt(event):
            event.ignore()
            return
        self.fit()
        event.accept()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if event.oldSize().width() != event.size().width():
            self._update_height()
        if self._fitted:
            self.fit()

    HINT = "Hold Alt: wheel zoom · drag pan · double-click fit  |  F: frame selection"

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not self._text and not self._busy and self._item is None:
            return
        p = QPainter(self.viewport())
        rect = self.viewport().rect()
        if self._item is not None and not self._busy:
            # The controls, always visible along the bottom of the preview.
            font = p.font()
            font.setPointSizeF(max(font.pointSizeF() - 1, 7))
            p.setFont(font)
            text = p.fontMetrics().elidedText(self.HINT, Qt.TextElideMode.ElideRight, rect.width() - 12)
            h = p.fontMetrics().height() + 6
            p.fillRect(QRectF(0, rect.height() - h, rect.width(), h), QColor(0, 0, 0, 170))
            p.setPen(QColor(theme.TEXT))
            p.drawText(QRectF(6, rect.height() - h, rect.width() - 12, h),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
        if self._text and not self._busy:
            p.setPen(QColor(theme.TEXT_DIM))
            p.drawText(QRectF(rect), Qt.AlignmentFlag.AlignCenter, self._text)
        if self._busy:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.fillRect(rect, QColor(0, 0, 0, 140))  # dim the old preview
            r = 18
            c = rect.center()
            box = QRectF(c.x() - r, c.y() - r - 8, 2 * r, 2 * r)
            p.setPen(QPen(QColor(theme.BORDER), 4))
            p.drawEllipse(box)
            pen = QPen(QColor(theme.ACCENT_LINE), 4)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawArc(box, -self._angle * 16, 100 * 16)
            if self._busy_text:
                p.setPen(QColor(theme.TEXT))
                p.drawText(QRectF(0, box.bottom() + 6, rect.width(), 20), Qt.AlignmentFlag.AlignHCenter,
                           self._busy_text)
        p.end()


def share_table(heads: list[str], rows: list[tuple[str, list[int]]], corner: str = "New state") -> str:
    """HTML table: one column per new state, one row per amount (provinces, manpower, buildings...)."""
    head = "".join(f"<th align='right'>&nbsp;{h}</th>" for h in heads)
    body = "".join(
        f"<tr><td>{name}</td>" + "".join(f"<td align='right'>&nbsp;{v:,}</td>" for v in values) + "</tr>"
        for name, values in rows
    )
    return f"<table cellspacing='2'><tr><th align='left'>{corner}</th>{head}</tr>{body}</table>"


def building_label(name: str) -> str:
    return name.replace("_", " ").capitalize()


class SplitOptions(QWidget):
    """Number of new states, one share slider per new state, and the resulting manpower/buildings."""
    changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.state: State | None = None
        self.count = FineSlider(Qt.Orientation.Horizontal)
        self.count.setRange(2, MAX_SPLIT)
        self.count.setPageStep(1)
        self.count.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.count.setTickInterval(1)
        self.count_label = QLabel("2")
        self.count_label.setMinimumWidth(24)
        self.count_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.count.valueChanged.connect(lambda v: (self.count_label.setText(str(v)), self._rebuild_sliders()))
        self.note = QLabel()
        self.note.setObjectName("Dim")
        self.note.setWordWrap(True)

        self.slider_grid = QGridLayout()
        self.slider_grid.setColumnStretch(1, 1)
        self.sliders: list[QSlider] = []
        self.percent_labels: list[QLabel] = []

        self.result = QLabel()
        self.result.setTextFormat(Qt.TextFormat.RichText)
        self.result.setWordWrap(True)

        count_row = QHBoxLayout()
        count_row.addWidget(self.count)
        count_row.addWidget(self.count_label)
        form = QFormLayout()
        form.addRow("New states:", count_row)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(form)
        layout.addWidget(self.note)
        share_label = QLabel("Share of manpower and buildings:")
        layout.addWidget(share_label)
        layout.addLayout(self.slider_grid)
        layout.addWidget(self.result)
        self.province_counts: list[int] = []

    def set_province_counts(self, counts: list[int]) -> None:
        """Provinces per new state, from the split preview."""
        if counts != self.province_counts:
            self.province_counts = counts
            self._update_result()

    def set_states(self, states: list[State]) -> None:
        """Several states split with the same shares: the table shows their totals."""
        if len(states) == 1:
            self.set_state(states[0])
            return
        total = State(-1, "selected states", None, [p for s in states for p in s.provinces], states[0].file,
                      manpower=sum(s.manpower for s in states))
        for s in states:
            for name, v in s.buildings.items():
                total.buildings[name] = total.buildings.get(name, 0) + v
        self.set_state(total, min((len(s.provinces) for s in states), default=0), len(states))

    def set_state(self, state: State, provinces: int | None = None, n_states: int = 1) -> None:
        self.state = state
        self.n_states = n_states
        provinces = len(state.provinces) if provinces is None else provinces
        max_states = max(2, min(MAX_SPLIT, provinces))
        self.count.blockSignals(True)
        self.count.setRange(2, max_states)
        self.count.setValue(2)
        self.count.blockSignals(False)
        self.count_label.setText("2")
        can_split = provinces >= 2
        self.setEnabled(can_split)
        if not can_split:
            self.note.setText("This state has only one province, so it can't be split." if n_states == 1 else
                              "One of the selected states has only one province, so they can't be split.")
        else:
            self.note.setText(f"Each of the {n_states} selected states is split with these shares "
                              f"(so {n_states} x the number of new states in total); the table shows their totals."
                              if n_states > 1 else "")
        self.note.setVisible(bool(self.note.text()))
        self._rebuild_sliders()

    def weights(self) -> list[int]:
        return [s.value() for s in self.sliders]

    def _rebuild_sliders(self) -> None:
        while self.slider_grid.count():
            item = self.slider_grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.sliders, self.percent_labels = [], []
        for i in range(self.count.value()):
            slider = FineSlider(Qt.Orientation.Horizontal)
            slider.setRange(1, 100)
            slider.setValue(50)
            slider.valueChanged.connect(self._update_result)
            pct = QLabel()
            pct.setMinimumWidth(42)
            pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            self.slider_grid.addWidget(QLabel(f"State {i + 1}"), i, 0)
            self.slider_grid.addWidget(slider, i, 1)
            self.slider_grid.addWidget(pct, i, 2)
            self.sliders.append(slider)
            self.percent_labels.append(pct)
        self._update_result()

    def _update_result(self) -> None:
        weights = self.weights()
        total = sum(weights) or 1
        for label, w in zip(self.percent_labels, weights):
            label.setText(f"{100 * w / total:.0f}%")
        if self.state is None:
            return
        n = len(weights)
        rows = []
        if self.province_counts and len(self.province_counts) == n:
            rows.append(("Provinces", self.province_counts))
        rows.append(("Manpower", split_shares(self.state.manpower, weights)))
        rows += [(building_label(name), split_building(name, v, weights)) for name, v in sorted(self.state.buildings.items())]
        self.result.setText(
            share_table([str(i + 1) for i in range(n)], rows) +
            f"<span style='color:{theme.TEXT_DIM}'>Province buildings (naval bases, bunkers...) and victory points "
            "stay with their provinces; every new state keeps the infrastructure level.</span>"
        )
        self.changed.emit()


REFERENCE_WARNING = ("WARNING: This option will attempt to update all state references in every possible location "
                     "in the mod directory. This has a large chance of bricking your codebase. Only use if you know "
                     "what you're doing.")


class ReferenceOptions(QWidget):
    """Update all References: a checkbox, a big warning and a scrollable picker of what to update."""

    def __init__(self) -> None:
        super().__init__()
        self.enable = QCheckBox("Update all References")
        self.enable.setToolTip("On export, find the split states' references in the mod's scripts (focuses, events, "
                               "decisions, scripted effects/triggers, on_actions, ideas, country history...) and add the "
                               "new states there. The original state keeps its ID, so its references stay valid either way.")
        warning = QLabel(REFERENCE_WARNING)
        warning.setWordWrap(True)
        warning.setStyleSheet(f"color:{theme.ERROR}; font-weight:bold; font-size:13pt; border:2px solid {theme.ERROR}; "
                              "padding:6px;")
        self.note = QLabel("Applied to copies of the mod's files when you export (the export preview shows every "
                           "change); the mod folder itself is never changed.")
        self.note.setObjectName("Dim")
        self.note.setWordWrap(True)

        self.boxes: dict[str, QCheckBox] = {}
        inner = QWidget()
        inner.setObjectName("RefList")
        inner.setStyleSheet(f"QWidget#RefList {{ background: {theme.INPUT}; }}")
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(2)
        for title, items in (("What to update", {k: (v[0], v[1]) for k, v in KINDS.items()}),
                             ("Where", {k: (v[0], ", ".join(f + "/" for f in v[1])) for k, v in WHERE.items()})):
            head = QLabel(f"<b>{title}</b>")
            lay.addWidget(head)
            for key, (label, tip) in items.items():
                box = QCheckBox(label)
                box.setChecked(True)
                box.setToolTip(tip)
                lay.addWidget(box)
                self.boxes[key] = box
        lay.addStretch()
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(inner)
        self.scroll.setMinimumHeight(150)
        self.scroll.setMaximumHeight(190)

        all_btn, none_btn = QPushButton("All"), QPushButton("None")
        all_btn.clicked.connect(lambda: [b.setChecked(True) for b in self.boxes.values()])
        none_btn.clicked.connect(lambda: [b.setChecked(False) for b in self.boxes.values()])
        buttons = QHBoxLayout()
        buttons.addWidget(all_btn)
        buttons.addWidget(none_btn)
        buttons.addStretch()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.addWidget(self.enable)
        layout.addWidget(warning)
        layout.addWidget(self.note)
        layout.addLayout(buttons)
        layout.addWidget(self.scroll)
        self._buttons = (all_btn, none_btn)
        self.enable.toggled.connect(self._sync)
        self._sync()

    def _sync(self) -> None:
        on = self.enable.isChecked()
        self.scroll.setEnabled(on)
        for b in self._buttons:
            b.setEnabled(on)

    def options(self) -> list[str]:
        """The picked options (both kinds and places), or [] when the checkbox is off."""
        if not self.enable.isChecked():
            return []
        picked = [k for k, b in self.boxes.items() if b.isChecked()]
        has_kind = any(k in KINDS for k in picked)
        has_where = any(k in WHERE for k in picked)
        return picked if has_kind and has_where else []


class PropertiesPanel(QFrame):
    preset_changed = pyqtSignal(str)
    action_requested = pyqtSignal(dict)
    options_changed = pyqtSignal()  # mode, split count or shares changed -> refresh preview

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Panel")
        self.selection_kind: str | None = None
        self.selection_key = None
        self.state: State | None = None
        # Which outputs the node graph has: decides the modes (and so which preview is shown).
        self.graph_has_provinces = True
        self.graph_has_split = False

        self.title = QLabel()
        self.title.setObjectName("PanelTitle")
        self.info = QLabel()
        self.info.setObjectName("Dim")
        self.info.setWordWrap(True)

        self.mode_combo = QComboBox()
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        self.mode_combo.activated.connect(lambda i: self._pick_mode(self.mode_combo.itemText(i)))
        self._preferred_mode: str | None = None  # the mode last picked by hand, kept across selections
        self.preset_combo = QComboBox()
        self.preset_combo.activated.connect(lambda i: self.preset_changed.emit(self.preset_combo.itemText(i)))
        self.preset_label = QLabel("Preset:")

        self.split_options = SplitOptions()
        self.split_options.changed.connect(self.options_changed)
        self.reference_options = ReferenceOptions()

        # Split States by Node Graph: manpower / buildings of the new states (set after each preview cook).
        self.graph_split_result = QLabel()
        self.graph_split_result.setTextFormat(Qt.TextFormat.RichText)
        self.graph_split_result.setWordWrap(True)

        self.preview = PreviewView()
        self.preview_caption = QLabel()
        self.preview_caption.setObjectName("Dim")
        self.preview_caption.setWordWrap(True)
        self.action_button = QPushButton()
        self.action_button.setObjectName("Primary")
        self.action_button.clicked.connect(self._emit_action)
        # Shown above the button when the graph's output has no Bounds node (see set_bounds_missing).
        self.bounds_missing = {"province": False, "split": False}
        self.bounds_warning = QLabel()
        self.bounds_warning.setWordWrap(True)
        self.bounds_warning.setStyleSheet(f"color:{theme.WARN}; border:1px solid {theme.WARN}; border-radius:4px; "
                                          "padding:6px;")
        self.bounds_warning.hide()

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.addRow("Mode:", self.mode_combo)
        form.addRow(self.preset_label, self.preset_combo)

        content = QWidget()
        inner = QVBoxLayout(content)
        inner.addWidget(self.title)
        inner.addWidget(self.info)
        divider = QFrame()
        divider.setFrameShape(QFrame.Shape.HLine)
        divider.setStyleSheet(f"color:{theme.BORDER};")
        inner.addWidget(divider)
        inner.addLayout(form)
        inner.addWidget(self.split_options)
        inner.addWidget(QLabel("Preview:"))
        inner.addWidget(self.preview)
        inner.addWidget(self.preview_caption)
        inner.addWidget(self.graph_split_result)
        inner.addWidget(self.reference_options)
        inner.addSpacing(6)
        inner.addWidget(self.bounds_warning)
        inner.addWidget(self.action_button)
        inner.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        # Only this widget is transparent; a bare "background:" rule would also hit every child,
        # which is what made the action button invisible before.
        content.setObjectName("PropsContent")
        content.setStyleSheet("QWidget#PropsContent { background: transparent; }")

        self.tabs = QTabWidget()
        self.tabs.addTab(scroll, "Selection")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(self.tabs)

        self.show_nothing()

    # ---- Selection -----------------------------------------------------------

    def _modes_for(self, kind: str | None) -> list[str]:
        modes = list(MODES_BY_KIND.get(kind or "", []))
        if kind in ("state", "states", "country", "countries"):
            if self.graph_has_split:
                # A graph with a State Split Output previews states first; without a Province
                # Output it can't regenerate provinces at all.
                if not self.graph_has_provinces:
                    modes = [m for m in modes if m not in REGEN_MODES]
                modes.insert(0, MODE_SPLIT_GRAPH)
        return modes

    def set_bounds_missing(self, province: bool, split: bool) -> None:
        """Whether the Province Output / State Split Output has no Bounds node before it."""
        self.bounds_missing = {"province": province, "split": split}
        self._update_bounds_warning(self.mode_combo.currentText())

    def _update_bounds_warning(self, mode: str) -> None:
        what = ("Province" if mode in REGEN_MODES and self.bounds_missing["province"]
                else "State" if mode == MODE_SPLIT_GRAPH and self.bounds_missing["split"] else None)
        # A single state: the area's edge is its state border, so there's nothing to cross.
        if what is None or self.selection_kind in (None, "province", "state"):
            self.bounds_warning.hide()
            return
        self.bounds_warning.setText(
            f"{what} Generation will not respect the current state borders: cells are generated across them "
            f"and only cut apart at the end, which can leave slivers. Consider adding a \"Bounds\" node. "
            "If this is intentional, you can continue generating.")
        self.bounds_warning.show()

    def set_graph_outputs(self, has_provinces: bool, has_split: bool) -> None:
        """Called when the node graph changes. Adding a State Split Output switches to its mode."""
        if (has_provinces, has_split) == (self.graph_has_provinces, self.graph_has_split):
            return
        added_split = has_split and not self.graph_has_split
        self.graph_has_provinces, self.graph_has_split = has_provinces, has_split
        current = self.mode_combo.currentText()
        if added_split:
            self._preferred_mode = None  # a new State Split Output: show its mode first
        self._set_modes(self.selection_kind, keep=None if added_split else current)

    def _set_modes(self, kind: str | None, keep: str | None = None) -> None:
        modes = self._modes_for(kind)
        self.mode_combo.blockSignals(True)
        self.mode_combo.clear()
        self.mode_combo.addItems(modes)
        if keep in modes:
            self.mode_combo.setCurrentText(keep)
        self.mode_combo.blockSignals(False)
        self.mode_combo.setEnabled(bool(modes))
        for i in range(self.mode_combo.count()):
            self.mode_combo.setItemData(i, MODE_TIPS.get(self.mode_combo.itemText(i), ""), Qt.ItemDataRole.ToolTipRole)
        self._on_mode_changed(self.mode_combo.currentText())

    def _pick_mode(self, mode: str) -> None:
        """A mode picked by hand: kept when the selection changes."""
        self._preferred_mode = mode

    def show_nothing(self) -> None:
        self.selection_kind, self.selection_key, self.state = None, None, None
        self.title.setText("Nothing selected")
        self.info.setText("Click the map to select. Use the Layer dropdown on the map to pick provinces, states or countries.")
        self.preview.set_image(None)
        self._set_modes(None)

    def show_province(self, info: dict, state: State | None) -> None:
        self.selection_kind, self.selection_key, self.state = "province", info["id"], None
        self.title.setText(f"Selected - Province {info['id']}")
        where = f"State {state.id}, owned by {state.owner or 'nobody'}" if state else "Not in any state"
        self.info.setText(
            f"{info['type'].capitalize()}, {info['terrain']}{', coastal' if info['coastal'] else ''}, "
            f"continent {info['continent']}. {where}."
        )
        self._set_modes("province", keep=self._preferred_mode)

    def show_state(self, state: State) -> None:
        self.selection_kind, self.selection_key, self.state = "state", state.id, state
        self.title.setText(f"Selected - State {state.id}")
        factories = sum(v for k, v in state.buildings.items() if k in ("industrial_complex", "arms_factory", "dockyard"))
        self.info.setText(
            f"{state.name} · owner {state.owner or 'none'} · {len(state.provinces)} provinces · "
            f"manpower {state.manpower:,} · {state.category or 'no category'} · {factories} factories"
        )
        self.split_options.set_state(state)
        self._set_modes("state", keep=self._preferred_mode)

    def show_states(self, states: list[State]) -> None:
        """Several states, from a Selection node."""
        self.selection_kind, self.selection_key, self.state = "states", tuple(s.id for s in states), None
        self.title.setText(f"Selected - {len(states)} states")
        provinces = sum(len(s.provinces) for s in states)
        manpower = sum(s.manpower for s in states)
        self.info.setText(", ".join(f"{s.id} {s.name}" for s in states[:8]) + ("..." if len(states) > 8 else "")
                          + f" · {provinces} provinces · manpower {manpower:,}")
        self.split_options.set_states(states)
        self._set_modes("states", keep=self._preferred_mode)

    def show_countries(self, tags: list[str], states: list[State]) -> None:
        self.selection_kind, self.selection_key, self.state = "countries", tuple(tags), None
        self.title.setText(f"Selected - {len(tags)} countries")
        provinces = sum(len(s.provinces) for s in states)
        self.info.setText(f"{', '.join(tags)} · {len(states)} states · {provinces} provinces")
        self.split_options.set_states(states)
        self._set_modes("countries", keep=self._preferred_mode)

    def show_country(self, tag: str, states: list[State]) -> None:
        self.selection_kind, self.selection_key, self.state = "country", tag, None
        self.title.setText(f"Selected - Country {tag}")
        provinces = sum(len(s.provinces) for s in states)
        manpower = sum(s.manpower for s in states)
        self.info.setText(f"{len(states)} states · {provinces} provinces · manpower {manpower:,}")
        self.split_options.set_states(states)
        self._set_modes("country", keep=self._preferred_mode)

    def set_graph_split_result(self, html: str) -> None:
        """The table of what each new state gets in Split States by Node Graph ("" hides it)."""
        self.graph_split_result.setText(html)
        self.graph_split_result.setVisible(self.current_mode() == MODE_SPLIT_GRAPH and bool(html))

    def set_preview_busy(self, busy: bool, text: str = "") -> None:
        self.preview.set_busy(busy, text)

    def set_preview(self, image: QImage | None, caption: str = "") -> None:
        self.preview.set_busy(False)
        self.preview.set_image(image)
        self.preview_caption.setText(caption)
        self.preview_caption.setVisible(bool(caption))

    def add_node_tab(self, editor: QWidget) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(editor)
        self.tabs.addTab(scroll, "Node")

    def set_preset_list(self, names: list, current: str) -> None:
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItems(names)
        self.preset_combo.setCurrentText(current)
        self.preset_combo.blockSignals(False)

    def current_mode(self) -> str:
        return self.mode_combo.currentText()

    # ---- Mode / action -------------------------------------------------------

    def _on_mode_changed(self, mode: str) -> None:
        is_split = mode == MODE_SPLIT_STATE
        is_regen = mode in GRAPH_MODES  # the preset combo picks the graph
        self.split_options.setVisible(is_split)
        self.reference_options.setVisible(mode in (MODE_SPLIT_STATE, MODE_SPLIT_GRAPH))
        self.graph_split_result.setVisible(mode == MODE_SPLIT_GRAPH and bool(self.graph_split_result.text()))
        self.preset_label.setVisible(is_regen)
        self.preset_combo.setVisible(is_regen)
        self.action_button.setVisible(bool(mode))
        self.action_button.setText(BUTTON_TEXT.get(mode, "Generate"))
        self._update_bounds_warning(mode)
        self.action_button.setEnabled(not is_split or self.split_options.isEnabled())
        self.options_changed.emit()

    def _emit_action(self) -> None:
        mode = self.mode_combo.currentText()
        request = {"mode": mode, "kind": self.selection_kind, "key": self.selection_key}
        if mode == MODE_SPLIT_STATE:
            request["count"] = self.split_options.count.value()
            request["weights"] = self.split_options.weights()
        else:
            request["preset"] = self.preset_combo.currentText()
        if mode in (MODE_SPLIT_STATE, MODE_SPLIT_GRAPH):
            request["ref_update"] = self.reference_options.options()
        self.action_requested.emit(request)

    def set_preset(self, name: str) -> None:
        if self.preset_combo.currentText() != name:
            self.preset_combo.setCurrentText(name)
