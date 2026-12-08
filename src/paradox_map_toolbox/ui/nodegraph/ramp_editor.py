"""Gradient editor for the Ramp node: drag stops, click the bar to add, right-click or Delete to remove."""
from __future__ import annotations

import copy

import numpy as np
from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PyQt6.QtCore import QPointF
from PyQt6.QtWidgets import QColorDialog, QFormLayout, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from ...core.nodes.library import eval_ramp
from ..widgets.fine_controls import FineDoubleSpinBox
from .. import theme

BAR_H = 22
HANDLE = 7


class _RampBar(QWidget):
    changed = pyqtSignal()
    selection_changed = pyqtSignal(int)

    def __init__(self) -> None:
        super().__init__()
        self.stops: list[list[float]] = []
        self.constant = False
        self.selected = 0
        self._dragging = False
        self.setMinimumHeight(BAR_H + HANDLE * 2 + 4)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setToolTip("Drag stops to move them. Click the bar to add a stop. Right-click a stop or press Delete to remove it.")

    def _bar(self) -> QRectF:
        return QRectF(HANDLE, 2, self.width() - 2 * HANDLE, BAR_H)

    def _x(self, pos: float) -> float:
        bar = self._bar()
        return bar.left() + pos * bar.width()

    def _pos(self, x: float) -> float:
        bar = self._bar()
        return float(np.clip((x - bar.left()) / max(bar.width(), 1), 0, 1))

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        bar = self._bar()
        w = max(int(bar.width()), 1)
        vals = eval_ramp(np.linspace(0, 1, w), self.stops, self.constant)
        rgb = np.ascontiguousarray(np.repeat((np.clip(vals, 0, 1) * 255).astype(np.uint8)[None], 2, axis=0))
        img = QImage(rgb.data, w, 2, 3 * w, QImage.Format.Format_RGB888)
        painter.drawImage(bar, img)
        painter.setPen(QPen(QColor(theme.BORDER), 1))
        painter.drawRect(bar)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for i, stop in enumerate(self.stops):
            x = self._x(stop[0])
            y = bar.bottom() + 2
            tri = QPolygonF([QPointF(x, y), QPointF(x - HANDLE, y + HANDLE * 1.6), QPointF(x + HANDLE, y + HANDLE * 1.6)])
            painter.setBrush(QColor.fromRgbF(*[min(max(c, 0), 1) for c in stop[1:4]]))
            painter.setPen(QPen(QColor(theme.HIGHLIGHT) if i == self.selected else QColor(theme.TEXT_DIM), 2 if i == self.selected else 1))
            painter.drawPolygon(tri)

    def _hit(self, x: float) -> int | None:
        best, best_d = None, HANDLE + 3
        for i, stop in enumerate(self.stops):
            d = abs(self._x(stop[0]) - x)
            if d < best_d:
                best, best_d = i, d
        return best

    def mousePressEvent(self, event) -> None:
        x = event.position().x()
        hit = self._hit(x)
        if event.button() == Qt.MouseButton.RightButton:
            if hit is not None:
                self.remove(hit)
            return
        if hit is None:
            pos = self._pos(x)
            color = eval_ramp(np.array([pos]), self.stops, self.constant)[0].tolist()
            self.stops.append([pos] + color)
            hit = len(self.stops) - 1
            self.changed.emit()
        self.selected = hit
        self._dragging = True
        self.selection_changed.emit(hit)
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._dragging and 0 <= self.selected < len(self.stops):
            self.stops[self.selected][0] = self._pos(event.position().x())
            self.changed.emit()
            self.selection_changed.emit(self.selected)
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        self._dragging = False

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.remove(self.selected)
        else:
            super().keyPressEvent(event)

    def remove(self, index: int) -> None:
        if len(self.stops) <= 2 or not 0 <= index < len(self.stops):
            return
        del self.stops[index]
        self.selected = max(0, min(self.selected, len(self.stops) - 1))
        self.changed.emit()
        self.selection_changed.emit(self.selected)
        self.update()


class RampEditor(QWidget):
    """Param editor for kind "ramp". mode_getter() returns "Float" or "Color"."""

    def __init__(self, on_change, mode_getter, interp_getter) -> None:
        super().__init__()
        self.on_change, self.mode_getter, self.interp_getter = on_change, mode_getter, interp_getter
        self.bar = _RampBar()
        self.pos_box = FineDoubleSpinBox()
        self.pos_box.setRange(0, 1)
        self.pos_box.setDecimals(3)
        self.pos_box.setSingleStep(0.01)
        self.value_box = FineDoubleSpinBox()
        self.value_box.setRange(-10, 10)
        self.value_box.setDecimals(3)
        self.value_box.setSingleStep(0.05)
        self.color_btn = QPushButton("Pick colour...")
        self.form = QFormLayout()
        self.form.addRow("Stop position", self.pos_box)
        self.form.addRow("Stop value", self.value_box)
        self.form.addRow("Stop colour", self.color_btn)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.bar)
        layout.addLayout(self.form)

        self.bar.changed.connect(self._emit)
        self.bar.selection_changed.connect(self._show_stop)
        self.pos_box.valueChanged.connect(self._pos_edited)
        self.value_box.valueChanged.connect(self._value_edited)
        self.color_btn.clicked.connect(self._pick_color)

    def set_value(self, stops) -> None:
        self.bar.stops = copy.deepcopy(stops)
        self.bar.constant = self.interp_getter() == "Constant"
        self.bar.selected = min(self.bar.selected, len(self.bar.stops) - 1)
        is_color = self.mode_getter() == "Color"
        self.form.setRowVisible(1, not is_color)
        self.form.setRowVisible(2, is_color)
        self._show_stop(self.bar.selected)
        self.bar.update()

    def _show_stop(self, index: int) -> None:
        if not 0 <= index < len(self.bar.stops):
            return
        stop = self.bar.stops[index]
        for box, value in ((self.pos_box, stop[0]), (self.value_box, stop[1])):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)
        c = QColor.fromRgbF(*[min(max(v, 0), 1) for v in stop[1:4]])
        self.color_btn.setStyleSheet(f"background: {c.name()}; color: {'#000' if c.lightness() > 128 else '#fff'};")

    def _pos_edited(self, value: float) -> None:
        self.bar.stops[self.bar.selected][0] = value
        self.bar.update()
        self._emit()

    def _value_edited(self, value: float) -> None:
        self.bar.stops[self.bar.selected][1:4] = [value, value, value]
        self.bar.update()
        self._emit()

    def _pick_color(self) -> None:
        stop = self.bar.stops[self.bar.selected]
        start = QColor.fromRgbF(*[min(max(v, 0), 1) for v in stop[1:4]])
        color = QColorDialog.getColor(start, self, "Stop colour")
        if color.isValid():
            stop[1:4] = [color.redF(), color.greenF(), color.blueF()]
            self._show_stop(self.bar.selected)
            self.bar.update()
            self._emit()

    def _emit(self) -> None:
        self.on_change(copy.deepcopy(self.bar.stops))
