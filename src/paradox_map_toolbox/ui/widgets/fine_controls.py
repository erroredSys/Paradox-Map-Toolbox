"""Sliders and number boxes that move in smaller steps while Alt is held (like Houdini/Blender).

- FineSlider: dragging moves the value at 1/10 speed while Alt is held. Pressing or releasing
  Alt mid-drag re-anchors, so the handle never jumps. The mouse wheel moves 1 step with Alt,
  otherwise 1/50 of the range.
- FineDoubleSpinBox / FineSpinBox: arrow keys, the arrow buttons and the mouse wheel step 1/10
  as far while Alt is held. (Qt reports Alt+wheel as a horizontal wheel; that is handled here.)
"""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QMouseEvent, QWheelEvent
from PyQt6.QtWidgets import QApplication, QDoubleSpinBox, QSlider, QSpinBox, QStyle, QStyleOptionSlider

FINE = 0.1


def _alt_held() -> bool:
    return bool(QApplication.keyboardModifiers() & Qt.KeyboardModifier.AltModifier)


def _wheel_steps(event: QWheelEvent) -> float:
    d = event.angleDelta()
    delta = d.y() if d.y() else d.x()  # Alt turns the vertical wheel into a horizontal one
    return delta / 120.0


class FineSlider(QSlider):
    def __init__(self, orientation=Qt.Orientation.Horizontal, parent=None) -> None:
        super().__init__(orientation, parent)
        self._drag = None  # (anchor x, anchor value, alt held)

    def _groove(self) -> tuple[int, int]:
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        style = self.style()
        groove = style.subControlRect(QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderGroove, self)
        handle = style.subControlRect(QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderHandle, self)
        return groove.x() + handle.width() // 2, max(1, groove.width() - handle.width())

    def _value_at(self, x: float) -> int:
        start, span = self._groove()
        return QStyle.sliderValueFromPosition(self.minimum(), self.maximum(), round(x - start), span)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self.orientation() != Qt.Orientation.Horizontal:
            super().mousePressEvent(event)
            return
        x = event.position().x()
        alt = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
        if not alt:  # a plain click jumps to the clicked spot, then drags from there
            self.setValue(self._value_at(x))
        self._drag = (x, self.value(), alt)
        self.setSliderDown(True)
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag is None:
            super().mouseMoveEvent(event)
            return
        x = event.position().x()
        alt = bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
        ax, av, aalt = self._drag
        if alt != aalt:  # modifier changed mid-drag: keep the value, change the speed from here
            self._drag = (x, self.value(), alt)
            return
        _, span = self._groove()
        per_px = (self.maximum() - self.minimum()) / span
        self.setValue(round(av + (x - ax) * per_px * (FINE if alt else 1.0)))
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._drag is None:
            super().mouseReleaseEvent(event)
            return
        self._drag = None
        self.setSliderDown(False)
        event.accept()

    def wheelEvent(self, event: QWheelEvent) -> None:
        steps = _wheel_steps(event)
        if self.invertedControls():
            steps = -steps
        unit = 1 if _alt_held() else max(1, (self.maximum() - self.minimum()) // 50)
        n = round(steps) or (1 if steps > 0 else -1)  # touchpads send small deltas
        self.setValue(self.value() + n * unit)
        event.accept()


class FineDoubleSpinBox(QDoubleSpinBox):
    def stepBy(self, steps: int) -> None:
        if _alt_held():
            self.setValue(self.value() + steps * self.singleStep() * FINE)
        else:
            super().stepBy(steps)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self.isEnabled() or not self.hasFocus() and self.focusPolicy() == Qt.FocusPolicy.StrongFocus:
            event.ignore()
            return
        steps = _wheel_steps(event)
        if steps:
            self.stepBy(1 if steps > 0 else -1)
        event.accept()


class FineSpinBox(QSpinBox):
    """Whole numbers can't go finer than 1, so Alt steps by 1 when the normal step is larger."""

    def stepBy(self, steps: int) -> None:
        if _alt_held() and self.singleStep() > 1:
            self.setValue(self.value() + steps)
        else:
            super().stepBy(steps)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if not self.isEnabled() or not self.hasFocus() and self.focusPolicy() == Qt.FocusPolicy.StrongFocus:
            event.ignore()
            return
        steps = _wheel_steps(event)
        if steps:
            self.stepBy(1 if steps > 0 else -1)
        event.accept()
