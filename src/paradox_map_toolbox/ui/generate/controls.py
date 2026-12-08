"""Small form builder for the generator settings: every control is bound to one setting
(group.key, or group.key[subkey] for dict settings) and writes it straight back."""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QCheckBox, QColorDialog, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QSizePolicy,
    QVBoxLayout, QWidget,
)

from ..widgets.fine_controls import FineDoubleSpinBox, FineSlider, FineSpinBox
from .. import theme


class SettingsForm(QWidget):
    """A column of labelled controls. `changed(group)` fires when the user edits a setting."""
    changed = pyqtSignal(str)

    def __init__(self, settings_provider, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._settings = settings_provider
        self._bindings: list = []  # (refresh function)
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(4)
        self._grid: QGridLayout | None = None
        self._row = 0
        self._loading = False
        self._conditions: list = []  # (widgets, predicate(settings) -> bool): greyed out when False

    # ---- Layout helpers --------------------------------------------------------------

    def section(self, title: str, note: str = "") -> None:
        head = QLabel(title)
        head.setObjectName("SectionTitle")
        self._layout.addSpacing(6)
        self._layout.addWidget(head)
        if note:
            n = QLabel(note)
            n.setObjectName("Dim")
            n.setWordWrap(True)
            self._layout.addWidget(n)
        frame = QWidget()
        self._grid = QGridLayout(frame)
        self._grid.setContentsMargins(0, 2, 0, 2)
        self._grid.setHorizontalSpacing(8)
        self._grid.setVerticalSpacing(5)
        self._grid.setColumnStretch(1, 1)
        self._grid.setColumnMinimumWidth(0, 135)
        self._layout.addWidget(frame)
        self._row = 0

    def note(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("Dim")
        label.setWordWrap(True)
        self._layout.addWidget(label)
        return label

    def widget(self, w: QWidget) -> None:
        self._layout.addWidget(w)

    def stretch(self) -> None:
        self._layout.addStretch()

    def _label(self, text: str, tip: str) -> QLabel:
        label = QLabel(text)
        label.setToolTip(tip)
        return label

    def _place(self, label: str, tip: str, *widgets: QWidget) -> list[QWidget]:
        if self._grid is None:
            self.section("")
        head = self._label(label, tip)
        self._grid.addWidget(head, self._row, 0)
        if len(widgets) == 1:
            self._grid.addWidget(widgets[0], self._row, 1, 1, 2)
        else:
            for i, w in enumerate(widgets):
                self._grid.addWidget(w, self._row, 1 + i)
        for w in widgets:
            w.setToolTip(tip)
        self._row += 1
        return [head, *widgets]

    def enable_if(self, widgets, predicate) -> None:
        """Grey out `widgets` whenever predicate(settings) is False (re-checked after every edit)."""
        self._conditions.append((list(widgets), predicate))
        self._apply_conditions()

    def update_conditions(self) -> None:
        """Re-check enable_if conditions (after a setting changed elsewhere)."""
        self._apply_conditions()

    def _apply_conditions(self) -> None:
        for widgets, predicate in self._conditions:
            on = bool(predicate(self._settings()))
            for w in widgets:
                w.setEnabled(on)

    # ---- Reading/writing settings ----------------------------------------------------

    def _get(self, group: str, key: str, sub: str | None):
        v = getattr(getattr(self._settings(), group), key)
        return v[sub] if sub is not None else v

    def _set(self, group: str, key: str, sub: str | None, value) -> None:
        if self._loading:
            return
        obj = getattr(self._settings(), group)
        if sub is not None:
            d = dict(getattr(obj, key))
            if d.get(sub) == value:
                return
            d[sub] = value
            setattr(obj, key, d)
        else:
            if getattr(obj, key) == value:
                return
            setattr(obj, key, value)
        self._apply_conditions()
        self.changed.emit(group)

    def refresh(self) -> None:
        """Show the current settings (after loading or resetting them)."""
        self._loading = True
        try:
            for fn in self._bindings:
                fn()
        finally:
            self._loading = False
        self._apply_conditions()

    # ---- Controls ----------------------------------------------------------------------

    def slider(self, group: str, key: str, label: str, lo: float, hi: float, decimals: int = 2,
               tip: str = "", sub: str | None = None, suffix: str = "") -> list[QWidget]:
        """Slider plus number box. The slider covers lo..hi; the box accepts a wider range.
        Returns [label, slider, box]."""
        steps = 1000
        slider = FineSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, steps)
        slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        box = FineDoubleSpinBox()
        box.setDecimals(decimals)
        span = hi - lo
        box.setRange(lo - span * 10 if lo < 0 else min(0.0, lo), hi + span * 10)
        box.setSingleStep(10 ** -decimals if decimals else 1)
        if suffix:
            box.setSuffix(suffix)
        box.setFixedWidth(92)
        box.setKeyboardTracking(False)

        def to_slider(v: float) -> int:
            return int(round((min(max(v, lo), hi) - lo) / span * steps))

        def from_slider(i: int) -> float:
            return round(lo + span * i / steps, decimals)

        def on_slider(i: int) -> None:
            v = from_slider(i)
            box.blockSignals(True)
            box.setValue(v)
            box.blockSignals(False)
            self._set(group, key, sub, float(v))

        def on_box(v: float) -> None:
            slider.blockSignals(True)
            slider.setValue(to_slider(v))
            slider.blockSignals(False)
            self._set(group, key, sub, float(v))

        def refresh() -> None:
            v = float(self._get(group, key, sub))
            for w in (slider, box):
                w.blockSignals(True)
            slider.setValue(to_slider(v))
            box.setValue(v)
            for w in (slider, box):
                w.blockSignals(False)

        slider.valueChanged.connect(on_slider)
        box.valueChanged.connect(on_box)
        self._bindings.append(refresh)
        refresh()
        return self._place(label, tip, slider, box)

    def integer(self, group: str, key: str, label: str, lo: int, hi: int, step: int = 1, tip: str = "",
                suffix: str = "") -> FineSpinBox:
        box = FineSpinBox()
        box.setRange(lo, hi)
        box.setSingleStep(step)
        box.setKeyboardTracking(False)
        if suffix:
            box.setSuffix(suffix)
        box.valueChanged.connect(lambda v: self._set(group, key, None, int(v)))
        self._bindings.append(lambda: box.setValue(int(self._get(group, key, None))))
        box.setValue(int(self._get(group, key, None)))
        box.setFixedWidth(92 if not suffix else 110)
        self._place(label, tip, QWidget(), box)  # number box lines up with the slider rows' boxes
        return box

    def check(self, group: str, key: str, label: str, tip: str = "") -> QCheckBox:
        box = QCheckBox(label)
        box.setToolTip(tip)
        box.toggled.connect(lambda on: self._set(group, key, None, bool(on)))
        self._bindings.append(lambda: box.setChecked(bool(self._get(group, key, None))))
        box.setChecked(bool(self._get(group, key, None)))
        if self._grid is None:
            self.section("")
        self._grid.addWidget(box, self._row, 0, 1, 3)
        self._row += 1
        return box

    def combo(self, group: str, key: str, label: str, options: list[str], tip: str = "") -> QComboBox:
        box = QComboBox()
        box.addItems(options)
        box.currentTextChanged.connect(lambda t: self._set(group, key, None, t))
        self._bindings.append(lambda: box.setCurrentText(str(self._get(group, key, None))))
        box.setCurrentText(str(self._get(group, key, None)))
        self._place(label, tip, box)
        return box

    def colour(self, group: str, key: str, sub: str, label: str, tip: str = "") -> None:
        button = QPushButton()
        button.setObjectName("ColourButton")
        button.setFixedHeight(22)

        def paint() -> None:
            c = str(self._get(group, key, sub))
            button.setStyleSheet(f"QPushButton#ColourButton {{ background: {c}; border: 1px solid {theme.BORDER_DARK}; }}")
            button.setText(c)

        def pick() -> None:
            current = QColor(str(self._get(group, key, sub)))
            chosen = QColorDialog.getColor(current, self, f"{label} colour")
            if chosen.isValid():
                self._set(group, key, sub, chosen.name())
                paint()

        button.clicked.connect(pick)
        self._bindings.append(paint)
        paint()
        self._place(label, tip, button)


def separator() -> QFrame:
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setStyleSheet(f"color: {theme.BORDER};")
    return line


def button_row(*buttons: QPushButton) -> QWidget:
    w = QWidget()
    row = QHBoxLayout(w)
    row.setContentsMargins(0, 0, 0, 0)
    for b in buttons:
        row.addWidget(b)
    return w
