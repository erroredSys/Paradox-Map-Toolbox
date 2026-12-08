"""Parameter editor for the selected node (used in the properties tab and the P overlay)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QColor, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QCheckBox, QColorDialog, QComboBox, QDialog, QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton,
    QTextBrowser, QVBoxLayout, QWidget,
)

from ...core.nodes.types import ParamSpec
from ..widgets.fine_controls import FineDoubleSpinBox, FineSlider, FineSpinBox
from .ramp_editor import RampEditor
from .. import theme

if TYPE_CHECKING:
    from .panel import NodeGraphPanel

SLIDER_STEPS = 10000
ALT_TIP = "Hold Alt while dragging the slider or scrolling/stepping the box for finer steps."


class _FloatParam(QWidget):
    """Houdini-style field + slider. The slider covers the useful range (spec.min..max); a
    typed value may go beyond it (spec.typed_range), and the slider then sits at its end."""

    def __init__(self, spec: ParamSpec, on_change) -> None:
        super().__init__()
        self.spec, self.on_change = spec, on_change
        self.box = FineDoubleSpinBox()
        self.box.setRange(*spec.typed_range)
        self.box.setDecimals(3 if max(abs(spec.min), abs(spec.max)) <= 10 else 2)
        self.box.setSingleStep((spec.max - spec.min) / 100)
        self.box.setFixedWidth(80)
        self.slider = FineSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, SLIDER_STEPS)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.box)
        layout.addWidget(self.slider)
        self.box.valueChanged.connect(self._box_changed)
        self.slider.valueChanged.connect(self._slider_changed)

    def set_value(self, value: float) -> None:
        self.box.blockSignals(True)
        self.slider.blockSignals(True)
        self.box.setValue(float(value))
        span = self.spec.max - self.spec.min or 1
        self.slider.setValue(round((float(value) - self.spec.min) / span * SLIDER_STEPS))
        self.box.blockSignals(False)
        self.slider.blockSignals(False)

    def _box_changed(self, value: float) -> None:
        self.set_value(value)
        self.on_change(value)

    def _slider_changed(self, step: int) -> None:
        value = self.spec.min + (self.spec.max - self.spec.min) * step / SLIDER_STEPS
        self.box.blockSignals(True)
        self.box.setValue(value)
        self.box.blockSignals(False)
        self.on_change(self.box.value())


class _IntParam(QWidget):
    def __init__(self, spec: ParamSpec, on_change) -> None:
        super().__init__()
        lo, hi = spec.typed_range
        self.box = FineSpinBox()
        self.box.setRange(int(lo), int(min(hi, 2**31 - 1)))
        self.box.setFixedWidth(80)
        self.slider = FineSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(int(spec.min), int(spec.max))
        self.slider.setVisible(spec.kind == "int")  # seeds don't need a slider
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.box)
        layout.addWidget(self.slider, 1)
        if spec.kind == "seed":
            layout.addStretch()
        self.box.valueChanged.connect(lambda v: (self._sync(v), on_change(v)))
        self.slider.valueChanged.connect(lambda v: (self._sync(v), on_change(v)))

    def _sync(self, value: int) -> None:
        for w in (self.box, self.slider):  # the slider clamps itself when the typed value is past it
            w.blockSignals(True)
            w.setValue(int(value))
            w.blockSignals(False)

    def set_value(self, value: int) -> None:
        self._sync(int(value))


class _BoolParam(QCheckBox):
    def __init__(self, spec: ParamSpec, on_change) -> None:
        super().__init__()
        self.toggled.connect(on_change)

    def set_value(self, value) -> None:
        self.blockSignals(True)
        self.setChecked(bool(value))
        self.blockSignals(False)


class _EnumParam(QComboBox):
    def __init__(self, spec: ParamSpec, on_change) -> None:
        super().__init__()
        self.addItems(spec.choices)
        self.currentTextChanged.connect(on_change)

    def set_value(self, value) -> None:
        self.blockSignals(True)
        self.setCurrentText(str(value))
        self.blockSignals(False)


class _StateParam(QWidget):
    """A state ID, typed in or picked by clicking the map."""

    def __init__(self, spec: ParamSpec, on_change, on_pick, namer) -> None:
        super().__init__()
        self.namer = namer
        self.box = FineSpinBox()
        self.box.setRange(int(spec.min), int(spec.max))
        self.box.setFixedWidth(80)
        self.pick = QPushButton("Pick on map")
        self.pick.setToolTip("Then click a state on the map.")
        self.pick.clicked.connect(on_pick)
        self.name = QLabel()
        self.name.setObjectName("Dim")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.box)
        layout.addWidget(self.pick)
        layout.addWidget(self.name, 1)
        self.box.valueChanged.connect(lambda v: (self._show_name(v), on_change(v)))

    def _show_name(self, value: int) -> None:
        self.name.setText(self.namer(int(value)) if self.namer else "")

    def set_value(self, value) -> None:
        self.box.blockSignals(True)
        self.box.setValue(int(value))
        self.box.blockSignals(False)
        self._show_name(int(value))


def _tip(spec: ParamSpec) -> str:
    if spec.kind not in ("float", "int"):
        return spec.help
    lo, hi = spec.typed_range
    extra = f"Slider: {spec.min:g} to {spec.max:g}."
    if lo < spec.min or hi > spec.max:
        bounds = [f"from {lo:g}" if lo > -1e6 else "", f"up to {hi:g}" if hi < 1e6 else ""]
        extra += " Type a value to go past it" + (" (" + ", ".join(b for b in bounds if b) + ")" if any(bounds) else "") + "."
    return "\n".join(t for t in (spec.help, extra, ALT_TIP) if t)


def _section_header(title: str) -> QWidget:
    """A titled separator line, e.g. ── Cell ID ─────────."""
    w = QWidget()
    row = QHBoxLayout(w)
    row.setContentsMargins(0, 8, 0, 2)
    label = QLabel(title)
    label.setObjectName("SectionTitle")
    label.setStyleSheet("font-weight: 600;")
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setStyleSheet(f"color: {theme.BORDER}; background: {theme.BORDER}; max-height: 1px;")
    row.addWidget(label)
    row.addWidget(line, 1)
    return w


class _TargetParam(QWidget):
    """The states/countries a Selection node pins, picked by clicking the map."""

    def __init__(self, spec: ParamSpec, on_change, namer) -> None:
        super().__init__()
        self.namer, self.on_change = namer, on_change
        self.name = QLabel()
        self.name.setWordWrap(True)
        hint = QLabel("While this node is selected, click the map to add a state/country; click it again to remove it.")
        hint.setObjectName("Dim")
        hint.setWordWrap(True)
        self.clear = QPushButton("Clear")
        self.clear.clicked.connect(lambda: on_change([]))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.name)
        layout.addWidget(hint)
        row = QHBoxLayout()
        row.addWidget(self.clear)
        row.addStretch()
        layout.addLayout(row)

    def set_value(self, value) -> None:
        self.name.setText(self.namer() if self.namer else str(value))
        self.clear.setEnabled(bool(value))


class _CodeParam(QWidget):
    """A Wrangle snippet. Applied after a short pause in typing, on Ctrl+Enter or when leaving it."""

    def __init__(self, spec: ParamSpec, on_change) -> None:
        super().__init__()
        self.on_change = on_change
        self.edit = QPlainTextEdit()
        font = theme.mono_font()
        self.edit.setFont(font)
        self.edit.setTabStopDistance(self.edit.fontMetrics().horizontalAdvance(" ") * 4)
        self.edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.edit.setMinimumHeight(200)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.setInterval(900)
        self.timer.timeout.connect(self._apply)
        self.edit.textChanged.connect(self.timer.start)
        self.edit.focusOutEvent = self._focus_out
        QShortcut(QKeySequence("Ctrl+Return"), self.edit, activated=self._apply)
        apply = QPushButton("Apply (Ctrl+Enter)")
        apply.clicked.connect(self._apply)
        functions = QPushButton("Functions...")
        functions.clicked.connect(self._show_help)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.addWidget(apply)
        buttons.addWidget(functions)
        buttons.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.edit)
        layout.addLayout(buttons)
        self._last = None

    def _focus_out(self, event) -> None:
        QPlainTextEdit.focusOutEvent(self.edit, event)
        self._apply()

    def _apply(self) -> None:
        self.timer.stop()
        text = self.edit.toPlainText()
        if text != self._last:
            self._last = text
            self.on_change(text)

    def set_value(self, value) -> None:
        if value != self.edit.toPlainText():
            self.edit.blockSignals(True)
            self.edit.setPlainText(str(value))
            self.edit.blockSignals(False)
        self._last = value

    def _show_help(self) -> None:
        from ...core.wrangle.nodes import HELP
        dialog = QDialog(self.window())
        dialog.setWindowTitle("Wrangle functions")
        dialog.resize(760, 640)
        view = QTextBrowser()
        view.setHtml(HELP)
        lay = QVBoxLayout(dialog)
        lay.addWidget(view)
        dialog.setModal(False)
        dialog.show()


class _LinesParam(QWidget):
    """Draw Bounds cut lines: drawn in the map viewport; here undo / delete / clear."""

    def __init__(self, spec: ParamSpec, on_change) -> None:
        super().__init__()
        self.on_change = on_change
        self.value: list = []
        self.label = QLabel()
        undo = QPushButton("Undo point")
        undo.clicked.connect(self._undo_point)
        delete = QPushButton("Delete last line")
        delete.clicked.connect(lambda: self._set(self.value[:-1]))
        clear = QPushButton("Clear")
        clear.clicked.connect(lambda: self._set([]))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.label)
        row = QHBoxLayout()
        for b in (undo, delete, clear):
            row.addWidget(b)
        lay.addLayout(row)

    def _undo_point(self) -> None:
        if not self.value:
            return
        lines = [dict(l) for l in self.value]
        pts = list(lines[-1].get("points", []))[:-1]
        if len(pts) < 2:
            lines.pop()
        else:
            lines[-1]["points"] = pts
        self._set(lines)

    def _set(self, value: list) -> None:
        if value != self.value:
            self.set_value(value)
            self.on_change(list(value))

    def set_value(self, value) -> None:
        self.value = list(value or [])
        n = len(self.value)
        pts = sum(len(l.get("points", [])) for l in self.value)
        self.label.setText(f"{n} line{'s' if n != 1 else ''}, {pts} points" if n else "No lines yet: select this node "
                           "and click on the map.")


class _ColorParam(QPushButton):
    """A colour swatch; click to pick (value is a '#rrggbb' string)."""

    def __init__(self, spec: ParamSpec, on_change) -> None:
        super().__init__()
        self.spec, self.on_change = spec, on_change
        self._value = str(spec.default)
        self.setFixedHeight(22)
        self.clicked.connect(self._pick)

    def set_value(self, value) -> None:
        self._value = str(value)
        self.setText(self._value)
        self.setStyleSheet(f"background: {self._value}; border: 1px solid {theme.BORDER_DARK}; color: "
                           f"{'#111' if QColor(self._value).lightness() > 140 else '#eee'};")

    def _pick(self) -> None:
        chosen = QColorDialog.getColor(QColor(self._value), self, self.spec.label)
        if chosen.isValid():
            self.set_value(chosen.name())
            self.on_change(chosen.name())


EDITORS = {"color": _ColorParam, "lines": _LinesParam, "code": _CodeParam, "float": _FloatParam, "int": _IntParam, "seed": _IntParam, "bool": _BoolParam, "enum": _EnumParam}


class NodeParamsEditor(QWidget):
    def __init__(self, panel: "NodeGraphPanel", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.panel = panel
        self.node_id: str | None = None
        self.editors: dict[str, QWidget] = {}
        self._labels: dict[str, QLabel] = {}

        self.header = QLabel()
        self.header.setObjectName("PanelTitle")
        self.name_edit = QLineEdit()
        self.name_edit.editingFinished.connect(self._rename)
        self.form_host = QWidget()
        self.form = QFormLayout(self.form_host)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.empty = QLabel("Select a node in the graph to edit its parameters.")
        self.empty.setObjectName("Dim")
        self.empty.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.addWidget(self.header)
        layout.addWidget(self.name_edit)
        layout.addWidget(self.form_host)
        layout.addWidget(self.empty)
        layout.addStretch()

        panel.selected_node_changed.connect(self.set_node)
        panel.node_params_changed.connect(self._on_params_changed)
        panel.graph_changed.connect(self._update_driven)
        self.set_node(None)

    def set_node(self, node_id: str | None) -> None:
        self.node_id = node_id
        while self.form.rowCount():
            self.form.removeRow(0)
        self.editors = {}
        self._labels: dict[str, QLabel] = {}
        node = self.panel.graph.nodes.get(node_id) if node_id else None
        for w in (self.header, self.name_edit, self.form_host):
            w.setVisible(node is not None)
        self.empty.setVisible(node is None)
        if node is None:
            return
        self.header.setText(node.type.label)
        self.name_edit.setText(node.name)
        if not node.type.params:
            self.form.addRow(QLabel("No parameters."))
        section = ""
        for spec in node.type.params:
            if spec.section and spec.section != section:
                self.form.addRow(_section_header(spec.section))
            section = spec.section or section
            on_change = lambda v, name=spec.name: self._changed(name, v)  # noqa: E731
            if spec.kind == "ramp":
                params = node.params
                editor = RampEditor(on_change, lambda p=params: p.get("mode", "Float"), lambda p=params: p.get("interpolation", "Linear"))
            elif spec.kind == "target":
                namer = self.panel.target_namer
                editor = _TargetParam(spec, on_change, (lambda n=node: namer(n.params)) if namer else None)
            elif spec.kind == "state":
                editor = _StateParam(spec, on_change,
                                     lambda _=False, nid=node.id, name=spec.name: self.panel.request_state_pick.emit(nid, name),
                                     self.panel.state_namer)
            else:
                editor = EDITORS[spec.kind](spec, on_change)
            editor.set_value(node.params[spec.name])
            tip = _tip(spec)
            if tip:
                editor.setToolTip(tip)
            label = QLabel(spec.label)
            label.setToolTip(tip)
            if spec.kind == "code":  # full width, under its label
                self.form.addRow(label)
                self.form.addRow(editor)
            else:
                self.form.addRow(label, editor)
            self.editors[spec.name] = editor
            self._labels[spec.name] = label
        self._update_driven()

    def _update_driven(self) -> None:
        """Grey out parameters whose input socket is connected (the input wins)."""
        node = self.panel.graph.nodes.get(self.node_id or "")
        if node is None:
            return
        for name, editor in self.editors.items():
            driven = any(i.name == name for i in node.type.inputs) and self.panel.graph.link_into(node.id, name) is not None
            spec = next(sp for sp in node.type.params if sp.name == name)
            unused = any(node.params.get(k) != v for k, v in spec.enabled_if)
            editor.setEnabled(not driven and not unused)
            self._labels[name].setEnabled(not driven and not unused)
            tip = "Driven by the connected input socket." if driven else _tip(spec)
            editor.setToolTip(tip)

    def _changed(self, name: str, value) -> None:
        self.panel.set_param(self.node_id, name, value, source=self)
        node = self.panel.graph.nodes.get(self.node_id or "")
        if node is not None and node.type.type_id == "selection" and name == "mode" and node.params.get("target"):
            self.panel.set_param(self.node_id, "target", [], source=self)  # states and countries don't mix
        for editor in self.editors.values():
            if isinstance(editor, _TargetParam):
                editor.set_value(node.params.get("target") if node is not None else [])
        self._update_driven()  # some parameters only apply for certain values of others
        if name in ("mode", "interpolation") and "stops" in self.editors:
            self.editors["stops"].set_value(self.panel.graph.nodes[self.node_id].params["stops"])

    def _on_params_changed(self, node_id: str, source: object) -> None:
        if node_id != self.node_id or source is self:
            return
        node = self.panel.graph.nodes.get(node_id)
        if node is None:
            self.set_node(None)
            return
        self.name_edit.setText(node.name)
        for name, editor in self.editors.items():
            editor.set_value(node.params[name])
        self._update_driven()

    def _rename(self) -> None:
        if self.node_id is not None:
            self.panel.rename_node(self.node_id, self.name_edit.text(), source=self)
