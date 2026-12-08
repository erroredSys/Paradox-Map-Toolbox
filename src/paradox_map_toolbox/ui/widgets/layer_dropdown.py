"""A layer dropdown that floats over the top-left corner of a map viewport (like a viewport
layer picker in a texturing tool), instead of a row of buttons above the map."""
from PyQt6.QtCore import QEvent, QObject, Qt, pyqtSignal
from PyQt6.QtGui import QStandardItemModel
from PyQt6.QtWidgets import QAbstractScrollArea, QComboBox, QFrame, QHBoxLayout, QLabel, QWidget
from .. import theme

STYLE = f"""
QFrame#LayerOverlay {{ background: {theme.rgba(theme.HEADER, 225)}; border: 1px solid {theme.BORDER_DARK}; border-radius: 2px; }}
QFrame#LayerOverlay QLabel {{ background: transparent; color: {theme.TEXT_DIM}; font-weight: 600; }}
QFrame#LayerOverlay QComboBox {{ min-width: 150px; font-weight: 600; }}
"""


class ViewportOverlay(QFrame):
    """A small translucent bar pinned to a corner of a scroll area's viewport. Widgets are
    added with add_widget(); it repositions itself whenever the view resizes."""

    def __init__(self, view: QAbstractScrollArea, corner: str = "top-left", margin: int = 8) -> None:
        super().__init__(view)  # a child of the view itself (not its viewport), so scrolling never moves it
        self.setObjectName("LayerOverlay")
        self.setStyleSheet(STYLE)
        self._view, self._corner, self._margin = view, corner, margin
        self.row = QHBoxLayout(self)
        self.row.setContentsMargins(6, 4, 6, 4)
        self.row.setSpacing(6)
        self._filter = _ResizeFilter(self._place)
        view.installEventFilter(self._filter)
        self.raise_()

    def add_widget(self, widget: QWidget) -> None:
        self.row.addWidget(widget)
        self.adjustSize()
        self._place()

    def _place(self) -> None:
        self.adjustSize()
        vp = self._view.viewport().geometry()
        m = self._margin
        x = vp.left() + m if "left" in self._corner else vp.right() - self.width() - m
        y = vp.top() + m if "top" in self._corner else vp.bottom() - self.height() - m
        self.move(max(0, x), max(0, y))
        self.raise_()


class LayerDropdown(ViewportOverlay):
    """'Layer: [Provinces v]' over the map. Keys not available are greyed out in the list."""
    changed = pyqtSignal(str)

    def __init__(self, view: QAbstractScrollArea, items=(), title: str = "Layer") -> None:
        super().__init__(view)
        self.title = QLabel(title)
        self.combo = QComboBox()
        self.combo.setMaxVisibleItems(20)
        self.row.addWidget(self.title)
        self.row.addWidget(self.combo)
        self.set_items(items)
        self.combo.currentIndexChanged.connect(self._on_index)
        self._place()

    def set_items(self, items, tips: dict | None = None) -> None:
        """items: (key, label) pairs. tips: optional tooltip per key."""
        self.combo.blockSignals(True)
        self.combo.clear()
        for key, label in items:
            self.combo.addItem(label, key)
            if tips and key in tips:
                self.combo.setItemData(self.combo.count() - 1, tips[key], Qt.ItemDataRole.ToolTipRole)
        self.combo.blockSignals(False)
        self._place()

    def keys(self) -> list[str]:
        return [self.combo.itemData(i) for i in range(self.combo.count())]

    def set_available(self, keys) -> None:
        keys = set(keys)
        model = self.combo.model()
        if isinstance(model, QStandardItemModel):
            for i in range(self.combo.count()):
                model.item(i).setEnabled(self.combo.itemData(i) in keys)

    def current(self) -> str | None:
        return self.combo.currentData()

    def set_current(self, key: str, emit: bool = False) -> None:
        i = self.combo.findData(key)
        if i < 0 or i == self.combo.currentIndex():
            return
        self.combo.blockSignals(not emit)
        self.combo.setCurrentIndex(i)
        self.combo.blockSignals(False)

    def _on_index(self, i: int) -> None:
        if i >= 0:
            self.changed.emit(self.combo.itemData(i))


class _ResizeFilter(QObject):
    def __init__(self, callback) -> None:
        super().__init__()
        self._callback = callback

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 (Qt name)
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.LayoutRequest):
            self._callback()
        return False
