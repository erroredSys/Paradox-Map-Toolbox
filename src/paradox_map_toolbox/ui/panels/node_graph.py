"""Node graph canvas. Step 1: grid background, pattern selector and two demo nodes."""
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QComboBox, QFrame, QGraphicsItem, QGraphicsPathItem, QGraphicsRectItem, QGraphicsScene,
    QGraphicsSimpleTextItem, QGraphicsView, QHBoxLayout, QLabel, QVBoxLayout, QWidget,
)

from ..widgets.zoom_pan_view import ZoomPanView

PATTERNS = ["voronoi_perlin_thing", "plain_voronoi", "fractal_coastline"]


class _GridScene(QGraphicsScene):
    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        painter.fillRect(rect, QColor("#23272e"))
        for step, color in ((20, "#2a2f37"), (100, "#323843")):
            painter.setPen(QPen(QColor(color), 1))
            left = int(rect.left()) - int(rect.left()) % step
            top = int(rect.top()) - int(rect.top()) % step
            x = left
            while x < rect.right():
                painter.drawLine(QPointF(x, rect.top()), QPointF(x, rect.bottom()))
                x += step
            y = top
            while y < rect.bottom():
                painter.drawLine(QPointF(rect.left(), y), QPointF(rect.right(), y))
                y += step


class _DemoNode(QGraphicsRectItem):
    def __init__(self, title: str, x: float, y: float) -> None:
        super().__init__(0, 0, 160, 90)
        self.setPos(x, y)
        self.setBrush(QBrush(QColor("#3c424c")))
        self.setPen(QPen(QColor("#5a6270"), 1))
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsMovable)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges)
        header = QGraphicsRectItem(0, 0, 160, 22, self)
        header.setBrush(QBrush(QColor("#c43cc4")))
        header.setPen(QPen(Qt.PenStyle.NoPen))
        label = QGraphicsSimpleTextItem(title, self)
        label.setBrush(QBrush(QColor("#ffffff")))
        label.setPos(8, 3)
        self.edges: list["_DemoEdge"] = []

    def output_pos(self) -> QPointF:
        return self.scenePos() + QPointF(160, 55)

    def input_pos(self) -> QPointF:
        return self.scenePos() + QPointF(0, 55)

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged:
            for edge in self.edges:
                edge.update_path()
        return super().itemChange(change, value)


class _DemoEdge(QGraphicsPathItem):
    def __init__(self, src: _DemoNode, dst: _DemoNode) -> None:
        super().__init__()
        self.src, self.dst = src, dst
        self.setPen(QPen(QColor("#b0b6c0"), 2))
        self.setZValue(-1)
        src.edges.append(self)
        dst.edges.append(self)
        self.update_path()

    def update_path(self) -> None:
        a, b = self.src.output_pos(), self.dst.input_pos()
        dx = max(40.0, abs(b.x() - a.x()) * 0.5)
        path = QPainterPath(a)
        path.cubicTo(a + QPointF(dx, 0), b - QPointF(dx, 0), b)
        self.setPath(path)


class NodeGraphPanel(QFrame):
    pattern_changed = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Panel")

        self.pattern_combo = QComboBox()
        self.pattern_combo.addItems(PATTERNS)
        self.pattern_combo.currentTextChanged.connect(self.pattern_changed)
        header = QHBoxLayout()
        header.addWidget(QLabel("Pattern:"))
        header.addWidget(self.pattern_combo)
        header.addStretch()

        self.scene = _GridScene(self)
        self.scene.setSceneRect(-2000, -2000, 4000, 4000)
        # Middle-drag pans, wheel zooms; left-drag selects. Right-click is left free for a node menu later.
        self.view = ZoomPanView(self.scene, pan_buttons=(Qt.MouseButton.MiddleButton,), min_zoom=0.25, max_zoom=3.0)
        self.view.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.view.setDragMode(QGraphicsView.DragMode.RubberBandDrag)

        noise = _DemoNode("Voronoi", 0, 0)
        perlin = _DemoNode("Perlin Distort", 260, 30)
        for node in (noise, perlin):
            self.scene.addItem(node)
        self.scene.addItem(_DemoEdge(noise, perlin))
        self.view.centerOn(210, 45)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.addLayout(header)
        layout.addWidget(self.view)

    def set_pattern(self, name: str) -> None:
        if self.pattern_combo.currentText() != name:
            self.pattern_combo.setCurrentText(name)
