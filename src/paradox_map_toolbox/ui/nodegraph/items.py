"""QGraphicsItems for nodes, sockets and links."""
from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QBrush, QFont, QPainter, QPainterPath, QPainterPathStroker, QPen
from PyQt6.QtWidgets import QGraphicsEllipseItem, QGraphicsItem, QGraphicsPathItem

from ...core.nodes.graph import Link, NodeInstance
from ...core.nodes.types import PRE, SocketSpec
from . import style

if TYPE_CHECKING:
    from .scene import NodeScene

NODE_WIDTH = 180
THUMB_H = 90
THUMB_GAP = 6
HEADER_H = 24
ROW_H = 22
SOCKET_R = 6


class SocketItem(QGraphicsEllipseItem):
    def __init__(self, node_item: "NodeItem", spec: SocketSpec, is_output: bool, row: int) -> None:
        super().__init__(-SOCKET_R, -SOCKET_R, 2 * SOCKET_R, 2 * SOCKET_R, node_item)
        self.node_item, self.spec, self.is_output = node_item, spec, is_output
        x = NODE_WIDTH if is_output else 0
        if spec.name == PRE and not is_output:  # Pre-process input: on the header, takes no row
            self.setPos(0, HEADER_H / 2)
        else:
            self.setPos(x, HEADER_H + ROW_H * row + ROW_H / 2 + 4)
        self.available = True
        self.color = style.SOCKET_COLORS[spec.type]
        self.setBrush(QBrush(self.color))
        self.setPen(QPen(style.NODE_BODY.darker(130), 1.5))
        self.setAcceptHoverEvents(True)
        self.setZValue(2)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setToolTip(f"{spec.label} ({spec.type.value})")

    @property
    def node_id(self) -> str:
        return self.node_item.node.id

    def set_available(self, ok: bool, why: str = "") -> None:
        """Greyed out when it can't take a link (one Pre-process input per node tree)."""
        self.available = ok
        self.setOpacity(1.0 if ok else 0.25)
        self.setToolTip(f"{self.spec.label} ({self.spec.type.value})" + ("" if ok else f"\n{why}"))

    def set_highlight(self, on: bool) -> None:
        self.setBrush(QBrush(self.color.lighter(150) if on else self.color))
        self.setPen(QPen(style.NODE_SELECTED, 2) if on else QPen(style.NODE_BODY.darker(130), 1.5))
        self.setScale(1.35 if on else 1.0)

    def hoverEnterEvent(self, event) -> None:
        self.set_highlight(True)

    def hoverLeaveEvent(self, event) -> None:
        self.set_highlight(False)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.scene().begin_link_drag(self, event.scenePos())
            event.accept()
        else:
            event.ignore()

    def mouseMoveEvent(self, event) -> None:
        self.scene().update_link_drag(event.scenePos())

    def mouseReleaseEvent(self, event) -> None:
        self.scene().end_link_drag(event.scenePos())


class NodeItem(QGraphicsItem):
    def __init__(self, node: NodeInstance) -> None:
        super().__init__()
        self.node = node
        t = node.type
        row_inputs = [s for s in t.inputs if s.name != PRE]
        rows = max(len(row_inputs), len(t.outputs), 1)
        self.height = HEADER_H + rows * ROW_H + 10
        self.inputs = {s.name: SocketItem(self, s, False, i) for i, s in enumerate(row_inputs)}
        if any(s.name == PRE for s in t.inputs):
            self.inputs[PRE] = SocketItem(self, t.input(PRE), False, 0)
        self.outputs = {s.name: SocketItem(self, s, True, i) for i, s in enumerate(t.outputs)}
        self.setFlags(
            QGraphicsItem.GraphicsItemFlag.ItemIsMovable
            | QGraphicsItem.GraphicsItemFlag.ItemIsSelectable
            | QGraphicsItem.GraphicsItemFlag.ItemSendsGeometryChanges
        )
        self.setPos(*node.pos)
        self.setZValue(1)
        self.thumbnail = None  # QImage, or a str with an error message
        self.show_thumbnail = True

    def set_thumbnail(self, thumb) -> None:
        self.thumbnail = thumb
        self.setToolTip(thumb if isinstance(thumb, str) else "")
        self.update()

    def boundingRect(self) -> QRectF:
        top = -(THUMB_H + THUMB_GAP) if self.show_thumbnail else 0
        return QRectF(-SOCKET_R - 2, top - 2, NODE_WIDTH + 2 * SOCKET_R + 4, self.height - top + 4)

    def _paint_thumbnail(self, painter: QPainter) -> None:
        box = QRectF(0, -(THUMB_H + THUMB_GAP), NODE_WIDTH, THUMB_H)
        painter.fillRect(box, style.NODE_BODY.darker(140))
        thumb = self.thumbnail
        if isinstance(thumb, str):
            painter.setPen(style.ERROR)
            font = QFont(painter.font())
            font.setPointSizeF(7.5)
            painter.setFont(font)
            painter.drawText(box.adjusted(6, 4, -6, -4), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, thumb)
        elif thumb is not None and not thumb.isNull():
            # Fit and centre, nearest-neighbour so region edges stay hard.
            scale = min(box.width() / thumb.width(), box.height() / thumb.height())
            w, h = thumb.width() * scale, thumb.height() * scale
            target = QRectF(box.center().x() - w / 2, box.center().y() - h / 2, w, h)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            painter.drawImage(target, thumb)
        painter.setPen(QPen(style.NODE_BORDER, 1))
        painter.drawRect(box)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        t = self.node.type
        rect = QRectF(0, 0, NODE_WIDTH, self.height)
        if self.show_thumbnail:
            self._paint_thumbnail(painter)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        body = QPainterPath()
        body.addRoundedRect(rect, 6, 6)
        painter.fillPath(body, style.NODE_BODY)

        header = QPainterPath()
        header.addRoundedRect(QRectF(0, 0, NODE_WIDTH, HEADER_H), 6, 6)
        header.addRect(QRectF(0, HEADER_H / 2, NODE_WIDTH, HEADER_H / 2))
        painter.fillPath(header.simplified(), style.CATEGORY_COLORS.get(t.category, style.NODE_BORDER))

        selected = self.isSelected()
        painter.setPen(QPen(style.NODE_SELECTED if selected else style.NODE_BORDER, 2 if selected else 1))
        painter.drawPath(body)

        font = QFont(painter.font())
        font.setPointSizeF(9)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(style.TEXT)
        painter.drawText(QRectF(10, 0, NODE_WIDTH - 18, HEADER_H), Qt.AlignmentFlag.AlignVCenter, self.node.name)
        font.setBold(False)
        font.setPointSizeF(7.5)
        painter.setFont(font)
        painter.setPen(QPen(style.TEXT).color().darker(120))
        painter.drawText(QRectF(8, 0, NODE_WIDTH - 16, HEADER_H), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, t.label)

        font.setPointSizeF(8.5)
        painter.setFont(font)
        painter.setPen(style.TEXT_DIM)
        for name, sock in self.inputs.items():
            if name == PRE:
                continue
            painter.drawText(QRectF(12, sock.y() - ROW_H / 2, NODE_WIDTH / 2, ROW_H), Qt.AlignmentFlag.AlignVCenter, sock.spec.label)
        for name, sock in self.outputs.items():
            painter.drawText(
                QRectF(NODE_WIDTH / 2 - 12, sock.y() - ROW_H / 2, NODE_WIDTH / 2, ROW_H),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, sock.spec.label,
            )

    def itemChange(self, change, value):
        if change == QGraphicsItem.GraphicsItemChange.ItemPositionHasChanged and self.scene() is not None:
            self.node.pos = (self.pos().x(), self.pos().y())
            self.scene().node_moved(self)
        return super().itemChange(change, value)


def link_path(a: QPointF, b: QPointF) -> QPainterPath:
    dx = max(40.0, abs(b.x() - a.x()) * 0.5)
    path = QPainterPath(a)
    path.cubicTo(a + QPointF(dx, 0), b - QPointF(dx, 0), b)
    return path


class LinkItem(QGraphicsPathItem):
    def __init__(self, link: Link, src: SocketItem, dst: SocketItem) -> None:
        super().__init__()
        self.link, self.src, self.dst = link, src, dst
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        self.setZValue(0)
        self.update_path()

    def update_path(self) -> None:
        self.setPath(link_path(self.src.scenePos(), self.dst.scenePos()))

    def shape(self) -> QPainterPath:
        stroker = QPainterPathStroker()
        stroker.setWidth(10)
        return stroker.createStroke(self.path())

    def paint(self, painter: QPainter, option, widget=None) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        color = style.NODE_SELECTED if self.isSelected() else self.src.color
        painter.setPen(QPen(color, 3 if self.isSelected() else 2))
        painter.drawPath(self.path())
