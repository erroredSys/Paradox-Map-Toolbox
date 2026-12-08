"""Scene that mirrors a Graph model and handles link dragging."""
from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, pyqtSignal
from PyQt6.QtGui import QPainter, QPen
from PyQt6.QtWidgets import QGraphicsPathItem, QGraphicsScene

from ...core.nodes.graph import Graph, GraphError
from ...core.nodes.types import PRE, can_connect
from .items import LinkItem, NodeItem, SocketItem, link_path
from . import style


class NodeScene(QGraphicsScene):
    graph_edited = pyqtSignal()    # structure or wiring changed -> re-evaluate
    layout_edited = pyqtSignal()   # nodes moved -> only marks the preset unsaved
    message = pyqtSignal(str)      # user-facing warning (e.g. invalid connection)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setSceneRect(-5000, -5000, 10000, 10000)
        self.graph = Graph()
        self.node_items: dict[str, NodeItem] = {}
        self.link_items: list[LinkItem] = []
        self._drag_from: SocketItem | None = None
        self._drag_path: QGraphicsPathItem | None = None
        self._snap_target: SocketItem | None = None

    # ---- Background ----------------------------------------------------------

    def drawBackground(self, painter: QPainter, rect: QRectF) -> None:
        painter.fillRect(rect, style.GRID_BG)
        for step, color in ((20, style.GRID_MINOR), (100, style.GRID_MAJOR)):
            painter.setPen(QPen(color, 0))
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

    # ---- Sync with model -----------------------------------------------------

    def set_graph(self, graph: Graph) -> None:
        self.clear()
        self.graph = graph
        self.node_items, self.link_items = {}, []
        self._drag_path = None
        for node in graph.nodes.values():
            self._add_node_item(node)
        self._rebuild_links()

    def _add_node_item(self, node) -> NodeItem:
        item = NodeItem(node)
        self.addItem(item)
        self.node_items[node.id] = item
        return item

    def _rebuild_links(self) -> None:
        for item in self.link_items:
            self.removeItem(item)
        self.link_items = []
        for link in self.graph.links:
            src = self.node_items[link.src_node].outputs[link.src_socket]
            dst = self.node_items[link.dst_node].inputs[link.dst_socket]
            item = LinkItem(link, src, dst)
            self.addItem(item)
            self.link_items.append(item)
        self._update_pre_sockets()

    def _update_pre_sockets(self) -> None:
        """One Pre-process input per node tree: grey out the ones in a tree that already has one."""
        for node_id, item in self.node_items.items():
            sock = item.inputs.get(PRE)
            if sock is None:
                continue
            used = self.graph.pre_conflict(node_id)
            ok = used is None
            why = "" if ok else (f"Only one node per node tree can take a Pre-process input "
                                 f"('{self.graph.nodes[used.dst_node].name}' in this tree has it).")
            sock.set_available(ok, why)

    def node_moved(self, item: NodeItem) -> None:
        for link in self.link_items:
            if link.src.node_item is item or link.dst.node_item is item:
                link.update_path()
        self.layout_edited.emit()

    def refresh_node(self, node_id: str) -> None:
        if node_id in self.node_items:
            self.node_items[node_id].update()

    # ---- Editing -------------------------------------------------------------

    def add_node(self, type_id: str, pos: QPointF) -> NodeItem:
        node = self.graph.add_node(type_id, (pos.x(), pos.y()))
        item = self._add_node_item(node)
        self.clearSelection()
        item.setSelected(True)
        self.graph_edited.emit()
        return item

    def delete_selected(self) -> None:
        changed = False
        for item in self.selectedItems():
            if isinstance(item, LinkItem):
                self.graph.remove_link(item.link)
                changed = True
        for item in self.selectedItems():
            if isinstance(item, NodeItem):
                self.graph.remove_node(item.node.id)
                self.node_items.pop(item.node.id, None)
                self.removeItem(item)
                changed = True
        if changed:
            self._rebuild_links()
            self.graph_edited.emit()

    # ---- Link dragging -------------------------------------------------------

    def begin_link_drag(self, socket: SocketItem, pos: QPointF) -> None:
        if not socket.is_output:
            existing = self.graph.link_into(socket.node_id, socket.spec.name)
            if existing is not None:
                # Grab an existing link by its input end and re-route it (Houdini/Blender style).
                self.graph.remove_link(existing)
                self._rebuild_links()
                self.graph_edited.emit()
                socket = self.node_items[existing.src_node].outputs[existing.src_socket]
        self._drag_from = socket
        self._drag_path = QGraphicsPathItem()
        self._drag_path.setPen(QPen(socket.color, 2, ))
        self._drag_path.setZValue(3)
        self.addItem(self._drag_path)
        self.update_link_drag(pos)

    SNAP_RADIUS_PX = 28  # on screen, so snapping feels the same at any zoom

    def _snap_candidate(self, pos: QPointF) -> SocketItem | None:
        """Nearest socket that the dragged link could legally connect to, within the snap radius."""
        start = self._drag_from
        if start is None:
            return None
        zoom = self.views()[0].transform().m11() if self.views() else 1.0
        radius = self.SNAP_RADIUS_PX / max(zoom, 1e-3)
        best, best_d = None, radius
        for node_item in self.node_items.values():
            if node_item is start.node_item:
                continue
            sockets = node_item.inputs if start.is_output else node_item.outputs
            for sock in sockets.values():
                out, inp = (start, sock) if start.is_output else (sock, start)
                if not can_connect(out.spec.type, inp.spec.type) or not inp.available:
                    continue
                d = (sock.scenePos() - pos).manhattanLength()
                if d < best_d:
                    best, best_d = sock, d
        return best

    def _set_snap_target(self, target: SocketItem | None) -> None:
        if target is self._snap_target:
            return
        if self._snap_target is not None:
            self._snap_target.set_highlight(False)
        self._snap_target = target
        if target is not None:
            target.set_highlight(True)

    def update_link_drag(self, pos: QPointF) -> None:
        if self._drag_from is None or self._drag_path is None:
            return
        target = self._snap_candidate(pos)
        self._set_snap_target(target)
        end = target.scenePos() if target is not None else pos
        a = self._drag_from.scenePos()
        self._drag_path.setPath(link_path(a, end) if self._drag_from.is_output else link_path(end, a))

    def end_link_drag(self, pos: QPointF) -> None:
        start = self._drag_from
        target = self._snap_candidate(pos)
        self._set_snap_target(None)
        if self._drag_path is not None:
            self.removeItem(self._drag_path)
        self._drag_from, self._drag_path = None, None
        if start is None or target is None:
            return
        out, inp = (start, target) if start.is_output else (target, start)
        if not can_connect(out.spec.type, inp.spec.type):
            self.message.emit(f"Can't connect {out.spec.type.value} to {inp.spec.type.value}.")
            return
        try:
            self.graph.connect(out.node_id, out.spec.name, inp.node_id, inp.spec.name)
        except GraphError as exc:
            self.message.emit(str(exc))
            return
        self._rebuild_links()
        self.graph_edited.emit()
