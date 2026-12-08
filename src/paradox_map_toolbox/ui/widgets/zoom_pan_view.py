"""QGraphicsView with mouse-wheel zoom and mouse-drag panning, shared by the map view and node graph."""
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QMouseEvent, QWheelEvent
from PyQt6.QtWidgets import QGraphicsScene, QGraphicsView


class ZoomPanView(QGraphicsView):
    clicked = pyqtSignal(QPointF)  # left click (not a drag), in scene coordinates
    view_changed = pyqtSignal()    # zoomed, panned or resized
    # paint mode: ("press" | "move" | "release" | "double", scene position, keyboard modifiers)
    painted = pyqtSignal(str, QPointF, int)
    hovered = pyqtSignal(QPointF)       # paint mode: mouse position (for the brush outline)
    CLICK_SLOP = 4  # pixels the mouse may move and still count as a click
    def __init__(
        self,
        scene: QGraphicsScene,
        pan_buttons: tuple[Qt.MouseButton, ...] = (Qt.MouseButton.MiddleButton,),
        min_zoom: float = 0.1,
        max_zoom: float = 40.0,
    ) -> None:
        super().__init__(scene)
        self.pan_buttons = pan_buttons
        self.min_zoom, self.max_zoom = min_zoom, max_zoom
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._pan_start = None
        self._pan_rest = QPointF(0, 0)
        self._press_pos = None
        self.paint_mode = False  # left drag paints instead of clicking (Draw Bounds)
        self._painting = False
        self.wheel_hook = None  # callable(event) -> True if it used the wheel event (e.g. to scroll a box)

    def zoom(self) -> float:
        return self.transform().m11()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self.wheel_hook is not None and self.wheel_hook(event):
            event.accept()
            return
        factor = 1.25 if event.angleDelta().y() > 0 else 0.8
        if self.min_zoom <= self.zoom() * factor <= self.max_zoom:
            self.scale(factor, factor)
            self.view_changed.emit()

    def scrollContentsBy(self, dx: int, dy: int) -> None:
        super().scrollContentsBy(dx, dy)
        self.view_changed.emit()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.view_changed.emit()

    def fit_scene(self) -> None:
        """Fit the whole scene in view (e.g. after loading a new map)."""
        self.resetTransform()
        self.fitInView(self.scene().itemsBoundingRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self.view_changed.emit()

    def frame_rect(self, rect: QRectF, margin: float = 0.1) -> None:
        """Zoom and centre on `rect` (scene coordinates) with `margin` of its size around it,
        within the view's zoom limits."""
        if rect.isEmpty():
            return
        pad = max(rect.width(), rect.height()) * margin
        self.resetTransform()
        self.fitInView(rect.adjusted(-pad, -pad, pad, pad), Qt.AspectRatioMode.KeepAspectRatio)
        z = self.zoom()
        clamped = min(max(z, self.min_zoom), self.max_zoom)
        if clamped != z:
            self.resetTransform()
            self.scale(clamped, clamped)
        self.centerOn(rect.center())
        self.view_changed.emit()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() in self.pan_buttons:
            self._pan_start = event.position()
            self._pan_rest = QPointF(0, 0)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self.paint_mode:
            self._painting = True
            self.painted.emit("press", self.mapToScene(event.position().toPoint()), event.modifiers().value)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_pos = event.position()
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self.paint_mode and event.button() == Qt.MouseButton.LeftButton:
            self._painting = False
            self.painted.emit("double", self.mapToScene(event.position().toPoint()), event.modifiers().value)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pan_start is not None:
            # Scroll bars move in whole pixels but mouse deltas are fractional (display scaling):
            # carry the remainder instead of truncating, which made panning right/down lag behind.
            delta = event.position() - self._pan_start + self._pan_rest
            self._pan_start = event.position()
            dx, dy = round(delta.x()), round(delta.y())
            self._pan_rest = QPointF(delta.x() - dx, delta.y() - dy)
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - dx)
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - dy)
            event.accept()
            return
        if self.paint_mode:
            pos = self.mapToScene(event.position().toPoint())
            self.hovered.emit(pos)
            if self._painting:
                self.painted.emit("move", pos, event.modifiers().value)
                event.accept()
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._pan_start is not None and event.button() in self.pan_buttons:
            self._pan_start = None
            self.unsetCursor()
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._painting:
            self._painting = False
            self.painted.emit("release", self.mapToScene(event.position().toPoint()), event.modifiers().value)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._press_pos is not None:
            moved = (event.position() - self._press_pos).manhattanLength()
            self._press_pos = None
            if moved <= self.CLICK_SLOP:
                self.clicked.emit(self.mapToScene(event.position().toPoint()))
        super().mouseReleaseEvent(event)
