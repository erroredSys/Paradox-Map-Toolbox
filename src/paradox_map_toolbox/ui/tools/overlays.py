"""Things the Tools tab draws on top of the map: railways and supply hubs, victory points,
adjacencies, trees.bmp and the tools' own markers (brush outline, rail being drawn...)."""
from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QBrush, QColor, QFont, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import (QGraphicsEllipseItem, QGraphicsItem, QGraphicsPathItem, QGraphicsRectItem,
                             QGraphicsSimpleTextItem)

from ...core.map_extras import province_centres
from ..qt_numpy import rgba_to_qimage

ADJ_COLORS = {"sea": QColor(90, 200, 255), "impassable": QColor(255, 80, 80), "": QColor(120, 255, 120),
              "lake": QColor(160, 160, 255)}


def _pen(color: QColor, width: float, style=Qt.PenStyle.SolidLine) -> QPen:
    pen = QPen(color, width)
    pen.setCosmetic(True)
    pen.setStyle(style)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    return pen


class OverlayGroup:
    """A set of scene items that are shown, hidden and rebuilt together."""

    def __init__(self, scene, z: float) -> None:
        self.scene, self.z = scene, z
        self.items: list = []
        self.visible = False
        self.built_for = None

    def clear(self) -> None:
        for item in self.items:
            if item.scene() is self.scene:
                self.scene.removeItem(item)
        self.items = []
        self.built_for = None

    def add(self, item) -> None:
        item.setZValue(self.z)
        item.setVisible(self.visible)
        if item.scene() is None:
            self.scene.addItem(item)
        self.items.append(item)

    def set_visible(self, on: bool) -> None:
        self.visible = on
        for item in self.items:
            item.setVisible(on)

    def forget_scene(self) -> None:
        """The scene was cleared (a new map): the items are gone."""
        self.items = []
        self.built_for = None


def _seam(width: int, ax: float, bx: float) -> bool:
    return abs(ax - bx) > width / 2


def build_rails(group: OverlayGroup, model, edges: dict, hubs, highlight: set | None = None) -> None:
    group.clear()
    centre = province_centres(model)
    width = model.size[0]
    by_level: dict[int, QPainterPath] = {}
    for (a, b), lv in edges.items():
        if a not in centre or b not in centre:
            continue
        (ax, ay), (bx, by) = centre[a], centre[b]
        if _seam(width, ax, bx):
            continue
        path = by_level.setdefault(max(1, min(int(lv), 5)), QPainterPath())
        path.moveTo(ax + 0.5, ay + 0.5)
        path.lineTo(bx + 0.5, by + 0.5)
    for level, path in sorted(by_level.items()):
        for colour, extra in ((QColor(255, 255, 255, 170), 2.0), (QColor(25, 25, 25), 0.0)):
            group.add(_path_item(path, _pen(colour, 1.4 + 0.7 * level + extra)))
    for p in hubs:
        if p not in centre:
            continue
        x, y = centre[p]
        dot = QGraphicsEllipseItem(-4, -4, 8, 8)
        dot.setPos(x + 0.5, y + 0.5)
        dot.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        dot.setBrush(QBrush(QColor(255, 210, 0)))
        dot.setPen(QPen(QColor(20, 20, 20), 1))
        dot.setToolTip(f"Supply hub in province {p}")
        group.add(dot)
    group.built_for = (model.index, id(edges), id(hubs))


def _path_item(path: QPainterPath, pen: QPen) -> QGraphicsPathItem:
    item = QGraphicsPathItem(path)
    item.setPen(pen)
    return item


def build_vps(group: OverlayGroup, model, names: dict) -> None:
    group.clear()
    centre = province_centres(model)
    font = QFont()
    font.setPointSizeF(7.5)
    font.setBold(True)
    for st in model.states.values():
        for p, value in st.victory_points.items():
            if p not in centre:
                continue
            x, y = centre[p]
            big = value >= 10
            size = 9 if big else 6
            mark = QGraphicsRectItem(-size / 2, -size / 2, size, size)
            mark.setRotation(45)
            mark.setPos(x + 0.5, y + 0.5)
            mark.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            mark.setBrush(QBrush(QColor(255, 255, 255) if big else QColor(230, 230, 230)))
            mark.setPen(QPen(QColor(10, 10, 10), 1))
            name = names.get(p, "")
            mark.setToolTip(f"{name + ': ' if name else ''}{value:g} victory point(s) (province {p}, state {st.id})")
            group.add(mark)
            text = QGraphicsSimpleTextItem(f"{value:g}" + (f" {name}" if name and big else ""))
            text.setFont(font)
            text.setBrush(QBrush(QColor(255, 255, 255)))
            text.setPen(QPen(QColor(0, 0, 0), 0.6))
            text.setPos(x + 0.5, y + 0.5)
            text.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            text.setTransform(text.transform().translate(6, -6))
            group.add(text)
    group.built_for = (model.index, id(model.states), id(names))


def adjacency_points(model, row) -> tuple[QPointF, QPointF] | None:
    centre = province_centres(model)
    h = model.size[1]
    if row.start_x >= 0 and row.start_y >= 0:
        a = QPointF(row.start_x + 0.5, h - 1 - row.start_y + 0.5)
    elif row.frm in centre:
        a = QPointF(centre[row.frm][0] + 0.5, centre[row.frm][1] + 0.5)
    else:
        return None
    if row.stop_x >= 0 and row.stop_y >= 0:
        b = QPointF(row.stop_x + 0.5, h - 1 - row.stop_y + 0.5)
    elif row.to in centre:
        b = QPointF(centre[row.to][0] + 0.5, centre[row.to][1] + 0.5)
    else:
        return None
    return a, b


def build_adjacencies(group: OverlayGroup, model, rows, bad: set[int], selected: int | None) -> None:
    group.clear()
    centre = province_centres(model)
    for i, r in enumerate(rows):
        pts = adjacency_points(model, r)
        if pts is None:
            continue
        a, b = pts
        path = QPainterPath(a)
        if r.through in centre:
            tx, ty = centre[r.through]
            path.quadTo(QPointF(tx + 0.5, ty + 0.5), b)
        else:
            path.lineTo(b)
        colour = QColor(255, 60, 200) if i in bad else ADJ_COLORS.get(r.kind, QColor(255, 255, 255))
        width = 4.0 if i == selected else 2.2
        group.add(_path_item(path, _pen(QColor(0, 0, 0, 170), width + 2)))
        item = _path_item(path, _pen(colour, width, Qt.PenStyle.DashLine if r.kind == "impassable" else Qt.PenStyle.SolidLine))
        item.setToolTip(f"Adjacency {i + 1}: {r.frm} -> {r.to} ({r.kind or 'land'})"
                        + (f" through {r.through}" if r.through >= 0 else "") + (f", rule {r.rule}" if r.rule else "")
                        + (f"\n{r.comment}" if r.comment else ""))
        group.add(item)
        for p in (a, b):
            dot = QGraphicsEllipseItem(-3, -3, 6, 6)
            dot.setPos(p)
            dot.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            dot.setBrush(QBrush(colour))
            dot.setPen(QPen(QColor(0, 0, 0), 1))
            group.add(dot)
    group.built_for = (model.index, id(rows), frozenset(bad), selected)


def build_trees(group: OverlayGroup, model, idx: np.ndarray, palette: np.ndarray) -> None:
    group.clear()
    rgba = np.zeros(idx.shape + (4,), np.uint8)
    rgba[..., :3] = palette[idx]
    rgba[..., 3] = np.where(idx > 0, 210, 0)
    item = group.scene.addPixmap(QPixmap.fromImage(rgba_to_qimage(rgba)))
    item.setTransformationMode(Qt.TransformationMode.FastTransformation)
    w, h = model.size
    item.setTransform(item.transform().scale(w / idx.shape[1], h / idx.shape[0]))
    group.add(item)
    group.built_for = (model.index, id(idx))


class Markers:
    """The active tool's own markers: brush circle, rail being drawn, picked provinces."""

    def __init__(self, scene) -> None:
        self.scene = scene
        self.brush = QGraphicsEllipseItem()
        self.brush.setPen(_pen(QColor(255, 255, 255), 1.2))
        self.brush.setZValue(10)
        self.brush.hide()
        scene.addItem(self.brush)
        self.group = OverlayGroup(scene, 9.5)
        self.group.visible = True

    def rebind(self, scene) -> None:
        """After scene.clear(): put the brush back."""
        self.scene = scene
        self.brush = QGraphicsEllipseItem()
        self.brush.setPen(_pen(QColor(255, 255, 255), 1.2))
        self.brush.setZValue(10)
        self.brush.hide()
        scene.addItem(self.brush)
        self.group = OverlayGroup(scene, 9.5)
        self.group.visible = True

    def show_brush(self, x: float, y: float, radius: float) -> None:
        self.brush.setRect(QRectF(x - radius, y - radius, 2 * radius, 2 * radius))
        self.brush.show()

    def hide_brush(self) -> None:
        self.brush.hide()

    def set_points(self, model, provinces: list[int], path: list[int] | None = None,
                   colour: QColor = QColor(126, 170, 208)) -> None:
        """Dots on some provinces and an optional line through others."""
        self.group.clear()
        centre = province_centres(model)
        if path and len(path) > 1:
            pp = QPainterPath()
            first = True
            for p in path:
                if p not in centre:
                    continue
                x, y = centre[p]
                if first:
                    pp.moveTo(x + 0.5, y + 0.5)
                    first = False
                else:
                    pp.lineTo(x + 0.5, y + 0.5)
            self.group.add(_path_item(pp, _pen(colour, 3.0, Qt.PenStyle.DashLine)))
        for i, p in enumerate(provinces):
            if p not in centre:
                continue
            x, y = centre[p]
            dot = QGraphicsEllipseItem(-5, -5, 10, 10)
            dot.setPos(x + 0.5, y + 0.5)
            dot.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            dot.setBrush(QBrush(colour))
            dot.setPen(QPen(QColor(0, 0, 0), 1.5))
            self.group.add(dot)
            label = QGraphicsSimpleTextItem(str(i + 1) if len(provinces) > 1 else "")
            label.setBrush(QBrush(QColor(255, 255, 255)))
            label.setPos(x + 0.5, y + 0.5)
            label.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            label.setTransform(label.transform().translate(7, -8))
            self.group.add(label)

    def clear(self) -> None:
        self.group.clear()
