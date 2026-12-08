"""Info boxes: small panels drawn on the map for the active tool, one per state (buildings,
ownership, development...), supply hub, railway line, victory point or adjacency.

Boxes keep their size on screen while zooming. Where they would overlap, the less important
ones (smaller states, lower values) are hidden until you zoom in. A box with more rows than fit
scrolls with the mouse wheel (the map zooms when the wheel is used anywhere else).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import QGraphicsItem

from ...core import map_extras as mx
from ...core import tools_defs as td
from ...core.game_icons import ICON_DIR

ICON = 16
_pixmaps: dict[str, QPixmap | None] = {}


def icon(name: str) -> QPixmap | None:
    """A game icon from assets/icons, scaled to ICON px high (None if it isn't there)."""
    if name not in _pixmaps:
        path = ICON_DIR / f"{name}.png"
        pix = QPixmap(str(path)) if path.is_file() else QPixmap()
        if pix.isNull():
            _pixmaps[name] = None
        else:
            _pixmaps[name] = pix.scaled(ICON, ICON, Qt.AspectRatioMode.KeepAspectRatio,
                                        Qt.TransformationMode.SmoothTransformation)
    return _pixmaps[name]


def building_icon(d: td.BuildingDef | None) -> QPixmap | None:
    return icon(f"building_{d.icon_frame:02d}") if d is not None and d.icon_frame else None


@dataclass
class Entry:
    """One row (list box) or cell (grid box)."""
    icon: QPixmap | QColor | None
    label: str
    value: str = ""
    tip: str = ""
    highlight: bool = False
    colour: QColor | None = None   # text colour (None = default)


BG = QColor(18, 20, 26, 225)
BORDER = QColor(110, 120, 140)
TEXT = QColor(235, 235, 235)
DIM = QColor(165, 170, 180)
HILITE = QColor(255, 200, 60)


def _fonts():
    f = QFont()
    f.setPointSizeF(8.0)
    b = QFont(f)
    b.setBold(True)
    return f, b


class InfoBox(QGraphicsItem):
    """A box of rows (list) or icon cells (grid), centred on a map point, same size at any zoom."""
    PAD = 4
    ROW_H = 18
    CELL_W = 44
    MAX_ROWS = 5

    def __init__(self, title: str, entries: list[Entry], grid: int = 0, accent: QColor | None = None,
                 max_rows: int | None = None, empty: str = "") -> None:
        super().__init__()
        self.title, self.entries, self.grid, self.accent = title, entries, grid, accent
        self.empty = empty
        self.offset = 0
        self.max_rows = max_rows or self.MAX_ROWS
        self.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        self.setAcceptHoverEvents(True)
        font, bold = _fonts()
        fm, fb = QFontMetrics(font), QFontMetrics(bold)
        if grid:
            cols = max(1, min(grid, len(entries)))
            body_w = cols * self.CELL_W
            self.rows = (len(entries) + grid - 1) // grid
        else:
            label_w = max((fm.horizontalAdvance(e.label) for e in entries), default=0)
            value_w = max((fm.horizontalAdvance(e.value) for e in entries), default=0)
            has_icon = any(e.icon is not None for e in entries)
            body_w = (ICON + 4 if has_icon else 0) + label_w + (8 + value_w if value_w else 0)
            self.rows = len(entries)
        if not entries and empty:
            body_w = fm.horizontalAdvance(empty)
            self.rows = 1
        title_w = fb.horizontalAdvance(title) if title else 0
        self.w = float(min(max(body_w, title_w, 30) + 2 * self.PAD + (6 if self.scrollable else 0), 260))
        self.title_h = (fb.height() + 2) if title else 0
        self.h = float(self.title_h + min(self.rows, self.max_rows) * self.ROW_H + 2 * self.PAD)
        self._rect = QRectF(-self.w / 2, -self.h / 2, self.w, self.h)

    @property
    def scrollable(self) -> bool:
        return self.rows > self.max_rows

    def boundingRect(self) -> QRectF:  # noqa: N802 - Qt name
        return self._rect.adjusted(-1, -1, 1, 1)

    def scroll(self, steps: int) -> bool:
        """Scroll by whole rows; False if the box doesn't scroll."""
        if not self.scrollable:
            return False
        new = max(0, min(self.rows - self.max_rows, self.offset + steps))
        if new != self.offset:
            self.offset = new
            self.update()
        return True

    def _entry_at(self, pos: QPointF) -> Entry | None:
        x = pos.x() - self._rect.left() - self.PAD
        y = pos.y() - self._rect.top() - self.PAD - self.title_h
        if y < 0:
            return None
        row = int(y // self.ROW_H) + self.offset
        i = row * self.grid + int(x // self.CELL_W) if self.grid else row
        return self.entries[i] if 0 <= i < len(self.entries) else None

    def hoverMoveEvent(self, event) -> None:  # noqa: N802 - Qt name
        e = self._entry_at(event.pos())
        tip = (e.tip or (f"{e.label}: {e.value}" if e.value else e.label)) if e else self.title
        if self.scrollable:
            tip += f"\n(scroll for more: {self.rows - self.max_rows} more row(s))" if self.offset == 0 else ""
        self.setToolTip(tip)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        font, bold = _fonts()
        r = self._rect
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(self.accent or BORDER, 1.2))
        painter.setBrush(QBrush(BG))
        painter.drawRoundedRect(r, 4, 4)
        x0, y = r.left() + self.PAD, r.top() + self.PAD
        inner_w = self.w - 2 * self.PAD - (6 if self.scrollable else 0)
        if self.title:
            painter.setFont(bold)
            painter.setPen(TEXT)
            painter.drawText(QRectF(x0, y, inner_w, self.title_h), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                             QFontMetrics(bold).elidedText(self.title, Qt.TextElideMode.ElideRight, int(inner_w)))
            y += self.title_h
        painter.setFont(font)
        fm = QFontMetrics(font)
        if not self.entries and self.empty:
            painter.setPen(DIM)
            painter.drawText(QRectF(x0, y, inner_w, self.ROW_H), Qt.AlignmentFlag.AlignVCenter, self.empty)
        visible = range(self.offset, min(self.rows, self.offset + self.max_rows))
        for vis, row in enumerate(visible):
            ry = y + vis * self.ROW_H
            if self.grid:
                for c in range(self.grid):
                    i = row * self.grid + c
                    if i >= len(self.entries):
                        break
                    e = self.entries[i]
                    cell = QRectF(x0 + c * self.CELL_W, ry, self.CELL_W - 2, self.ROW_H - 1)
                    if e.highlight:
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.setBrush(QColor(255, 200, 60, 70))
                        painter.drawRoundedRect(cell, 3, 3)
                    ix = self._draw_icon(painter, e.icon, cell.left() + 1, ry + (self.ROW_H - ICON) / 2)
                    painter.setPen(HILITE if e.highlight else (e.colour or TEXT))
                    painter.drawText(QRectF(ix, ry, cell.right() - ix, self.ROW_H),
                                     Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, e.value or e.label)
            else:
                e = self.entries[row]
                line = QRectF(x0, ry, inner_w, self.ROW_H)
                if e.highlight:
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(255, 200, 60, 60))
                    painter.drawRoundedRect(line, 3, 3)
                ix = self._draw_icon(painter, e.icon, x0, ry + (self.ROW_H - ICON) / 2) if e.icon is not None else x0
                painter.setPen(HILITE if e.highlight else (e.colour or TEXT))
                vw = fm.horizontalAdvance(e.value)
                painter.drawText(QRectF(ix, ry, line.right() - ix - vw - 6, self.ROW_H),
                                 Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                                 fm.elidedText(e.label, Qt.TextElideMode.ElideRight, int(line.right() - ix - vw - 6)))
                if e.value:
                    painter.setPen(HILITE if e.highlight else TEXT)
                    painter.drawText(QRectF(ix, ry, line.right() - ix, self.ROW_H),
                                     Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, e.value)
        if self.scrollable:
            track = QRectF(r.right() - self.PAD - 3, y, 3, self.max_rows * self.ROW_H)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 255, 255, 40))
            painter.drawRoundedRect(track, 1.5, 1.5)
            frac, start = self.max_rows / self.rows, self.offset / self.rows
            painter.setBrush(QColor(255, 255, 255, 160))
            painter.drawRoundedRect(QRectF(track.left(), track.top() + start * track.height(), 3,
                                           max(6.0, frac * track.height())), 1.5, 1.5)

    @staticmethod
    def _draw_icon(painter: QPainter, ic, x: float, y: float) -> float:
        if isinstance(ic, QPixmap):
            painter.drawPixmap(int(x + (ICON - ic.width()) / 2), int(y + (ICON - ic.height()) / 2), ic)
            return x + ICON + 3
        if isinstance(ic, QColor):
            painter.setPen(QPen(QColor(0, 0, 0), 1))
            painter.setBrush(ic)
            painter.drawRect(QRectF(x + 2, y + 2, ICON - 4, ICON - 4))
            return x + ICON + 3
        return x


class InfoLayer:
    """All the boxes for the current tool, and which of them fit on screen."""
    Z = 20.0

    def __init__(self, scene) -> None:
        self.scene = scene
        self.boxes: list[tuple[InfoBox, float]] = []   # (box, priority)
        self.visible = True
        self.built_for = None

    def forget_scene(self, scene) -> None:
        self.scene = scene
        self.boxes = []
        self.built_for = None

    def clear(self) -> None:
        for box, _p in self.boxes:
            if box.scene() is self.scene:
                self.scene.removeItem(box)
        self.boxes = []
        self.built_for = None

    def set_boxes(self, boxes: list[tuple[InfoBox, QPointF, float]], key) -> None:
        self.clear()
        for box, pos, priority in boxes:
            box.setPos(pos)
            box.setZValue(self.Z + min(priority, 1e9) * 1e-12)
            box.setVisible(False)
            self.scene.addItem(box)
            self.boxes.append((box, priority))
        self.built_for = key

    def set_visible(self, on: bool) -> None:
        self.visible = on
        if not on:
            for box, _p in self.boxes:
                box.setVisible(False)

    def layout(self, view) -> None:
        """Show the boxes that fit in the view without overlapping, most important first."""
        if not self.boxes:
            return
        if not self.visible:
            return
        t = view.viewportTransform()
        vw, vh = view.viewport().width(), view.viewport().height()
        n = len(self.boxes)
        xs = np.empty(n)
        ys = np.empty(n)
        for i, (box, _p) in enumerate(self.boxes):
            p = box.pos()
            xs[i], ys[i] = p.x(), p.y()
        sx = t.m11() * xs + t.m21() * ys + t.dx()
        sy = t.m12() * xs + t.m22() * ys + t.dy()
        order = sorted(range(n), key=lambda i: -self.boxes[i][1])
        cell = 96
        grid: dict[tuple[int, int], list[tuple[float, float, float, float]]] = {}
        for i in order:
            box = self.boxes[i][0]
            x, y = sx[i], sy[i]
            hw, hh = box.w / 2 + 2, box.h / 2 + 2
            l, r, tp, b = x - hw, x + hw, y - hh, y + hh
            if r < 0 or l > vw or b < 0 or tp > vh:
                box.setVisible(False)
                continue
            cells = [(cx, cy) for cx in range(int(l // cell), int(r // cell) + 1)
                     for cy in range(int(tp // cell), int(b // cell) + 1)]
            hit = False
            for c in cells:
                for (ol, orr, ot, ob) in grid.get(c, ()):
                    if l < orr and r > ol and tp < ob and b > ot:
                        hit = True
                        break
                if hit:
                    break
            box.setVisible(not hit)
            if not hit:
                for c in cells:
                    grid.setdefault(c, []).append((l, r, tp, b))

    def box_at(self, view, pos) -> InfoBox | None:
        for item in view.items(pos):
            while item is not None and not isinstance(item, InfoBox):
                item = item.parentItem()
            if isinstance(item, InfoBox) and item.isVisible():
                return item
        return None


# ---- What each tool shows ------------------------------------------------------------------------

def _num(v: float) -> str:
    v = float(v)
    if abs(v) >= 1e6:
        return f"{v / 1e6:.1f}M".replace(".0M", "M")
    if abs(v) >= 1e4:
        return f"{v / 1e3:.0f}k"
    return f"{v:g}"


def _pretty(name: str) -> str:
    return name.replace("_", " ").capitalize()


def state_anchors(model) -> dict[int, tuple[QPointF, float]]:
    """State id -> (a point inside the state near its middle, its size in pixels)."""
    key = (id(model.states), id(model.index))
    cache = getattr(model.index, "_info_anchor", None)
    if cache is not None and cache[0] == key:
        return cache[1]
    centre = mx.province_centres(model)
    area = np.bincount(model.index.inverse.ravel(), minlength=len(model.index.colors))
    parea: dict[int, int] = {}
    for u, p in enumerate(model.province_of.tolist()):
        parea[p] = parea.get(p, 0) + int(area[u])
    out = {}
    for sid, st in model.states.items():
        pts = [(centre[p], parea.get(p, 1)) for p in st.provinces if p in centre]
        if not pts:
            continue
        tot = sum(a for _c, a in pts)
        mx_ = sum(c[0] * a for c, a in pts) / tot
        my_ = sum(c[1] * a for c, a in pts) / tot
        (cx, cy), _a = min(pts, key=lambda ca: (ca[0][0] - mx_) ** 2 + (ca[0][1] - my_) ** 2)
        out[sid] = (QPointF(cx + 0.5, cy + 0.5), float(tot))
    try:
        model.index._info_anchor = (key, out)
    except AttributeError:
        pass
    return out


def _state_title(model, st) -> str:
    names = td.state_names(model.files)
    name = names.get(st.name, st.name)
    if name.startswith("STATE_"):
        name = f"State {st.id}"
    return f"{name} ({st.id})"


def _country(model, tag: str | None) -> QColor:
    rgb = model.country_colors.get(tag) if tag else None
    return QColor(*rgb) if rgb else QColor(90, 90, 90)


def boxes_for_tool(tool: str, model, ctx: dict) -> list[tuple[InfoBox, QPointF, float]]:
    """The boxes the given tool shows. ctx has what the workspace knows: picked building,
    category colours, railways, supply hubs, adjacency rows and their check results..."""
    fn = {"select": _select, "building": _buildings, "rail": _rails, "supply": _supply, "vp": _vps,
          "owner": _owners, "category": _categories, "gameplay": _gameplay, "adj": _adjacencies}.get(tool)
    return fn(model, ctx) if fn else []


def _land_states(model):
    anchors = state_anchors(model)
    water = {int(p) for p, w in zip(model.province_of.tolist(), np.asarray(model.water_of, bool).tolist()) if w}
    for sid, st in model.states.items():
        if sid in anchors and not all(p in water for p in st.provinces):
            yield st, anchors[sid]


def _select(model, ctx):
    defs = {d.name: d for d in td.building_defs(model.files)}
    out = []
    for st, (pos, area) in _land_states(model):
        rows = [Entry(_country(model, st.owner), "Owner", st.owner or "none")]
        if st.controller and st.controller != st.owner:
            rows.append(Entry(_country(model, st.controller), "Controller", st.controller))
        rows.append(Entry(icon("state"), "Category", _pretty(st.category) if st.category else "none"))
        rows.append(Entry(icon("manpower"), "Manpower", _num(st.manpower)))
        rows.append(Entry(building_icon(defs.get("infrastructure")) or icon("infrastructure"), "Infrastructure",
                          str(st.buildings.get("infrastructure", 0))))
        rows.append(Entry(icon("civ_factory"), "Civilian factories", str(st.buildings.get("industrial_complex", 0))))
        rows.append(Entry(icon("mil_factory"), "Military factories", str(st.buildings.get("arms_factory", 0))))
        if st.victory_points:
            rows.append(Entry(icon("victory_point"), "Victory points", _num(sum(st.victory_points.values()))))
        if st.cores:
            rows.append(Entry(None, "Cores", ", ".join(st.cores)))
        out.append((InfoBox(_state_title(model, st), rows), pos, area))
    return out


def _buildings(model, ctx):
    defs = td.building_defs(model.files)
    by_name = {d.name: d for d in defs}
    order = {d.name: i for i, d in enumerate(defs)}
    picked = ctx.get("building")
    out = []
    for st, (pos, area) in _land_states(model):
        cells = []
        for name, lv in sorted(st.buildings.items(), key=lambda kv: order.get(kv[0], 999)):
            if lv:
                d = by_name.get(name)
                cells.append(Entry(building_icon(d) or icon("fort"), _pretty(name), _num(lv),
                                   f"{_pretty(name)}: level {lv:g}", name == picked))
        prov: dict[str, list[int]] = {}
        for _p, b in st.province_buildings.items():
            for name, lv in b.items():
                if lv:
                    prov.setdefault(name, []).append(lv)
        for name, lvs in sorted(prov.items(), key=lambda kv: order.get(kv[0], 999)):
            d = by_name.get(name)
            cells.append(Entry(building_icon(d) or icon("fort"), _pretty(name), _num(sum(lvs)),
                               f"{_pretty(name)}: total level {sum(lvs):g} in {len(lvs)} province(s)", name == picked))
        accent = HILITE if any(c.highlight for c in cells) else None
        out.append((InfoBox(_state_title(model, st), cells, grid=4, accent=accent, max_rows=3, empty="No buildings"),
                    pos, area))
    return out


RAIL_COLOURS = {1: QColor(170, 170, 170), 2: QColor(120, 200, 255), 3: QColor(120, 255, 140),
                4: QColor(255, 210, 80), 5: QColor(255, 120, 80)}


def _rail_levels_at(edges: dict) -> dict[int, int]:
    best: dict[int, int] = {}
    for (a, b), lv in edges.items():
        best[a] = max(best.get(a, 0), int(lv))
        best[b] = max(best.get(b, 0), int(lv))
    return best


def _hub_boxes(model, ctx, priority: float, compact: bool = False):
    edges, hubs = ctx.get("edges") or {}, ctx.get("hubs") or set()
    centre = mx.province_centres(model)
    levels = _rail_levels_at(edges)
    state_of = {p: st for st in model.states.values() for p in st.provinces}
    vp_names = ctx.get("vp_names") or {}
    defs = {d.name: d for d in td.building_defs(model.files)}
    out = []
    for p in sorted(hubs):
        if p not in centre:
            continue
        st = state_of.get(p)
        lv = levels.get(p, 0)
        x, y = centre[p]
        if compact:
            e = Entry(icon("supply_hub"), "", str(lv) if lv else "-",
                      f"Supply hub {p}: railway level {lv}" if lv else f"Supply hub {p}: no railway",
                      colour=RAIL_COLOURS.get(lv, QColor(255, 120, 120)))
            out.append((InfoBox("", [e], grid=1, accent=QColor(255, 210, 0)), QPointF(x + 0.5, y + 0.5),
                        priority + lv))
            continue
        rows = [Entry(icon("railway"), "Railway level", str(lv) if lv else "no railway",
                      colour=None if lv else QColor(255, 120, 120))]
        if st is not None:
            rows.append(Entry(building_icon(defs.get("infrastructure")) or icon("infrastructure"), "Infrastructure",
                              str(st.buildings.get("infrastructure", 0))))
            nb = st.province_buildings.get(p, {}).get("naval_base", 0)
            if nb:
                rows.append(Entry(building_icon(defs.get("naval_base")), "Naval base", str(nb)))
        name = vp_names.get(p) or (_state_title(model, st) if st else "")
        title = f"Supply hub {p}" + (f" - {name}" if name else "")
        out.append((InfoBox(title, rows, accent=QColor(255, 210, 0)), QPointF(x + 0.5, y + 0.5),
                    priority + lv))
    return out


def _rails(model, ctx):
    from ...core.railways import _chains
    edges, hubs = ctx.get("edges") or {}, ctx.get("hubs") or set()
    centre = mx.province_centres(model)
    out = []
    for line in _chains(edges, set(hubs)):
        if len(line) < 2:
            continue
        lv = int(edges.get((min(line[0], line[1]), max(line[0], line[1])), 1))
        mid = line[len(line) // 2] if len(line) > 2 else None
        if mid is not None and mid in centre:
            x, y = centre[mid]
        elif line[0] in centre and line[1] in centre:
            x = (centre[line[0]][0] + centre[line[1]][0]) / 2
            y = (centre[line[0]][1] + centre[line[1]][1]) / 2
        else:
            continue
        e = Entry(icon("railway"), "", str(lv), f"Railway level {lv}, {len(line)} provinces "
                  f"({line[0]} to {line[-1]})", colour=RAIL_COLOURS.get(lv))
        box = InfoBox("", [e], grid=1, accent=RAIL_COLOURS.get(lv))
        out.append((box, QPointF(x + 0.5, y + 0.5), lv * 10 + len(line) * 0.01))
    out += _hub_boxes(model, ctx, 1000.0, compact=True)
    return out


def _supply(model, ctx):
    return _hub_boxes(model, ctx, 0.0)


def _vps(model, ctx):
    centre = mx.province_centres(model)
    names = ctx.get("vp_names") or {}
    out = []
    for st in model.states.values():
        for p, v in st.victory_points.items():
            if p not in centre:
                continue
            x, y = centre[p]
            e = Entry(icon("victory_point"), names.get(p, f"Province {p}"), _num(v),
                      f"{names.get(p, f'Province {p}')}: {v:g} victory point(s), state {st.id}")
            out.append((InfoBox("", [e]), QPointF(x + 0.5, y + 0.5), float(v)))
    return out


def _owners(model, ctx):
    out = []
    for st, (pos, area) in _land_states(model):
        rows = [Entry(_country(model, st.owner), "Owner", st.owner or "none")]
        if st.controller and st.controller != st.owner:
            rows.append(Entry(_country(model, st.controller), "Controller", st.controller))
        for tag in st.cores:
            rows.append(Entry(_country(model, tag), "Core", tag))
        for tag in st.claims:
            rows.append(Entry(_country(model, tag), "Claim", tag, colour=DIM))
        out.append((InfoBox(_state_title(model, st), rows, accent=_country(model, st.owner)), pos, area))
    return out


def _categories(model, ctx):
    colours = ctx.get("category_colors") or {}
    slots = td.category_slots(model.files, colours)
    shares = {d.name for d in td.building_defs(model.files) if d.shares_slots}
    out = []
    for st, (pos, area) in _land_states(model):
        cat = st.category
        rgb = colours.get(cat)
        rows = [Entry(QColor(*rgb) if rgb else None, _pretty(cat) if cat else "No category", "")]
        if cat in slots:
            used = sum(v for k, v in st.buildings.items() if k in shares)
            rows.append(Entry(icon("civ_factory"), "Building slots", f"{used:g}/{slots[cat]}",
                              colour=QColor(255, 120, 120) if used > slots[cat] else None))
        out.append((InfoBox(_state_title(model, st), rows, accent=QColor(*rgb) if rgb else None), pos, area))
    return out


def _gameplay(model, ctx):
    from ...core.terrain import GAMEPLAY_COLORS
    colours = dict(GAMEPLAY_COLORS, **(ctx.get("terrain_colors") or {}))
    info = model.province_info
    out = []
    for st, (pos, area) in _land_states(model):
        counts: dict[str, int] = {}
        for p in st.provinces:
            t = (info.get(p) or {}).get("terrain", "unknown") or "unknown"
            counts[t] = counts.get(t, 0) + 1
        rows = []
        for t, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            rgb = colours.get(t)
            rows.append(Entry(QColor(*rgb) if rgb else None, _pretty(t), str(n),
                              f"{_pretty(t)}: {n} province(s)"))
        out.append((InfoBox(_state_title(model, st), rows), pos, area))
    return out


def _adjacencies(model, ctx):
    from .overlays import ADJ_COLORS, adjacency_points
    rows_ = ctx.get("adj_rows") or []
    status = ctx.get("adj_status") or {}
    selected = ctx.get("adj_selected")
    out = []
    for i, r in enumerate(rows_):
        pts = adjacency_points(model, r)
        if pts is None:
            continue
        a, b = pts
        level, text = status.get(i, ("", ""))
        colour = ADJ_COLORS.get(r.kind, QColor(255, 255, 255))
        rows = [Entry(colour, "Type", r.kind or "land"), Entry(None, "From / to", f"{r.frm} / {r.to}")]
        if r.through >= 0:
            rows.append(Entry(None, "Through", str(r.through)))
        if r.rule:
            rows.append(Entry(None, "Rule", r.rule))
        if level:
            rows.append(Entry(None, level.capitalize(), "", text,
                              colour=QColor(255, 90, 90) if level == "error" else QColor(255, 200, 90)))
        accent = QColor(255, 60, 200) if level == "error" else (HILITE if i == selected else colour)
        mid = QPointF((a.x() + b.x()) / 2, (a.y() + b.y()) / 2)
        title = f"Adjacency {i + 1}" + (f": {r.comment}" if r.comment else "")
        priority = (1e6 if i == selected else 0) + (1000 if level == "error" else 10 if level else 0)
        out.append((InfoBox(title, rows, accent=accent), mid, priority))
    return out
