"""Tools tab: the map over (nearly) the whole window, every map layer, and hand-editing tools for
railways, supply hubs, victory points, buildings, ownership, state development, gameplay and
visual terrain, trees.bmp and adjacencies.

Every edit makes a new MapModel (core.map_update.derive_model, which only re-renders what
changed) and hands it to the main window, which keeps it on the undo stack like the Edit tab's
edits. Nothing is written to the mod; File > Export writes the changed files.
"""
from __future__ import annotations

import copy
import math

import numpy as np
from PyQt6.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QKeySequence, QPixmap, QShortcut
from PyQt6.QtWidgets import (
    QButtonGroup, QCheckBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMessageBox,
    QPushButton, QScrollArea, QSizePolicy, QSplitter, QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)

from ...core import map_extras as mx
from ...core.map_extras import AdjRow
from ...core.map_layers import SEA_COLOR
from ...core.map_model import Selection, selection_overlay
from ...core.map_update import category_colours, derive_model, render_layer
from ...core.tools_checks import check_adjacencies, check_adjacency, check_rails, check_states
from ...core import tools_defs as td
from ..panels.console_panel import ConsolePanel
from ..panels.map_view import MODE_TIPS, MODES, MapView
from ..qt_numpy import rgb_to_qimage
from ..widgets.layer_dropdown import ViewportOverlay
from .info_boxes import InfoLayer, boxes_for_tool
from .overlays import Markers, OverlayGroup, build_adjacencies, build_rails, build_trees, build_vps
from . import panels as P

TOOL_MODES = MODES + (("category", "State development"), ("buildings", "Buildings"))
TOOL_TIPS = dict(MODE_TIPS, category="Each state in the colour of its state category (development level).",
                 buildings="Levels of the building picked in the Buildings tool: per state for state buildings,\n"
                           "per province for naval bases, bunkers... Brighter = higher.")

# (key, button label, tooltip, view to switch to)
TOOLS = [
    ("select", "Select", "Select provinces and states and edit them in the inspector.", None),
    ("rail", "Railways", "Draw, erase and change the level of railways.", None),
    ("supply", "Supply hubs", "Add and remove supply hubs.", None),
    ("vp", "Victory points", "Set victory points and their names.", None),
    ("building", "Buildings", "Set state and province buildings.", "buildings"),
    ("owner", "Ownership", "Give states to another country.", "countries"),
    ("category", "Development", "Set the state category (development level) of states.", "category"),
    ("gameplay", "Gameplay terrain", "Paint the terrain type of provinces (definition.csv).", "terrain"),
    ("visual", "Visual terrain", "Paint terrain.bmp, or make it from the gameplay terrain.", "terrain_bmp"),
    ("trees", "Trees", "Paint or generate trees.bmp.", None),
    ("adj", "Adjacencies", "Add, check and delete adjacencies (adjacencies.csv).", None),
]

SHIFT, CTRL, ALT = (Qt.KeyboardModifier.ShiftModifier.value, Qt.KeyboardModifier.ControlModifier.value,
                    Qt.KeyboardModifier.AltModifier.value)

# Vanilla terrain.bmp palette (for maps that don't have a terrain.bmp yet).
VANILLA_TERRAIN_PALETTE = {0: (86, 124, 27), 1: (0, 86, 6), 2: (112, 74, 31), 3: (206, 169, 99), 4: (6, 200, 11),
                           5: (255, 0, 24), 6: (134, 84, 30), 7: (252, 255, 0), 8: (73, 59, 15), 9: (75, 147, 174),
                           10: (174, 0, 255), 11: (92, 83, 76), 12: (255, 0, 240), 13: (240, 255, 0),
                           14: (8, 31, 130), 15: (8, 31, 130), 16: (255, 255, 255), 17: (132, 255, 0),
                           18: (255, 128, 0), 19: (114, 137, 105), 20: (58, 131, 82), 21: (255, 0, 127),
                           22: (0, 82, 82), 27: (27, 27, 27), 31: (243, 199, 147)}


def _box_union(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))


class ToolsWorkspace(QWidget):
    open_map_requested = pyqtSignal()
    open_project_requested = pyqtSignal()
    validate_regions = pyqtSignal()
    validate_coastal = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = None
        self.committer = lambda model, note: None   # set by the main window: keeps undo, marks unsaved
        self.orig_provider = lambda: None          # the map as loaded
        self.category_colors: dict = {}
        self.country_color_loader = lambda tag: None  # tag -> RGB from the mod's files (main window)
        self._pending_full = False
        self._shown_index = None
        self._tool_layers: dict[str, np.ndarray] = {}
        self._province: int | None = None    # selection
        self._sel_state: int | None = None
        self._sel_country: str | None = None
        self._stroke: dict | None = None
        self._rail_last: int | None = None
        self._adj_pick: list[int] = []
        self._adj_selected: int | None = None
        self._adj_status: dict[int, tuple[str, str]] = {}
        self._painted_provinces: set[int] = set()
        self._router = None
        self._router_key = None
        self._temp_items: list = []

        self.map_view = MapView(modes=TOOL_MODES, mode_tips=TOOL_TIPS)
        self.map_view.rails_check.hide()  # this tab draws its own (editable) railways
        self.map_view.view.paint_mode = True
        self.map_view.map_painted.connect(self._on_painted)
        self.map_view.view.hovered.connect(self._on_hover)
        self.map_view.mode_changed.connect(self._on_mode_changed)
        self.map_view.open_map_requested.connect(self.open_map_requested)
        self.map_view.open_project_requested.connect(self.open_project_requested)
        self.map_view.validate_regions.connect(self.validate_regions)
        self.map_view.validate_coastal.connect(self.validate_coastal)
        self.console = ConsolePanel()
        self.map_view.layer_note.connect(lambda text, warn: (self.console.warn if warn else self.console.info)(text))

        scene = self.map_view.scene
        self.rails = OverlayGroup(scene, 0.95)
        self.vps = OverlayGroup(scene, 0.97)
        self.adjs = OverlayGroup(scene, 0.98)
        self.trees = OverlayGroup(scene, 0.92)
        self.markers = Markers(scene)
        self.info = InfoLayer(scene)
        self._info_timer = QTimer(self)
        self._info_timer.setSingleShot(True)
        self._info_timer.setInterval(40)
        self._info_timer.timeout.connect(lambda: self.info.layout(self.map_view.view))
        self.map_view.view.view_changed.connect(self._info_timer.start)
        self.map_view.view.wheel_hook = self._info_wheel
        self.overlay_checks: dict[str, QCheckBox] = {}
        for key, label, tip in (("rails", "Railways", "Railways and supply hubs (as they'll be exported)."),
                                ("vps", "Victory points", "Victory point markers with their values."),
                                ("adjs", "Adjacencies", "Adjacencies: blue = sea crossing/canal, red dashed = impassable,\n"
                                                        "green = land, magenta = has an error."),
                                ("trees", "Trees", "trees.bmp drawn over the map."),
                                ("info", "Info boxes", "Boxes on the map with what the selected tool works on: buildings\n"
                                                       "per state, railway levels, supply hubs, owners, development...\n"
                                                       "Scroll the mouse wheel over a box to see more rows. Boxes that\n"
                                                       "would overlap are hidden until you zoom in.")):
            check = QCheckBox(label)
            check.setToolTip(tip)
            check.setEnabled(False)
            check.toggled.connect(self._update_overlays)
            self.map_view.add_bar_widget(check)
            self.overlay_checks[key] = check
        self.overlay_checks["info"].setChecked(True)

        # Hover read-out, bottom-right of the map.
        self.hover_box = ViewportOverlay(self.map_view.view, "bottom-right")
        self.hover_label = QLabel("")
        self.hover_box.add_widget(self.hover_label)
        self.hover_box.hide()

        # ---- Side panel ----
        side = QFrame()
        side.setObjectName("Panel")
        side_col = QVBoxLayout(side)
        side_col.setContentsMargins(8, 8, 8, 8)
        title = QLabel("Tools")
        title.setObjectName("PanelTitle")
        side_col.addWidget(title)
        grid = QGridLayout()
        grid.setSpacing(3)
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        self.tool_buttons: dict[str, QToolButton] = {}
        for i, (key, label, tip, _view) in enumerate(TOOLS):
            b = QToolButton()
            b.setText(label)
            b.setToolTip(tip)
            b.setCheckable(True)
            b.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            b.setMinimumHeight(26)
            self.tool_group.addButton(b, i)
            self.tool_buttons[key] = b
            grid.addWidget(b, i // 2, i % 2)
        side_col.addLayout(grid)
        self.tool_group.idClicked.connect(lambda i: self.set_tool(TOOLS[i][0]))

        self.pages = {
            "select": P.SelectPage(), "rail": P.RailPage(), "supply": P.SupplyPage(), "vp": P.VpPage(),
            "building": P.BuildingPage(), "owner": P.OwnerPage(), "category": P.CategoryPage(),
            "gameplay": P.GameplayPage(), "visual": P.VisualPage(), "trees": P.TreesPage(), "adj": P.AdjacencyPage(),
        }
        self.stack = QStackedWidget()
        for key, *_ in TOOLS:
            self.stack.addWidget(self.pages[key])
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(self.stack)
        side_col.addWidget(scroll, 3)

        side_col.addWidget(P.section("Selection"))
        self.inspector = P.Inspector()
        self.inspector.edited.connect(self._on_inspector_edit)
        insp_scroll = QScrollArea()
        insp_scroll.setWidgetResizable(True)
        insp_scroll.setFrameShape(QFrame.Shape.NoFrame)
        insp_scroll.setWidget(self.inspector)
        side_col.addWidget(insp_scroll, 2)

        row = QHBoxLayout()
        check_button = QPushButton("Check map")
        check_button.setToolTip("Check railways, supply hubs, adjacencies (province IDs, rules, types, the end line) "
                                "and states (owners, buildings, victory points).")
        check_button.clicked.connect(self.run_checks)
        row.addWidget(check_button)
        side_col.addLayout(row)
        self.issues = QListWidget()
        self.issues.setMaximumHeight(130)
        self.issues.setToolTip("Double-click an entry to zoom to it.")
        self.issues.itemDoubleClicked.connect(self._on_issue_clicked)
        side_col.addWidget(self.issues)

        left = QSplitter(Qt.Orientation.Vertical)
        left.addWidget(self.map_view)
        left.addWidget(self.console)
        left.setStretchFactor(0, 6)
        left.setStretchFactor(1, 1)
        left.setSizes([800, 110])
        main = QSplitter(Qt.Orientation.Horizontal)
        main.addWidget(left)
        main.addWidget(side)
        main.setStretchFactor(0, 5)
        main.setStretchFactor(1, 1)
        main.setSizes([1260, 340])
        layout = QHBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.addWidget(main)

        # Page signals.
        rp = self.pages["rail"]
        rp.connect_hubs.connect(self._rail_connect_hubs)
        rp.clear_all.connect(self._rail_clear)
        rp.mode.idClicked.connect(lambda _i: self._rail_finish())
        self.pages["building"].building_changed.connect(self._on_building_pick)
        self.pages["owner"].tag.currentTextChanged.connect(self._update_tag_swatch)
        self.pages["gameplay"].generate.connect(lambda: self._generate_visual(self.pages["gameplay"].gen))
        self.pages["visual"].generate.connect(lambda: self._generate_visual(self.pages["visual"].gen))
        self.pages["trees"].generate.connect(self._generate_trees)
        ap = self.pages["adj"]
        ap.start_pick.connect(self._adj_start_pick)
        ap.delete_rows.connect(self._adj_delete)
        ap.apply_row.connect(self._adj_apply_row)
        ap.validate.connect(lambda: self._adj_validate(log=True))
        ap.row_selected.connect(self._adj_select_row)

        for keys, slot in ((Qt.Key.Key_F, self.frame_selection), (Qt.Key.Key_Escape, self._escape)):
            sc = QShortcut(QKeySequence(keys), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(slot)

        self.tool = "select"
        self.tool_buttons["select"].setChecked(True)
        self.stack.setCurrentWidget(self.pages["select"])

    # ---- Model in and out --------------------------------------------------------------------

    def set_model(self, model) -> None:
        """A new map, or the map after an edit made elsewhere (Edit tab, undo): redraw everything.
        Done when the tab is shown (it's a few seconds on a big map)."""
        self.model = model
        self._stroke = None
        self._rail_last = None
        self._adj_pick = []
        self._router = None
        if self.isVisible():
            self._refresh_all()
        else:
            self._pending_full = True

    def showEvent(self, event) -> None:  # noqa: N802 - Qt name
        super().showEvent(event)
        if self._pending_full:
            QTimer.singleShot(0, self._refresh_all)

    def _refresh_all(self) -> None:
        self._pending_full = False
        model = self.model
        mv = self.map_view
        if model is None:
            mv.set_source(None, None)
            mv.set_layer_sources(None)
            for c in self.overlay_checks.values():
                c.setEnabled(False)
            return
        from PyQt6.QtWidgets import QApplication
        from PyQt6.QtGui import QCursor
        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            same_map = self._shown_index is not None and self._shown_index.inverse.shape == model.index.inverse.shape
            self._shown_index = model.index
            self._tool_layers = {}
            mv.set_source(model.index, model.lookups)
            images = {k: rgb_to_qimage(v) for k, v in model.layers.items()}
            images.update({k: rgb_to_qimage(v) for k, v in self._build_tool_layers().items()})
            mv.set_layers(images, keep_view=same_map)
            mv.set_layer_sources(model)
            mv.rails_check.hide()
            for g in (self.rails, self.vps, self.adjs, self.trees):
                g.forget_scene()
            self.info.forget_scene(mv.scene)
            self._temp_items = []
            self.markers.rebind(mv.scene)
            for c in self.overlay_checks.values():
                c.setEnabled(True)
            self._fill_pages()
            self._update_overlays()
            self._show_selection()
        finally:
            QApplication.restoreOverrideCursor()

    def _orig(self):
        orig = self.orig_provider()
        if orig is not None and orig.index.inverse.shape != self.model.index.inverse.shape:
            return None
        return orig

    def _commit(self, new_model, note: str, changed_layers=(), changed_states=(), quiet: bool = False) -> None:
        """Hand an edited model to the main window (undo) and show it."""
        self.committer(new_model, note)
        self.model = new_model
        self._show_quick(new_model, changed_layers, changed_states)
        if not quiet:
            self.console.info(note + " (Ctrl+Z to undo)")

    def _show_quick(self, model, changed_layers=(), changed_states=()) -> None:
        """Show a model with the same provinces: only the changed layers are re-uploaded."""
        mv = self.map_view
        images = {k: (rgb_to_qimage(model.layers[k]) if k in model.layers else None) for k in changed_layers
                  if k in model.layers or k in mv.layers}
        if changed_states:
            images.update({k: rgb_to_qimage(v) for k, v in self._update_tool_layers(model, changed_states).items()})
        if images:
            mv.update_layers(images)
        mv.swap_model(model, terrain_changed="terrain_bmp" in changed_layers or "terrain" in changed_layers)
        self._update_overlays()
        self._show_selection(update_overlay=False)

    # ---- Layers only this tab has -------------------------------------------------------------

    def _building_colours(self, model):
        name = self.pages["building"].building.currentData()
        defs = {d.name: d for d in td.building_defs(model.files)}
        d = defs.get(name)
        n = len(model.index.colors)
        colour = np.empty((n, 3), np.uint8)
        land = (60, 60, 60)
        colour[:] = land
        if d is None:
            return colour, None
        levels = np.zeros(n, np.float64)
        if d.provincial:
            per_prov = {p: b.get(name, 0) for st in model.states.values() for p, b in st.province_buildings.items()}
            levels = np.array([per_prov.get(int(p), 0) for p in model.province_of.tolist()], np.float64)
            group = None
        else:
            per_state = {sid: st.buildings.get(name, 0) for sid, st in model.states.items()}
            levels = np.array([per_state.get(int(s), 0) if s >= 0 else 0 for s in model.state_of.tolist()], np.float64)
            group = model.tools_groups(self.category_colors)[0]
        top = max(float(levels.max()) if levels.size else 1.0, float(d.max_level or 1), 1.0)
        t = np.clip(levels / top, 0, 1)[:, None]
        lo, hi = np.array([60, 90, 140]), np.array([255, 225, 80])
        colour = np.where(levels[:, None] > 0, lo + (hi - lo) * t, land).astype(np.uint8)
        water = np.asarray(model.water_of, bool)
        colour[water] = SEA_COLOR
        return colour, group

    def _build_tool_layers(self) -> dict[str, np.ndarray]:
        model = self.model
        colour, group = category_colours(model, self.category_colors)
        self._tool_layers["category"] = render_layer(model, colour, group)
        colour, group = self._building_colours(model)
        self._tool_layers["buildings"] = render_layer(model, colour, group, darken=0.7 if group is None else 0.45)
        return dict(self._tool_layers)

    def _update_tool_layers(self, model, changed_states) -> dict[str, np.ndarray]:
        provs = {p for sid in changed_states for st in (model.states.get(sid), self.model.states.get(sid)) if st
                 for p in st.provinces}
        box = mx.province_bbox(model, provs)
        if box is None:
            return {}
        out = {}
        if "category" in self._tool_layers:
            colour, group = category_colours(model, self.category_colors)
            self._tool_layers["category"] = out["category"] = render_layer(model, colour, group,
                                                                           base=self._tool_layers["category"], box=box)
        if "buildings" in self._tool_layers:
            colour, group = self._building_colours(model)
            self._tool_layers["buildings"] = out["buildings"] = render_layer(
                model, colour, group, darken=0.7 if group is None else 0.45, base=self._tool_layers["buildings"], box=box)
        return out

    def _on_building_pick(self) -> None:
        if self.model is None or "buildings" not in self._tool_layers:
            return
        colour, group = self._building_colours(self.model)
        self._tool_layers["buildings"] = render_layer(self.model, colour, group, darken=0.7 if group is None else 0.45)
        self.map_view.update_layers({"buildings": rgb_to_qimage(self._tool_layers["buildings"])})
        self._update_info()
        d = {x.name: x for x in td.building_defs(self.model.files)}.get(self.pages["building"].building.currentData())
        if d is not None:
            bits = ["one level per province" if d.provincial else "one level per state"]
            if d.max_level:
                bits.append(f"max {d.max_level}")
            if d.coastal_only:
                bits.append("coastal provinces only")
            if d.shares_slots:
                bits.append("uses building slots")
            self.pages["building"].info.setText(", ".join(bits).capitalize() + ".")

    # ---- Pages --------------------------------------------------------------------------------

    def _fill_pages(self) -> None:
        model = self.model
        files = model.files
        self.pages["building"].set_buildings(td.building_defs(files))
        tags = sorted(set(td.country_tags(files)) | set(model.tags))
        self.pages["owner"].set_tags(tags)
        self._update_tag_swatch()
        cats = td.state_categories(files, self.category_colors)
        self.pages["category"].set_categories(cats, self.category_colors)
        from ...core.terrain import GAMEPLAY_COLORS, read_terrain_defs
        try:
            tcats, graphical = read_terrain_defs(files.resolver)
        except Exception:  # noqa: BLE001
            tcats, graphical = {}, {}
        self.pages["gameplay"].set_types(td.gameplay_types(files, model.definitions), {**tcats, **GAMEPLAY_COLORS})
        terrain = self._terrain()
        if terrain is not None:
            idx, pal = terrain
            used = np.bincount(idx.ravel(), minlength=256) > 0
            self.pages["visual"].set_palette(pal, graphical, used)
        trees = mx.current_trees(model)
        from ...core.terrain_gen import tree_palette
        tpal = tree_palette(trees[1] if trees else None)
        used = (np.bincount(trees[0].ravel(), minlength=256) > 0) if trees else None
        self.pages["trees"].set_palette(tpal, used)
        self.pages["adj"].set_rules(sorted(td.adjacency_rules(files)))
        self._adj_refresh_table()

    def _update_tag_swatch(self) -> None:
        tag = self.pages["owner"].current_tag()
        rgb = self.model.country_colors.get(tag) if self.model is not None else None
        pix = QPixmap(18, 18)
        pix.fill(QColor(*rgb) if rgb else QColor(0, 0, 0, 0))
        self.pages["owner"].colour.setPixmap(pix)

    def set_tool(self, key: str) -> None:
        self._end_stroke(cancel=True)
        self._rail_finish()
        self._adj_pick = []
        self._adj_picking = False
        self.markers.clear()
        self.markers.hide_brush()
        self.tool = key
        self.tool_buttons[key].setChecked(True)
        self.stack.setCurrentWidget(self.pages[key])
        view = next(v for k, _l, _t, v in TOOLS if k == key)
        if view and self.model is not None and view in self.map_view.layers:
            self.map_view.set_mode(view)
        want = {"rail": "rails", "supply": "rails", "vp": "vps", "trees": "trees", "adj": "adjs"}.get(key)
        if want and not self.overlay_checks[want].isChecked():
            self.overlay_checks[want].setChecked(True)
        if key == "adj":
            self._adj_validate(log=False)
        self._update_info()
        cursor = Qt.CursorShape.ArrowCursor if key == "select" else Qt.CursorShape.CrossCursor
        self.map_view.view.viewport().setCursor(cursor)

    def _on_mode_changed(self, mode: str) -> None:
        self._show_selection()

    # ---- Overlays ----------------------------------------------------------------------------

    def _update_overlays(self) -> None:
        model = self.model
        if model is None:
            return
        on = {k: c.isChecked() for k, c in self.overlay_checks.items()}
        if on["rails"]:
            edges, hubs = mx.current_rails(model, self._orig()), mx.current_supply(model, self._orig())
            if self.rails.built_for != (model.index, id(edges), id(hubs)):
                build_rails(self.rails, model, edges, hubs)
        self.rails.set_visible(on["rails"])
        if on["vps"]:
            names = self._vp_names()
            if self.vps.built_for != (model.index, id(model.states), id(names)):
                build_vps(self.vps, model, names)
        self.vps.set_visible(on["vps"])
        if on["adjs"]:
            rows = mx.current_adjacencies(model, self._orig())
            bad = {i for i, (lv, _t) in self._adj_status.items() if lv == "error"}
            if self.adjs.built_for != (model.index, id(rows), frozenset(bad), self._adj_selected):
                build_adjacencies(self.adjs, model, rows, bad, self._adj_selected)
        self.adjs.set_visible(on["adjs"])
        if on["trees"]:
            trees = mx.current_trees(model)
            if trees is None:
                self.console.warn("No trees.bmp in the mod or the game yet: use the Trees tool's Generate button.")
                self.overlay_checks["trees"].setChecked(False)
            elif self.trees.built_for != (model.index, id(trees[0])):
                from ...core.terrain_gen import tree_palette
                build_trees(self.trees, model, trees[0], tree_palette(trees[1]))
        self.trees.set_visible(on["trees"])
        self._update_info()

    def _info_context(self) -> dict:
        model, tool = self.model, self.tool
        ctx: dict = {}
        if tool in ("rail", "supply"):
            ctx["edges"] = mx.current_rails(model, self._orig())
            ctx["hubs"] = mx.current_supply(model, self._orig())
        if tool in ("rail", "supply", "vp"):
            ctx["vp_names"] = self._vp_names()
        if tool == "building":
            ctx["building"] = self.pages["building"].building.currentData()
        if tool == "category":
            ctx["category_colors"] = self.category_colors
        if tool == "adj":
            ctx["adj_rows"] = mx.current_adjacencies(model, self._orig())
            ctx["adj_status"] = dict(self._adj_status)
            ctx["adj_selected"] = self._adj_selected
        return ctx

    def _update_info(self) -> None:
        """(Re)build the info boxes of the current tool when what they show changed."""
        model = self.model
        on = self.overlay_checks["info"].isChecked()
        self.info.set_visible(on)
        if model is None or not on:
            return
        ctx = self._info_context()
        key = (self.tool, model.index, id(model.states), id(model.country_colors),
               tuple((k, id(v) if not isinstance(v, (str, int, type(None))) else v) for k, v in ctx.items()
                     if k != "adj_status"),
               tuple(sorted(self._adj_status.items())) if self.tool == "adj" else None)
        if self.info.built_for != key:
            self.info.set_boxes(boxes_for_tool(self.tool, model, ctx), key)
        self.info.layout(self.map_view.view)

    def _info_wheel(self, event) -> bool:
        """Mouse wheel over an info box that has more rows: scroll the box, not the map."""
        if not self.info.visible:
            return False
        box = self.info.box_at(self.map_view.view, event.position().toPoint())
        return box is not None and box.scroll(-1 if event.angleDelta().y() > 0 else 1)

    def _vp_names(self) -> dict:
        base = td.vp_names(self.model.files)
        extra = self.model.extras.vp_names
        if not extra:
            return base
        key = (id(base), id(extra))
        if getattr(self, "_vp_names_key", None) != key:
            self._vp_names_key, self._vp_names_cache = key, {**base, **extra}
        return self._vp_names_cache

    # ---- Picking -----------------------------------------------------------------------------

    def _at(self, x: float, y: float) -> tuple[int, int, int] | None:
        """(province, state, unique colour index) under a map position, or None off the map."""
        model = self.model
        if model is None:
            return None
        xi, yi = int(math.floor(x)), int(math.floor(y))
        w, h = model.size
        if not (0 <= xi < w and 0 <= yi < h):
            return None
        u = int(model.index.inverse[yi, xi])
        return int(model.province_of[u]), int(model.state_of[u]), u

    def _on_hover(self, pos) -> None:
        hit = self._at(pos.x(), pos.y())
        if self.tool in ("visual", "trees") and hit is not None:
            r = self.pages[self.tool].radius.value()
            if self.tool == "trees":
                trees = mx.current_trees(self.model)
                if trees is not None:
                    r = r * self.model.size[0] / trees[0].shape[1]
            self.markers.show_brush(pos.x(), pos.y(), r)
        else:
            self.markers.hide_brush()
        if hit is None:
            self.hover_box.hide()
            return
        pid, sid, _u = hit
        model = self.model
        info = model.province_info.get(pid)
        parts = [f"Province {pid}" + (f" ({info['type']}, {info.get('terrain')})" if info else "")]
        st = model.states.get(sid)
        if st is not None:
            parts.append(f"State {sid} {st.name}" + (f", {st.owner}" if st.owner else "")
                         + (f", {st.category}" if st.category else ""))
            vp = st.victory_points.get(pid)
            if vp:
                parts.append(f"{vp:g} VP")
            if self.tool == "building":
                name = self.pages["building"].building.currentData()
                lv = st.province_buildings.get(pid, {}).get(name) or st.buildings.get(name)
                if lv:
                    parts.append(f"{name} {lv}")
        if self.tool == "rail" and self._rail_last is not None and info and info["type"] == "land":
            path = self._route(self._rail_last, pid, max_nodes=4000) or [self._rail_last, pid]
            self.markers.set_points(model, [self._rail_last], path)
        self.hover_label.setText("  |  ".join(parts))
        self.hover_box.show()
        self.hover_box._place()

    # ---- Selection -------------------------------------------------------------------------------

    def select_at(self, x: float, y: float) -> None:
        hit = self._at(x, y)
        if hit is None:
            self._province = self._sel_state = self._sel_country = None
        else:
            pid, sid, _u = hit
            self._province = pid if pid >= 0 else None
            self._sel_state = sid if sid >= 0 else None
            st = self.model.states.get(sid)
            self._sel_country = st.owner if (st is not None and self.map_view.mode == "countries") else None
        self._show_selection()

    def _selection(self) -> Selection | None:
        if self._sel_country:
            return Selection("country", self._sel_country)
        if self._sel_state is not None and self._sel_state in self.model.states:
            return Selection("state", self._sel_state)
        if self._province is not None:
            return Selection("province", self._province)
        return None

    def _show_selection(self, update_overlay: bool = True) -> None:
        model = self.model
        if model is None:
            return
        if update_overlay:
            sel = self._selection()
            cropped = model.mask(sel) if sel is not None else None
            if cropped is None:
                self.map_view.set_overlay(None)
                self._sel_rect = None
            else:
                mask, x0, y0 = cropped
                rgba = selection_overlay(mask)
                if self._province is not None and sel.kind != "province":
                    pm = (model.province_of[model.index.inverse[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]]]
                          == self._province)
                    rgba[pm] = (255, 255, 255, 90)
                from ..qt_numpy import rgba_to_qimage
                self.map_view.set_overlay(rgba_to_qimage(rgba), x0, y0)
                self._sel_rect = QRectF(x0, y0, mask.shape[1], mask.shape[0])
        st = model.states.get(self._sel_state) if self._sel_state is not None else None
        if self._province is None and st is None:
            self.inspector.clear()
            return
        files = model.files
        self.inspector.show(model, self._province, st, sorted(set(td.country_tags(files)) | set(model.tags)),
                            td.state_categories(files, self.category_colors), td.building_defs(files),
                            td.gameplay_types(files, model.definitions), self._vp_names())

    def frame_selection(self) -> None:
        if self.model is None:
            return
        rect = getattr(self, "_sel_rect", None)
        self.map_view.frame(rect if (rect is not None and self._selection() is not None) else None)

    def _frame_province(self, pid: int) -> None:
        box = mx.province_bbox(self.model, [pid])
        if box is not None:
            y0, y1, x0, x1 = box
            self.map_view.frame(QRectF(x0, y0, x1 - x0, y1 - y0).adjusted(-30, -30, 30, 30))

    # ---- Painting dispatch ------------------------------------------------------------------------

    def _on_painted(self, kind: str, x: float, y: float, mods: int) -> None:
        if self.model is None:
            return
        handler = getattr(self, f"_paint_{self.tool}", None)
        if handler is not None:
            handler(kind, x, y, mods)

    def _escape(self) -> None:
        if self.tool == "rail":
            self._rail_finish()
        elif self.tool == "adj" and getattr(self, "_adj_picking", False):
            self._adj_pick = []
            self._adj_picking = False
            self.markers.clear()
            self.pages["adj"].status.setText("Picking cancelled.")
        self._end_stroke(cancel=True)

    def _end_stroke(self, cancel: bool = False) -> None:
        stroke, self._stroke = self._stroke, None
        for item in self._temp_items:
            if item.scene() is not None:
                item.scene().removeItem(item)
        self._temp_items = []
        if stroke is None:
            return
        if cancel and stroke.get("model") is not None and stroke["model"] is not self.model:
            self._show_quick(self.model, stroke.get("layers", ()), stroke.get("states", ()))

    def _paint_select(self, kind, x, y, mods) -> None:
        if kind == "press":
            self.select_at(x, y)

    # ---- Railways ----------------------------------------------------------------------------------

    def _router_for(self, model):
        key = (model.index, id(model.definitions))
        if self._router_key != key:
            self._router, self._router_key = mx.rail_router(model), key
        return self._router

    def _route(self, a: int, b: int, max_nodes: int = 200_000) -> list[int] | None:
        router = self._router_for(self.model)
        if a == b:
            return [a]
        if router.touches(a, b):
            return [a, b]
        return router.route(a, b, max_nodes=max_nodes)

    def _rail_finish(self) -> None:
        self._rail_last = None
        self.markers.clear()

    def _nearest_edge(self, edges: dict, x: float, y: float):
        if not edges:
            return None
        centre = mx.province_centres(self.model)
        keys = [k for k in edges if k[0] in centre and k[1] in centre]
        if not keys:
            return None
        a = np.array([centre[k[0]] for k in keys]) + 0.5
        b = np.array([centre[k[1]] for k in keys]) + 0.5
        p = np.array([x, y])
        ab = b - a
        t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-9), 0, 1)
        d = np.hypot(*(a + ab * t[:, None] - p).T)
        i = int(np.argmin(d))
        tol = 10.0 / max(self.map_view.view.zoom(), 1e-6)
        return keys[i] if d[i] <= tol else None

    def _chain_of(self, edges: dict, edge, hubs) -> list[tuple[int, int]]:
        """The stretch of railway (between junctions, ends and hubs) that contains edge."""
        from ...core.railways import _chains
        for chain in _chains(edges, set(hubs)):
            steps = [(min(u, v), max(u, v)) for u, v in zip(chain, chain[1:])]
            if edge in steps:
                return steps
        return [edge]

    def _paint_rail(self, kind, x, y, mods) -> None:
        if kind == "double":
            self._rail_finish()
            return
        if kind != "press":
            return
        model = self.model
        orig = self._orig()
        edges = mx.current_rails(model, orig)
        hubs = mx.current_supply(model, orig)
        page = self.pages["rail"]
        mode = page.mode.checkedId()
        level = page.level.value()
        if mode in (1, 2):
            edge = self._nearest_edge(edges, x, y)
            if edge is None:
                return
            steps = [edge] if mods & SHIFT else self._chain_of(edges, edge, hubs)
            new = dict(edges)
            for s in steps:
                if mode == 1:
                    new.pop(s, None)
                else:
                    new[s] = level
            what = "Removed" if mode == 1 else f"Set to level {level}"
            self._commit_extras(model.extras.replace(rail_edges=new),
                                f"{what} {len(steps)} railway step(s) ({steps[0][0]}-{steps[-1][1]})")
            return
        hit = self._at(x, y)
        if hit is None:
            return
        pid = hit[0]
        info = model.province_info.get(pid)
        if info is None or info["type"] != "land":
            self.console.warn("Railways can only run over land provinces.")
            return
        if self._rail_last is None or mods & SHIFT:
            self._rail_last = pid
            self.markers.set_points(model, [pid])
            return
        path = self._route(self._rail_last, pid)
        if path is None:
            self.console.warn(f"No land route from province {self._rail_last} to {pid} (different landmass?).")
            return
        new = dict(edges)
        for u, v in zip(path, path[1:]):
            k = (min(u, v), max(u, v))
            new[k] = max(new.get(k, 0), level) if k in edges else level
        self._commit_extras(model.extras.replace(rail_edges=new),
                            f"Railway level {level} from {path[0]} to {path[-1]} ({len(path) - 1} step(s))")
        self._rail_last = pid
        self.markers.set_points(model, [pid])

    def _rail_connect_hubs(self) -> None:
        if self.model is None:
            return
        from ...core.railways import generate_network
        model = self.model
        hubs = mx.current_supply(model, self._orig())
        if len(hubs) < 2:
            self.console.warn("Add supply hubs first (Supply hubs tool).")
            return
        router = self._router_for(model)
        net = generate_network(router, [([p], p) for p in hubs])
        edges = dict(mx.current_rails(model, self._orig()))
        level = self.pages["rail"].level.value()
        added = 0
        for lv, chain in net.railways:
            for u, v in zip(chain, chain[1:]):
                k = (min(u, v), max(u, v))
                if k not in edges:
                    edges[k] = level
                    added += 1
        for n in net.notes:
            self.console.warn(n)
        self._commit_extras(model.extras.replace(rail_edges=edges), f"Connected the supply hubs: {added} new railway step(s)")

    def _rail_clear(self) -> None:
        if self.model is None:
            return
        if QMessageBox.question(self, "Remove all railways", "Remove every railway on the map?") \
                != QMessageBox.StandardButton.Yes:
            return
        self._commit_extras(self.model.extras.replace(rail_edges={}), "Removed all railways")

    # ---- Supply hubs ----------------------------------------------------------------------------

    def _paint_supply(self, kind, x, y, mods) -> None:
        if kind != "press":
            return
        hit = self._at(x, y)
        if hit is None:
            return
        pid = hit[0]
        model = self.model
        hubs = set(mx.current_supply(model, self._orig()))
        info = model.province_info.get(pid)
        if pid in hubs:
            hubs.discard(pid)
            note = f"Removed the supply hub in province {pid}"
        else:
            if info is None or info["type"] != "land":
                self.console.warn("Supply hubs can only be on land provinces.")
                return
            hubs.add(pid)
            note = f"Added a supply hub in province {pid}"
        self._commit_extras(model.extras.replace(supply_nodes=tuple(sorted(hubs))), note)

    # ---- Extras / states / definitions commits ---------------------------------------------------

    def _commit_extras(self, extras, note: str, terrain_box=None, changed_states=()) -> None:
        new, changed = derive_model(self.model, extras=extras, category_colors=self.category_colors,
                                    terrain_box=terrain_box)
        self._commit(new, note, changed, changed_states)

    def _state_copy(self, states: dict, sid: int):
        st = copy.deepcopy(states[sid])
        states[sid] = st
        return st

    def _commit_states(self, states: dict, sids, note: str, country_colors=None, extras=None) -> None:
        new, changed = derive_model(self.model, states=states, changed_states=sids, country_colors=country_colors,
                                    category_colors=self.category_colors, extras=extras)
        self._commit(new, note, changed, sids)

    # ---- Victory points ---------------------------------------------------------------------------

    def _paint_vp(self, kind, x, y, mods) -> None:
        if kind != "press":
            return
        hit = self._at(x, y)
        if hit is None:
            return
        pid, sid, _u = hit
        model = self.model
        page = self.pages["vp"]
        st = model.states.get(sid)
        if st is None or pid not in st.provinces:
            self.console.warn(f"Province {pid} isn't in a state, so it can't have victory points.")
            return
        if mods & ALT:
            page.value.setValue(float(st.victory_points.get(pid, 1) or 1))
            page.name.setText(self._vp_names().get(pid, ""))
            return
        states = dict(model.states)
        st = self._state_copy(states, sid)
        extras = None
        if mods & CTRL:
            if pid not in st.victory_points:
                return
            del st.victory_points[pid]
            note = f"Removed the victory points of province {pid}"
        else:
            value = float(page.value.value())
            st.victory_points[pid] = int(value) if value.is_integer() else value
            name = page.name.text().strip()
            if name:
                extras = model.extras.replace(vp_names={**model.extras.vp_names, pid: name})
            note = f"Province {pid}: {value:g} victory point(s)" + (f" ({name})" if name else "")
        self._commit_states(states, [sid], note, extras=extras)
        self._province, self._sel_state = pid, sid
        self._show_selection()

    # ---- Buildings ----------------------------------------------------------------------------------

    def _paint_building(self, kind, x, y, mods) -> None:
        if kind == "release":
            self._finish_state_stroke()
            return
        if kind not in ("press", "move"):
            return
        hit = self._at(x, y)
        if hit is None:
            return
        pid, sid, _u = hit
        model = self._stroke_model() if kind == "move" else self.model
        if kind == "press":
            self._stroke = {"model": self.model, "states": [], "done": set(), "layers": set(), "notes": []}
        stroke = self._stroke
        if stroke is None:
            return
        page = self.pages["building"]
        name = page.building.currentData()
        d = {b.name: b for b in td.building_defs(model.files)}.get(name)
        if d is None:
            return
        key = pid if d.provincial else sid
        if key in stroke["done"] or sid < 0 or sid not in model.states:
            return
        stroke["done"].add(key)
        info = model.province_info.get(pid)
        if d.provincial and d.coastal_only and not (info and info.get("coastal")):
            self.console.warn(f"{name} can only be built in coastal provinces; {pid} isn't coastal.")
            return
        if d.provincial and (not info or info["type"] != "land"):
            return
        states = dict(model.states)
        st = self._state_copy(states, sid)
        mode, level = page.mode.checkedId(), page.level.value()
        if d.provincial:
            blds = dict(st.province_buildings.get(pid, {}))
            cur = int(blds.get(name, 0))
            new = level if mode == 0 else cur + level if mode == 1 else 0
            if d.max_level and new > d.max_level:
                self.console.warn(f"{name} is at most level {d.max_level}; set to {d.max_level}.")
                new = d.max_level
            if new:
                blds[name] = new
            else:
                blds.pop(name, None)
            if blds:
                st.province_buildings[pid] = blds
            else:
                st.province_buildings.pop(pid, None)
            stroke["notes"].append(f"{name} {new} in province {pid}")
            if name == "naval_base" and new:
                stroke["naval"] = True
        else:
            cur = int(st.buildings.get(name, 0))
            new = level if mode == 0 else cur + level if mode == 1 else 0
            if d.max_level and new > d.max_level:
                self.console.warn(f"{name} is at most level {d.max_level} per state; set to {d.max_level}.")
                new = d.max_level
            if new:
                st.buildings[name] = new
            else:
                st.buildings.pop(name, None)
            stroke["notes"].append(f"{name} {new} in state {sid}")
        self._stroke_step(states, [sid])

    # ---- State strokes (buildings, ownership, development) ---------------------------------------

    def _stroke_model(self):
        return self._stroke["model"] if self._stroke is not None else self.model

    def _stroke_step(self, states, sids, country_colors=None) -> None:
        stroke = self._stroke
        base = stroke["model"]
        new, changed = derive_model(base, states=states, changed_states=sids, country_colors=country_colors,
                                    category_colors=self.category_colors)
        stroke["model"] = new
        stroke["states"] = list(stroke["states"]) + list(sids)
        stroke["layers"] = set(stroke["layers"]) | set(changed)
        self._show_quick(new, changed, sids)

    def _finish_state_stroke(self) -> None:
        stroke, self._stroke = self._stroke, None
        if stroke is None or stroke["model"] is self.model:
            return
        notes = stroke["notes"]
        note = notes[0] if len(notes) == 1 else f"{len(notes)} edits: " + "; ".join(notes[:4]) + ("..." if len(notes) > 4 else "")
        self.committer(stroke["model"], note)
        self.model = stroke["model"]
        self.console.info(note + " (Ctrl+Z to undo)")
        if stroke.get("naval"):
            self.console.info("New naval bases need a position in map/buildings.txt: run the Nudge Fixer's "
                              "'Coastal provinces without a port' check, or place them in the game's Nudger.")
        self._show_selection()

    # ---- Ownership ---------------------------------------------------------------------------------

    def _paint_owner(self, kind, x, y, mods) -> None:
        if kind == "release":
            self._finish_state_stroke()
            return
        if kind not in ("press", "move"):
            return
        hit = self._at(x, y)
        if hit is None:
            return
        pid, sid, _u = hit
        page = self.pages["owner"]
        if kind == "press" and mods & ALT:
            st = self.model.states.get(sid)
            if st is not None and st.owner:
                page.tag.setCurrentText(st.owner)
            return
        if kind == "press":
            tag = page.current_tag()
            if len(tag) != 3 or not tag.isalnum():
                self.console.warn("Pick a country tag (three letters, like GER) first.")
                return
            known = td.country_tags(self.model.files)
            if known and tag not in known:
                self.console.warn(f"{tag} isn't in common/country_tags; HoI4 won't know that country.")
            colors = self.model.country_colors
            if tag not in colors:
                rgb = self.country_color_loader(tag)
                colors = {**colors, tag: rgb or (255, 0, 255)}
            self._stroke = {"model": self.model, "states": [], "done": set(), "layers": set(), "notes": [],
                            "tag": tag, "colors": colors}
        stroke = self._stroke
        if stroke is None or sid in stroke["done"]:
            return
        model = stroke["model"]
        st0 = model.states.get(sid)
        stroke["done"].add(sid)
        if st0 is None or st0.owner == stroke["tag"]:
            return
        states = dict(model.states)
        st = self._state_copy(states, sid)
        old, tag = st.owner, stroke["tag"]
        st.owner = tag
        if page.controller.isChecked() and st.controller:
            st.controller = tag
        if page.drop_core.isChecked() and old in st.cores:
            st.cores = [c for c in st.cores if c != old]
        if page.add_core.isChecked() and tag not in st.cores:
            st.cores = list(st.cores) + [tag]
        stroke["notes"].append(f"State {sid} {old or '(none)'} -> {tag}")
        self._stroke_step(states, [sid], country_colors=stroke["colors"])

    # ---- Development (state category) ---------------------------------------------------------------

    def _paint_category(self, kind, x, y, mods) -> None:
        if kind == "release":
            self._finish_state_stroke()
            return
        if kind not in ("press", "move"):
            return
        hit = self._at(x, y)
        if hit is None:
            return
        pid, sid, _u = hit
        page = self.pages["category"]
        if kind == "press" and mods & ALT:
            st = self.model.states.get(sid)
            if st is not None:
                i = page.category.findData(st.category)
                if i >= 0:
                    page.category.setCurrentIndex(i)
            return
        if kind == "press":
            self._stroke = {"model": self.model, "states": [], "done": set(), "layers": set(), "notes": []}
        stroke = self._stroke
        if stroke is None or sid in stroke["done"]:
            return
        stroke["done"].add(sid)
        model = stroke["model"]
        cat = page.category.currentData()
        st0 = model.states.get(sid)
        if st0 is None or not cat or st0.category == cat:
            return
        states = dict(model.states)
        st = self._state_copy(states, sid)
        stroke["notes"].append(f"State {sid}: {st.category or '(none)'} -> {cat}")
        st.category = cat
        self._stroke_step(states, [sid])

    # ---- Gameplay terrain -------------------------------------------------------------------------

    def _paint_gameplay(self, kind, x, y, mods) -> None:
        if kind == "release":
            self._finish_gameplay_stroke()
            return
        if kind not in ("press", "move"):
            return
        hit = self._at(x, y)
        if hit is None:
            return
        pid, _sid, u = hit
        page = self.pages["gameplay"]
        if kind == "press" and mods & ALT:
            info = self.model.province_info.get(pid)
            if info:
                i = page.terrain.findData(info.get("terrain"))
                if i >= 0:
                    page.terrain.setCurrentIndex(i)
            return
        if kind == "press":
            self._stroke = {"model": self.model, "provs": [], "done": set(), "layers": set(), "states": ()}
        stroke = self._stroke
        if stroke is None or pid in stroke["done"]:
            return
        stroke["done"].add(pid)
        model = stroke["model"]
        rgb = tuple(int(c) for c in model.index.colors[u])
        info = model.definitions.get(rgb)
        terrain = page.terrain.currentData()
        if info is None or info["type"] != "land" or not terrain or info.get("terrain") == terrain:
            return
        defs = dict(model.definitions)
        defs[rgb] = dict(info, terrain=terrain)
        new, changed = derive_model(model, definitions=defs, changed_provinces=[pid], category_colors=self.category_colors)
        stroke["model"] = new
        stroke["provs"].append(pid)
        stroke["layers"] = set(stroke["layers"]) | set(changed)
        self._show_quick(new, changed)

    def _finish_gameplay_stroke(self) -> None:
        stroke, self._stroke = self._stroke, None
        if stroke is None or not stroke["provs"]:
            return
        model = stroke["model"]
        provs = stroke["provs"]
        terrain = self.pages["gameplay"].terrain.currentData()
        note = (f"Gameplay terrain of {len(provs)} province(s) set to {terrain}"
                + (f" ({', '.join(map(str, provs[:8]))}{'...' if len(provs) > 8 else ''})"))
        self._painted_provinces |= set(provs)
        if self.pages["gameplay"].update_visual.isChecked():
            got = self._visual_for(model, provs, self.pages["gameplay"].gen)
            if got is not None:
                idx, pal, box = got
                model, changed = derive_model(model, extras=model.extras.replace(terrain_idx=idx, terrain_palette=pal),
                                              category_colors=self.category_colors, terrain_box=box)
                stroke["layers"] = set(stroke["layers"]) | set(changed)
                note += ", visual terrain repainted"
        self.committer(model, note)
        self.model = model
        self._show_quick(model, stroke["layers"])
        self.console.info(note + " (Ctrl+Z to undo)")

    # ---- Visual terrain ----------------------------------------------------------------------------

    def _terrain(self):
        """terrain.bmp (indices, palette). A map without one gets one made from its gameplay
        terrain, with the vanilla palette."""
        got = mx.current_terrain(self.model)
        if got is not None:
            return got
        from ...core.terrain_gen import visual_from_gameplay
        pal = np.zeros((256, 3), np.uint8)
        for i, c in VANILLA_TERRAIN_PALETTE.items():
            pal[i] = c
        h, w = self.model.index.inverse.shape
        self.console.info("No terrain.bmp yet: starting from one made from the gameplay terrain.")
        return visual_from_gameplay(self.model, np.zeros((h, w), np.uint8), self._visual_mix(self.model)), pal

    def _visual_mix(self, model):
        from ...core.terrain import read_terrain_entries
        from ...core.terrain_gen import visual_mix
        try:
            _cats, entries = read_terrain_entries(model.files.resolver if model.files else None)
        except Exception:  # noqa: BLE001
            entries = []
        return visual_mix(entries)

    def _visual_for(self, model, provs, gen: "P.GenerateVisualBox"):
        """New terrain.bmp with the pixels of provs regenerated from gameplay terrain."""
        from ...core.terrain_gen import visual_from_gameplay
        box = mx.province_bbox(model, provs)
        if box is None:
            return None
        terrain = mx.current_terrain(model)
        if terrain is None:
            terrain = self._terrain()
        idx, pal = terrain
        y0, y1, x0, x1 = box
        sub = model.province_of[model.index.inverse[y0:y1, x0:x1]]
        mask = np.isin(sub, np.array(sorted(provs)))
        new = visual_from_gameplay(model, idx, self._visual_mix(model), box, mask, seed=gen.seed.value(),
                                   patch=float(gen.patch.value()), wobble=float(gen.wobble.value()))
        return new, pal, box

    def _generate_visual(self, gen) -> None:
        if self.model is None:
            return
        from PyQt6.QtWidgets import QApplication
        from PyQt6.QtGui import QCursor
        from ...core.terrain_gen import visual_from_gameplay
        model = self.model
        scope = gen.scope.currentIndex()
        if scope == 0:
            provs = None
        elif scope == 1:
            st = model.states.get(self._sel_state) if self._sel_state is not None else None
            if st is None:
                self.console.warn("Select a state first (Select tool).")
                return
            provs = list(st.provinces)
        elif scope == 2:
            st = model.states.get(self._sel_state) if self._sel_state is not None else None
            if st is None or not st.owner:
                self.console.warn("Select a state of the country first (Select tool).")
                return
            provs = [p for s in model.states_of_country(st.owner) for p in s.provinces]
        else:
            provs = sorted(self._painted_provinces)
            if not provs:
                self.console.warn("No provinces painted with the Gameplay terrain tool yet.")
                return
        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            if provs is None:
                idx, pal = self._terrain()
                new = visual_from_gameplay(model, idx, self._visual_mix(model), None, None, seed=gen.seed.value(),
                                           patch=float(gen.patch.value()), wobble=float(gen.wobble.value()))
                box = None
                what = "the whole map"
            else:
                new, pal, box = self._visual_for(model, provs, gen)
                what = f"{len(provs)} province(s)"
            self._commit_extras(model.extras.replace(terrain_idx=new, terrain_palette=pal),
                                f"Visual terrain generated from gameplay terrain for {what}", terrain_box=box)
            if self.map_view.mode != "terrain_bmp" and "terrain_bmp" in self.map_view.layers:
                self.map_view.set_mode("terrain_bmp")
            self.pages["visual"].set_palette(pal, self._graphical(), np.bincount(new.ravel(), minlength=256) > 0)
        finally:
            QApplication.restoreOverrideCursor()

    def _graphical(self) -> dict:
        from ...core.terrain import read_terrain_defs
        try:
            return read_terrain_defs(self.model.files.resolver)[1]
        except Exception:  # noqa: BLE001
            return {}

    def _disc_points(self, a, b, radius):
        """Points along a stroke segment, close enough for the discs to overlap."""
        (ax, ay), (bx, by) = a, b
        n = max(1, int(math.hypot(bx - ax, by - ay) / max(radius * 0.5, 0.5)))
        return [(ax + (bx - ax) * t / n, ay + (by - ay) * t / n) for t in range(1, n + 1)]

    def _paint_visual(self, kind, x, y, mods) -> None:
        model = self.model
        page = self.pages["visual"]
        if kind == "press" and mods & ALT:
            terrain = mx.current_terrain(model)
            if terrain is not None:
                w, h = model.size
                if 0 <= int(x) < w and 0 <= int(y) < h:
                    page.select_index(int(terrain[0][int(y), int(x)]))
            return
        if kind == "release":
            self._finish_visual_stroke()
            return
        if kind == "press":
            hit = self._at(x, y)
            if hit is None:
                return
            idx, pal = self._terrain()
            value = page.current()
            if value is None:
                return
            self._stroke = {"idx": idx.copy(), "pal": pal, "value": value, "box": None, "last": (x, y),
                            "water": bool(model.water_of[hit[2]]), "pid": hit[0]}
            pts = [(x, y)]
        elif kind == "move" and self._stroke is not None and "idx" in self._stroke:
            pts = self._disc_points(self._stroke["last"], (x, y), page.radius.value())
            self._stroke["last"] = (x, y)
        else:
            return
        s = self._stroke
        r = page.radius.value()
        h, w = model.index.inverse.shape
        seg_box = None
        for (px, py) in pts:
            y0, y1 = max(int(py - r), 0), min(int(py + r) + 1, h)
            x0, x1 = max(int(px - r), 0), min(int(px + r) + 1, w)
            if y0 >= y1 or x0 >= x1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            m = (xx + 0.5 - px) ** 2 + (yy + 0.5 - py) ** 2 <= r * r
            u = model.index.inverse[y0:y1, x0:x1]
            if page.same_side.isChecked():
                m &= model.water_of[u] == s["water"]
            if page.one_province.isChecked():
                m &= model.province_of[u] == s["pid"]
            s["idx"][y0:y1, x0:x1][m] = s["value"]
            seg_box = _box_union(seg_box, (y0, y1, x0, x1))
        if seg_box is None:
            return
        s["box"] = _box_union(s["box"], seg_box)
        y0, y1, x0, x1 = seg_box
        item = self.map_view.scene.addPixmap(QPixmap.fromImage(rgb_to_qimage(s["pal"][s["idx"][y0:y1, x0:x1]])))
        item.setPos(x0, y0)
        item.setZValue(0.9)
        item.setVisible(self.map_view.mode == "terrain_bmp")
        self._temp_items.append(item)

    def _finish_visual_stroke(self) -> None:
        s = self._stroke
        if s is None or "idx" not in s:
            return
        idx, pal, box = s["idx"], s["pal"], s["box"]
        self._end_stroke()
        if box is None:
            return
        self._commit_extras(self.model.extras.replace(terrain_idx=idx, terrain_palette=pal),
                            f"Painted terrain.bmp index {s['value']}", terrain_box=box)

    # ---- Trees -----------------------------------------------------------------------------------

    def _trees(self):
        from ...core.terrain_gen import tree_palette, trees_shape
        got = mx.current_trees(self.model)
        if got is not None:
            return got
        shape = trees_shape(self.model, None)
        return np.zeros(shape, np.uint8), tree_palette(None)

    def _paint_trees(self, kind, x, y, mods) -> None:
        model = self.model
        page = self.pages["trees"]
        if kind == "release":
            s = self._stroke
            if s is not None and "tidx" in s:
                self._stroke = None
                if s["changed"]:
                    self._commit_extras(model.extras.replace(trees_idx=s["tidx"], trees_palette=s["pal"]),
                                        "Painted trees" if s["value"] else "Erased trees")
            return
        if kind == "press":
            idx, pal = self._trees()
            self._stroke = {"tidx": idx.copy(), "pal": pal, "value": int(page.kinds.currentData() or 0),
                            "last": (x, y), "changed": False}
            pts = [(x, y)]
            if not self.overlay_checks["trees"].isChecked():
                self.overlay_checks["trees"].setChecked(True)
        elif kind == "move" and self._stroke is not None and "tidx" in self._stroke:
            pts = self._disc_points(self._stroke["last"], (x, y), page.radius.value())
            self._stroke["last"] = (x, y)
        else:
            return
        s = self._stroke
        th, tw = s["tidx"].shape
        w, h = model.size
        sx, sy = tw / w, th / h
        r = page.radius.value() * 1.0  # trees.bmp pixels
        for (px, py) in pts:
            cx, cy = px * sx, py * sy
            y0, y1 = max(int(cy - r), 0), min(int(cy + r) + 1, th)
            x0, x1 = max(int(cx - r), 0), min(int(cx + r) + 1, tw)
            if y0 >= y1 or x0 >= x1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            m = (xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= r * r
            s["tidx"][y0:y1, x0:x1][m] = s["value"]
            s["changed"] = True
        build_trees(self.trees, model, s["tidx"], s["pal"])
        self.trees.set_visible(True)

    def _generate_trees(self) -> None:
        if self.model is None:
            return
        from ...core.terrain_gen import generate_trees
        model = self.model
        page = self.pages["trees"]
        idx, pal = self._trees()
        scope = page.scope.currentIndex()
        mask_provs = None
        if scope in (1, 2):
            st = model.states.get(self._sel_state) if self._sel_state is not None else None
            if st is None:
                self.console.warn("Select a state first (Select tool).")
                return
            mask_provs = st.provinces if scope == 1 else [p for s in model.states_of_country(st.owner) for p in s.provinces]
        new = generate_trees(model, idx.shape, page.density.value() / 100.0, page.seed.value())
        if mask_provs is not None:
            th, tw = idx.shape
            h, w = model.index.inverse.shape
            ys = np.minimum((np.arange(th) + 0.5) * h / th, h - 1).astype(np.int64)
            xs = np.minimum((np.arange(tw) + 0.5) * w / tw, w - 1).astype(np.int64)
            under = model.province_of[model.index.inverse[np.ix_(ys, xs)]]
            inside = np.isin(under, np.array(sorted(mask_provs)))
            new = np.where(inside, new, idx).astype(np.uint8)
        self._commit_extras(model.extras.replace(trees_idx=new, trees_palette=pal),
                            "Generated trees.bmp" + (" for the selection" if mask_provs is not None else ""))
        if not self.overlay_checks["trees"].isChecked():
            self.overlay_checks["trees"].setChecked(True)

    # ---- Adjacencies -------------------------------------------------------------------------------

    def _adj_rows(self):
        return mx.current_adjacencies(self.model, self._orig()) if self.model is not None else ()

    def _adj_refresh_table(self) -> None:
        self.pages["adj"].set_rows(self._adj_rows(), self._adj_status)

    def _adj_validate(self, log: bool) -> list:
        if self.model is None:
            return []
        rows = self._adj_rows()
        lines = mx.read_lines(self.model.files, "adjacencies", "map/adjacencies.csv") \
            if self.model.extras.adjacencies is None else None
        issues = check_adjacencies(self.model, rows, td.adjacency_rules(self.model.files), lines)
        status: dict[int, tuple[str, str]] = {}
        for iss in issues:
            if iss.row is None:
                continue
            level, text = status.get(iss.row, ("ok", ""))
            level = "error" if "error" in (level, iss.level) else "warning"
            status[iss.row] = (level, (text + "\n" if text else "") + iss.text)
        self._adj_status = status
        self._adj_refresh_table()
        self._update_overlays()
        n_err = sum(1 for i in issues if i.level == "error")
        n_warn = len(issues) - n_err
        self.pages["adj"].status.setText(f"{len(rows)} adjacencies: {n_err} error(s), {n_warn} warning(s)."
                                         if issues else f"{len(rows)} adjacencies, no problems found.")
        if log:
            for iss in issues:
                (self.console.error if iss.level == "error" else self.console.warn)("Adjacencies: " + iss.text)
            if not issues:
                self.console.info("Adjacencies: no problems found.")
        return issues

    def _adj_start_pick(self) -> None:
        if self.model is None:
            return
        self._adj_pick = []
        self._adj_picking = True
        self.markers.clear()
        self.pages["adj"].status.setText("Click the From province...")

    def _paint_adj(self, kind, x, y, mods) -> None:
        if kind != "press":
            return
        hit = self._at(x, y)
        if hit is None:
            return
        pid = hit[0]
        page = self.pages["adj"]
        if not getattr(self, "_adj_picking", False):
            # Not picking: a click selects the nearest adjacency row.
            rows = self._adj_rows()
            for i, r in enumerate(rows):
                if pid in (r.frm, r.to):
                    page.table.selectRow(i)
                    return
            return
        self._adj_pick.append(pid)
        kind_key = page.kind.currentData()
        need = 3 if kind_key in ("sea", "lake") else 2
        self.markers.set_points(self.model, list(self._adj_pick), list(self._adj_pick))
        if len(self._adj_pick) < need:
            page.status.setText(["Click the From province...", "Click the To province...",
                                 "Click the province crossed (sea/lake, or the canal's land province)..."][len(self._adj_pick)])
            return
        frm, to = self._adj_pick[0], self._adj_pick[1]
        through = self._adj_pick[2] if need == 3 else -1
        self._adj_pick = []
        self._adj_picking = False
        self.markers.clear()
        row = AdjRow(frm, to, kind_key, through, rule=page.rule.currentData() or "", comment=page.comment.text().strip())
        rules = td.adjacency_rules(self.model.files)
        issues = check_adjacency(self.model, row, None, rules)
        errors = [i for i in issues if i.level == "error"]
        if errors:
            for i in errors:
                self.console.error("Adjacency not added: " + i.text)
            page.status.setText("Not added: " + errors[0].text)
            return
        for i in issues:
            self.console.warn("Adjacency added with a warning: " + i.text)
        rows = tuple(self._adj_rows()) + (row,)
        self._commit_extras(self.model.extras.replace(adjacencies=rows),
                            f"Added adjacency {frm} -> {to} ({kind_key or 'land'}"
                            + (f" through {through}" if through >= 0 else "") + ")")
        self._adj_validate(log=False)
        page.table.selectRow(len(rows) - 1)

    def _adj_delete(self) -> None:
        sel = self.pages["adj"].selected_rows()
        if not sel or self.model is None:
            return
        rows = [r for i, r in enumerate(self._adj_rows()) if i not in sel]
        self._adj_selected = None
        self._commit_extras(self.model.extras.replace(adjacencies=tuple(rows)), f"Deleted {len(sel)} adjacency row(s)")
        self._adj_validate(log=False)

    def _adj_apply_row(self) -> None:
        sel = self.pages["adj"].selected_rows()
        if not sel or self.model is None:
            return
        page = self.pages["adj"]
        rows = list(self._adj_rows())
        import dataclasses
        rules = td.adjacency_rules(self.model.files)
        for i in sel:
            new = dataclasses.replace(rows[i], kind=page.kind.currentData(), rule=page.rule.currentData() or "",
                                      comment=page.comment.text().strip())
            errors = [x for x in check_adjacency(self.model, new, None, rules) if x.level == "error"]
            if errors:
                self.console.error(f"Row {i + 1} not changed: " + errors[0].text)
                continue
            rows[i] = new
        self._commit_extras(self.model.extras.replace(adjacencies=tuple(rows)), f"Changed {len(sel)} adjacency row(s)")
        self._adj_validate(log=False)

    def _adj_select_row(self, i: int) -> None:
        rows = self._adj_rows()
        if not 0 <= i < len(rows):
            return
        self._adj_selected = i
        r = rows[i]
        page = self.pages["adj"]
        page.kind.setCurrentIndex(max(page.kind.findData(r.kind), 0))
        page.rule.setCurrentIndex(max(page.rule.findData(r.rule), 0))
        page.comment.setText(r.comment)
        level, text = self._adj_status.get(i, ("ok", ""))
        page.status.setText(text or "No problems found.")
        self._update_overlays()
        box = mx.province_bbox(self.model, [p for p in (r.frm, r.to, r.through) if p >= 0])
        if box is not None:
            y0, y1, x0, x1 = box
            if (x1 - x0) < self.model.size[0] / 2:
                self.map_view.frame(QRectF(x0, y0, x1 - x0, y1 - y0).adjusted(-40, -40, 40, 40))

    # ---- Inspector edits ---------------------------------------------------------------------------

    def _on_inspector_edit(self, key: str, value) -> None:
        model = self.model
        if model is None:
            return
        pid, sid = self._province, self._sel_state
        if key == "terrain" and pid is not None:
            info = model.province_info.get(pid)
            rgb = next((c for c, i in model.definitions.items() if i["id"] == pid), None)
            if info is None or rgb is None or info.get("terrain") == value:
                return
            defs = dict(model.definitions)
            defs[rgb] = dict(info, terrain=value)
            new, changed = derive_model(model, definitions=defs, changed_provinces=[pid], category_colors=self.category_colors)
            self._commit(new, f"Province {pid}: gameplay terrain {value}", changed)
            return
        if key == "vp_name" and pid is not None:
            if model.extras.vp_names.get(pid, td.vp_names(model.files).get(pid, "")) == value:
                return
            self._commit_extras(model.extras.replace(vp_names={**model.extras.vp_names, pid: value}),
                                f"Province {pid}: victory point name {value!r}")
            return
        if sid is None or sid not in model.states:
            return
        states = dict(model.states)
        st = self._state_copy(states, sid)
        colors = None
        if key == "owner":
            tag = str(value)
            if tag == (st.owner or "") or len(tag) != 3:
                if len(tag) != 3:
                    self.console.warn("A country tag has three letters.")
                return
            if tag not in model.country_colors:
                colors = {**model.country_colors, tag: self.country_color_loader(tag) or (255, 0, 255)}
            st.owner = tag
            if st.controller:
                st.controller = tag
            if tag not in st.cores:
                st.cores = list(st.cores) + [tag]
            note = f"State {sid}: owner {tag}"
        elif key == "category":
            if st.category == value:
                return
            st.category = value
            note = f"State {sid}: development {value}"
        elif key == "manpower":
            st.manpower = int(value)
            note = f"State {sid}: manpower {int(value)}"
        elif key == "vp" and pid is not None:
            if value:
                st.victory_points[pid] = int(value) if float(value).is_integer() else float(value)
            else:
                st.victory_points.pop(pid, None)
            note = f"Province {pid}: {value:g} victory point(s)"
        elif key.startswith("building:"):
            name = key.split(":", 1)[1]
            if value:
                st.buildings[name] = int(value)
            else:
                st.buildings.pop(name, None)
            note = f"State {sid}: {name} {int(value)}"
        elif key.startswith("pbuilding:") and pid is not None:
            name = key.split(":", 1)[1]
            blds = dict(st.province_buildings.get(pid, {}))
            if value:
                blds[name] = int(value)
            else:
                blds.pop(name, None)
            if blds:
                st.province_buildings[pid] = blds
            else:
                st.province_buildings.pop(pid, None)
            note = f"Province {pid}: {name} {int(value)}"
        else:
            return
        new, changed = derive_model(model, states=states, changed_states=[sid], country_colors=colors,
                                    category_colors=self.category_colors)
        self.committer(new, note)
        self.model = new
        self.console.info(note + " (Ctrl+Z to undo)")
        # Don't rebuild the inspector under the user's cursor: only the map.
        mv = self.map_view
        images = {k: rgb_to_qimage(new.layers[k]) for k in changed if k in new.layers}
        images.update({k: rgb_to_qimage(v) for k, v in self._update_tool_layers(new, [sid]).items()})
        if images:
            mv.update_layers(images)
        mv.swap_model(new)
        self._update_overlays()

    # ---- Checks ----------------------------------------------------------------------------------

    def run_checks(self) -> None:
        if self.model is None:
            return
        model, orig = self.model, self._orig()
        files = model.files
        issues = check_rails(model, mx.current_rails(model, orig), mx.current_supply(model, orig))
        issues += self._adj_validate(log=False)
        issues += check_states(model, td.country_tags(files), td.building_defs(files))
        self.issues.clear()
        for iss in issues:
            item = QListWidgetItem(("ERROR: " if iss.level == "error" else "") + iss.text)
            item.setToolTip(iss.text)
            item.setForeground(QColor(220, 110, 110) if iss.level == "error" else QColor(200, 170, 100))
            item.setData(Qt.ItemDataRole.UserRole, iss.province if iss.province is not None else -1)
            self.issues.addItem(item)
        n_err = sum(1 for i in issues if i.level == "error")
        if issues:
            self.console.warn(f"Check map: {n_err} error(s), {len(issues) - n_err} warning(s) (listed under Check map).")
        else:
            self.issues.addItem("No problems found.")
            self.console.info("Check map: no problems found.")

    def _on_issue_clicked(self, item) -> None:
        pid = item.data(Qt.ItemDataRole.UserRole)
        if pid is not None and pid >= 0 and self.model is not None:
            self._frame_province(int(pid))
