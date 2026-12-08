"""Option panels of the Tools tab (one per tool) and the selection inspector. Widgets only; what
they do is in workspace.py."""
from __future__ import annotations

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QCompleter, QDoubleSpinBox, QFormLayout, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QRadioButton, QButtonGroup, QSpinBox,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..panels.properties_panel import building_label


def hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("Dim")
    label.setWordWrap(True)
    return label


def section(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("SectionTitle")
    return label


def swatch(rgb) -> QIcon:
    pix = QPixmap(14, 14)
    pix.fill(QColor(*[int(c) for c in rgb]) if rgb is not None else QColor(0, 0, 0, 0))
    return QIcon(pix)


def radio_row(labels: list[str]) -> tuple[QWidget, QButtonGroup]:
    box = QWidget()
    row = QHBoxLayout(box)
    row.setContentsMargins(0, 0, 0, 0)
    group = QButtonGroup(box)
    for i, text in enumerate(labels):
        b = QRadioButton(text)
        group.addButton(b, i)
        row.addWidget(b)
        if i == 0:
            b.setChecked(True)
    row.addStretch()
    return box, group


class Page(QWidget):
    def __init__(self, help_text: str) -> None:
        super().__init__()
        self.col = QVBoxLayout(self)
        self.col.setContentsMargins(0, 0, 0, 0)
        self.col.setSpacing(6)
        self.col.addWidget(hint(help_text))

    def finish(self) -> None:
        self.col.addStretch()


class SelectPage(Page):
    def __init__(self) -> None:
        super().__init__("Click the map to select a province and its state; edit them in the inspector below. "
                         "In the Countries view a click selects the whole country.")
        self.finish()


class RailPage(Page):
    connect_hubs = pyqtSignal()
    clear_all = pyqtSignal()

    def __init__(self) -> None:
        super().__init__("Draw: click provinces one after another; each step is routed over touching land "
                         "provinces. Double-click or Esc ends the line, Shift+click starts a new one.\n"
                         "Erase / Set level: click a railway. Shift+click works on one step only, "
                         "otherwise on the whole stretch between junctions and hubs.")
        box, self.mode = radio_row(["Draw", "Erase", "Set level"])
        self.col.addWidget(box)
        form = QFormLayout()
        self.level = QSpinBox()
        self.level.setRange(1, 5)
        self.level.setToolTip("Railway level (1 to 5). Higher levels carry more supply.")
        form.addRow("Level", self.level)
        self.col.addLayout(form)
        b = QPushButton("Connect all supply hubs")
        b.setToolTip("Add railways joining every supply hub on each landmass (minimum spanning tree, routed over "
                     "touching land provinces). Existing railways are kept.")
        b.clicked.connect(self.connect_hubs)
        self.col.addWidget(b)
        b = QPushButton("Remove all railways")
        b.clicked.connect(self.clear_all)
        self.col.addWidget(b)
        self.finish()


class SupplyPage(Page):
    def __init__(self) -> None:
        super().__init__("Click a land province to add a supply hub, click a hub to remove it. Hubs must be on land; "
                         "connect them to a railway (Railways tool) so they carry supply.")
        self.finish()


class VpPage(Page):
    def __init__(self) -> None:
        super().__init__("Click a province to give it victory points (replaces its value). Ctrl+click removes them, "
                         "Alt+click copies a province's value and name into the boxes. The province must be in a state.")
        form = QFormLayout()
        self.value = QDoubleSpinBox()
        self.value.setRange(0.5, 500)
        self.value.setDecimals(1)
        self.value.setValue(1)
        form.addRow("Victory points", self.value)
        self.name = QLineEdit()
        self.name.setPlaceholderText("(keep the current name)")
        self.name.setToolTip("Written to localisation/english/pmt_victory_points_l_english.yml as VICTORY_POINTS_<province>.")
        form.addRow("Name", self.name)
        self.col.addLayout(form)
        self.finish()


class BuildingPage(Page):
    building_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__("Pick a building and click states (state buildings) or provinces (naval bases, bunkers...). "
                         "Drag to paint several. The Buildings view shows the picked building's levels.")
        form = QFormLayout()
        self.building = QComboBox()
        self.building.currentIndexChanged.connect(lambda _i: self.building_changed.emit())
        form.addRow("Building", self.building)
        box, self.mode = radio_row(["Set to", "Add", "Remove all"])
        form.addRow("Click", box)
        self.level = QSpinBox()
        self.level.setRange(0, 99)
        self.level.setValue(1)
        form.addRow("Level", self.level)
        self.col.addLayout(form)
        self.info = hint("")
        self.col.addWidget(self.info)
        self.finish()

    def set_buildings(self, defs) -> None:
        cur = self.building.currentData()
        self.building.blockSignals(True)
        self.building.clear()
        for d in sorted(defs, key=lambda d: (d.provincial, d.name)):
            kind = "province" if d.provincial else "state"
            self.building.addItem(f"{building_label(d.name)} ({kind})", d.name)
        i = self.building.findData(cur)
        self.building.setCurrentIndex(max(i, 0))
        self.building.blockSignals(False)
        self.building_changed.emit()


class OwnerPage(Page):
    def __init__(self) -> None:
        super().__init__("Click or drag over states to give them to this country. Alt+click picks a country from the map.")
        form = QFormLayout()
        row = QHBoxLayout()
        self.tag = QComboBox()
        self.tag.setEditable(True)
        self.tag.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.tag.setMinimumWidth(110)
        self.colour = QLabel()
        self.colour.setFixedSize(18, 18)
        row.addWidget(self.tag, 1)
        row.addWidget(self.colour)
        form.addRow("Country", row)
        self.col.addLayout(form)
        self.add_core = QCheckBox("Add a core of the new owner")
        self.add_core.setChecked(True)
        self.drop_core = QCheckBox("Remove the old owner's core")
        self.controller = QCheckBox("Also set the controller")
        self.controller.setChecked(True)
        self.controller.setToolTip("States with a controller = line get the new owner as controller too.")
        for c in (self.add_core, self.drop_core, self.controller):
            self.col.addWidget(c)
        self.finish()

    def set_tags(self, tags: list[str]) -> None:
        cur = self.tag.currentText()
        self.tag.blockSignals(True)
        self.tag.clear()
        self.tag.addItems(tags)
        comp = QCompleter(tags, self.tag)
        comp.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.tag.setCompleter(comp)
        if cur:
            self.tag.setCurrentText(cur)
        self.tag.blockSignals(False)

    def current_tag(self) -> str:
        return self.tag.currentText().strip().upper()


class CategoryPage(Page):
    def __init__(self) -> None:
        super().__init__("State development level (state_category). Click or drag over states to set it; "
                         "Alt+click picks a state's level.")
        form = QFormLayout()
        self.category = QComboBox()
        form.addRow("Level", self.category)
        self.col.addLayout(form)
        self.finish()

    def set_categories(self, names: list[str], colors: dict) -> None:
        cur = self.category.currentData()
        self.category.clear()
        for n in names:
            self.category.addItem(swatch(colors.get(n, (200, 200, 200))), n.replace("_", " "), n)
        i = self.category.findData(cur)
        self.category.setCurrentIndex(i if i >= 0 else max(self.category.findData("rural"), 0))


class GameplayPage(Page):
    generate = pyqtSignal()

    def __init__(self) -> None:
        super().__init__("Click or drag over land provinces to set their gameplay terrain (definition.csv). "
                         "Alt+click picks a province's terrain.")
        form = QFormLayout()
        self.terrain = QComboBox()
        form.addRow("Terrain", self.terrain)
        self.col.addLayout(form)
        self.update_visual = QCheckBox("Repaint visual terrain under painted provinces")
        self.update_visual.setToolTip("terrain.bmp under the provinces you paint is regenerated from their new gameplay\n"
                                      "terrain, using the settings of 'Visual terrain from gameplay terrain' below.")
        self.update_visual.setChecked(True)
        self.col.addWidget(self.update_visual)
        self.col.addWidget(section("Visual terrain from gameplay terrain"))
        self.gen = GenerateVisualBox()
        self.gen.button.clicked.connect(self.generate)
        self.col.addWidget(self.gen)
        self.finish()

    def set_types(self, names: list[str], colors: dict) -> None:
        cur = self.terrain.currentData()
        self.terrain.clear()
        for n in names:
            if n in ("ocean", "lakes"):
                continue
            self.terrain.addItem(swatch(colors.get(n)), n, n)
        i = self.terrain.findData(cur)
        self.terrain.setCurrentIndex(i if i >= 0 else max(self.terrain.findData("plains"), 0))


class GenerateVisualBox(QWidget):
    def __init__(self) -> None:
        super().__init__()
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.addWidget(hint("Fills terrain.bmp from each province's gameplay terrain, with the graphical terrains the "
                           "vanilla map uses for that type, in noisy patches with wobbly edges."))
        form = QFormLayout()
        self.scope = QComboBox()
        self.scope.addItems(["Whole map", "Selected state", "Selected country", "Provinces painted in this tab"])
        form.addRow("Area", self.scope)
        self.patch = QSpinBox()
        self.patch.setRange(4, 400)
        self.patch.setValue(48)
        self.patch.setSuffix(" px")
        self.patch.setToolTip("Size of the patches where one graphical terrain of a type is used.")
        form.addRow("Patch size", self.patch)
        self.wobble = QSpinBox()
        self.wobble.setRange(0, 8)
        self.wobble.setValue(3)
        self.wobble.setSuffix(" px")
        self.wobble.setToolTip("How far the textures may stray over province borders (never across the coast).")
        form.addRow("Edge wobble", self.wobble)
        self.seed = QSpinBox()
        self.seed.setRange(0, 99999)
        self.seed.setValue(1)
        form.addRow("Seed", self.seed)
        col.addLayout(form)
        self.button = QPushButton("Generate visual terrain")
        col.addWidget(self.button)


class VisualPage(Page):
    generate = pyqtSignal()

    def __init__(self) -> None:
        super().__init__("Paint terrain.bmp with a round brush. Alt+click picks the index under the cursor.")
        self.indices = QListWidget()
        self.indices.setMaximumHeight(190)
        self.col.addWidget(self.indices)
        form = QFormLayout()
        self.radius = QSpinBox()
        self.radius.setRange(1, 200)
        self.radius.setValue(8)
        self.radius.setSuffix(" px")
        form.addRow("Brush radius", self.radius)
        self.col.addLayout(form)
        self.same_side = QCheckBox("Don't paint across the coast")
        self.same_side.setToolTip("Only paint pixels on the same side (land or water) as where the stroke started.")
        self.same_side.setChecked(True)
        self.one_province = QCheckBox("Stay inside the starting province")
        self.col.addWidget(self.same_side)
        self.col.addWidget(self.one_province)
        self.col.addWidget(section("Visual terrain from gameplay terrain"))
        self.gen = GenerateVisualBox()
        self.gen.button.clicked.connect(self.generate)
        self.col.addWidget(self.gen)
        self.finish()

    def set_palette(self, palette: np.ndarray, names: dict, used: np.ndarray | None) -> None:
        cur = self.current()
        self.indices.clear()
        for i in range(256):
            name = names.get(i)
            if not name and (used is None or not used[i]):
                continue
            item = QListWidgetItem(swatch(palette[i]), f"{i}: {name}" if name else f"{i}")
            item.setData(Qt.ItemDataRole.UserRole, i)
            self.indices.addItem(item)
        self.select_index(cur if cur is not None else 0)

    def current(self) -> int | None:
        item = self.indices.currentItem()
        return None if item is None else int(item.data(Qt.ItemDataRole.UserRole))

    def select_index(self, i: int) -> None:
        for r in range(self.indices.count()):
            if self.indices.item(r).data(Qt.ItemDataRole.UserRole) == i:
                self.indices.setCurrentRow(r)
                return
        if self.indices.count():
            self.indices.setCurrentRow(0)


TREE_NAMES = {0: "No trees (erase)", 5: "Temperate, light", 6: "Temperate", 2: "Conifer, light", 3: "Conifer",
              28: "Jungle", 29: "Jungle, dark", 11: "Palms"}


class TreesPage(Page):
    generate = pyqtSignal()

    def __init__(self) -> None:
        super().__init__("trees.bmp says where the game draws trees (and counts as forest for its automatic "
                         "terrain). Paint with a brush or generate it from the gameplay terrain.")
        self.kinds = QComboBox()
        form = QFormLayout()
        form.addRow("Paint", self.kinds)
        self.radius = QSpinBox()
        self.radius.setRange(1, 200)
        self.radius.setValue(10)
        self.radius.setSuffix(" px")
        form.addRow("Brush radius", self.radius)
        self.col.addLayout(form)
        self.col.addWidget(section("Generate trees.bmp"))
        self.col.addWidget(hint("Trees on forest and jungle provinces (and a few elsewhere), in clumps, with the tree "
                                "types and densities of the vanilla map."))
        form = QFormLayout()
        self.scope = QComboBox()
        self.scope.addItems(["Whole map", "Selected state", "Selected country"])
        form.addRow("Area", self.scope)
        self.density = QSpinBox()
        self.density.setRange(0, 200)
        self.density.setValue(100)
        self.density.setSuffix(" %")
        form.addRow("Density", self.density)
        self.seed = QSpinBox()
        self.seed.setRange(0, 99999)
        self.seed.setValue(7)
        form.addRow("Seed", self.seed)
        self.col.addLayout(form)
        b = QPushButton("Generate trees")
        b.clicked.connect(self.generate)
        self.col.addWidget(b)
        self.finish()

    def set_palette(self, palette: np.ndarray, used: np.ndarray | None) -> None:
        cur = self.kinds.currentData()
        self.kinds.clear()
        for i in sorted(set(TREE_NAMES) | (set(np.flatnonzero(used).tolist()) if used is not None else set())):
            self.kinds.addItem(swatch(palette[i]), f"{TREE_NAMES.get(i, 'Index ' + str(i))} ({i})", i)
        idx = self.kinds.findData(cur)
        self.kinds.setCurrentIndex(idx if idx >= 0 else max(self.kinds.findData(6), 0))


ADJ_TYPE_LABELS = [("sea", "Sea crossing / canal"), ("impassable", "Impassable border"), ("", "Land connection"),
                   ("lake", "Lake crossing")]


class AdjacencyPage(Page):
    start_pick = pyqtSignal()
    delete_rows = pyqtSignal()
    apply_row = pyqtSignal()
    validate = pyqtSignal()
    row_selected = pyqtSignal(int)

    def __init__(self) -> None:
        super().__init__("New: press 'Pick on map', then click the From province, the To province and (for sea and "
                         "lake crossings) the province crossed. For a canal between two seas, click the two sea "
                         "provinces and then the canal's land province. Every row is checked before it's added.")
        form = QFormLayout()
        self.kind = QComboBox()
        for key, label in ADJ_TYPE_LABELS:
            self.kind.addItem(label, key)
        form.addRow("Type", self.kind)
        self.rule = QComboBox()
        form.addRow("Rule", self.rule)
        self.comment = QLineEdit()
        form.addRow("Comment", self.comment)
        self.col.addLayout(form)
        row = QHBoxLayout()
        self.pick = QPushButton("Pick on map")
        self.pick.setObjectName("Primary")
        self.pick.clicked.connect(self.start_pick)
        self.apply = QPushButton("Apply to row")
        self.apply.setToolTip("Set the selected row's type, rule and comment to the ones above.")
        self.apply.clicked.connect(self.apply_row)
        row.addWidget(self.pick)
        row.addWidget(self.apply)
        self.col.addLayout(row)
        self.status = hint("")
        self.col.addWidget(self.status)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["From", "To", "Type", "Through", "Rule", "Comment", "Check"])
        self.table.verticalHeader().setDefaultSectionSize(20)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        # Interactive + one resize after filling: ResizeToContents re-measures on every setItem,
        # which took seconds for vanilla's ~250 rows.
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(220)
        self.table.itemSelectionChanged.connect(self._on_select)
        self.col.addWidget(self.table, 1)
        row = QHBoxLayout()
        b = QPushButton("Delete selected")
        b.clicked.connect(self.delete_rows)
        row.addWidget(b)
        b = QPushButton("Check all")
        b.clicked.connect(self.validate)
        row.addWidget(b)
        self.col.addLayout(row)

    def _on_select(self) -> None:
        rows = self.selected_rows()
        if rows:
            self.row_selected.emit(rows[0])

    def selected_rows(self) -> list[int]:
        return sorted({i.row() for i in self.table.selectedIndexes()})

    def set_rules(self, names: list[str]) -> None:
        cur = self.rule.currentData()
        self.rule.clear()
        self.rule.addItem("(none)", "")
        for n in names:
            self.rule.addItem(n, n)
        i = self.rule.findData(cur)
        self.rule.setCurrentIndex(max(i, 0))

    def set_rows(self, rows, status: dict[int, tuple[str, str]]) -> None:
        sel = self.selected_rows()
        self.table.blockSignals(True)
        self.table.setUpdatesEnabled(False)
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            level, text = status.get(i, ("ok", ""))
            vals = [str(r.frm), str(r.to), r.kind or "land", str(r.through), r.rule, r.comment,
                    {"error": "ERROR", "warning": "warning"}.get(level, "ok")]
            for c, v in enumerate(vals):
                item = QTableWidgetItem(v)
                if c == 6:
                    item.setToolTip(text or "No problems found.")
                    if level == "error":
                        item.setForeground(QColor(220, 110, 110))
                    elif level == "warning":
                        item.setForeground(QColor(200, 170, 100))
                self.table.setItem(i, c, item)
        self.table.resizeColumnsToContents()
        self.table.setUpdatesEnabled(True)
        self.table.blockSignals(False)
        if sel and sel[0] < len(rows):
            self.table.selectRow(sel[0])


class Inspector(QWidget):
    """What's selected (province and its state), with editable fields."""
    edited = pyqtSignal(str, object)  # (field, value): owner, category, manpower, building:<name>,
    #                                   pbuilding:<name>, vp, terrain, vp_name

    def __init__(self) -> None:
        super().__init__()
        self.col = QVBoxLayout(self)
        self.col.setContentsMargins(0, 0, 0, 0)
        self.title = QLabel("Nothing selected")
        self.title.setObjectName("SectionTitle")
        self.title.setWordWrap(True)
        self.col.addWidget(self.title)
        self.form_host = QWidget()
        self.form = QFormLayout(self.form_host)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.col.addWidget(self.form_host)
        self._loading = False

    def clear(self, text: str = "Nothing selected") -> None:
        self.title.setText(text)
        while self.form.rowCount():
            self.form.removeRow(0)

    def _spin(self, value: int, maximum: int, key: str, double=False):
        box = QDoubleSpinBox() if double else QSpinBox()
        box.setRange(0, max(maximum, 1) if maximum else 2_000_000_000)
        if double:
            box.setDecimals(1)
        box.setValue(value)
        box.setKeyboardTracking(False)
        box.valueChanged.connect(lambda v, k=key: None if self._loading else self.edited.emit(k, v))
        return box

    def show(self, model, province: int | None, state, tags: list[str], categories: list[str],
             buildings, terrain_types: list[str], vp_names: dict) -> None:  # noqa: A003 - Qt name, intended
        self._loading = True
        self.clear("")
        info = model.province_info.get(province) if province is not None else None
        head = []
        if info:
            head.append(f"Province {province}: {info['type']}, {info.get('terrain')}"
                        + (", coastal" if info.get("coastal") else ""))
        if state is not None:
            head.append(f"State {state.id}: {state.name}")
        self.title.setText("\n".join(head) or "Nothing selected")
        if info and info["type"] == "land":
            terrain = QComboBox()
            for t in terrain_types:
                if t not in ("ocean", "lakes"):
                    terrain.addItem(t, t)
            terrain.setCurrentIndex(max(terrain.findData(info.get("terrain")), 0))
            terrain.currentIndexChanged.connect(
                lambda _i, b=terrain: None if self._loading else self.edited.emit("terrain", b.currentData()))
            self.form.addRow("Gameplay terrain", terrain)
        if state is not None:
            owner = QComboBox()
            owner.setEditable(True)
            owner.addItems(tags if state.owner in tags or not state.owner else [state.owner] + tags)
            owner.setCurrentText(state.owner or "")
            owner.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            owner.lineEdit().editingFinished.connect(
                lambda b=owner: None if self._loading else self.edited.emit("owner", b.currentText().strip().upper()))
            owner.activated.connect(
                lambda _i, b=owner: None if self._loading else self.edited.emit("owner", b.currentText().strip().upper()))
            self.form.addRow("Owner", owner)
            cat = QComboBox()
            for n in categories:
                cat.addItem(n.replace("_", " "), n)
            if state.category and cat.findData(state.category) < 0:
                cat.addItem(state.category, state.category)
            cat.setCurrentIndex(max(cat.findData(state.category), 0))
            cat.currentIndexChanged.connect(
                lambda _i, b=cat: None if self._loading else self.edited.emit("category", b.currentData()))
            self.form.addRow("Development", cat)
            self.form.addRow("Manpower", self._spin(state.manpower, 0, "manpower"))
            if info and info["type"] == "land" and province in state.provinces:
                vp = self._spin(0, 500, "vp", double=True)
                vp.setValue(float(state.victory_points.get(province, 0)))
                vp.setToolTip("0 = no victory points")
                self.form.addRow("Victory points", vp)
                name = QLineEdit(vp_names.get(province, ""))
                name.editingFinished.connect(
                    lambda b=name: None if self._loading else self.edited.emit("vp_name", b.text().strip()))
                self.form.addRow("VP name", name)
            for d in sorted((b for b in buildings if not b.provincial), key=lambda d: d.name):
                lv = int(state.buildings.get(d.name, 0))
                if lv or d.name in ("infrastructure", "industrial_complex", "arms_factory", "dockyard", "air_base"):
                    self.form.addRow(building_label(d.name), self._spin(lv, 0, "building:" + d.name))
            if info and province in state.provinces:
                pb = state.province_buildings.get(province, {})
                for d in sorted((b for b in buildings if b.provincial), key=lambda d: d.name):
                    lv = int(pb.get(d.name, 0))
                    if lv or (d.name in ("naval_base", "bunker", "coastal_bunker")
                              and (not d.coastal_only or info.get("coastal"))):
                        self.form.addRow(f"{building_label(d.name)} (province)",
                                         self._spin(lv, 0, "pbuilding:" + d.name))
        self._loading = False
