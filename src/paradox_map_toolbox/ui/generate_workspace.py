"""Generate mode: build a HoI4 map from scratch (or on top of an imported one).

Laid out like a game engine:
- left: the Map panel (seed, size, water level, preview, presets, import, Generate map),
- middle: the map with a layer dropdown over it, and the node graph under it while the
  Height or Colour step is in Procedural mode,
- right: the steps (Height ... Export) as tabs, the selected step's settings, and the big
  "Open in Edit tab" button,
- bottom: the console.

Height, weather, terrain, colour and density update live while settings change. Big previews
are refined progressively (a rough version first, then sharper ones). Provinces, states,
countries and strategic regions are made on demand, always at full size.
"""
from __future__ import annotations

import copy
import random
import shutil
import time
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QSplitter, QStackedWidget, QTabBar, QVBoxLayout, QWidget,
)
from scipy import ndimage

from ..core.config import Config, program_dir
from ..core.generate import fields as F
from ..core.generate import importer as I
from ..core.generate import political as P
from ..core.generate.graphs import default_colour_graph, default_height_graph, graph_dict
from ..core.generate.pipeline import POLITICAL_DEPENDS, FieldCache, compute_fields
from ..core.generate.settings import DEFAULT_COLOURS, MAP_SIZES, TERRAINS, GeneratorSettings
from ..core.generate.writer import write_generated
from ..core.nodes.types import Cancelled, EvalContext
from .cook import Cooker
from .generate.controls import SettingsForm
from .generate.map_panel import GenMapView
from .generate.pages import (STEP_TITLES, STEPS, ExportPage, ImportPane, ModePage, ProceduralPane, QuickPage,
                             colour_page, density_page, height_page, terrain_page, weather_page)
from .nodegraph.panel import NodeGraphPanel
from .panels.console_panel import ConsolePanel
from .qt_numpy import rgb_to_qimage
from .widgets.fine_controls import FineSpinBox
from . import theme

FIELD_GROUPS = ("map", "height", "weather", "terrain", "colour", "density")
POLITICAL_STEPS = ("provinces", "states", "countries", "regions")
PREVIEW_STEPS = (("Full size", 1), ("1/2 size", 2), ("1/4 size", 4))
SETTINGS_FILE = "generator_settings.json"
EDIT_FOLDER = "generated_map"  # where "Open in Edit tab" writes the map (next to the program)
PROGRESSIVE_MIN_PIXELS = 400_000  # previews smaller than this are fast enough without a rough pass
ROUGH_PIXELS = 40_000             # size of the first rough pass


def _render_fields(f: dict) -> dict[str, np.ndarray]:
    out = {}
    if "height" in f:
        out["height"] = F.render_height(f["height"])
    if "temperature" in f:
        out["temperature"] = F.render_temperature(f["temperature"])
        out["moisture"] = F.render_moisture(f["moisture"], f["height"])
    if "terrain" in f:
        out["terrain"] = F.render_terrain(f["terrain"])
    if "colour" in f:
        out["colour"] = f["colour"]
    if "density" in f:
        out["density"] = F.render_density(f["density"], f["terrain"])
    return out


def _render_political(pol: P.Political) -> dict[str, np.ndarray]:
    out = {"provinces": pol.rgb}
    if pol.states:
        out["states"] = P.render_states(pol)
    if pol.countries:
        out["countries"] = P.render_countries(pol)
    if pol.regions:
        out["regions"] = P.render_regions(pol)
    return out


def _render_step(name: str, f: dict) -> dict[str, np.ndarray]:
    """The display images of one field step, as soon as that step is done."""
    if name == "height":
        return {"height": F.render_height(f["height"])}
    if name == "weather":
        return {"temperature": F.render_temperature(f["temperature"]),
                "moisture": F.render_moisture(f["moisture"], f["height"])}
    if name == "terrain":
        return {"terrain": F.render_terrain(f["terrain"])}
    if name == "colour":
        return {"colour": f["colour"]}
    if name == "density":
        return {"density": F.render_density(f["density"], f["terrain"])}
    return {}


def refine_steps(width: int, height: int, target: int) -> list[int]:
    """Grid steps for progressive refinement, coarse to fine, ending with `target`.
    Small previews get just [target]."""
    pixels = (width / target) * (height / target)
    if pixels < PROGRESSIVE_MIN_PIXELS:
        return [target]
    k = 0
    while pixels / 4 ** (k + 1) >= ROUGH_PIXELS:
        k += 1
    # Each level 4x the pixels of the one before, skipping the one just above the target (it
    # costs nearly as much as the target itself, mostly erosion), then the target.
    return [target * 2 ** j for j in range(k, 1, -1)] + [target]


def qimage_to_gray(image: QImage) -> np.ndarray:
    img = image.convertToFormat(QImage.Format.Format_Grayscale8)
    w, h = img.width(), img.height()
    ptr = img.constBits()
    ptr.setsize(img.sizeInBytes())
    return np.frombuffer(ptr, np.uint8).reshape(h, img.bytesPerLine())[:, :w].copy()


class GenerateWorkspace(QWidget):
    open_in_edit = pyqtSignal(str)  # provinces.bmp of a written map, to load in the Edit tab

    def __init__(self, config: Config | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config or Config.load()
        self.settings = GeneratorSettings()
        self._settings_path = program_dir() / SETTINGS_FILE
        self._load_error = ""
        if self._settings_path.is_file():
            try:
                self.settings = GeneratorSettings.load(self._settings_path)
            except (OSError, ValueError) as exc:
                self._load_error = f"Couldn't read {self._settings_path.name} ({exc}); using the default settings."
        self.model_provider = None      # set by the main window: returns the Edit tab's MapModel (or None)
        self.cache = FieldCache()
        self.cooker = Cooker(self)
        self.fields: dict = {}          # latest field arrays shown (preview or full size)
        self.fields_step = 0
        self.fields_key = ""            # the settings those fields were made with
        self._state_of_province = None
        self.pol: P.Political | None = None
        self.pol_fields: dict | None = None  # the full-size fields the provinces were made from
        self.pol_key = ""
        self._kinds: dict[str, str] = {}  # channel -> what its running job is ("preview", "political"...)
        self._job_started = 0.0
        self._rough_seconds = 0.25        # how long the last preview took to show something
        self._open_after = False        # open in the Edit tab once the provinces are made

        self.console = ConsolePanel()
        self.map_view = GenMapView()
        self.map_view.probe = self._probe

        # Node graphs for the Procedural modes (shown under the map).
        self.height_graph = NodeGraphPanel(kind="heightmap")
        self.colour_graph = NodeGraphPanel(kind="colour")
        for panel, provider in ((self.height_graph, self._height_thumb_context),
                                (self.colour_graph, self._colour_thumb_context)):
            panel.set_cooker(self.cooker)
            panel.set_context_provider(provider)
            panel.message.connect(self.console.warn)
            panel.info.connect(self.console.info)
        self.height_graph.graph_changed.connect(lambda: self._on_graph_changed("height", self.height_graph))
        self.colour_graph.graph_changed.connect(lambda: self._on_graph_changed("colour", self.colour_graph))
        self._load_graphs()

        sp = lambda: self.settings  # noqa: E731 - pages always read the current settings object
        self.height_procedural = ProceduralPane(self.height_graph, "heightmap")
        self.height_procedural.reset_graph.connect(lambda: self._reset_graph("height"))
        self.import_pane = ImportPane()
        self.import_pane.import_file.connect(self.import_heightmap_dialog)
        self.import_pane.import_edit.connect(self.import_from_edit)
        self.colour_procedural = ProceduralPane(self.colour_graph, "colour")
        self.colour_procedural.reset_graph.connect(lambda: self._reset_graph("colour"))
        colour_simple = colour_page(sp)
        colour_simple.reset_colours.connect(self._reset_colours)
        self.pages = {
            "height": ModePage(height_page(sp), [
                ("Procedural", self.height_procedural, "A node graph: noises, masks, erosion... (under the map)."),
                ("Imported", self.import_pane, "An existing heightmap image, or the map open in the Edit tab."),
            ]),
            "weather": weather_page(sp), "terrain": terrain_page(sp),
            "colour": ModePage(colour_simple, [
                ("Procedural", self.colour_procedural,
                 "Every colour and shading setting is an input of the Colour Output node: drive them with noise."),
            ]),
            "density": density_page(sp), "quick": QuickPage(sp),
            "export": ExportPage(sp, self.config),
        }
        for page in self.pages.values():
            page.form.changed.connect(self._on_setting_changed)
        self.pages["height"].mode_changed.connect(lambda m: self._on_mode_changed("height", m))
        self.pages["colour"].mode_changed.connect(lambda m: self._on_mode_changed("colour", m))
        self.pages["quick"].run.connect(self.run_political)

        # ---- Layout -----------------------------------------------------------------
        self.graph_stack = QStackedWidget()
        self.graph_stack.addWidget(self.height_graph)
        self.graph_stack.addWidget(self.colour_graph)
        self.center = QSplitter(Qt.Orientation.Vertical)
        self.center.addWidget(self.map_view)
        self.center.addWidget(self.graph_stack)
        self.center.setStretchFactor(0, 3)
        self.center.setStretchFactor(1, 2)
        self.center.setSizes([420, 300])
        self.graph_stack.hide()

        top = QSplitter(Qt.Orientation.Horizontal)
        top.addWidget(self._build_map_panel())
        top.addWidget(self.center)
        top.addWidget(self._build_step_panel())
        top.setStretchFactor(0, 0)
        top.setStretchFactor(1, 3)
        top.setStretchFactor(2, 1)
        top.setSizes([270, 960, 470])
        main = QSplitter(Qt.Orientation.Vertical)
        main.addWidget(top)
        main.addWidget(self.console)
        main.setStretchFactor(0, 4)
        main.setStretchFactor(1, 1)
        main.setSizes([700, 160])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.addWidget(main, 1)

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(250)
        self._preview_timer.timeout.connect(self.update_preview)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(1000)
        self._save_timer.timeout.connect(self.save_settings)

        self.cooker.done.connect(self._on_done)
        self.cooker.partial.connect(self._on_partial)
        self.cooker.failed.connect(self._on_failed)
        self.cooker.busy_changed.connect(self._on_busy)

        self._restore_import()
        self._refresh_map_panel()
        self._refresh_modes()
        self.map_view.set_map_size(self.settings.map.width, self.settings.map.height)
        self._on_step_changed(0)
        self.console.info("Generate tab ready. Change any setting to see it live, or press Generate map.")
        if self._load_error:
            self.console.warn(self._load_error)
        if self.auto_button.isChecked():
            QTimer.singleShot(0, self.update_preview)
        else:
            self.console.info("Auto-generate is off: nothing is made until you press Update preview or Generate map "
                              "(or turn Auto-generate on, top left).")
        self._set_thumbnails_paused(not self.auto_button.isChecked())

    # ---- Left: the Map panel ---------------------------------------------------------

    def _build_map_panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("Panel")
        panel.setMinimumWidth(250)
        v = QVBoxLayout(panel)
        v.setContentsMargins(10, 8, 10, 10)
        v.setSpacing(6)
        head = QHBoxLayout()
        title = QLabel("Map")
        title.setObjectName("PanelTitle")
        head.addWidget(title)
        head.addStretch()
        self.auto_button = QPushButton()
        self.auto_button.setCheckable(True)
        self.auto_button.setChecked(False)  # always starts off: nothing is generated at start-up
        self.auto_button.setToolTip(
            "Auto-generate: preview the map when the program starts and every time a setting changes\n"
            "(a change stops the cook that's running and starts again with the new settings).\n"
            "Off: nothing is generated, not even node thumbnails, until you press Update preview,\n"
            "Generate map or a Political button yourself. Always off when the program starts.")
        self.auto_button.toggled.connect(self._on_auto_toggled)
        head.addWidget(self.auto_button)
        v.addLayout(head)
        self._style_auto_button()

        # Seed first: it's the setting you change most.
        seed_title = QLabel("Seed")
        seed_title.setObjectName("SectionTitle")
        v.addWidget(seed_title)
        row = QHBoxLayout()
        self.seed_box = FineSpinBox()
        self.seed_box.setRange(0, 2_000_000_000)
        self.seed_box.setKeyboardTracking(False)
        self.seed_box.setToolTip("The same seed and settings always give the same map.")
        self.seed_box.setStyleSheet(f"font-size: {theme.pt(1.3)}; font-weight: 600; padding: 3px;")
        self.seed_box.valueChanged.connect(self._on_seed)
        dice = QPushButton("Random")
        dice.setToolTip("Pick a random seed: a completely different map with the same settings.")
        dice.clicked.connect(lambda: self.seed_box.setValue(random.randrange(0, 1_000_000)))
        row.addWidget(self.seed_box, 1)
        row.addWidget(dice)
        v.addLayout(row)

        size_title = QLabel("Size")
        size_title.setObjectName("SectionTitle")
        v.addWidget(size_title)
        self.size_combo = QComboBox()
        self.size_combo.setToolTip("Size of provinces.bmp. HoI4 needs multiples of 256; the base game is 5632 x 2048.\n"
                                   "Smaller maps generate much faster while you experiment.")
        for w, h in MAP_SIZES:
            self.size_combo.addItem(f"{w} x {h}", f"{w}x{h}")
        self.size_combo.addItem("Custom", None)
        self.size_combo.currentIndexChanged.connect(self._on_size_preset)
        v.addWidget(self.size_combo)
        row = QHBoxLayout()
        self.width_box, self.height_box = FineSpinBox(), FineSpinBox()
        for box, tip in ((self.width_box, "Map width"), (self.height_box, "Map height")):
            box.setRange(256, 16384)
            box.setSingleStep(256)
            box.setKeyboardTracking(False)
            box.setToolTip(tip + " in pixels (multiple of 256).")
            box.valueChanged.connect(self._on_size_box)
        row.addWidget(self.width_box, 1)
        row.addWidget(QLabel("x"))
        row.addWidget(self.height_box, 1)
        v.addLayout(row)

        sp = lambda: self.settings  # noqa: E731
        self.map_form = SettingsForm(sp)
        self.map_form.section("Land and sea")
        self.map_form.slider("height", "water_level", "Water level", 0, 1, 3,
                             "Height below which it's sea. Higher: less land. The land share is shown below.\n"
                             "Works for every heightmap mode (Simple, Procedural and Imported).")
        self.map_form.check("height", "wrap_x", "Wrap east-west (like HoI4's globe)",
                            "The left and right edges join up seamlessly, so land can cross the edge.")
        self.map_form._grid.setColumnMinimumWidth(0, 80)
        self.map_form.changed.connect(self._on_setting_changed)
        self.map_form.changed.connect(lambda _: self.pages["height"].form.update_conditions())
        v.addWidget(self.map_form)
        self.land_label = QLabel("")
        self.land_label.setObjectName("Dim")
        v.addWidget(self.land_label)

        prev_title = QLabel("Preview")
        prev_title.setObjectName("SectionTitle")
        v.addWidget(prev_title)
        row = QHBoxLayout()
        self.preview_combo = QComboBox()
        self.preview_combo.setStyleSheet("min-width: 90px;")
        self.preview_combo.setToolTip("Resolution of the live preview of height, weather, terrain, colour and density.\n"
                                      "Provinces and the export always use full size.")
        for label, step in PREVIEW_STEPS:
            self.preview_combo.addItem(label, step)
        self.preview_combo.setCurrentIndex(1)
        self.preview_combo.currentIndexChanged.connect(lambda _: self._on_setting_changed("map"))
        row.addWidget(self.preview_combo, 1)
        v.addLayout(row)
        self.progressive_check = QCheckBox("Rough first, then sharper")
        self.progressive_check.setChecked(True)
        self.progressive_check.setToolTip(
            "Progressive refinement: big previews show a rough version within a moment, then sharper\n"
            "versions as they finish, so you can see what a change does without waiting.")
        v.addWidget(self.progressive_check)

        set_title = QLabel("Settings")
        set_title.setObjectName("SectionTitle")
        v.addWidget(set_title)
        grid = QGridLayout()
        grid.setSpacing(4)
        for i, (text, tip, slot) in enumerate((
                ("Load...", "Load generator settings from a .json file.", self.load_settings_dialog),
                ("Save...", "Save the generator settings to a .json file.", self.save_settings_dialog),
                ("Reset", "Back to the default settings.", self.reset_settings))):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            grid.addWidget(b, 0, i)
        v.addLayout(grid)

        imp_title = QLabel("Import")
        imp_title.setObjectName("SectionTitle")
        v.addWidget(imp_title)
        b = QPushButton("Map from the Edit tab")
        b.setToolTip("Bring the map open in the Edit tab here: its heightmap, provinces, states and countries.\n"
                     "Then change its weather, terrain, colours, strategic regions... and export or open it again.")
        b.clicked.connect(self.import_from_edit)
        v.addWidget(b)
        b = QPushButton("Heightmap image...")
        b.setToolTip("Use an existing heightmap.bmp (or any greyscale image) as the height.")
        b.clicked.connect(self.import_heightmap_dialog)
        v.addWidget(b)

        v.addStretch()
        self.generate_button = QPushButton("Generate map")
        self.generate_button.setObjectName("Primary")
        self.generate_button.setToolTip("Everything at full size: height, weather, terrain, colour, density,\n"
                                        "provinces, states, countries and strategic regions.")
        self.generate_button.clicked.connect(self._on_generate_button)
        v.addWidget(self.generate_button)
        return panel

    def _style_auto_button(self) -> None:
        on = self.auto_button.isChecked()
        self.auto_button.setText("Auto-generate: ON" if on else "Auto-generate: OFF")
        self.auto_button.setStyleSheet(
            "QPushButton { padding: 4px 10px; font-weight: 700; "
            + ("background: #2f4a36; color: #c9dccd; }" if on else "background: #4a2e2e; color: #dcc9c9; }"))

    def _set_thumbnails_paused(self, paused: bool) -> None:
        for panel in (self.height_graph, self.colour_graph):
            panel.set_paused(paused)

    def _on_auto_toggled(self, on: bool) -> None:
        self._style_auto_button()
        self._set_thumbnails_paused(not on)
        if on:
            self.console.info("Auto-generate on: the preview follows every change.")
            if self.fields_key != self.settings.key(*FIELD_GROUPS):
                self.update_preview()
        else:
            if self._kinds.get("generate") == "preview" and self.cooker.running("generate"):
                self.cooker.cancel("generate")
                self.map_view.detail_label.setText("")
            self._preview_timer.stop()
            self.console.info("Auto-generate off: nothing is made until you press Update preview or Generate map.")

    def _refresh_map_panel(self) -> None:
        m = self.settings.map
        for w in (self.size_combo, self.width_box, self.height_box, self.seed_box):
            w.blockSignals(True)
        idx = self.size_combo.findData(f"{m.width}x{m.height}")
        self.size_combo.setCurrentIndex(idx if idx >= 0 else self.size_combo.count() - 1)
        self.width_box.setValue(m.width)
        self.height_box.setValue(m.height)
        self.seed_box.setValue(m.seed)
        for w in (self.size_combo, self.width_box, self.height_box, self.seed_box):
            w.blockSignals(False)
        self.map_form.refresh()

    def _on_size_preset(self, _index: int) -> None:
        data = self.size_combo.currentData()
        if data:
            w, h = (int(v) for v in data.split("x"))
            self._set_size(w, h)

    def _on_size_box(self) -> None:
        w, h = self.width_box.value(), self.height_box.value()
        idx = self.size_combo.findData(f"{w}x{h}")
        self.size_combo.blockSignals(True)
        self.size_combo.setCurrentIndex(idx if idx >= 0 else self.size_combo.count() - 1)
        self.size_combo.blockSignals(False)
        self._set_size(w, h)

    def _set_size(self, w: int, h: int) -> None:
        m = self.settings.map
        if (m.width, m.height) == (w, h):
            return
        if w % 256 or h % 256:
            self.console.warn(f"Map size {w} x {h}: HoI4 needs width and height to be multiples of 256.")
        m.width, m.height = w, h
        self._refresh_map_panel()
        self.map_view.set_map_size(w, h)
        if self.pol is not None:
            self.console.info("Map size changed: the provinces were cleared. Generate them again in Political.")
        self.pol, self.pol_fields, self.fields, self.fields_key = None, None, {}, ""
        self.map_view.set_borders(None)
        self._on_setting_changed("map")

    def _on_seed(self, value: int) -> None:
        if self.settings.map.seed != value:
            self.settings.map.seed = int(value)
            self._on_setting_changed("map")

    # ---- Right: steps ------------------------------------------------------------------

    def _build_step_panel(self) -> QFrame:
        props = QFrame()
        props.setObjectName("Panel")
        pv = QVBoxLayout(props)
        pv.setContentsMargins(8, 8, 6, 10)
        pv.setSpacing(6)
        self.step_bar = QTabBar()
        self.step_bar.setDocumentMode(True)
        self.step_bar.setExpanding(False)
        self.step_bar.setUsesScrollButtons(True)
        self.step_bar.setStyleSheet(f"QTabBar::tab {{ padding: 4px 6px; margin-right: 1px; font-size: {theme.pt(0.95)}; }}")
        for key, title, _, desc in STEPS:
            i = self.step_bar.addTab(title)
            self.step_bar.setTabToolTip(i, desc)
        self.step_bar.currentChanged.connect(self._on_step_changed)
        self.step_title = QLabel()
        self.step_title.setObjectName("PanelTitle")
        self.step_desc = QLabel()
        self.step_desc.setObjectName("Dim")
        self.step_desc.setWordWrap(True)
        self.stack = QStackedWidget()
        for key, *_ in STEPS:
            self.stack.addWidget(self.pages[key])
        self.action_button = QPushButton()
        self.action_button.clicked.connect(self._on_action)
        self.edit_button = QPushButton("Open in Edit tab")
        self.edit_button.setObjectName("Primary")
        self.edit_button.setMinimumHeight(54)
        self.edit_button.setStyleSheet(f"font-size: {theme.pt(1.25)};")
        self.edit_button.setToolTip(
            "Edit this map in the Edit tab right away, without exporting it anywhere.\n"
            "Makes the provinces first if there are none yet. The files go to a scratch folder\n"
            f"next to the program ({EDIT_FOLDER}), which is replaced every time.")
        self.edit_button.clicked.connect(self.open_in_edit_now)
        pv.addWidget(self.step_bar)
        pv.addWidget(self.step_title)
        pv.addWidget(self.step_desc)
        pv.addWidget(self.stack, 1)
        pv.addWidget(self.action_button)
        pv.addSpacing(4)
        pv.addWidget(self.edit_button)
        return props

    def _step_key(self) -> str:
        return STEPS[max(0, self.step_bar.currentIndex())][0]

    def _on_step_changed(self, index: int) -> None:
        key, title, layer, desc = STEPS[index]
        self.stack.setCurrentWidget(self.pages[key])
        self.step_title.setText(STEP_TITLES.get(key, title))
        self.step_desc.setText(desc)
        if key == "quick" and self.pol is not None:
            layer = next((k for k in ("countries", "states", "provinces") if k in self.map_view.layers), layer)
        elif key == "quick":
            layer = "density"
        self.map_view.show_layer(layer)
        self._update_graph_area()
        self._update_action_button()

    def _update_graph_area(self) -> None:
        """The node graph sits under the map while a Procedural step is open."""
        key = self._step_key()
        panel = None
        if key == "height" and self.settings.height.mode == "Procedural":
            panel = self.height_graph
        elif key == "colour" and self.settings.colour.mode == "Procedural":
            panel = self.colour_graph
        if panel is None:
            self.graph_stack.hide()
            return
        self.graph_stack.setCurrentWidget(panel)
        if not self.graph_stack.isVisible():
            self.graph_stack.show()
            total = sum(self.center.sizes()) or 720
            self.center.setSizes([int(total * 0.58), int(total * 0.42)])
            QTimer.singleShot(0, panel.view.frame_all)

    def _update_action_button(self) -> None:
        key = self._step_key()
        busy = self._heavy_running()
        self.action_button.setObjectName("")
        if busy:
            self.action_button.setText("Cancel")
        elif key == "quick":
            self.action_button.setText("Generate provinces, states, countries, regions")
        elif key == "export":
            self.action_button.setText("Export to folder")
        else:
            self.action_button.setText("Update preview")
        self.generate_button.setText("Cancel" if busy and self._job_kind == "full" else "Generate map")
        self.edit_button.setEnabled(not busy or self._open_after)
        self.edit_button.setText("Opening in Edit tab..." if self._open_after else "Open in Edit tab")

    def _on_action(self) -> None:
        if self._heavy_running():
            self.cancel()
            return
        key = self._step_key()
        if key == "quick":
            self.run_political("provinces")
        elif key == "export":
            self.export()
        else:
            self.update_preview(force=True)

    # ---- Modes and node graphs -----------------------------------------------------------

    def _refresh_modes(self) -> None:
        self.pages["height"].set_mode(self.settings.height.mode)
        self.pages["colour"].set_mode(self.settings.colour.mode)
        self._update_import_label()
        self._update_graph_area()

    def _on_mode_changed(self, group: str, mode: str) -> None:
        obj = getattr(self.settings, group)
        if obj.mode == mode:
            return
        if group == "height" and mode == "Imported" and F.imported_height() is None:
            self.console.info("Nothing imported yet: import a heightmap image or the Edit tab's map (Imported tab).")
        if group == "height" and obj.mode == "Imported" and mode != "Imported" \
                and abs(obj.water_level - I.HOI4_SEA_LEVEL) < 1e-3:
            obj.water_level = 0.56  # back to the generator's own sea level
            self.map_form.refresh()
        obj.mode = mode
        self._update_graph_area()
        self._on_setting_changed(group)

    def _load_graphs(self) -> None:
        self.height_graph.set_graph_data(self.settings.height.graph)
        self.colour_graph.set_graph_data(self.settings.colour.graph)

    def _on_graph_changed(self, group: str, panel: NodeGraphPanel) -> None:
        data = graph_dict(panel.graph)
        obj = getattr(self.settings, group)
        if obj.graph == data:
            return
        obj.graph = data
        if obj.mode == "Procedural":
            self._on_setting_changed(group)
        else:
            self._save_timer.start()

    def _reset_graph(self, group: str) -> None:
        if QMessageBox.question(self, "Reset graph", f"Replace the {group} graph with the default one?") \
                != QMessageBox.StandardButton.Yes:
            return
        obj = getattr(self.settings, group)
        obj.graph = default_height_graph() if group == "height" else default_colour_graph()
        (self.height_graph if group == "height" else self.colour_graph).set_graph_data(obj.graph)
        self._on_setting_changed(group)

    def _thumb_grid(self, w: int, h: int):
        W, H = self.settings.map.width, self.settings.map.height
        gy, gx = np.meshgrid((np.arange(h) + 0.5) * H / h, (np.arange(w) + 0.5) * W / w, indexing="ij")
        return gx, gy, (W / w) * (H / h)

    def _height_thumb_context(self, w: int, h: int) -> EvalContext:
        gx, gy, area = self._thumb_grid(w, h)
        ctx = EvalContext(gx, gy, pixel_area=area, preview=True)
        ctx.store["map_size"] = (self.settings.map.width, self.settings.map.height)
        return ctx

    def _colour_thumb_context(self, w: int, h: int) -> EvalContext:
        ctx = self._height_thumb_context(w, h)
        f = self.fields
        if "terrain" in f:
            st = max(1, self.fields_step)
            rows = np.minimum((ctx.y[:, 0] / st).astype(int), f["height"].shape[0] - 1)
            cols = np.minimum((ctx.x[0, :] / st).astype(int), f["height"].shape[1] - 1)
            sub = {k: f[k][np.ix_(rows, cols)] for k in ("height", "temperature", "moisture", "latitude", "terrain",
                                                          "seasonality") if k in f}
            sub["coast_distance"] = ndimage.distance_transform_edt(sub["height"] >= 0.5) * np.sqrt(ctx.pixel_area)
            ctx.store["fields"] = sub
        return ctx

    # ---- Settings ------------------------------------------------------------------------

    def _on_setting_changed(self, group: str) -> None:
        self._save_timer.start()
        if group in FIELD_GROUPS:
            if self.auto_button.isChecked() and not self._preview_timer.isActive():
                # Throttle, not debounce: while a slider is being dragged a new preview starts every
                # interval (stopping the one that's cooking), instead of only after you let go.
                # The interval is about as long as the rough pass takes, so each one gets shown.
                self._preview_timer.setInterval(int(min(800, max(120, self._rough_seconds * 1100))))
                self._preview_timer.start()
            self._update_stale()

    def _update_stale(self) -> None:
        page = self.pages["quick"]
        stale = self.pol is not None and self.settings.key(*POLITICAL_DEPENDS) != self.pol_key
        page.stale.setVisible(stale)
        if stale:
            page.stale.setText("The provinces were made with different height, weather, terrain or density "
                               "settings. Generate provinces again to use the new ones.")

    def _replace_settings(self, s: GeneratorSettings) -> None:
        self.settings = s
        self._restore_import()
        self._refresh_map_panel()
        for key, page in self.pages.items():
            page.refresh(lambda: self.settings) if key == "export" else page.form.refresh()
        self._load_graphs()
        self._refresh_modes()
        self.map_view.set_map_size(s.map.width, s.map.height)
        self._on_setting_changed("map")

    def _reset_colours(self) -> None:
        self.settings.colour.colours = dict(DEFAULT_COLOURS)
        self.pages["colour"].form.refresh()
        self._on_setting_changed("colour")

    def reset_settings(self) -> None:
        if QMessageBox.question(self, "Reset", "Reset every generator setting to its default?") \
                != QMessageBox.StandardButton.Yes:
            return
        folder = self.settings.export.folder
        s = GeneratorSettings()
        s.export.folder = folder
        self._replace_settings(s)
        self.console.info("Generator settings reset to the defaults.")

    def save_settings(self) -> None:
        try:
            self.settings.save(self._settings_path)
        except OSError as exc:
            self.console.warn(f"Couldn't save the generator settings to {self._settings_path}: {exc}")

    def save_settings_dialog(self) -> None:
        start = str(Path(self.config.last_generate_dir or Path.home()) / "generator_settings.json")
        name, _ = QFileDialog.getSaveFileName(self, "Save generator settings", start, "Generator settings (*.json)")
        if not name:
            return
        try:
            self.settings.save(name)
            self.console.info(f"Saved generator settings to {name}")
        except OSError as exc:
            self.console.error(f"Couldn't save the settings: {exc}")

    def load_settings_dialog(self) -> None:
        name, _ = QFileDialog.getOpenFileName(self, "Load generator settings", self.config.last_generate_dir or str(Path.home()),
                                              "Generator settings (*.json);;All files (*)")
        if not name:
            return
        try:
            s = GeneratorSettings.load(name)
        except (OSError, ValueError) as exc:
            self.console.error(f"Couldn't load {name}: {exc}")
            return
        self._replace_settings(s)
        self.console.info(f"Loaded generator settings from {name}")

    # ---- Importing ---------------------------------------------------------------------------

    def _read_gray(self, path: str) -> np.ndarray | None:
        image = QImage(path)
        return None if image.isNull() else qimage_to_gray(image)

    def _restore_import(self) -> None:
        """Imported mode after a restart: read the heightmap image again."""
        hs = self.settings.height
        imp = F.imported_height()
        if hs.mode != "Imported" or (imp is not None and imp[0] == hs.import_path):
            return
        gray = self._read_gray(hs.import_path) if hs.import_path and Path(hs.import_path).is_file() else None
        if gray is None:
            self._load_error = (self._load_error + " " if self._load_error else "") + \
                "The imported heightmap isn't available any more; the Height step is back on Simple."
            hs.mode = "Simple"
            hs.water_level = 0.56
            return
        I.register_height(hs.import_path, gray)
        self.cache.clear()

    def _update_import_label(self) -> None:
        hs = self.settings.height
        imp = F.imported_height()
        if imp is not None:
            key, gray = imp
            where = key if Path(key).is_file() else "the Edit tab's map (made from its provinces)"
            self.import_pane.source.setText(f"Imported: {where}\n{gray.shape[1]} x {gray.shape[0]} pixels"
                                            + ("" if hs.mode == "Imported" else " (not used: pick this tab to use it)"))
        else:
            self.import_pane.source.setText("Nothing imported yet.")

    def _use_imported(self, key: str, gray: np.ndarray, path: str) -> None:
        I.register_height(key, gray)
        self.cache.clear()
        hs = self.settings.height
        hs.mode, hs.import_path = "Imported", path
        hs.water_level = I.HOI4_SEA_LEVEL
        hs.smoothing = 0.0
        self.map_form.refresh()
        self.pages["height"].form.refresh()
        self._refresh_modes()

    def import_heightmap_dialog(self) -> None:
        start = self.config.last_generate_dir or (self.config.game_dir and str(Path(self.config.game_dir) / "map")) \
            or str(Path.home())
        name, _ = QFileDialog.getOpenFileName(self, "Import heightmap", start,
                                              "Images (*.bmp *.png *.tga *.jpg *.tif *.tiff);;All files (*)")
        if not name:
            return
        gray = self._read_gray(name)
        if gray is None:
            self.console.error(f"Couldn't read {name} as an image.")
            return
        h, w = gray.shape
        self._use_imported(name, gray, name)
        if (w, h) != (self.settings.map.width, self.settings.map.height):
            if QMessageBox.question(self, "Import heightmap",
                                    f"The heightmap is {w} x {h}; the map is {self.settings.map.width} x "
                                    f"{self.settings.map.height}.\nChange the map size to {w} x {h}?") \
                    == QMessageBox.StandardButton.Yes:
                self._set_size(w, h)
        self.console.info(f"Imported the heightmap {name} ({w} x {h}). Sea level set to HoI4's (95).")
        self.step_bar.setCurrentIndex(0)
        self._on_setting_changed("height")

    def import_from_edit(self) -> None:
        """Bring the map open in the Edit tab into the generator: its heightmap (or one made from
        its provinces), provinces, states and countries."""
        model = self.model_provider() if self.model_provider else None
        if model is None:
            QMessageBox.information(self, "Import", "Open a map in the Edit tab first (File > Open map...).\n"
                                                    "It needs a definition.csv to bring its provinces along.")
            return
        if self._heavy_running():
            self.console.warn("Wait for the current job to finish (or cancel it) before importing.")
            return
        inverse = model.index.inverse
        H, W = inverse.shape
        path = model.files.found.get("heightmap") if getattr(model, "files", None) is not None else None
        gray = self._read_gray(str(path)) if path else None
        if gray is None:
            self.console.warn("The map has no readable heightmap.bmp; made a simple one from its land and sea provinces.")
            gray, key, keep = I.height_from_provinces(inverse, model.water_of), "edit-tab-map", ""
        else:
            key = keep = str(path)
        s = self.settings
        s.map.width, s.map.height = W, H
        self.map_view.set_map_size(W, H)
        self.pol, self.pol_fields, self.fields, self.fields_key = None, None, {}, ""
        self.map_view.set_borders(None)
        self._use_imported(key, gray, keep)
        defs = model.definitions.values()
        owners = {st.owner for st in model.states.values() if st.owner}
        p = s.political
        p.land_provinces = max(10, sum(d.get("type") == "land" for d in defs))
        p.sea_provinces = sum(d.get("type") == "sea" for d in defs)
        p.states = max(1, len(model.states))
        p.countries = max(1, len(owners))
        for page in self.pages.values():
            page.form.refresh()
        self._refresh_map_panel()
        s = copy.deepcopy(self.settings)
        defs_copy, states, colors = dict(model.definitions), dict(model.states), dict(model.country_colors)
        uniq = model.index.colors.copy()

        def work(report, cancelled):
            f = compute_fields(s, 1, self.cache, lambda t, x: report(t, x * 0.5), cancelled,
                               upto=("terrain", "density"))
            if cancelled():
                raise Cancelled()
            pol = I.political_from_map(inverse, uniq, defs_copy, states, colors, f, s.height.wrap_x,
                                       lambda t, x: report(t, 0.5 + x * 0.4), cancelled)
            if pol is None:
                raise Cancelled()
            report("Grouping strategic regions and their weather", 0.92)
            pol = P.generate_regions(s, pol)
            return {"pol": pol, "pol_fields": f, "images": _render_political(pol), "settings": s,
                    "start": "import"}

        self.console.info(f"Importing the Edit tab's map ({W} x {H}, {len(model.definitions)} provinces, "
                          f"{len(model.states)} states)...")
        self.step_bar.setCurrentIndex(0)
        self._start("import", work)

    # ---- Cooking -----------------------------------------------------------------------------

    @property
    def _job_kind(self) -> str:
        """What's cooking: the Generate channel's job, else the export's ("" when idle)."""
        for channel in ("generate", "export"):
            if self.cooker.running(channel) and channel in self._kinds:
                return self._kinds[channel]
        return ""

    def _heavy_running(self) -> bool:
        return self._job_kind in ("political", "full", "export", "import")

    def _start(self, kind: str, work, channel: str = "generate") -> None:
        self._kinds[channel] = kind
        self._job_started = time.perf_counter()
        self.cooker.start(channel, work)
        self._update_action_button()

    def shutdown(self) -> None:
        """Closing: stop every background job (they stop at their next check)."""
        for channel in ("generate", "export", self.height_graph.thumb_channel, self.colour_graph.thumb_channel):
            self.cooker.cancel(channel)

    def cancel(self) -> None:
        self.cooker.cancel("generate")
        self.cooker.cancel("export")
        self.console.info("Cancelled.")
        self._kinds.clear()
        self._open_after = False
        self.map_view.detail_label.setText("")
        self._update_action_button()

    def _ladder(self, s, target: int, report, cancelled, upto=None, progressive: bool = True) -> dict:
        """Fields at `target`, after rough versions. Everything is handed over with report.partial
        as soon as it exists: each layer the moment its step is done, each pass when complete."""
        # Runs in a worker thread: everything it needs is passed in (no widgets are read here).
        steps = refine_steps(s.map.width, s.map.height, target) if progressive else [target]
        kw = {} if upto is None else {"upto": upto}
        n = len(steps)
        partial = getattr(report, "partial", None)
        for i, st in enumerate(steps):
            sub = (lambda t, x, i=i: report(t + (f" (pass {i + 1} of {n})" if n > 1 else ""), (i + x) / n))

            def on_step(name, out, st=st, i=i):
                if partial is not None and not cancelled():
                    partial({"layers": _render_step(name, out), "step": st, "pass": (i + 1, n), "done": name})

            f = compute_fields(s, st, self.cache, sub, cancelled, on_step=on_step, **kw)
            if cancelled():
                raise Cancelled()
            if i < n - 1 and partial is not None:
                partial({"fields": f, "step": st, "images": {}, "settings": s, "pass": (i + 1, n)})
        return f

    def update_preview(self, force: bool = False) -> None:
        """Recompute the per-pixel layers at the preview resolution (in the background). Starting it
        stops whatever the Generate channel is cooking (a newer job replaces the older one)."""
        if not force and not self.auto_button.isChecked():
            return
        kind = self._kinds.get("generate") if self.cooker.running("generate") else ""
        if kind == "import" and not force:
            return  # finishing an import first; the preview follows when it's done (_on_done)
        if kind in ("political", "full"):
            what = "making the provinces" if kind == "political" else "Generate map"
            self.console.info(f"Settings changed: stopped {what} (they'd be made from the old settings). "
                              "Press it again when you're done changing things.")
            if self._open_after:
                self._open_after = False
        s = copy.deepcopy(self.settings)
        step = int(self.preview_combo.currentData() or 1)
        progressive = self.progressive_check.isChecked()

        def work(report, cancelled):
            f = self._ladder(s, step, report, cancelled, progressive=progressive)
            return {"fields": f, "step": step, "images": _render_fields(f), "settings": s}

        self._start("preview", work)

    def run_political(self, start: str = "provinces") -> None:
        """Make provinces (and/or states, countries, regions) at full size in the background."""
        if start != "provinces" and self.pol is None:
            start = "provinces"
        s = copy.deepcopy(self.settings)
        old = self.pol
        old_fields = self.pol_fields
        self._start("political", lambda report, cancelled: self._political_work(s, start, old, old_fields, report, cancelled))

    def _political_work(self, s, start, pol, f, report, cancelled):
        first = POLITICAL_STEPS.index(start)
        if first == 0 or f is None:
            f = compute_fields(s, 1, self.cache, lambda t, x: report(t, x * 0.3), cancelled,
                               upto=("terrain", "density"))
            if cancelled():
                raise Cancelled()
            pol = P.generate_provinces(s, f, lambda t, x: report(t, 0.3 + x * 0.55), cancelled)
            if pol is None:
                raise Cancelled()
        if first <= 1:
            report("Grouping provinces into states", 0.86)
            pol = P.generate_states(s, pol)
        if first <= 2:
            report("Handing out states to countries", 0.9)
            pol = P.generate_countries(s, pol)
        report("Grouping strategic regions and their weather", 0.93)
        pol = P.generate_regions(s, pol)
        report("Drawing the political layers", 0.96)
        return {"pol": pol, "pol_fields": f, "images": _render_political(pol), "settings": s, "start": start}

    def _on_generate_button(self) -> None:
        if self._job_kind == "full":
            self.cancel()
            return
        s = copy.deepcopy(self.settings)
        progressive = self.progressive_check.isChecked()

        def work(report, cancelled):
            sub = lambda t, x: report(t, x * 0.3)  # noqa: E731
            sub.partial = getattr(report, "partial", None)
            f = self._ladder(s, 1, sub, cancelled, progressive=progressive)
            out = self._political_work(s, "provinces", None, f, lambda t, x: report(t, 0.3 + x * 0.7), cancelled)
            out.update({"fields": f, "step": 1, "field_images": _render_fields(f)})
            return out

        self.console.info(f"Generating a {s.map.width} x {s.map.height} map (seed {s.map.seed})...")
        self._start("full", work)

    def _on_busy(self, busy: bool) -> None:
        self._update_action_button()

    def _on_failed(self, channel: str, job: int, exc) -> None:
        if channel not in ("generate", "export") or not self.cooker.is_current(channel, job):
            return
        what = {"preview": "Preview", "political": "Quick generate", "full": "Generate map",
                "export": "Export", "import": "Import"}.get(self._kinds.pop(channel, ""), "Generate")
        self.console.error(f"{what} failed: {exc}")
        self.map_view.detail_label.setText("")
        if self._open_after:
            self._open_after = False
            self._update_action_button()
        trace = getattr(exc, "trace", "")
        if trace:
            print(trace)

    def _on_partial(self, channel: str, job: int, result) -> None:
        # Signals from worker threads arrive queued on the GUI thread; a job replaced in the
        # meantime must not paint over a newer one.
        if channel != "generate" or not result or not self.cooker.is_current(channel, job):
            return
        i, n = result.get("pass", (1, 1))
        if result.get("pass", (0, 0))[0] == 1 and result.get("done") == "density":
            self._rough_seconds = time.perf_counter() - self._job_started
        if "layers" in result:  # one step of a pass is done: show its layers right away
            for name, rgb in result["layers"].items():
                self.map_view.set_layer(name, rgb, result["step"])
            what = {"height": "height", "weather": "weather", "terrain": "terrain", "colour": "colour",
                    "density": "density"}[result["done"]]
            stage = "final detail" if i == n else f"pass {i} of {n}"
            self.map_view.detail_label.setText(f"Preview: {what} done ({stage}), working on the rest...")
            return
        if "fields" in result:  # a whole rough pass is done (its layers were shown step by step)
            self.fields = dict(result["fields"])
            self.fields_step = result["step"]
            self._update_stats()

    def _on_done(self, channel: str, job: int, result) -> None:
        if channel in ("generate", "export") and not self.cooker.is_current(channel, job):
            return  # replaced by a newer job before this result reached the GUI thread
        if channel == "export":
            self._kinds.pop("export", None)
            self._on_export_done(result)
            self._update_action_button()
            return
        if channel != "generate" or result is None:
            return
        took = time.perf_counter() - self._job_started
        kind = self._kinds.pop(channel, "")
        self.map_view.detail_label.setText("")
        if "fields" in result:
            self._show_fields(result["fields"], result["step"], result.get("field_images") or result["images"])
        elif "pol_fields" in result and result.get("start") == "import":
            f = result["pol_fields"]
            self._show_fields(f, 1, _render_fields(f))
        if "pol" in result:
            self._show_political(result)
            pol = result["pol"]
            land = sum(p.kind == "land" for p in pol.provinces)
            verb = "Imported" if result.get("start") == "import" else "Made"
            self.console.info(
                f"{verb} {len(pol.provinces)} provinces ({land} land, {len(pol.provinces) - land} sea/lake), "
                f"{len(pol.states)} states, {len(pol.countries)} countries and {len(pol.regions)} strategic regions "
                f"in {took:.1f} s.")
            if result.get("start") == "import":
                self.map_view.show_layer("countries" if pol.countries else "provinces")
                self.console.info("Change any step now; Open in Edit tab or Export writes it all again. "
                                  "Province numbers are renumbered 1..N in their old order.")
            if self._open_after:
                self._open_after = False
                self._write_for_edit()
        elif kind == "preview" and took > 4 and int(self.preview_combo.currentData() or 1) == 1:
            self.console.info(f"Full-size preview took {took:.1f} s. A smaller preview size is faster while experimenting.")
        if "fields" in result or result.get("start") == "import":
            self.fields_key = result["settings"].key(*FIELD_GROUPS)
        # Settings changed while this was cooking: bring the preview up to date. (Only the
        # Generate channel matters: node thumbnails cooking elsewhere must not block this.)
        self._update_action_button()
        if (not self.cooker.running("generate") and self.auto_button.isChecked()
                and self.fields_key != self.settings.key(*FIELD_GROUPS)):
            self._preview_timer.start()

    def _show_fields(self, f: dict, step: int, images: dict) -> None:
        self.fields = dict(f)
        self.fields_step = step
        for name, rgb in images.items():
            self.map_view.set_layer(name, rgb, step)
        self._update_stats()
        if self.settings.colour.mode == "Procedural":
            self.colour_graph.refresh_thumbnails()  # Map Layers thumbnails show the new fields

    def _show_political(self, result: dict) -> None:
        self.pol = result["pol"]
        self.pol_fields = result["pol_fields"]
        self.pol_key = result["settings"].key(*POLITICAL_DEPENDS)
        self._state_of_province = self.pol.state_of_province()
        self.map_view.remove_layers([k for k in ("states", "countries", "regions") if k not in result["images"]])
        for name, rgb in result["images"].items():
            self.map_view.set_layer(name, rgb, 1)
        self.map_view.set_borders(self.pol.labels)
        if self._step_key() == "quick":
            self.map_view.show_layer("countries" if self.pol.countries else "provinces")
        self._update_stale()
        self._update_stats()

    def _update_stats(self) -> None:
        f = self.fields
        if "height" in f:
            land = float((f["height"] >= 0.5).mean()) * 100
            self.pages["height"].stats.setText(f"Land: {land:.1f}% of the map.")
            self.land_label.setText(f"Land: {land:.1f}% of the map")
        if "terrain" in f:
            ter = f["terrain"]
            land = ter >= 2
            if land.any():
                counts = np.bincount(ter[land], minlength=len(TERRAINS))
                parts = [f"{TERRAINS[i]} {counts[i] / land.sum() * 100:.0f}%" for i in range(2, len(TERRAINS))
                         if counts[i]]
                lakes = int((ter == 1).sum())
                self.pages["terrain"].stats.setText("Land: " + ", ".join(parts) + (f". Lake pixels: {lakes}." if lakes else "."))
        if "temperature" in f:
            t = f["temperature"][f["height"] >= 0.5]
            if t.size:
                self.pages["weather"].stats.setText(f"Land temperature: {t.min():.0f} to {t.max():.0f} C, "
                                                    f"mean {t.mean():.1f} C.")
        if self.pol is not None:
            pol = self.pol
            land = [p for p in pol.provinces if p.kind == "land"]
            sizes = np.array([p.pixels for p in land]) if land else np.zeros(1)
            names = ", ".join(f"{c.name} ({c.tag})" for c in pol.countries[:6])
            self.pages["quick"].stats.setText(
                f"{len(pol.provinces)} provinces: {len(land)} land (median {np.median(sizes):.0f} px), "
                f"{sum(p.kind == 'sea' for p in pol.provinces)} sea, {sum(p.kind == 'lake' for p in pol.provinces)} lakes.\n"
                f"{len(pol.states)} states, {len(pol.countries)} countries, {len(pol.regions)} strategic regions.\n"
                + (f"Countries: {names}{'...' if len(pol.countries) > 6 else ''}" if names else ""))

    # ---- Hover read-out ------------------------------------------------------------------------

    def _probe(self, x: int, y: int) -> str:
        parts = [f"x {x}, y {y}"]
        f, st = self.fields, max(1, self.fields_step)
        if "height" in f:
            h = f["height"]
            fy, fx = min(y // st, h.shape[0] - 1), min(x // st, h.shape[1] - 1)
            parts.append(f"height {int(F.heightmap_bytes(h[fy:fy + 1, fx:fx + 1])[0, 0])}")
            if "temperature" in f:
                parts.append(f"{f['temperature'][fy, fx]:.1f} C")
                if h[fy, fx] >= 0.5:
                    parts.append(f"moisture {f['moisture'][fy, fx]:.2f}")
            if "terrain" in f:
                parts.append(TERRAINS[int(f["terrain"][fy, fx])])
        pol = self.pol
        if pol is not None and y < pol.labels.shape[0] and x < pol.labels.shape[1]:
            p = pol.provinces[int(pol.labels[y, x])]
            parts.append(f"province {p.id} ({p.kind}, {p.terrain}{', coastal' if p.coastal else ''})")
            if p.kind == "land" and pol.states:
                si = self._state_of_province[p.id - 1]
                if si >= 0:
                    state = pol.states[si]
                    parts.append(f"state {state.id} {state.name} ({state.category})"
                                 + (f", {state.owner}" if state.owner else ""))
        return "  |  ".join(parts)

    # ---- Open in the Edit tab (no export) ----------------------------------------------------------

    def open_in_edit_now(self) -> None:
        """Write the map to a scratch folder and load it in the Edit tab. Makes the provinces first
        when there are none yet."""
        if self._open_after:
            return
        if self._heavy_running():
            self.console.info("Busy: wait for the current job (or cancel it) and press Open in Edit tab again.")
            return
        if self.pol is None or self.pol_fields is None:
            self._open_after = True
            self.console.info("No provinces yet: making them first, then opening the map in the Edit tab.")
            self.run_political("provinces")
            return
        if self.settings.key(*POLITICAL_DEPENDS) != self.pol_key:
            self.console.warn("Opening the provinces as they are; they were made with older height/terrain settings "
                              "(Political step: generate them again to update).")
        self._write_for_edit()

    def _write_for_edit(self) -> None:
        out = program_dir() / EDIT_FOLDER
        s = copy.deepcopy(self.settings)
        for flag in ("map_files", "states", "countries", "strategic_regions", "railways", "localisation"):
            setattr(s.export, flag, True)
        s.export.previews = False
        pol, f = self.pol, self.pol_fields

        def work(report, cancelled):
            if out.exists():
                shutil.rmtree(out)  # our own scratch folder: always a clean copy of this map
            out.mkdir(parents=True, exist_ok=True)
            res = write_generated(out, s, f, pol, report)
            return {"result": res, "out": out, "images": {}, "settings": s, "for_edit": True}

        self._open_after = True
        self.console.info("Writing the map for the Edit tab...")
        self._start("export", work, channel="export")

    # ---- Export ---------------------------------------------------------------------------------

    def export(self) -> None:
        if self.pol is None or self.pol_fields is None:
            QMessageBox.information(self, "Export", "Generate the provinces first (Political step, or Generate map).")
            return
        folder = self.settings.export.folder.strip()
        if not folder:
            folder = QFileDialog.getExistingDirectory(self, "Export generated map to folder",
                                                      self.config.last_generate_dir or str(Path.home()))
            if not folder:
                return
            self.settings.export.folder = folder
            self.pages["export"].folder.setText(folder)
        out = Path(folder).expanduser()
        game = Path(self.config.game_dir).resolve() if self.config.game_dir else None
        if game is not None and (out.resolve() == game or game in out.resolve().parents):
            QMessageBox.warning(self, "Export", f"Export to a separate folder, not inside the game folder\n{game}.")
            return
        if out.exists() and any(out.iterdir()):
            answer = QMessageBox.question(self, "Export", f"{out} isn't empty. Files with the same names will be "
                                                          "replaced. Continue?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        if self.settings.key(*POLITICAL_DEPENDS) != self.pol_key:
            self.console.warn("Exporting the provinces as they are; they were made with older height/terrain settings.")
        s, pol, f = copy.deepcopy(self.settings), self.pol, self.pol_fields
        images = {name: rgb for name, rgb in _render_political(pol).items()}
        images.update(_render_fields(f))

        def work(report, cancelled):
            out.mkdir(parents=True, exist_ok=True)
            res = write_generated(out, s, f, pol, report)
            return {"result": res, "out": out, "images": images if s.export.previews else {}, "settings": s}

        self.console.info(f"Exporting to {out}...")
        self._start("export", work, channel="export")

    def _on_export_done(self, result) -> None:
        if result is None:
            return
        res, out = result["result"], result["out"]
        if result.get("for_edit"):
            self._open_after = False
            self._update_action_button()
            for w in res.warnings:
                self.console.warn(f"Open in Edit tab: {w}")
            provinces = out / "map" / "provinces.bmp"
            if provinces.is_file():
                self.open_in_edit.emit(str(provinces))
            else:
                self.console.error(f"Couldn't write the map to {out}.")
            return
        for name, rgb in result["images"].items():
            path = out / "_previews" / f"{name}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            if rgb_to_qimage(rgb).save(str(path)):
                res.written.append(f"_previews/{name}.png")
        for w in res.warnings:
            self.console.warn(f"Export: {w}")
        self.console.info(f"Exported {len(res.written)} file(s) to {out}.")
        self.config.last_generate_dir = str(out)
        self.config.save()
        self.save_settings()
        if result["settings"].export.open_in_edit and (out / "map" / "provinces.bmp").is_file():
            self.open_in_edit.emit(str(out / "map" / "provinces.bmp"))
