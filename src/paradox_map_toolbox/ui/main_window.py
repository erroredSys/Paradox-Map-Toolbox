import numpy as np
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QAction, QCursor, QImage, QKeySequence
from PyQt6.QtWidgets import (
    QApplication, QFileDialog, QLabel, QMainWindow, QMessageBox, QProgressBar, QProgressDialog, QTabWidget,
)

from ..core.config import Config, config_path
from ..core.game_install import check_game_dir
from ..core.map_data import LoadReport, load_category_colors, load_country_colors, load_states
from ..core.map_files import MapFiles, locate_map_files, read_definitions
from ..core.map_layers import ProvinceIndex, build_layers
from ..core.strategic_regions import add_region_layer, check_regions, load_regions
from ..core.terrain import add_terrain_layers
from ..core.nodes.graph import GraphError
from ..core.nodes.types import Cancelled
from ..core.map_checks import check_definition_duplicates, check_province_shapes
from ..core.export import export_map
from ..core.map_edit import MapSnapshot, apply_regenerate, apply_split_many, apply_state_plan, snapshot
from ..core.state_split import plan_state_split
from ..core.project import EXT as PROJECT_EXT, Project, load_project, save_project
from ..core.map_model import MapModel
from ..core.preview import generate_region
from .dialogs.game_dir_dialog import GameDirDialog
from .edit_workspace import EditWorkspace
from .panels.properties_panel import MODE_SPLIT_GRAPH
from ..core.nodes import parallel
from .generate_workspace import GenerateWorkspace
from .nudge_workspace import NudgeWorkspace
from .tools.workspace import ToolsWorkspace
from .cook import node_counter
from .qt_numpy import qimage_to_rgb, rgb_to_qimage

MAX_LOG_LINES_PER_KIND = 50


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Paradox Map Toolbox")
        self.resize(1600, 900)
        self.config = Config.load()

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.edit_workspace = EditWorkspace()
        # The Railways overlay shows railways the way Export will write them, so it needs the loaded map.
        self.edit_workspace.map_view.original_provider = lambda: self.original_model
        self.edit_workspace.map_view.validate_regions.connect(self.validate_regions)
        self.edit_workspace.map_view.validate_coastal.connect(self.validate_coastal)
        self.edit_workspace.map_view.open_map_requested.connect(self.open_provinces_dialog)
        self.edit_workspace.map_view.open_project_requested.connect(self.open_project_dialog)
        self.generate_workspace = GenerateWorkspace(self.config)
        self.tabs.addTab(self.edit_workspace, "Edit")
        # Tools: hand-editing (railways, buildings, ownership, terrain, adjacencies...) on a full-window map.
        self.tools_workspace = ToolsWorkspace()
        tw = self.tools_workspace
        tw.committer = self._apply_tools_edit
        tw.orig_provider = lambda: self.original_model
        tw.country_color_loader = self._load_country_color
        tw.open_map_requested.connect(self.open_provinces_dialog)
        tw.open_project_requested.connect(self.open_project_dialog)
        tw.validate_regions.connect(self.validate_regions)
        tw.validate_coastal.connect(self.validate_coastal)
        self.tabs.addTab(tw, "Tools")
        self._edit_stale = False  # the Edit tab's map view is behind a Tools edit
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.tabs.addTab(self.generate_workspace, "Generate")
        self.nudge_workspace = NudgeWorkspace(self._nudge_context, [
            ("Strategic regions", "States spread over several strategic regions, provinces in none or in two.",
             self.validate_regions),
            ("Coastal flags", "\"Bitmap and province definition disagree on whether or not province N is coastal.\"",
             self.validate_coastal),
        ])
        self.nudge_workspace.added_changed.connect(self._on_nudge_changed)
        self.tabs.addTab(self.nudge_workspace, "Nudge Fixer")
        self.setCentralWidget(self.tabs)
        self.console = self.edit_workspace.console
        self.edit_workspace.properties.action_requested.connect(self._on_action_requested)

        self.model: MapModel | None = None
        self.files: MapFiles | None = None
        self.country_colors: dict = {}
        self.category_colors: dict = {}
        self.undo_stack: list[MapSnapshot] = []
        self.redo_stack: list[MapSnapshot] = []
        self.unsaved_edits = False
        self.original_model: MapModel | None = None  # the map as loaded from disk (for export)
        self.project_path: Path | None = None
        self._apply_dialog: QProgressDialog | None = None
        self._apply_mode = ""
        self._build_menu()
        self.statusBar().showMessage("Ready")
        # Cook progress at the bottom of the window (preview, thumbnails, generate/regenerate).
        self.cook_label = QLabel()
        self.cook_bar = QProgressBar()
        self.cook_bar.setRange(0, 100)
        self.cook_bar.setFixedWidth(200)
        self.cook_bar.setTextVisible(False)
        self.cook_bar.hide()
        self.statusBar().addPermanentWidget(self.cook_label)
        self.statusBar().addPermanentWidget(self.cook_bar)
        cooker = self.edit_workspace.cooker
        cooker.progress.connect(self._on_cook_progress)
        cooker.busy_changed.connect(self._on_cook_busy)
        cooker.done.connect(self._on_cook_done)
        cooker.failed.connect(self._on_cook_failed)
        gen_cooker = self.generate_workspace.cooker
        gen_cooker.progress.connect(self._on_cook_progress)
        gen_cooker.busy_changed.connect(self._on_cook_busy)
        self.generate_workspace.open_in_edit.connect(self._open_generated)
        self.generate_workspace.model_provider = lambda: self.model
        self.console.info("Paradox Map Toolbox started.")
        # Run after the window is shown so the popup appears on top of it.
        QTimer.singleShot(0, self._check_game_dir_on_startup)

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        open_action = QAction("&Open provinces.bmp...", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self.open_provinces_dialog)
        file_menu.addAction(open_action)
        file_menu.addSeparator()
        open_project = QAction("Open &project...", self)
        open_project.setShortcut(QKeySequence("Ctrl+Shift+O"))
        open_project.triggered.connect(self.open_project_dialog)
        file_menu.addAction(open_project)
        self.save_project_action = QAction("&Save project", self)
        self.save_project_action.setShortcut(QKeySequence.StandardKey.Save)
        self.save_project_action.triggered.connect(lambda: self.save_project(ask_path=False))
        file_menu.addAction(self.save_project_action)
        self.save_project_as_action = QAction("Save project &as...", self)
        self.save_project_as_action.setShortcut(QKeySequence("Ctrl+Shift+S"))
        self.save_project_as_action.triggered.connect(lambda: self.save_project(ask_path=True))
        file_menu.addAction(self.save_project_as_action)
        file_menu.addSeparator()
        self.export_action = QAction("&Export map to folder...", self)
        self.export_action.setShortcut(QKeySequence("Ctrl+E"))
        self.export_action.triggered.connect(self.export_dialog)
        file_menu.addAction(self.export_action)
        self.diff_action = QAction("Review &changed files...", self)
        self.diff_action.setShortcut(QKeySequence("Ctrl+D"))
        self.diff_action.setToolTip("Diff of the history (and other) files an export would write, against the mod/game.")
        self.diff_action.triggered.connect(self.show_diff_window)
        file_menu.addAction(self.diff_action)
        file_menu.addSeparator()
        to_generate = QAction("Edit this map in the &Generate tab", self)
        to_generate.setToolTip("Bring the open map (heightmap, provinces, states, countries) into the Generate tab.")
        to_generate.triggered.connect(self._edit_in_generate)
        file_menu.addAction(to_generate)
        file_menu.addSeparator()
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        edit_menu = self.menuBar().addMenu("&Edit")
        self.undo_action = QAction("&Undo map edit", self)
        self.undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        self.undo_action.triggered.connect(self.undo)
        self.redo_action = QAction("&Redo map edit", self)
        self.redo_action.setShortcut(QKeySequence.StandardKey.Redo)
        self.redo_action.triggered.connect(self.redo)
        edit_menu.addAction(self.undo_action)
        edit_menu.addAction(self.redo_action)
        edit_menu.addSeparator()
        edit_menu.addAction(self.diff_action)
        validate_action = QAction("Validate &strategic regions...", self)
        validate_action.triggered.connect(self.validate_regions)
        edit_menu.addAction(validate_action)
        coastal_action = QAction("Validate &coastal flags...", self)
        coastal_action.triggered.connect(self.validate_coastal)
        edit_menu.addAction(coastal_action)
        self._update_undo_actions()

        settings_menu = self.menuBar().addMenu("&Settings")
        game_dir_action = QAction("Hearts of Iron IV &folder...", self)
        game_dir_action.triggered.connect(lambda: self.ask_game_dir(first_run=False))
        settings_menu.addAction(game_dir_action)

    # ---- HoI4 install folder -------------------------------------------------

    def _check_game_dir_on_startup(self) -> None:
        if self.config.skip_game_install:
            self.console.warn("Running without a Hearts of Iron IV install. Mods that rely on the game's files may "
                              "load with missing data. Set the folder under Settings > Hearts of Iron IV folder.")
            return
        if not self.config.game_dir:
            self.ask_game_dir(first_run=True)
            return
        check = check_game_dir(self.config.game_dir)
        if check.ok:
            self.console.info(f"Hearts of Iron IV folder: {check.path}")
        else:
            self.console.error(f"Saved Hearts of Iron IV folder is no longer valid. {check.message}")
            self.ask_game_dir(first_run=False)

    def ask_game_dir(self, first_run: bool) -> None:
        dialog = GameDirDialog(self.config.game_dir, first_run=first_run, parent=self,
                               skip=self.config.skip_game_install)
        if dialog.exec():
            self.config.skip_game_install = dialog.skipped()
            if dialog.skipped():
                self.config.save()
                self.console.warn("Continuing without a Hearts of Iron IV install (saved to "
                                  f"{config_path()}). The Generate tab works fully; the Edit tab may miss data.")
                return
            self.config.game_dir = dialog.path()
            self.config.save()
            self.console.info(f"Hearts of Iron IV folder set to {self.config.game_dir} (saved to {config_path()}).")
        elif self.config.skip_game_install:
            return
        elif not check_game_dir(self.config.game_dir).ok:
            self.console.error(
                "No Hearts of Iron IV folder set. Files missing from a mod can't be loaded from the game. "
                "Set it under Settings > Hearts of Iron IV folder."
            )

    def _game_dir(self) -> str | None:
        if self.config.skip_game_install:
            return None
        return self.config.game_dir if self.config.game_dir and check_game_dir(self.config.game_dir).ok else None

    # ---- Map loading ---------------------------------------------------------

    def _open_generated(self, provinces_path: str) -> None:
        """Load a map the Generate tab just exported, in the Edit tab."""
        if not self._confirm_discard_edits():
            self.generate_workspace.console.info("Exported map not opened in the Edit tab (kept your unsaved edits).")
            return
        self.project_path = None
        self.tabs.setCurrentWidget(self.edit_workspace)
        if self.load_map(provinces_path) is not None:
            self.generate_workspace.console.info(f"Opened {provinces_path} in the Edit tab.")

    def _edit_in_generate(self) -> None:
        self.tabs.setCurrentWidget(self.generate_workspace)
        self.generate_workspace.import_from_edit()

    def _confirm_discard_edits(self, closing: bool = False) -> bool:
        """Ask about unsaved work. When closing, the node graph counts too."""
        ng = self.edit_workspace.node_graph
        graph_dirty = closing and ng.dirty
        if not self.unsaved_edits and not graph_dirty:
            return True
        items = []
        if self.unsaved_edits:
            items.append("map edits that aren't saved in a project")
        if graph_dirty:
            items.append(f"node graph changes not saved to {'preset ' + repr(ng.current_preset) if ng.current_preset else 'a preset'}")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Unsaved changes")
        box.setText("You have " + " and ".join(items) + ".")
        box.setInformativeText("Save before " + ("closing?" if closing else "continuing?"))
        box.setStandardButtons(QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Save)
        answer = box.exec()
        if answer == QMessageBox.StandardButton.Cancel:
            return False
        if answer == QMessageBox.StandardButton.Save:
            if self.unsaved_edits and not self.save_project(ask_path=self.project_path is None):
                return False
            if graph_dirty:
                ng.save()
                if ng.dirty:  # Save As was cancelled
                    return False
        return True

    def closeEvent(self, event) -> None:
        if self._confirm_discard_edits(closing=True):
            self.generate_workspace.save_settings()
            # Stop background work: cancel every job, drop queued noise chunks.
            self.generate_workspace.shutdown()
            for channel in ("preview", "thumbnails", "apply"):
                self.edit_workspace.cooker.cancel(channel)
            parallel.shutdown()
            event.accept()
        else:
            event.ignore()

    def open_provinces_dialog(self) -> None:
        if not self._confirm_discard_edits():
            return
        start_dir = self.config.last_map_dir or str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self, "Open provinces.bmp", start_dir, "Province map (provinces.bmp *.bmp);;All files (*)"
        )
        if path:
            self.config.last_map_dir = str(Path(path).parent)
            self.config.save()
            self.project_path = None
            self.load_map(path)

    def _log_report(self, report: LoadReport) -> None:
        for kind, items, log in (("error", report.errors, self.console.error), ("warning", report.warnings, self.console.warn)):
            for line in items[:MAX_LOG_LINES_PER_KIND]:
                log(line)
            if len(items) > MAX_LOG_LINES_PER_KIND:
                log(f"...and {len(items) - MAX_LOG_LINES_PER_KIND} more {kind}s.")

    def load_map(self, provinces_path: str) -> MapFiles | None:
        console = self.console
        files = locate_map_files(provinces_path, self._game_dir())
        console.info(f"Loading {files.provinces}")
        if files.mod_root is None:
            console.warn("provinces.bmp is not inside a 'map' folder, so the mod's history/common folders can't be found.")
        if files.resolver.replace_paths:
            console.info("Mod replaces: " + ", ".join(sorted(files.resolver.replace_paths)))
        for key, path in sorted(files.found.items()):
            console.info(f"Found {key}: {path.name} ({files.sources[key]})")
        for key, rel in sorted(files.missing.items()):
            console.warn(f"Missing {key}: {rel} is in neither the mod nor the game folder")

        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            return self._load_map_data(files)
        finally:
            QApplication.restoreOverrideCursor()

    def _load_map_data(self, files: MapFiles) -> MapFiles | None:
        console = self.console
        image = QImage(str(files.provinces))
        if image.isNull():
            console.error(f"Could not read {files.provinces.name} as an image.")
            return None
        w, h = image.width(), image.height()
        if w % 256 or h % 256:
            console.error(f"Map size {w}x{h}: HoI4 needs width and height to be multiples of 256.")

        if "definitions" not in files.found:
            console.error("definition.csv not found, so only the Provinces view is available.")
            self.edit_workspace.set_model(None)
            self.tools_workspace.set_model(None)
            self.edit_workspace.map_view.set_layers({"provinces": image})
            return files

        definitions = read_definitions(files.found["definitions"])
        land = sum(1 for p in definitions.values() if p["type"] == "land")
        console.info(f"{len(definitions)} provinces in definition.csv ({land} land).")

        report = LoadReport()
        states = load_states(files.resolver, report)
        owners = {s.owner for s in states.values() if s.owner}
        console.info(f"{len(states)} states, {len(owners)} owning countries.")
        colors = load_country_colors(files.resolver, owners, report)

        self.files, self.country_colors = files, colors
        self.category_colors = load_category_colors(files.resolver)
        self.original_model = None  # this map is the original
        self.model = self._build_model(qimage_to_rgb(image), definitions, states, report)
        self.original_model = self.model
        check_definition_duplicates(files.found["definitions"], report)
        check_province_shapes(self.model, report)
        self._log_report(report)
        self.undo_stack.clear()
        self.redo_stack.clear()
        self.nudge_workspace.set_added({})
        self.unsaved_edits = False
        self._update_undo_actions()

        self.edit_workspace.map_view.set_layers({k: rgb_to_qimage(v) for k, v in self.model.layers.items()})
        self.edit_workspace.set_model(self.model)
        self._edit_stale = False
        self.tools_workspace.category_colors = self.category_colors
        self.tools_workspace.set_model(self.model)
        self._update_title()
        self.statusBar().showMessage(f"{files.provinces.name}  {w} x {h}")
        console.info(
            f"Map loaded with {len(report.errors)} error(s) and {len(report.warnings)} warning(s)."
        )
        return files

    # ---- Editing (in memory only; nothing is written to the mod) ---------------

    def _build_model(self, rgb, definitions, states, report: LoadReport | None = None, extras=None) -> MapModel:
        report = report if report is not None else LoadReport()
        index = ProvinceIndex.from_rgb(rgb)
        layers, province_of, state_of, lookups = build_layers(index, definitions, states, self.country_colors, report, self.category_colors)
        model = MapModel(self.files, definitions, states, self.country_colors, index, layers, province_of, state_of, lookups)
        if self.files is not None and self.files.resolver.directory_files("map/strategicregions"):
            try:
                add_region_layer(model, self.original_model, load_regions(self.files))
            except Exception as exc:  # noqa: BLE001 - a display layer must not stop the map from loading
                report.warnings.append(f"Strategic regions layer couldn't be built: {exc}")
        if extras is not None:
            model.extras = extras
        try:
            add_terrain_layers(model, report)
        except Exception as exc:  # noqa: BLE001 - a display layer must not stop the map from loading
            report.warnings.append(f"Terrain layers couldn't be built: {exc}")
        if extras is not None and extras.terrain_idx is not None:  # terrain.bmp painted in the Tools tab
            from ..core.map_update import terrain_legend
            model.layers["terrain_bmp"] = extras.terrain_palette[extras.terrain_idx]
            model.legends["terrain_bmp"] = terrain_legend(model, extras.terrain_idx, extras.terrain_palette)
        return model

    def _show_snapshot(self, snap: MapSnapshot, model: MapModel | None = None, report: LoadReport | None = None) -> None:
        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            selection = self.edit_workspace.selection
            if model is None:
                report = LoadReport()
                extras = snap.extras if snap.extras is not None else (self.model.extras if self.model else None)
                model = self._build_model(snap.rgb, snap.definitions, snap.states, report, extras)
            self.model = model
            for line in (report.errors if report else []):
                self.console.error(line)
            self.edit_workspace.map_view.set_layers(
                {k: rgb_to_qimage(v) for k, v in self.model.layers.items()}, keep_view=True
            )
            self.edit_workspace.set_model(self.model, keep_selection=selection)
            self._edit_stale = False
            self.tools_workspace.set_model(self.model)
        finally:
            QApplication.restoreOverrideCursor()
        self._update_undo_actions()
        self._update_title()

    # ---- Applying edits (cooked in the background with a progress bar) ----------

    def _on_action_requested(self, request: dict) -> None:
        if self.model is None or self._apply_dialog is not None:
            return
        ws = self.edit_workspace
        selection, model, mode = ws.selection, self.model, request["mode"]
        graph = ws.node_graph.graph.copy()
        split_graph = mode == MODE_SPLIT_GRAPH
        total = graph.count_upstream("state_split_output" if split_graph else "province_output") + 1
        previous = ws.last_region(model, selection)  # so the applied colours match the preview

        def work(report, cancelled):
            if mode == "Split State":
                report("Splitting state", 0.2)
                snap = apply_split_many(model, model.selected_states(selection), request["weights"],
                                        request.get("ref_update"))
                issues = []
            elif split_graph:
                # State Split Output: only states change, provinces.bmp and definition.csv don't.
                plan = plan_state_split(model, selection, graph, float("inf"),
                                        node_counter(report, total, "Cooking", 0.0, 0.7), cancelled)
                if plan is None:
                    return None
                if plan.split_count == 0:
                    raise GraphError("no state would be split. " + " ".join(plan.issues))
                issues = list(plan.issues)
                report("Splitting states", 0.75)
                snap = apply_state_plan(model, plan, request.get("ref_update"))
            else:
                region = generate_region(model, selection, graph, float("inf"),
                                         node_counter(report, total, "Cooking", 0.0, 0.7), cancelled,
                                         previous=previous)
                if region is None:
                    return None
                issues = [i for i in region.issues if "downsampled" not in i] + region.warnings
                report("Writing new provinces into the map", 0.75)
                snap = apply_regenerate(model, region)
            if cancelled():
                raise Cancelled()
            report("Rebuilding map layers", 0.85)
            rep = LoadReport()
            new_model = self._build_model(snap.rgb, snap.definitions, snap.states, rep, model.extras)
            if not np.array_equal(snap.rgb, model.layers["provinces"]):
                # Tools tab edits (railways, hubs, adjacencies...) move onto the new provinces.
                from ..core.map_extras import remap_extras
                new_model.extras, notes = remap_extras(model.extras, model, new_model)
                issues = list(issues) + notes
            return snap, new_model, rep, issues, model

        dialog = QProgressDialog(f"{mode}...", "Cancel", 0, 100, self)
        dialog.setWindowTitle(mode)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.canceled.connect(self._cancel_apply)
        dialog.setValue(0)
        dialog.show()
        self._apply_dialog = dialog
        self._apply_mode = mode
        self.edit_workspace.cooker.start("apply", work)

    def _cancel_apply(self) -> None:
        self.edit_workspace.cooker.cancel("apply")
        self._close_apply_dialog()
        self.console.info("Cancelled; the map is unchanged.")

    def _close_apply_dialog(self) -> None:
        if self._apply_dialog is not None:
            dialog, self._apply_dialog = self._apply_dialog, None
            dialog.canceled.disconnect(self._cancel_apply)
            dialog.close()
            dialog.deleteLater()

    def _on_cook_progress(self, channel: str, job: int, text: str, frac: float) -> None:
        self.cook_label.setText(f"{channel.capitalize()}: {text}")
        self.cook_bar.setValue(int(frac * 100))
        self.cook_bar.show()
        if channel == "apply" and self._apply_dialog is not None:
            self._apply_dialog.setLabelText(text)
            self._apply_dialog.setValue(int(frac * 100))

    def _on_cook_busy(self, busy: bool) -> None:
        if not busy:
            self.cook_label.setText("")
            self.cook_bar.hide()

    def _on_cook_done(self, channel: str, job: int, result) -> None:
        if channel != "apply":
            return
        mode = self._apply_mode
        self._close_apply_dialog()
        if result is None:
            return
        snap, new_model, rep, issues, based_on = result
        if based_on is not self.model:
            self.console.warn(f"{mode} skipped: the map changed while it was cooking.")
            return
        for issue in issues:
            self.console.warn(f"{mode} applied with a problem: {issue}")
        self.undo_stack.append(snapshot(self.model))
        del self.undo_stack[:-20]  # keep the last 20 edits
        self.redo_stack.clear()
        self.unsaved_edits = True
        self._show_snapshot(snap, new_model, rep)
        for note in snap.notes:
            self.console.info(note)
        self.console.info(f"{mode} applied to the map in memory (Ctrl+Z to undo). Your mod files are unchanged.")

    def _on_cook_failed(self, channel: str, job: int, exc) -> None:
        if channel != "apply":
            return
        self._close_apply_dialog()
        self.console.error(f"{self._apply_mode} failed: {exc}")

    def _nudge_context(self):
        if self.model is None or self.files is None:
            return None
        from ..core.nudge import NudgeContext
        return NudgeContext(self.model, self.files, self.nudge_workspace.added, self.original_model)

    def _on_nudge_changed(self) -> None:
        self.unsaved_edits = True
        self._update_title()

    def validate_coastal(self) -> None:
        """Compare definition.csv's coastal flags with sea adjacency on the bitmap, like HoI4 does."""
        if self.model is None:
            return
        import copy
        from ..core.map_layers import coastal_mismatches
        from .dialogs.regions_dialog import ValidationDialog, coastal_html
        missing, extra = coastal_mismatches(self.model.index, self.model.definitions)
        n = len(missing) + len(extra)
        if n:
            self.console.warn(f"Coastal flags: {len(missing)} province(s) touch the sea but aren't coastal, "
                              f"{len(extra)} are coastal but don't touch it.")
        else:
            self.console.info("Coastal flags: every land province matches the map.")
        dialog = ValidationDialog(
            "Validate coastal flags",
            f"{n} province(s) have a coastal flag in definition.csv that disagrees with the map." if n
            else "No problems found.",
            coastal_html(missing, extra), f"Fix {n} province(s)" if n else "",
            "Set the coastal flag in definition.csv to match the map. Undo with Ctrl+Z;\n"
            "written to definition.csv when you export.", self)
        dialog.exec()
        if not dialog.fix_requested:
            return
        wrong = set(missing) | set(extra)
        definitions = copy.deepcopy(self.model.definitions)
        for info in definitions.values():
            if info["id"] in wrong:
                info["coastal"] = info["id"] in missing
        snap = MapSnapshot(self.model.layers["provinces"], definitions, self.model.states,
                           [f"Set the coastal flag of {len(missing)} province(s) to true and {len(extra)} to false."])
        self.undo_stack.append(snapshot(self.model))
        del self.undo_stack[:-20]
        self.redo_stack.clear()
        self.unsaved_edits = True
        self._show_snapshot(snap)
        self.console.info(snap.notes[0] + " (Ctrl+Z to undo). definition.csv is rewritten when you export; "
                          "your mod files are unchanged.")
        self.edit_workspace.map_view.set_mode("coastal")

    def validate_regions(self) -> None:
        """Check that every state lies in one strategic region; offer to fix the ones that don't."""
        if self.model is None or self.files is None:
            return
        import copy
        from .dialogs.regions_dialog import RegionsDialog
        regions = load_regions(self.files)
        if not regions.regions:
            self.console.warn("No strategic regions found (map/strategicregions in the mod or the game).")
            return
        check = check_regions(self.model, self.original_model, regions)
        if check.ok:
            self.console.info("Strategic regions: every state is in exactly one region.")
        else:
            self.console.warn(f"Strategic regions: {len(check.split_states)} state(s) span several regions, "
                              f"{len(check.duplicates)} province(s) are listed in two, "
                              f"{len(check.homeless) + len(check.homeless_sea)} are in none.")
        dialog = RegionsDialog(check, regions, self.model, self)
        dialog.exec()
        if not dialog.fix_requested:
            return
        states = copy.deepcopy(self.model.states)
        for sid, rid in check.fixes.items():
            if sid in states:
                states[sid].strategic_region = rid
        snap = MapSnapshot(self.model.layers["provinces"], self.model.definitions, states,
                           [f"Moved state {sid} wholly into strategic region {rid}." for sid, rid in sorted(check.fixes.items())])
        self.undo_stack.append(snapshot(self.model))
        del self.undo_stack[:-20]
        self.redo_stack.clear()
        self.unsaved_edits = True
        self._show_snapshot(snap)
        for note in snap.notes[:20]:
            self.console.info(note)
        self.console.info(f"Fixed {len(check.fixes)} state(s) (Ctrl+Z to undo). The region files are "
                          "rewritten when you export; your mod files are unchanged.")
        self.edit_workspace.map_view.set_mode("regions")

    def undo(self) -> None:
        if not self.undo_stack or self.model is None:
            return
        self.redo_stack.append(snapshot(self.model))
        snap = self.undo_stack.pop()
        if not self._quick_snapshot(snap):
            self._show_snapshot(snap)
        self._current_console().info("Undid the last map edit.")

    def redo(self) -> None:
        if not self.redo_stack or self.model is None:
            return
        self.undo_stack.append(snapshot(self.model))
        snap = self.redo_stack.pop()
        if not self._quick_snapshot(snap):
            self._show_snapshot(snap)
        self._current_console().info("Redid the map edit.")

    def _current_console(self):
        return self.tools_workspace.console if self.tabs.currentWidget() is self.tools_workspace else self.console

    def _quick_snapshot(self, snap: MapSnapshot) -> bool:
        """Undo/redo of an edit that kept provinces.bmp (Tools tab edits): derive the map from the
        current one instead of rebuilding it (a couple of seconds on a big map). False when the
        snapshot differs in ways only a full rebuild shows."""
        from ..core.map_update import derive_model
        cur = self.model
        if cur is None or (snap.rgb is not cur.layers["provinces"]
                           and not np.array_equal(snap.rgb, cur.layers["provinces"])):
            return False
        if set(cur.states) != set(snap.states) or set(cur.definitions) != set(snap.definitions):
            return False
        sids = [sid for sid in snap.states if snap.states[sid] is not cur.states[sid]]
        for sid in sids:
            a, b = cur.states[sid], snap.states[sid]
            if a.strategic_region != b.strategic_region or a.provinces != b.provinces:
                return False
        pids = []
        for rgb, info in snap.definitions.items():
            old = cur.definitions[rgb]
            if old is not info:
                if {k: v for k, v in old.items() if k != "terrain"} != {k: v for k, v in info.items() if k != "terrain"}:
                    return False
                pids.append(info["id"])
        extras = snap.extras if snap.extras is not None else cur.extras
        new, changed = derive_model(cur, states=snap.states if sids else None,
                                    definitions=snap.definitions if pids else None, extras=extras,
                                    changed_states=sids, changed_provinces=pids,
                                    category_colors=self.category_colors)
        self.model = new
        tw = self.tools_workspace
        if self.tabs.currentWidget() is tw and tw.model is not None and not tw._pending_full:
            tw.model = new
            tw._show_quick(new, changed, sids)
        else:
            tw.set_model(new)
        if self.tabs.currentWidget() is self.edit_workspace:
            ws = self.edit_workspace
            ws.map_view.set_layers({k: rgb_to_qimage(v) for k, v in new.layers.items()}, keep_view=True)
            ws.set_model(new, keep_selection=ws.selection)
            self._edit_stale = False
        else:
            self._edit_stale = True
        self.unsaved_edits = True
        self._update_undo_actions()
        self._update_title()
        return True

    def _update_undo_actions(self) -> None:
        self.undo_action.setEnabled(bool(self.undo_stack))
        self.redo_action.setEnabled(bool(self.redo_stack))

    # ---- Projects and export ---------------------------------------------------

    def save_project(self, ask_path: bool) -> bool:
        if self.model is None or self.files is None:
            self.console.warn("Open a map first.")
            return False
        path = self.project_path
        if ask_path or path is None:
            start = str(path) if path else str(Path(self.config.last_project_dir or Path.home()) / f"map{PROJECT_EXT}")
            name, _ = QFileDialog.getSaveFileName(self, "Save project", start, f"Map Toolbox project (*{PROJECT_EXT})")
            if not name:
                return False
            path = Path(name) if name.endswith(PROJECT_EXT) else Path(name + PROJECT_EXT)
        ng = self.edit_workspace.node_graph
        project = Project(str(self.files.provinces), self.model.layers["provinces"], self.model.definitions,
                          self.model.states, ng.graph.to_dict(), ng.current_preset, ng.dirty, self.config.last_export_dir,
                          nudge_added=self.nudge_workspace.added, extras=self.model.extras)
        try:
            save_project(path, project)
        except OSError as exc:
            self.console.error(f"Could not save the project: {exc}")
            return False
        self.project_path = path
        self.config.last_project_dir = str(path.parent)
        self.config.save()
        self.unsaved_edits = False
        self._update_title()
        self.console.info(f"Saved project to {path}")
        return True

    def open_project_dialog(self) -> None:
        if not self._confirm_discard_edits():
            return
        name, _ = QFileDialog.getOpenFileName(self, "Open project", self.config.last_project_dir or str(Path.home()),
                                              f"Map Toolbox project (*{PROJECT_EXT});;All files (*)")
        if name:
            self.open_project(name)

    def open_project(self, path: str) -> None:
        try:
            project = load_project(path)
        except (OSError, ValueError, KeyError) as exc:
            self.console.error(f"Could not open the project: {exc}")
            return
        if not Path(project.provinces_bmp).is_file():
            self.console.error(f"The project's original map is missing: {project.provinces_bmp}")
            return
        self.unsaved_edits = False
        if self.load_map(project.provinces_bmp) is None or self.model is None:
            return
        if project.rgb.shape != self.model.layers["provinces"].shape:
            self.console.error("The original provinces.bmp changed size since the project was saved; edits not loaded.")
            return
        self._show_snapshot(MapSnapshot(project.rgb, project.definitions, project.states, extras=project.extras))
        if project.graph:
            self.edit_workspace.node_graph.set_project_graph(project.graph, project.preset, project.graph_dirty)
        self.nudge_workspace.set_added(project.nudge_added)
        self.project_path = Path(path)
        self.config.last_project_dir = str(Path(path).parent)
        self.config.save()
        self.unsaved_edits = False
        self._update_title()
        self.console.info(f"Opened project {path}")

    def export_dialog(self) -> None:
        if self.model is None or self.original_model is None or self.files is None:
            self.console.warn("Open a map first.")
            return
        start = self.config.last_export_dir or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Export map to folder", start)
        if not folder:
            return
        out = Path(folder).resolve()
        protected = [p for p in (self.files.mod_root, Path(self.config.game_dir) if self.config.game_dir else None) if p]
        for root in protected:
            root = Path(root).resolve()
            if out == root or root in out.parents:
                QMessageBox.warning(self, "Export", f"Export to a separate folder, not inside\n{root}.")
                return
        if any(out.iterdir()):
            answer = QMessageBox.question(self, "Export", f"{out} isn't empty. Files with the same names will be replaced. Continue?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.export_to(out)

    # ---- Diff of changed files ------------------------------------------------

    def _collect_diffs(self) -> list:
        from ..core.export import export_map
        from .dialogs.diff_window import FileDiff
        if self.model is None or self.original_model is None:
            return []
        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            result = export_map(self.model, self.original_model, self.files, None, self.nudge_workspace.added)
        except (OSError, ValueError) as exc:
            self.console.error(f"Couldn't build the export preview: {exc}")
            return []
        finally:
            QApplication.restoreOverrideCursor()
        diffs = []
        for rel, text in result.contents.items():
            found = self.files.resolver.file(rel)
            old, source = None, "new"
            if found is not None:
                path, source = found
                if text is not None:
                    try:
                        old = path.read_text(encoding="utf-8-sig", errors="replace")
                    except OSError:
                        old = None
                else:
                    old = ""
            normalized = None
            if old and rel.endswith(".txt") and rel.startswith(("history/", "map/strategicregions/")):
                try:
                    from ..core.pdx_script import dump, parse
                    normalized = dump(parse(old))
                except Exception:  # not script (or unparsable): compare as plain text
                    normalized = None
            diffs.append(FileDiff(rel, old, text, source, normalized))
        return diffs

    def show_diff_window(self) -> None:
        from .dialogs.diff_window import DiffWindow
        if self.model is None:
            self.console.warn("Open a map first.")
            return
        if getattr(self, "_diff_window", None) is None:
            self._diff_window = DiffWindow(self._collect_diffs, self)
        self._diff_window.refresh()
        self._diff_window.show()
        self._diff_window.raise_()
        self._diff_window.activateWindow()

    def export_to(self, out: Path) -> bool:
        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            result = export_map(self.model, self.original_model, self.files, out, self.nudge_workspace.added)
        except (OSError, ValueError) as exc:
            self.console.error(f"Export failed: {exc}")
            return False
        finally:
            QApplication.restoreOverrideCursor()
        self.config.last_export_dir = str(out)
        self.config.save()
        for w in result.warnings:
            self.console.warn(f"Export: {w}")
        if result.written:
            self.console.info(f"Exported {len(result.written)} file(s) to {out}: {', '.join(result.written)}")
        else:
            self.console.info("Nothing to export: the map has no edits.")
        return True

    # ---- Tools tab -------------------------------------------------------------------------

    def _apply_tools_edit(self, new_model: MapModel, note: str) -> None:
        """An edit made in the Tools tab: keep the old map for undo and take the new one."""
        if self.model is None:
            return
        self.undo_stack.append(snapshot(self.model))
        del self.undo_stack[:-20]
        self.redo_stack.clear()
        self.model = new_model
        self.country_colors.update(new_model.country_colors)
        self.unsaved_edits = True
        self._edit_stale = True
        self._update_undo_actions()
        self._update_title()

    def _on_tab_changed(self, _index: int) -> None:
        if self.tabs.currentWidget() is self.edit_workspace and self._edit_stale and self.model is not None:
            self._edit_stale = False
            ws = self.edit_workspace
            QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
            try:
                ws.map_view.set_layers({k: rgb_to_qimage(v) for k, v in self.model.layers.items()}, keep_view=True)
                ws.set_model(self.model, keep_selection=ws.selection)
            finally:
                QApplication.restoreOverrideCursor()

    def _load_country_color(self, tag: str):
        if self.files is None:
            return None
        return load_country_colors(self.files.resolver, {tag}, LoadReport()).get(tag)

    def _update_title(self) -> None:
        where = (self.files.mod_root or self.files.map_dir) if self.files else ""
        if self.project_path is not None:
            where = f"{self.project_path.name} ({where})"
        star = " *" if self.unsaved_edits else ""
        self.setWindowTitle(f"Paradox Map Toolbox - {where}{star}" if where else "Paradox Map Toolbox")
