"""The settings pages of the Generate tab, one per step (Heightmap ... Export)."""
from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QFileDialog, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QStackedWidget, QTabBar, QVBoxLayout,
    QWidget,
)

from ...core.generate.settings import DEFAULT_COLOURS
from ...core.generate.writer import NOT_GENERATED
from .controls import SettingsForm, separator
from .. import theme

# (key, tab title, layer shown when the page opens, one-line description)
STEPS = (
    ("height", "Height", "height", "Land and sea, continents and mountain chains."),
    ("weather", "Weather", "temperature", "Temperature and moisture: they decide terrain and strategic region weather."),
    ("terrain", "Terrain", "terrain", "Plains, forest, hills, mountains, desert, marsh, jungle and lakes."),
    ("colour", "Colour", "colour", "How the map looks (a satellite-style picture; display only for now)."),
    ("density", "Density", "density", "Where provinces are small and many, or big and few."),
    ("quick", "Political", "countries", "Quick generate: provinces, states, countries and strategic regions."),
    ("export", "Export", "colour", "Write the map to a folder laid out like a mod."),
)
STEP_TITLES = {"height": "Heightmap", "quick": "Quick generate"}


class Page(QScrollArea):
    """A scrollable settings form with optional fixed action buttons below it."""

    def __init__(self, settings_provider) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        self.box = QVBoxLayout(inner)
        self.box.setContentsMargins(2, 0, 8, 8)
        self.form = SettingsForm(settings_provider)
        self.box.addWidget(self.form)
        self.stats = QLabel("")
        self.stats.setObjectName("Dim")
        self.stats.setWordWrap(True)
        self.box.addWidget(self.stats)
        self.box.addStretch()
        self.setWidget(inner)


def height_page(sp) -> Page:
    """The Simple heightmap settings (sliders)."""
    page = Page(sp)
    f = page.form
    f.section("Shape", "Water level and east-west wrapping are in the Map panel on the left.")
    f.combo("height", "shape", "Shape", ["Continents", "Single continent", "Archipelago"],
            "Continents: several land masses. Single continent: one big land mass in the middle.\n"
            "Archipelago: many smaller islands.")
    f.slider("height", "continent_size", "Continent size", 0.05, 1.0, 2,
             "Size of the main land masses, as a share of the map width.")
    f.slider("height", "warp", "Coast twist", 0, 1.5, 2, "Twists the coastlines into bays, peninsulas and gulfs.")
    f.section("Detail")
    f.integer("height", "octaves", "Detail levels", 1, 10, 1, "Noise octaves: more adds smaller bumps and coastline detail.")
    f.slider("height", "roughness", "Roughness", 0.2, 0.8, 2, "How strongly the small details show (fbm gain).")
    f.slider("height", "smoothing", "Smoothing", 0, 8, 1, "Blur the heightmap a little (pixels).", suffix=" px")
    f.section("Mountains")
    f.slider("height", "mountains", "Mountain strength", 0, 1.5, 2, "How high and frequent the mountain chains are.")
    f.slider("height", "mountain_size", "Mountain chain size", 0.02, 0.4, 2,
             "Length scale of mountain chains, as a share of the map width.")
    f.section("Ocean at the edges", "Pushes the land away from the map edges, so the map ends in sea.")
    f.slider("height", "polar_ocean", "Top and bottom", 0, 0.3, 2,
             "How far (share of the map height) the sea reaches in from the top and bottom edges.\n"
             "At 0 land can touch the top and bottom of the map.")
    side = f.slider("height", "edge_ocean", "Left and right", 0, 0.3, 2,
                    "How far (share of the map width) the sea reaches in from the left and right edges.\n"
                    "Only when the map doesn't wrap east-west: a wrapping map has no left and right edge,\n"
                    "so this is greyed out while \"Wrap east-west\" (Map panel) is on.")
    f.enable_if(side, lambda s: not s.height.wrap_x)
    return page


class ModePage(QWidget):
    """A step with several ways to make it: Simple (sliders) | Procedural (node graph) | Imported.
    The tab that is showing is the mode used. `form` and `stats` are the Simple page's, so the
    workspace treats it like any other page."""
    mode_changed = pyqtSignal(str)

    def __init__(self, simple: Page, modes: list[tuple[str, QWidget, str]]) -> None:
        super().__init__()
        self.simple = simple
        self.form = simple.form
        self.stats = QLabel("")
        self.stats.setObjectName("Dim")
        self.stats.setWordWrap(True)
        simple.stats.hide()
        self.tabs = QTabBar()
        self.tabs.setDocumentMode(True)
        self.tabs.setExpanding(False)
        self.tabs.setObjectName("ModeTabs")
        self.stack = QStackedWidget()
        self.modes: list[str] = []
        for name, widget, tip in [("Simple", simple, "Sliders: quick and easy.")] + list(modes):
            i = self.tabs.addTab(name)
            self.tabs.setTabToolTip(i, tip)
            self.stack.addWidget(widget)
            self.modes.append(name)
        self.tabs.currentChanged.connect(self._on_tab)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.tabs)
        layout.addWidget(self.stack, 1)
        layout.addWidget(self.stats)

    def mode(self) -> str:
        return self.modes[max(0, self.tabs.currentIndex())]

    def set_mode(self, mode: str) -> None:
        """Show a mode's tab without emitting mode_changed (after loading settings)."""
        i = self.modes.index(mode) if mode in self.modes else 0
        self.tabs.blockSignals(True)
        self.tabs.setCurrentIndex(i)
        self.tabs.blockSignals(False)
        self.stack.setCurrentIndex(i)

    def _on_tab(self, i: int) -> None:
        self.stack.setCurrentIndex(i)
        self.mode_changed.emit(self.modes[i])


class ProceduralPane(QWidget):
    """The Procedural mode: parameters of the node selected in the graph under the map."""
    reset_graph = pyqtSignal()

    def __init__(self, panel, what: str) -> None:
        super().__init__()
        from ..nodegraph.params_editor import NodeParamsEditor
        note = QLabel(f"The {what} node graph is under the map: Tab or right-click there to add nodes, "
                      "drag between sockets to connect them. The selected node's settings are shown here.")
        note.setObjectName("Dim")
        note.setWordWrap(True)
        reset = QPushButton("Reset graph to the default")
        reset.setToolTip(f"Replace the {what} graph with the default one (Save As in the graph keeps yours as a preset).")
        reset.clicked.connect(self.reset_graph.emit)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(NodeParamsEditor(panel))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.addWidget(note)
        layout.addWidget(scroll, 1)
        layout.addWidget(reset)


class ImportPane(QWidget):
    """The Imported height mode: an existing heightmap.bmp (or any greyscale image)."""
    import_file = pyqtSignal()
    import_edit = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.source = QLabel("Nothing imported yet.")
        self.source.setWordWrap(True)
        note = QLabel("Uses an existing heightmap instead of making one. HoI4's sea level is 95 (out of 255); "
                      "the Water level slider is set to that when you import. Weather, terrain, colour and "
                      "density are then made on top of it as usual.\n\n"
                      "To change the imported heightmap (noise, erosion, masks), switch to Procedural and use "
                      "the Imported Heightmap node.")
        note.setObjectName("Dim")
        note.setWordWrap(True)
        b_file = QPushButton("Import heightmap image...")
        b_file.setToolTip("heightmap.bmp or any greyscale image. It is stretched to the map size if it differs.")
        b_file.clicked.connect(self.import_file.emit)
        b_edit = QPushButton("Import the map open in the Edit tab")
        b_edit.setToolTip("Its heightmap, provinces, states and countries (see the Map panel).")
        b_edit.clicked.connect(self.import_edit.emit)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.addWidget(self.source)
        layout.addWidget(b_file)
        layout.addWidget(b_edit)
        layout.addWidget(note)
        layout.addStretch()


def weather_page(sp) -> Page:
    page = Page(sp)
    f = page.form
    f.section("Latitude", "Which part of the globe the map covers. Decides how hot or cold each row is.")
    f.slider("weather", "north_latitude", "Top edge", -90, 90, 0, "Latitude of the top of the map.", suffix=" deg")
    f.slider("weather", "south_latitude", "Bottom edge", -90, 90, 0, "Latitude of the bottom of the map.", suffix=" deg")
    f.section("Temperature")
    f.slider("weather", "equator_temp", "Equator", 0, 40, 1, "Yearly mean temperature at sea level on the equator.", suffix=" C")
    f.slider("weather", "pole_temp", "Poles", -50, 10, 1, "Yearly mean temperature at sea level at 90 degrees.", suffix=" C")
    f.slider("weather", "lapse", "Mountain cooling", 0, 50, 1, "How much colder the highest peak is than the coast.", suffix=" C")
    f.slider("weather", "temp_noise", "Variation", 0, 10, 1, "Random warm and cold patches.", suffix=" C")
    f.slider("weather", "seasonality", "Seasons", 0, 40, 1,
             "Summer/winter swing near the poles (smaller near the equator and the sea).\n"
             "Used for the monthly weather of strategic regions.", suffix=" C")
    f.section("Moisture")
    f.slider("weather", "base_moisture", "Base", 0, 1, 2, "Moisture everywhere before the effects below.")
    f.slider("weather", "coast_moisture", "Sea moisture", 0, 1, 2, "Extra moisture near the sea.")
    f.slider("weather", "coast_reach", "Sea reach", 0.005, 0.3, 3, "How far inland the sea's moisture goes (share of the map width).")
    f.slider("weather", "moisture_noise", "Variation", 0, 1, 2, "Random wet and dry patches.")
    f.slider("weather", "rain_shadow", "Rain shadow", 0, 1, 2,
             "Mountains dry out the land downwind of them (westerlies between 30 and 60 degrees,\n"
             "easterlies elsewhere).")
    f.slider("weather", "desert_belt", "Desert belt", 0, 1, 2, "A drier band around 25 degrees north and south, like the Sahara.")
    return page


def terrain_page(sp) -> Page:
    page = Page(sp)
    f = page.form
    f.section("Height", "0 is the lowest land, 1 the highest. 0.72 means the highest 28% of the land.")
    f.slider("terrain", "hills_level", "Hills from", 0, 1, 2, "Land higher than this is hills.")
    f.slider("terrain", "mountain_level", "Mountains from", 0, 1, 2, "Land higher than this is mountains.")
    f.section("Climate")
    f.slider("terrain", "forest_moisture", "Forest wetter than", 0, 1, 2, "Moisture above which land is forest.")
    f.slider("terrain", "desert_moisture", "Desert drier than", 0, 1, 2, "Moisture below which warm land is desert.")
    f.slider("terrain", "desert_min_temp", "Desert warmer than", -20, 30, 1, "Cold dry land stays plains (steppe/tundra).", suffix=" C")
    f.slider("terrain", "jungle_moisture", "Jungle wetter than", 0, 1, 2, "Moisture above which hot land is jungle.")
    f.slider("terrain", "jungle_temp", "Jungle warmer than", 0, 35, 1, "", suffix=" C")
    f.slider("terrain", "marsh_moisture", "Marsh wetter than", 0, 1, 2, "Very wet, low land is marsh.")
    f.slider("terrain", "marsh_max_height", "Marsh lower than", 0, 0.5, 2, "Height rank below which wet land can be marsh.")
    f.section("Borders and lakes")
    f.slider("terrain", "border_noise", "Border noise", 0, 0.4, 2, "Makes terrain borders irregular instead of following contour lines.")
    f.integer("terrain", "lake_max_size", "Lakes up to", 0, 500000, 500,
              "Water not touching the map edge and smaller than this becomes lakes; bigger becomes inland sea.",
              suffix=" px")
    return page


COLOUR_LABELS = (("deep_sea", "Deep sea"), ("shallow_sea", "Shallow sea"), ("lakes", "Lakes"),
                 ("plains", "Plains"), ("forest", "Forest"), ("hills", "Hills"), ("mountain", "Mountain"),
                 ("desert", "Desert"), ("marsh", "Marsh"), ("jungle", "Jungle"), ("snow", "Snow"))


class ColourPage(Page):
    reset_colours = pyqtSignal()

    def __init__(self, sp) -> None:
        super().__init__(sp)
        f = self.form
        f.section("Colours")
        for key, label in COLOUR_LABELS:
            f.colour("colour", "colours", key, label)
        reset = QPushButton("Reset colours")
        reset.clicked.connect(self.reset_colours.emit)
        f.widget(reset)
        f.section("Shading")
        f.slider("colour", "hillshade", "Hill shading", 0, 1.5, 2, "Light and shadow on slopes.")
        f.slider("colour", "light_angle", "Light from", 0, 360, 0, "Direction of the light (0 = north, 90 = east).", suffix=" deg")
        f.slider("colour", "moisture_tint", "Moisture tint", 0, 1, 2, "Wetter land greener, drier land browner.")
        f.slider("colour", "snow_temp", "Snow below", -30, 10, 1, "Yearly mean temperature below which land is drawn snowy.", suffix=" C")
        f.slider("colour", "blend", "Blend", 0, 10, 1, "Soften the borders between terrain colours.", suffix=" px")


def colour_page(sp) -> ColourPage:
    return ColourPage(sp)


def density_page(sp) -> Page:
    page = Page(sp)
    f = page.form
    f.section("Terrain", "Relative density per terrain: 1.0 is normal, 0.5 means provinces about twice as big.")
    for key in ("plains", "forest", "hills", "mountain", "desert", "marsh", "jungle"):
        f.slider("density", "weights", key.capitalize(), 0.05, 2, 2, "", sub=key)
    f.section("Modifiers")
    f.slider("density", "coast_bonus", "Coast bonus", 0, 3, 2, "Smaller provinces along coasts.")
    f.slider("density", "coast_reach", "Coast reach", 0.002, 0.1, 3, "How far inland the coast bonus goes (share of the map width).")
    f.slider("density", "cold_penalty", "Cold penalty", 0, 1, 2, "Bigger provinces where it's below freezing.")
    f.slider("density", "noise", "Variation", 0, 1.5, 2, "Random denser and emptier areas.")
    f.slider("density", "noise_size", "Variation size", 0.01, 0.4, 2, "Size of those areas (share of the map width).")
    f.slider("density", "contrast", "Contrast", 0.3, 3, 2, "Above 1: dense areas get denser and empty areas emptier.")
    f.section("Sea and cities")
    f.slider("density", "sea_coast_bonus", "Coastal sea", 0, 6, 2, "Sea provinces smaller near the coast, bigger far out.")
    f.slider("density", "urban_percent", "Urban provinces", 0, 20, 1, "Share of land provinces (the densest) that get urban terrain.", suffix=" %")
    return page


class QuickPage(Page):
    run = pyqtSignal(str)  # "provinces" | "states" | "countries" | "regions"

    def __init__(self, sp) -> None:
        super().__init__(sp)
        f = self.form
        self.stale = QLabel("")
        self.stale.setWordWrap(True)
        self.stale.setStyleSheet(f"color:{theme.WARN};")
        self.stale.hide()
        f.widget(self.stale)

        def run_button(text: str, step: str, tip: str) -> QPushButton:
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda: self.run.emit(step))
            f.widget(b)
            return b

        f.section("Provinces", "Placed by the density map; land and sea separately. Lakes are one province each.")
        f.integer("political", "land_provinces", "Land provinces", 10, 30000, 50, "About how many land provinces.")
        f.integer("political", "sea_provinces", "Sea provinces", 0, 10000, 25, "About how many sea provinces.")
        f.slider("political", "border_noise", "Border wiggle", 0, 1.5, 2, "How irregular province borders are.")
        f.integer("political", "relax", "Even out", 0, 10, 1, "Relaxation passes: more makes province sizes more even.")
        f.integer("political", "min_province_size", "Smallest province", 1, 500, 1,
                  "Pieces smaller than this merge into a neighbour.", suffix=" px")
        f.check("political", "clean", "Clean borders for HoI4 (thin bits, X-crossings; slower)",
                "Removes 1-pixel-thin parts and points where four provinces meet, which HoI4 complains about.")
        self.provinces_button = run_button("Generate provinces (and everything below)", "provinces",
                                           "Make new provinces, then states, countries and strategic regions for them.")
        f.section("States")
        f.integer("political", "states", "States", 1, 5000, 10, "About how many states (land only).")
        run_button("Generate states (and below)", "states", "Regroup the provinces into new states, keeping the provinces.")
        f.section("Countries")
        f.integer("political", "countries", "Countries", 1, 500, 1, "About how many countries. Small islands join the nearest one.")
        run_button("Generate countries (and below)", "countries", "Hand out the states to new countries.")
        f.section("Strategic regions", "Each gets 12 months of weather from the Weather step.")
        f.integer("political", "land_regions", "Land regions", 1, 2000, 5, "")
        f.integer("political", "sea_regions", "Sea regions", 0, 2000, 5, "")
        run_button("Generate strategic regions", "regions", "Regroup states and sea provinces into strategic regions.")
        f.section("Names")
        f.integer("political", "name_seed_offset", "Name variant", 0, 99999, 1,
                  "Change this for different state, country and region names with the same map.")


class ExportPage(Page):
    export = pyqtSignal()

    def __init__(self, sp, config) -> None:
        super().__init__(sp)
        self.config = config
        f = self.form
        f.section("Folder", "Pick an empty folder, for example a new mod folder. Existing files with the same "
                  "names are replaced.")
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        self.folder = QLineEdit(sp().export.folder or config.last_generate_dir)
        self.folder.setPlaceholderText("Export folder")
        self.folder.textChanged.connect(lambda t: setattr(sp().export, "folder", t.strip()))
        browse = QPushButton("Browse...")
        browse.clicked.connect(self._browse)
        h.addWidget(self.folder, 1)
        h.addWidget(browse)
        f.widget(row)
        f.section("What to write")
        f.check("export", "map_files", "Map: provinces.bmp, heightmap.bmp, definition.csv, continent.txt")
        f.check("export", "states", "History: states")
        f.check("export", "countries", "Countries: tags, colours, history (capital)")
        f.check("export", "strategic_regions", "Strategic regions with monthly weather")
        f.check("export", "railways", "Supply nodes (one per state) and railways joining them")
        f.check("export", "localisation", "English localisation (state, country, region and city names)")
        f.check("export", "previews", "PNG previews of every layer (in _previews)")
        f.check("export", "open_in_edit", "Open the exported map in the Edit tab afterwards")
        f.note("To try the map in the Edit tab without exporting, use \"Open in Edit tab\" at the bottom.")
        f.widget(separator())
        f.note("Not generated yet (a playable map also needs these; the game's own files won't match):\n- "
               + "\n- ".join(NOT_GENERATED))

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Export generated map to folder", self.folder.text())
        if folder:
            self.folder.setText(folder)

    def refresh(self, sp) -> None:
        self.folder.setText(sp().export.folder)
        self.form.refresh()


DEFAULTS = DEFAULT_COLOURS
