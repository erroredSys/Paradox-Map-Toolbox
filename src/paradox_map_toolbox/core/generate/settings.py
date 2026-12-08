"""Every setting of the map generator, grouped by step. Saved as plain JSON
(generator_settings.json next to config.json, and with every export)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from .graphs import default_colour_graph, default_height_graph

# Terrain types, in the order used by the terrain index arrays. The names are HoI4 terrain keys
# (common/terrain/00_terrain.txt), written as-is into definition.csv.
TERRAINS = ("ocean", "lakes", "plains", "forest", "hills", "mountain", "desert", "marsh", "jungle", "urban")
T = {name: i for i, name in enumerate(TERRAINS)}
LAND_TERRAINS = TERRAINS[2:]

MAP_SIZES = ((1024, 512), (2048, 1024), (3072, 1280), (4096, 2048), (5632, 2048))


@dataclass
class MapSettings:
    width: int = 2048
    height: int = 1024
    seed: int = 1936


@dataclass
class HeightSettings:
    mode: str = "Simple"           # Simple (the sliders below) | Procedural (node graph) | Imported (an image)
    import_path: str = ""          # Imported: the heightmap image it came from (re-read on start)
    graph: dict = field(default_factory=default_height_graph)
    water_level: float = 0.56      # height (0..1) below which it's sea; the result's land share is shown
    shape: str = "Continents"      # Continents | Single continent | Archipelago
    continent_size: float = 0.35   # main noise feature size, as a share of the map width
    octaves: int = 6
    roughness: float = 0.5         # fbm gain: how much the small details count
    warp: float = 0.35             # domain warp: twists the coastlines
    mountains: float = 0.45        # strength of the ridged mountain chains
    mountain_size: float = 0.12    # mountain chain feature size, as a share of the map width
    polar_ocean: float = 0.06      # share of the map height pushed under water at the top and bottom
    edge_ocean: float = 0.08       # same at the left/right edges (only when not wrapping)
    wrap_x: bool = True            # east and west edges join up (HoI4 maps wrap around)
    smoothing: float = 1.0         # blur radius in pixels


@dataclass
class WeatherSettings:
    north_latitude: float = 72.0   # latitude of the top edge
    south_latitude: float = -56.0  # latitude of the bottom edge
    equator_temp: float = 27.0     # yearly mean temperature at sea level on the equator, C
    pole_temp: float = -22.0       # same at 90 degrees
    lapse: float = 28.0            # how much colder the highest peak is than sea level, C
    temp_noise: float = 3.0        # random variation, C
    seasonality: float = 24.0      # summer/winter swing at the poles, C (less near the equator)
    base_moisture: float = 0.35
    coast_moisture: float = 0.45   # extra moisture next to the sea, fading inland
    coast_reach: float = 0.06      # how far inland the sea's moisture goes, share of the map width
    moisture_noise: float = 0.35
    rain_shadow: float = 0.4       # mountains dry out the land downwind of them
    desert_belt: float = 0.25      # drier band around 25 degrees (like the Sahara)


@dataclass
class TerrainSettings:
    hills_level: float = 0.72      # height rank among all land (0 = lowest, 1 = highest) where hills start
    mountain_level: float = 0.90
    desert_moisture: float = 0.22  # drier than this (and warm) is desert
    desert_min_temp: float = 10.0
    forest_moisture: float = 0.52
    jungle_temp: float = 21.0
    jungle_moisture: float = 0.62
    marsh_moisture: float = 0.78
    marsh_max_height: float = 0.06
    border_noise: float = 0.10     # jitters the thresholds so terrain borders look natural
    lake_max_size: int = 6000      # water areas not touching the map edge and smaller than this (pixels) are lakes


DEFAULT_COLOURS = {
    "deep_sea": "#1b3550", "shallow_sea": "#3c6e8f", "lakes": "#4b7fa3",
    "plains": "#8fa65a", "forest": "#3f6b35", "hills": "#9b8f5c", "mountain": "#7d7468",
    "desert": "#d8c08a", "marsh": "#5f7a58", "jungle": "#2f5e2a", "urban": "#9a8f86", "snow": "#eef2f5",
}


@dataclass
class ColourSettings:
    mode: str = "Simple"           # Simple (the settings below) | Procedural (node graph)
    graph: dict = field(default_factory=default_colour_graph)
    colours: dict = field(default_factory=lambda: dict(DEFAULT_COLOURS))
    hillshade: float = 0.55
    light_angle: float = 315.0     # where the light comes from, degrees (0 = north, clockwise)
    moisture_tint: float = 0.25    # wetter = greener, drier = browner
    snow_temp: float = -6.0        # colder than this (yearly mean) is drawn snowy
    blend: float = 2.0             # soften borders between terrain colours, pixels


@dataclass
class DensitySettings:
    weights: dict = field(default_factory=lambda: {
        "plains": 1.0, "forest": 0.7, "hills": 0.6, "mountain": 0.35, "desert": 0.25,
        "marsh": 0.4, "jungle": 0.45, "urban": 1.6,
    })
    coast_bonus: float = 0.6       # extra density on the coast
    coast_reach: float = 0.02      # share of the map width
    cold_penalty: float = 0.6      # less density where the yearly mean is below freezing
    noise: float = 0.35
    noise_size: float = 0.08       # share of the map width
    contrast: float = 1.0          # >1 makes dense areas denser and empty areas emptier
    sea_coast_bonus: float = 2.0   # sea provinces are smaller near the coast
    urban_percent: float = 3.0     # share of land provinces made urban (the densest ones)


@dataclass
class PoliticalSettings:
    land_provinces: int = 1600
    sea_provinces: int = 300
    border_noise: float = 0.45     # how wiggly province borders are
    relax: int = 2                 # Lloyd relaxation passes: evens out province sizes
    clean: bool = True             # remove thin bits and X-crossings (slower, HoI4-safe)
    min_province_size: int = 12    # pixels
    states: int = 180
    countries: int = 24
    land_regions: int = 40
    sea_regions: int = 24
    name_seed_offset: int = 0      # change for different names with the same map


@dataclass
class ExportSettings:
    folder: str = ""
    map_files: bool = True         # provinces.bmp, definition.csv, heightmap.bmp, continent.txt
    states: bool = True
    countries: bool = True
    strategic_regions: bool = True
    railways: bool = True          # map/supply_nodes.txt and map/railways.txt
    localisation: bool = True
    previews: bool = True          # a PNG of every layer, in _previews/
    open_in_edit: bool = True


@dataclass
class GeneratorSettings:
    map: MapSettings = field(default_factory=MapSettings)
    height: HeightSettings = field(default_factory=HeightSettings)
    weather: WeatherSettings = field(default_factory=WeatherSettings)
    terrain: TerrainSettings = field(default_factory=TerrainSettings)
    colour: ColourSettings = field(default_factory=ColourSettings)
    density: DensitySettings = field(default_factory=DensitySettings)
    political: PoliticalSettings = field(default_factory=PoliticalSettings)
    export: ExportSettings = field(default_factory=ExportSettings)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "GeneratorSettings":
        """Unknown keys are ignored and missing ones keep their default, so old files still load."""
        out = cls()
        for f in fields(cls):
            group, values = getattr(out, f.name), data.get(f.name)
            if not isinstance(values, dict):
                continue
            for g in fields(group):
                if g.name not in values:
                    continue
                v, default = values[g.name], getattr(group, g.name)
                if g.name == "graph" and isinstance(v, dict):
                    setattr(group, g.name, v)
                elif isinstance(default, dict) and isinstance(v, dict):
                    merged = dict(default)
                    merged.update({k: type(default[k])(x) if k in default else x for k, x in v.items()})
                    setattr(group, g.name, merged)
                elif isinstance(default, bool):
                    setattr(group, g.name, bool(v))
                elif isinstance(default, (int, float, str)):
                    try:
                        setattr(group, g.name, type(default)(v))
                    except (TypeError, ValueError):
                        pass
        return out

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "GeneratorSettings":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def key(self, *groups: str) -> str:
        """Text that changes whenever a setting in these groups changes (for caching)."""
        d = self.to_dict()
        return json.dumps([d[g] for g in groups], sort_keys=True)
