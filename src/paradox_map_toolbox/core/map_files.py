"""Find a HoI4 map's related files, starting from its provinces.bmp.

Typical mod layout:
    <mod>/map/provinces.bmp
    <mod>/map/default.map          names the map files (definitions, terrain, rivers...)
    <mod>/map/definition.csv
    <mod>/history/states/
    <mod>/common/countries/colors.txt
Files the mod doesn't have are taken from the HoI4 install folder, like the game does.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .pdx_script import parse_file

# Keys in default.map we care about, with HoI4's default file names as fallback.
DEFAULT_MAP_KEYS = {
    "definitions": "definition.csv",
    "terrain": "terrain.bmp",
    "rivers": "rivers.bmp",
    "heightmap": "heightmap.bmp",
    "tree_definition": "trees.bmp",
    "continent": "continent.txt",
    "adjacencies": "adjacencies.csv",
    "adjacency_rules": "adjacency_rules.txt",
    "supply_nodes": "supply_nodes.txt",
    "railways": "railways.txt",
}
# Files/folders that aren't listed in default.map but live in fixed places (relative to mod root).
FIXED_FILES = {
    "buildings": "map/buildings.txt",
    "strategic_regions": "map/strategicregions",
    "states": "history/states",
    "country_colors": "common/countries/colors.txt",
    "country_tags": "common/country_tags",
}
REQUIRED = ("definitions",)

_ASSIGNMENT = re.compile(r'^\s*(\w+)\s*=\s*"([^"]+)"', re.MULTILINE)


class FileResolver:
    """Looks files up in the mod first, then in the game, honouring the mod's replace_path."""

    def __init__(self, mod_root: Path | None, game_dir: Path | None) -> None:
        self.mod_root = mod_root
        self.game_dir = game_dir
        self.replace_paths: set[str] = set()
        if mod_root is not None:
            descriptor = mod_root / "descriptor.mod"
            if descriptor.is_file():
                try:
                    block = parse_file(descriptor)
                    self.replace_paths = {p.strip("/").lower() for p in block.get_all("replace_path") if isinstance(p, str)}
                except OSError:
                    pass

    def roots(self) -> list[tuple[str, Path]]:
        result = []
        if self.mod_root is not None:
            result.append(("mod", self.mod_root))
        if self.game_dir is not None and self.game_dir != self.mod_root:
            result.append(("game", self.game_dir))
        return result

    def file(self, rel: str) -> tuple[Path, str] | None:
        """First existing match for a relative path, with its source ('mod' or 'game')."""
        for source, root in self.roots():
            path = root / rel
            if path.exists():
                return path, source
        return None

    def directory_files(self, rel: str, pattern: str = "*.txt") -> list[Path]:
        """Merge a folder like the game does: mod files replace game files with the same name,
        and the game's folder is skipped entirely if the mod uses replace_path on it."""
        merged: dict[str, Path] = {}
        for source, root in reversed(self.roots()):  # game first, then mod overrides
            if source == "game" and rel.strip("/").lower() in self.replace_paths:
                continue
            folder = root / rel
            if folder.is_dir():
                for path in folder.glob(pattern):
                    merged[path.name.lower()] = path
        return sorted(merged.values(), key=lambda p: p.name.lower())


@dataclass
class MapFiles:
    provinces: Path
    map_dir: Path
    mod_root: Path | None
    resolver: FileResolver
    default_map: Path | None = None
    found: dict[str, Path] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)  # key -> "mod" / "game"
    missing: dict[str, str] = field(default_factory=dict)  # key -> relative path looked for

    @property
    def is_complete(self) -> bool:
        return all(key in self.found for key in REQUIRED)


def parse_default_map(path: Path) -> dict[str, str]:
    """Return key -> quoted value assignments from default.map (comments stripped)."""
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    text = re.sub(r"#.*", "", text)
    return {key: value for key, value in _ASSIGNMENT.findall(text)}


def locate_map_files(provinces_bmp: str | Path, game_dir: str | Path | None = None) -> MapFiles:
    provinces = Path(provinces_bmp).resolve()
    map_dir = provinces.parent
    mod_root = map_dir.parent if map_dir.name.lower() == "map" else None
    game = Path(game_dir).resolve() if game_dir else None
    resolver = FileResolver(mod_root, game)
    result = MapFiles(provinces=provinces, map_dir=map_dir, mod_root=mod_root, resolver=resolver)

    names = dict(DEFAULT_MAP_KEYS)
    found_default = (map_dir / "default.map", "mod") if (map_dir / "default.map").is_file() else resolver.file("map/default.map")
    if found_default:
        result.default_map = found_default[0]
        overrides = parse_default_map(found_default[0])
        names.update({k: v for k, v in overrides.items() if k in DEFAULT_MAP_KEYS})

    candidates = {key: f"map/{name}" for key, name in names.items()}
    candidates.update(FIXED_FILES)

    for key, rel in candidates.items():
        # Map files sit next to the chosen provinces.bmp even if it isn't in a "map" folder.
        local = map_dir / rel.removeprefix("map/") if rel.startswith("map/") else None
        if local is not None and local.exists():
            result.found[key], result.sources[key] = local, "mod"
            continue
        hit = resolver.file(rel)
        if hit:
            result.found[key], result.sources[key] = hit
        else:
            result.missing[key] = rel
    return result


def read_definitions(path: Path) -> dict[tuple[int, int, int], dict]:
    """Parse definition.csv: id;r;g;b;type;coastal;terrain;continent -> {rgb: info}."""
    provinces: dict[tuple[int, int, int], dict] = {}
    with path.open(encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            parts = line.strip().split(";")
            if len(parts) < 8 or not parts[0].lstrip("-").isdigit():
                continue
            pid, r, g, b = (int(p) for p in parts[:4])
            if pid == 0:  # id 0 is a dummy entry
                continue
            provinces[(r, g, b)] = {
                "id": pid,
                "type": parts[4],
                "coastal": parts[5].lower() == "true",
                "terrain": parts[6],
                "continent": int(parts[7]) if parts[7].isdigit() else 0,
            }
    return provinces
