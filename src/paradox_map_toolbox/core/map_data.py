"""States and country colours read from history/states and common/countries."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .map_files import FileResolver
from .pdx_script import Block, block_to_rgb, parse_file


@dataclass
class State:
    id: int
    name: str
    owner: str | None
    provinces: list[int]
    file: Path
    manpower: int = 0
    category: str = ""
    buildings: dict[str, int] = field(default_factory=dict)  # state-level, e.g. industrial_complex
    province_buildings: dict[int, dict[str, int]] = field(default_factory=dict)  # e.g. naval_base
    victory_points: dict[int, float] = field(default_factory=dict)
    source_id: int | None = None  # for states made by Split: the state they were split from
    # Read only (Wrangle nodes can query them); never written back by export.
    cores: list[str] = field(default_factory=list)
    claims: list[str] = field(default_factory=list)
    controller: str | None = None
    resources: dict[str, float] = field(default_factory=dict)
    # Set by "Validate strategic regions" -> Fix: every province of the state goes to this region.
    strategic_region: int | None = field(default=None, compare=False)
    # Set by a split with "Update all References": the options (core.references.ALL_OPTIONS) for
    # adding this split-off state next to its source state in the mod's scripts on export.
    ref_update: list[str] = field(default_factory=list, compare=False)


def _to_int(value, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _read_history(history: Block, state: State) -> None:
    buildings = history.get("buildings")
    if isinstance(buildings, Block):
        for key, value in buildings.items():
            if key.isdigit() and isinstance(value, Block):
                # Block-valued entries (e.g. landmarks with level/allowed) aren't plain levels:
                # export keeps them from the file as they are.
                state.province_buildings[int(key)] = {k: _to_int(v) for k, v in value.items() if isinstance(v, str)}
            elif isinstance(value, str):
                state.buildings[key] = _to_int(value)
    state.cores = [str(v) for v in history.get_all("add_core_of") if isinstance(v, str)]
    state.claims = [str(v) for v in history.get_all("add_claim_by") if isinstance(v, str)]
    controller = history.get("controller")
    state.controller = controller if isinstance(controller, str) else None
    for vp in history.get_all("victory_points"):
        if isinstance(vp, Block):
            nums = vp.values()
            for i in range(0, len(nums) - 1, 2):
                try:
                    state.victory_points[int(nums[i])] = float(nums[i + 1])
                except (TypeError, ValueError):
                    pass


@dataclass
class LoadReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def load_states(resolver: FileResolver, report: LoadReport) -> dict[int, State]:
    states: dict[int, State] = {}
    for path in resolver.directory_files("history/states"):
        try:
            root = parse_file(path)
        except OSError as exc:
            report.errors.append(f"Could not read {path.name}: {exc}")
            continue
        for block in root.get_all("state"):
            if not isinstance(block, Block):
                continue
            try:
                sid = int(block.get("id", ""))
            except ValueError:
                report.errors.append(f"{path.name}: state has no valid id.")
                continue
            history = block.get("history")
            owner = history.get("owner") if isinstance(history, Block) else None  # undated owner only
            prov_block = block.get("provinces")
            provinces = []
            if isinstance(prov_block, Block):
                for v in prov_block.values():
                    if isinstance(v, str) and v.isdigit():
                        provinces.append(int(v))
            if sid in states:
                report.errors.append(f"State id {sid} is defined twice ({states[sid].file.name} and {path.name}).")
            if not provinces:
                report.warnings.append(f"State {sid} ({path.name}) has no provinces.")
            state = State(
                sid, str(block.get("name", f"STATE_{sid}")), owner if isinstance(owner, str) else None, provinces, path,
                manpower=_to_int(block.get("manpower")),
                category=str(block.get("state_category", "")),
            )
            if isinstance(history, Block):
                _read_history(history, state)
            resources = block.get("resources")
            if isinstance(resources, Block):
                for key, value in resources.items():
                    try:
                        state.resources[key] = float(value)
                    except (TypeError, ValueError):
                        pass
            states[sid] = state
    return states


def load_country_colors(resolver: FileResolver, tags: set[str], report: LoadReport) -> dict[str, tuple[int, int, int]]:
    """Colours from common/countries/colors.txt; tags not in there fall back to the colour
    in the country's own file (common/country_tags -> common/countries/<Name>.txt)."""
    colors: dict[str, tuple[int, int, int]] = {}
    hit = resolver.file("common/countries/colors.txt")
    if hit:
        for tag, block in parse_file(hit[0]).items():
            if isinstance(block, Block) and (rgb := block_to_rgb(block.get("color"))):
                colors[tag.upper()] = rgb
    else:
        report.warnings.append("common/countries/colors.txt not found in the mod or the game.")

    missing = {t for t in tags if t not in colors}
    if not missing:
        return colors

    country_files: dict[str, str] = {}
    for path in resolver.directory_files("common/country_tags"):
        for tag, value in parse_file(path).items():
            if isinstance(value, str) and len(tag) == 3:
                country_files[tag.upper()] = value
    for tag in sorted(missing):
        rel = country_files.get(tag)
        if rel is None:
            report.warnings.append(f"Country {tag} has no colour in colors.txt and no entry in common/country_tags.")
            continue
        found = resolver.file(f"common/{rel}")
        if found is None:
            report.warnings.append(f"Country {tag}: common/{rel} not found.")
            continue
        rgb = block_to_rgb(parse_file(found[0]).get("color"))
        if rgb is None:
            report.warnings.append(f"Country {tag}: no colour in common/{rel}.")
            continue
        colors[tag] = rgb
    return colors


# Fallback colours for state categories (used when the game's common/state_category files have
# no colour): grey for empty land, greens for rural, yellow to red for towns and cities.
DEFAULT_CATEGORY_COLORS = {
    "wasteland": (128, 128, 128),
    "enclave": (175, 175, 175),
    "tiny_island": (120, 180, 210),
    "small_island": (80, 150, 210),
    "pastoral": (150, 205, 100),
    "rural": (60, 165, 60),
    "town": (230, 215, 60),
    "large_town": (240, 175, 40),
    "city": (240, 125, 35),
    "large_city": (220, 65, 35),
    "metropolis": (185, 30, 70),
    "megalopolis": (125, 20, 120),
}


def load_category_colors(resolver: FileResolver) -> dict[str, tuple[int, int, int]]:
    """State category -> colour, from common/state_category (mod first), else the defaults."""
    colors = dict(DEFAULT_CATEGORY_COLORS)
    for path in resolver.directory_files("common/state_category"):
        try:
            root = parse_file(path)
        except OSError:
            continue
        for _, cats in root.items():
            if not isinstance(cats, Block):
                continue
            for name, body in cats.items():
                if isinstance(body, Block) and (rgb := block_to_rgb(body.get("color"))):
                    colors[name] = rgb
                elif isinstance(body, Block) and name not in colors:
                    colors[name] = (200, 200, 200)
    return colors
