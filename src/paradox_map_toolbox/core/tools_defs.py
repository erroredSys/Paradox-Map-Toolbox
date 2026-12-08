"""Game definitions the Tools tab needs: buildings, country tags, state categories, adjacency
rules, victory point names and terrain types. Read from the mod first, then the game, and
cached on the MapFiles object."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .game_icons import VANILLA_FRAMES
from .pdx_script import Block, parse_file


@dataclass
class BuildingDef:
    name: str
    provincial: bool          # level per province (naval base, bunker...) instead of per state
    max_level: int            # state_max / province_max (0 = unknown)
    coastal_only: bool = False
    shares_slots: bool = False
    icon_frame: int = 0       # frame of the game's building icon strip (1-based, 0 = none)


# Used when common/buildings can't be read.
FALLBACK_BUILDINGS = [
    BuildingDef("infrastructure", False, 5), BuildingDef("arms_factory", False, 20, shares_slots=True),
    BuildingDef("industrial_complex", False, 20, shares_slots=True), BuildingDef("air_base", False, 10),
    BuildingDef("dockyard", False, 20, True, True), BuildingDef("anti_air_building", False, 5),
    BuildingDef("synthetic_refinery", False, 3, shares_slots=True), BuildingDef("fuel_silo", False, 0, shares_slots=True),
    BuildingDef("radar_station", False, 6), BuildingDef("rocket_site", False, 0),
    BuildingDef("naval_base", True, 10, True), BuildingDef("bunker", True, 10),
    BuildingDef("coastal_bunker", True, 10, True), BuildingDef("supply_node", True, 1), BuildingDef("rail_way", True, 5),
]


def _cache(files) -> dict:
    store = getattr(files, "_tools_defs2", None)
    if store is None:
        store = {}
        try:
            files._tools_defs2 = store
        except AttributeError:
            pass
    return store


def building_defs(files) -> list[BuildingDef]:
    store = _cache(files)
    if "buildings" in store:
        return store["buildings"]
    out: dict[str, BuildingDef] = {}
    try:
        paths = files.resolver.directory_files("common/buildings") if files is not None else []
    except Exception:  # noqa: BLE001
        paths = []
    for path in paths:
        try:
            root = parse_file(path)
        except Exception:  # noqa: BLE001
            continue
        block = root.get("buildings")
        if not isinstance(block, Block):
            continue
        for name, body in block.items():
            if not isinstance(body, Block):
                continue
            cap = body.get("level_cap")
            state_max = province_max = 0
            shares = False
            if isinstance(cap, Block):
                try:
                    state_max = int(float(cap.get("state_max", 0) or 0))
                    province_max = int(float(cap.get("province_max", 0) or 0))
                except (TypeError, ValueError):
                    pass
                shares = str(cap.get("shares_slots", "")) == "yes"
            # Dynamic / special buildings (landmarks) are left out: they aren't placed by hand.
            if str(body.get("special_icon", "")) or name.startswith("landmark"):
                continue
            provincial = province_max > 0
            try:
                frame = int(float(body.get("icon_frame", 0) or 0))
            except (TypeError, ValueError):
                frame = 0
            out[name] = BuildingDef(name, provincial, province_max if provincial else state_max,
                                    str(body.get("only_costal", body.get("only_coastal", ""))) == "yes", shares,
                                    frame or VANILLA_FRAMES.get(name, 0))
    result = list(out.values()) or [BuildingDef(d.name, d.provincial, d.max_level, d.coastal_only, d.shares_slots,
                                                VANILLA_FRAMES.get(d.name, 0)) for d in FALLBACK_BUILDINGS]
    store["buildings"] = result
    return result


def country_tags(files) -> list[str]:
    store = _cache(files)
    if "tags" not in store:
        tags = set()
        try:
            for path in files.resolver.directory_files("common/country_tags"):
                for tag, value in parse_file(path).items():
                    if isinstance(value, str) and len(tag) == 3 and tag.isalnum():
                        tags.add(tag.upper())
        except Exception:  # noqa: BLE001
            pass
        store["tags"] = sorted(tags)
    return store["tags"]


def state_categories(files, colors: dict) -> list[str]:
    """State categories in common/state_category (else the ones in the colour table)."""
    store = _cache(files)
    if "cats" not in store:
        names = []
        slots: dict[str, int] = {}
        try:
            for path in files.resolver.directory_files("common/state_category"):
                root = parse_file(path)
                for _, cats in root.items():
                    if isinstance(cats, Block):
                        for n, b in cats.items():
                            if isinstance(b, Block):
                                names.append(n)
                                try:
                                    slots[n] = int(float(b.get("local_building_slots", 0) or 0))
                                except (TypeError, ValueError):
                                    pass
        except Exception:  # noqa: BLE001
            pass
        order = list(colors)
        names = sorted(set(names) or set(order), key=lambda n: (order.index(n) if n in order else 99, n))
        store["cats"] = names
        store["cat_slots"] = slots
    return store["cats"]


def category_slots(files, colors: dict) -> dict[str, int]:
    """local_building_slots of each state category."""
    state_categories(files, colors)
    return _cache(files).get("cat_slots", {})


@dataclass
class AdjacencyRule:
    name: str
    required_provinces: list[int] = field(default_factory=list)
    icon: int | None = None
    file: str = ""


def adjacency_rules(files) -> dict[str, AdjacencyRule]:
    store = _cache(files)
    if "rules" in store:
        return store["rules"]
    rules: dict[str, AdjacencyRule] = {}
    path = None
    found = getattr(files, "found", {}) or {}
    if "adjacency_rules" in found:
        path = found["adjacency_rules"]
    elif files is not None:
        hit = files.resolver.file("map/adjacency_rules.txt")
        path = hit[0] if hit else None
    if path is not None:
        try:
            root = parse_file(path)
            for b in root.get_all("adjacency_rule"):
                if not isinstance(b, Block):
                    continue
                name = str(b.get("name", "")).strip('"')
                req = b.get("required_provinces")
                provs = [int(v) for v in req.values() if str(v).isdigit()] if isinstance(req, Block) else []
                icon = b.get("icon")
                rules[name] = AdjacencyRule(name, provs, int(icon) if isinstance(icon, str) and icon.isdigit() else None,
                                            str(path))
        except Exception:  # noqa: BLE001
            pass
    store["rules"] = rules
    return rules


_LOC_LINE = re.compile(r'^\s*VICTORY_POINTS_(\d+)\s*:\s*\d*\s*"(.*)"')


def vp_names(files) -> dict[int, str]:
    """VICTORY_POINTS_<province> names from the English localisation (mod first)."""
    return _loc_names(files, "vp", "*victory*l_english.yml", _LOC_LINE)


_STATE_LINE = re.compile(r'^\s*(STATE_\d+)\s*:\s*\d*\s*"(.*)"')


def state_names(files) -> dict[str, str]:
    """STATE_<id> -> English name from the localisation (mod first)."""
    return _loc_names(files, "states", "*state_names*l_english.yml", _STATE_LINE, as_int=False)


def _loc_names(files, key: str, pattern: str, line_re, as_int: bool = True) -> dict:
    store = _cache(files)
    if key in store:
        return store[key]
    names: dict = {}
    try:
        roots = list(reversed(files.resolver.roots()))  # game first, mod overrides
    except Exception:  # noqa: BLE001
        roots = []
    for _source, root in roots:
        folder = root / "localisation" / "english"
        if not folder.is_dir():
            folder = root / "localisation"
            if not folder.is_dir():
                continue
        for path in sorted(folder.rglob(pattern)):
            try:
                text = path.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                continue
            for line in text.splitlines():
                m = line_re.match(line)
                if m:
                    names[int(m.group(1)) if as_int else m.group(1)] = m.group(2)
    store[key] = names
    return names


def gameplay_types(files, definitions: dict) -> list[str]:
    """Gameplay terrain types: common/terrain categories, plus those used in definition.csv."""
    from .terrain import GAMEPLAY_COLORS, read_terrain_defs
    store = _cache(files)
    if "gameplay" not in store:
        try:
            cats, _ = read_terrain_defs(files.resolver if files is not None else None)
        except Exception:  # noqa: BLE001
            cats = {}
        names = set(cats) | {k for k in GAMEPLAY_COLORS if k != "unknown"}
        store["gameplay"] = sorted(names)
    used = {(i.get("terrain") or "").lower() for i in definitions.values()}
    return sorted(set(store["gameplay"]) | (used - {""}))
