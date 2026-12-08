"""Write a generated map to a folder laid out like a mod (map/, history/, common/, localisation/)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..export import write_bmp24
from .fields import heightmap_bytes
from ..railways import TERRAIN_COST, RailRouter, generate_network
from .political import Political
from .settings import GeneratorSettings

# Files a playable HoI4 map also needs that the generator doesn't make yet (shown after export).
NOT_GENERATED = (
    "map/terrain.bmp, map/trees.bmp, map/rivers.bmp, map/world_normal.bmp, map/cities.bmp",
    "map/terrain/colormap_rgb_cityemissivemask_a.dds and the water colour maps",
    "map/adjacencies.csv, map/buildings.txt",
    "map/airports.txt, map/rocketsites.txt, map/unitstacks.txt, map/weatherpositions.txt, map/default.map",
)


@dataclass
class WriteResult:
    written: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def write_bmp8_grey(path: Path, data: np.ndarray) -> None:
    """8-bit greyscale BMP with a palette (what HoI4 expects for heightmap.bmp)."""
    h, w = data.shape
    row = (w + 3) & ~3
    pixels = np.zeros((h, row), dtype=np.uint8)
    pixels[:, :w] = data[::-1]
    palette = np.repeat(np.arange(256, dtype=np.uint8), 4).reshape(256, 4)
    palette[:, 3] = 0
    offset = 54 + 1024
    size = offset + pixels.size
    header = b"BM" + size.to_bytes(4, "little") + b"\0\0\0\0" + offset.to_bytes(4, "little")
    info = (
        (40).to_bytes(4, "little") + w.to_bytes(4, "little") + h.to_bytes(4, "little", signed=True)
        + (1).to_bytes(2, "little") + (8).to_bytes(2, "little") + b"\0" * 4
        + pixels.size.to_bytes(4, "little") + (2835).to_bytes(4, "little") * 2
        + (256).to_bytes(4, "little") + (256).to_bytes(4, "little")
    )
    path.write_bytes(header + info + palette.tobytes() + pixels.tobytes())


def _safe(name: str) -> str:
    return "".join(c for c in name if c.isalnum() or c in " -_").strip() or "unnamed"


def _num(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".") if v != int(v) else f"{int(v)}.0"


def state_text(st) -> str:
    lines = ["state = {", f"\tid = {st.id}", f'\tname = "STATE_{st.id}"', f"\tmanpower = {st.manpower}",
             f"\tstate_category = {st.category}", "", "\thistory = {"]
    if st.owner:
        lines += [f"\t\towner = {st.owner}", f"\t\tadd_core_of = {st.owner}"]
    for pid, vp in st.victory_points.items():
        lines.append(f"\t\tvictory_points = {{ {pid} {vp} }}")
    lines += ["\t\tbuildings = {", "\t\t\tinfrastructure = 1", "\t\t}", "\t}", "",
              "\tprovinces = {", "\t\t" + " ".join(map(str, st.provinces)), "\t}", "}", ""]
    return "\n".join(lines)


def region_text(r) -> str:
    lines = ["strategic_region = {", f"\tid = {r.id}", f'\tname = "STRATEGICREGION_{r.id}"',
             "\tprovinces = {", "\t\t" + " ".join(map(str, r.provinces)), "\t}"]
    if r.is_sea:
        lines.append("\tnaval_terrain = water_deep_ocean")
    lines.append("\tweather = {")
    for p in r.weather:
        lines += ["\t\tperiod = {", f"\t\t\tbetween = {{ {p['between']} }}",
                  f"\t\t\ttemperature = {{ {_num(p['temperature'][0])} {_num(p['temperature'][1])} }}"]
        for key in ("no_phenomenon", "rain_light", "rain_heavy", "snow", "blizzard", "arctic_water", "mud",
                    "sandstorm", "min_snow_level"):
            lines.append(f"\t\t\t{key} = {_num(float(p[key]))}")
        lines.append("\t\t}")
    lines += ["\t}", "}", ""]
    return "\n".join(lines)


def network_for(pol: Political, wrap_x: bool):
    """Supply node on each state's main province (its victory point, else its biggest province),
    railways joining them; level 3 between country capitals."""
    by_id = {p.id: p for p in pol.provinces}
    adj = {(int(a) + 1, int(b) + 1) for a, b in pol.adjacency.tolist()}  # indices -> IDs
    router = RailRouter(adj, {p.id: (p.cx, p.cy) for p in pol.provinces},
                        {p.id for p in pol.provinces if p.kind == "land"},
                        {p.id: TERRAIN_COST.get(p.terrain, 1.0) for p in pol.provinces},
                        pol.labels.shape[1] if wrap_x else None)

    def main(st) -> int:
        if st.victory_points:
            return max(st.victory_points, key=lambda p: (st.victory_points[p], -p))
        return max(st.provinces, key=lambda p: (by_id[p].pixels, -p))

    mains = {st.id: main(st) for st in pol.states}
    capitals = {mains[c.capital] for c in pol.countries if c.capital in mains}
    return generate_network(router, [(st.provinces, mains[st.id]) for st in pol.states], capitals)


def write_generated(out: str | Path, s: GeneratorSettings, f: dict, pol: Political, report=None) -> WriteResult:
    """f: full-size fields (needs height). Writes only the parts switched on in s.export."""
    report = report or (lambda text, frac: None)
    out = Path(out)
    e = s.export
    res = WriteResult()

    def write(rel: str, text: str | None = None, writer=None, bom: bool = False) -> None:
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if writer is not None:
            writer(path)
        else:
            path.write_text(text, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
        res.written.append(rel)

    if e.map_files:
        report("Writing provinces.bmp", 0.1)
        write("map/provinces.bmp", writer=lambda p: write_bmp24(p, pol.rgb))
        report("Writing heightmap.bmp", 0.25)
        height = f["height"]
        if height.shape != pol.labels.shape:
            res.warnings.append("heightmap.bmp skipped: the heightmap is not full size.")
        else:
            write("map/heightmap.bmp", writer=lambda p: write_bmp8_grey(p, heightmap_bytes(height)))
        report("Writing definition.csv", 0.4)
        rows = ["0;0;0;0;land;false;unknown;0"]
        for p in pol.provinces:
            kind = {"land": "land", "sea": "sea", "lake": "lake"}[p.kind]
            r, g, b = p.color
            rows.append(f"{p.id};{r};{g};{b};{kind};{'true' if p.coastal else 'false'};{p.terrain};{p.continent}")
        write("map/definition.csv", "\n".join(rows) + "\n")
        n_cont = max((p.continent for p in pol.provinces), default=0)
        write("map/continent.txt", "continents = {\n" + "".join(f"\tgenerated_continent_{i}\n" for i in range(1, n_cont + 1)) + "}\n")

    if e.states and pol.states:
        report("Writing states", 0.55)
        for st in pol.states:
            write(f"history/states/{st.id}-STATE_{st.id}.txt", state_text(st))
    elif e.states:
        res.warnings.append("No states yet: run Quick generate first.")

    if e.countries and pol.countries:
        report("Writing countries", 0.7)
        tags = ["# Made by Paradox Map Toolbox"] + [f'{c.tag} = "countries/{_safe(c.name)}.txt"' for c in pol.countries]
        write("common/country_tags/50_generated_countries.txt", "\n".join(tags) + "\n")
        for c in pol.countries:
            r, g, b = c.color
            write(f"common/countries/{_safe(c.name)}.txt",
                  f"graphical_culture = western_european_gfx\ngraphical_culture_2d = western_european_2d\n\n"
                  f"color = {{ {r} {g} {b} }}\n")
            write(f"history/countries/{c.tag} - {_safe(c.name)}.txt",
                  f"capital = {c.capital}\n\nset_research_slots = 3\nset_stability = 0.6\nset_war_support = 0.5\n\n"
                  f"set_politics = {{\n\truling_party = neutrality\n\tlast_election = \"1932.1.1\"\n\t"
                  f"election_frequency = 48\n\telections_allowed = no\n}}\n")
    elif e.countries:
        res.warnings.append("No countries yet: run Quick generate first.")

    if e.strategic_regions and pol.regions:
        report("Writing strategic regions", 0.82)
        for r in pol.regions:
            write(f"map/strategicregions/{r.id}-STRATEGICREGION_{r.id}.txt", region_text(r))
    elif e.strategic_regions:
        res.warnings.append("No strategic regions yet: run Quick generate first.")

    if e.railways and pol.states:
        report("Writing supply nodes and railways", 0.86)
        net = network_for(pol, s.height.wrap_x)
        write("map/supply_nodes.txt", net.supply_text())
        write("map/railways.txt", net.railways_text())
        res.warnings.extend(net.notes)
    elif e.railways:
        res.warnings.append("No supply nodes or railways: they need states (run Quick generate first).")

    if e.localisation:
        report("Writing localisation", 0.9)
        lines = ["l_english:"]
        for st in pol.states:
            lines.append(f' STATE_{st.id}:0 "{st.name}"')
            for pid, name in st.city_names.items():
                lines.append(f' VICTORY_POINTS_{pid}:0 "{name}"')
        for c in pol.countries:
            lines += [f' {c.tag}:0 "{c.name}"', f' {c.tag}_DEF:0 "{c.name}"', f' {c.tag}_ADJ:0 "{c.name}n"']
        for r in pol.regions:
            lines.append(f' STRATEGICREGION_{r.id}:0 "{r.name}"')
        n_cont = max((p.continent for p in pol.provinces), default=0)
        for i in range(1, n_cont + 1):
            lines.append(f' generated_continent_{i}:0 "Continent {i}"')
        write("localisation/english/generated_map_l_english.yml", "\n".join(lines) + "\n", bom=True)

    s.save(out / "generator_settings.json")
    res.written.append("generator_settings.json")
    report("Export done", 1.0)
    return res
