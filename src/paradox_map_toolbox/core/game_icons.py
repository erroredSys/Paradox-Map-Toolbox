"""Icons from the game (DDS) converted to PNG for the Tools tab's info boxes.

The PNGs live in paradox_map_toolbox/assets/icons and are made once from a Hearts of Iron IV
install with:

    python -m paradox_map_toolbox.core.game_icons "C:/.../Hearts of Iron IV"

Only reads the game folder; nothing is written there.
"""
from __future__ import annotations

import sys
from pathlib import Path

ICON_DIR = Path(__file__).resolve().parent.parent / "assets" / "icons"

# png name -> (file in the game folder, frame count of the strip, frame to take (1-based))
SINGLE = {
    "supply_hub": ("gfx/texticons/supply_hub_texticon.dds", 1, 1),
    "naval_supply_hub": ("gfx/texticons/naval_supply_hub_texticon.dds", 1, 1),
    "railway": ("gfx/texticons/railways_texticon.dds", 1, 1),
    "victory_point": ("gfx/texticons/victory_point_texticon.dds", 1, 1),
    "infrastructure": ("gfx/texticons/infrastructure_texticon.dds", 1, 1),
    "manpower": ("gfx/texticons/manpower_texticon.dds", 1, 1),
    "civ_factory": ("gfx/texticons/civ_factory.dds", 1, 1),
    "mil_factory": ("gfx/texticons/mil_factory.dds", 1, 1),
    "state": ("gfx/texticons/state.dds", 1, 1),
    "fort": ("gfx/interface/buildings/building_fort_icon.dds", 1, 1),
    "supply_hub_map": ("gfx/interface/mapicons/supply/supply_hub_icon_strip.dds", 5, 1),
}
BUILDING_STRIP = "gfx/interface/buildings/building_icon_strip.dds"
BUILDING_FRAMES = 31

# Vanilla icon_frame of each building (common/buildings/00_buildings.txt), used when a mod's
# building files can't be read.
VANILLA_FRAMES = {
    "infrastructure": 3, "arms_factory": 2, "industrial_complex": 1, "air_base": 5, "supply_node": 15,
    "rail_way": 16, "naval_facility": 18, "naval_base": 6, "bunker": 7, "coastal_bunker": 8,
    "stronghold_network": 23, "dockyard": 4, "anti_air_building": 9, "synthetic_refinery": 10, "fuel_silo": 14,
    "radar_station": 11, "mega_gun_emplacement": 24, "rocket_site": 12, "naval_supply_hub": 28,
    "naval_headquarters": 29, "nuclear_reactor": 13, "nuclear_reactor_heavy_water": 13,
    "commercial_nuclear_reactor": 27, "nuclear_facility": 20, "air_facility": 17, "land_facility": 19,
    "dam": 26, "dam_mountain": 26, "cataract_dam_mountain": 26, "canal_kiel": 25, "canal_panama": 1,
    "energy_infrastructure": 30, "industrial_infrastructure": 31,
}


def _frame(img, frames: int, frame: int):
    w = img.width // frames
    return img.crop(((frame - 1) * w, 0, frame * w, img.height))


def convert_icons(game_dir: Path, out_dir: Path = ICON_DIR) -> list[Path]:
    """Read the game's DDS icons and write PNGs to out_dir. Returns the files written."""
    from PIL import Image
    game_dir, out_dir = Path(game_dir), Path(out_dir)
    if out_dir.resolve().is_relative_to(game_dir.resolve()):
        raise ValueError("Won't write icons inside the game folder.")
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, (rel, frames, frame) in SINGLE.items():
        src = game_dir / rel
        if not src.is_file():
            continue
        img = _frame(Image.open(src).convert("RGBA"), frames, frame)
        dst = out_dir / f"{name}.png"
        img.save(dst)
        written.append(dst)
    strip = game_dir / BUILDING_STRIP
    if strip.is_file():
        img = Image.open(strip).convert("RGBA")
        frames = max(1, round(img.width / img.height)) if img.width % BUILDING_FRAMES else BUILDING_FRAMES
        for i in range(1, frames + 1):
            dst = out_dir / f"building_{i:02d}.png"
            _frame(img, frames, i).save(dst)
            written.append(dst)
    return written


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    out = convert_icons(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else ICON_DIR)
    print(f"Wrote {len(out)} icons to {out[0].parent if out else ICON_DIR}")
