"""Validate a Hearts of Iron IV install folder."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Folders a HoI4 install must contain for the toolbox to use it as a fallback.
EXPECTED_DIRS = (
    "map",
    "history/states",
    "common/countries",
    "common/country_tags",
)

STEAM_GUESSES = (
    r"C:\Program Files (x86)\Steam\steamapps\common\Hearts of Iron IV",
    r"C:\Program Files\Steam\steamapps\common\Hearts of Iron IV",
    "~/.steam/steam/steamapps/common/Hearts of Iron IV",
    "~/Library/Application Support/Steam/steamapps/common/Hearts of Iron IV",
)


@dataclass
class GameDirCheck:
    path: Path
    found: list[str]
    missing: list[str]

    @property
    def ok(self) -> bool:
        return self.path.is_dir() and not self.missing

    @property
    def message(self) -> str:
        if not str(self.path).strip() or not self.path.is_dir():
            return f"The folder does not exist:\n{self.path}"
        if not self.found:
            return (
                "This doesn't look like a Hearts of Iron IV folder: none of the expected folders "
                f"({', '.join(EXPECTED_DIRS)}) were found."
            )
        if self.missing:
            return (
                "This looks like an incomplete Hearts of Iron IV folder. Missing:\n  "
                + "\n  ".join(self.missing)
            )
        return "Hearts of Iron IV folder found."


def check_game_dir(path: str | Path) -> GameDirCheck:
    root = Path(path).expanduser()
    found, missing = [], []
    for rel in EXPECTED_DIRS:
        (found if (root / rel).is_dir() else missing).append(rel)
    return GameDirCheck(root, found, missing)


def guess_game_dir() -> str:
    for guess in STEAM_GUESSES:
        if check_game_dir(guess).ok:
            return str(Path(guess).expanduser())
    return ""
