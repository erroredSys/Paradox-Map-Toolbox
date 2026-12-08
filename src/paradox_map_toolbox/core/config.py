"""User settings stored as config.json in the program folder (portable install).

The file is plain JSON, so it can be edited by hand while the program is closed.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

APP_NAME = "ParadoxMapToolbox"


def program_dir() -> Path:
    """Folder the program runs from: next to the .exe when frozen, else the project root (where main.py is)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[3]


def config_path() -> Path:
    return program_dir() / "config.json"


def _legacy_config_path() -> Path:
    """Where earlier versions saved the config (per-user folder)."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / APP_NAME / "config.json"


@dataclass
class Config:
    game_dir: str = ""
    last_map_dir: str = ""
    last_project_dir: str = ""
    last_export_dir: str = ""
    skip_game_install: bool = False  # "Continue without game install" on the start-up popup
    last_generate_dir: str = ""      # Generate tab: last export folder

    @classmethod
    def load(cls) -> "Config":
        path = config_path()
        if not path.is_file():
            legacy = _legacy_config_path()
            if not legacy.is_file():
                return cls()
            path = legacy  # migrate: next save() writes it to the program folder
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return cls()
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        config = cls(**known)
        if path != config_path():
            config.save()  # migrated from the old per-user location
        return config

    def save(self) -> None:
        path = config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
