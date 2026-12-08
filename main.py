"""Entry point: run `python main.py` from the project folder."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from paradox_map_toolbox.app import run  # noqa: E402

if __name__ == "__main__":
    sys.exit(run())
