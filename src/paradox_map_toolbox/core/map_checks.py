"""Whole-map checks run after loading: things HoI4's map loader complains about."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .contiguity import fragment_counts, thin_spots, x_crossings
from .map_data import LoadReport


def check_definition_duplicates(path: Path, report: LoadReport) -> None:
    seen_rgb: dict[tuple[int, int, int], int] = {}
    seen_id: set[int] = set()
    with path.open(encoding="utf-8-sig", errors="replace") as fh:
        for line in fh:
            parts = line.strip().split(";")
            if len(parts) < 4 or not parts[0].isdigit():
                continue
            pid = int(parts[0])
            try:
                rgb = (int(parts[1]), int(parts[2]), int(parts[3]))
            except ValueError:
                report.errors.append(f"definition.csv: province {pid} has an invalid colour.")
                continue
            if pid in seen_id:
                report.errors.append(f"definition.csv: province id {pid} is listed more than once.")
            seen_id.add(pid)
            if pid != 0 and rgb in seen_rgb:
                report.errors.append(f"definition.csv: provinces {seen_rgb[rgb]} and {pid} share the colour {rgb}.")
            seen_rgb.setdefault(rgb, pid)


def check_province_shapes(model, report: LoadReport, max_listed: int = 25) -> None:
    """X-crossings and provinces made of several disconnected pieces."""
    crossings = x_crossings(model.index.inverse)
    if len(crossings):
        sample = ", ".join(f"({x}, {y})" for x, y in crossings[:max_listed].tolist())
        more = f" and {len(crossings) - max_listed} more" if len(crossings) > max_listed else ""
        report.errors.append(f"{len(crossings)} X-crossing(s) (four provinces meeting at one point) at {sample}{more}.")

    frags = fragment_counts(model.index.inverse.astype(np.int64))
    if frags:
        listed = []
        for u, n in sorted(frags.items(), key=lambda kv: -kv[1])[:max_listed]:
            pid = int(model.province_of[u])
            label = f"province {pid}" if pid >= 0 else f"colour {tuple(model.index.colors[u].tolist())}"
            listed.append(f"{label} ({n} pieces)")
        more = f" and {len(frags) - max_listed} more" if len(frags) > max_listed else ""
        report.warnings.append(f"{len(frags)} discontiguous province(s): " + ", ".join(listed) + more + ".")

    spots = thin_spots(model.index.inverse)
    if spots:
        sample = ", ".join(f"({x}, {y})" for x, y in spots[:max_listed])
        more = f" and {len(spots) - max_listed} more" if len(spots) > max_listed else ""
        report.warnings.append(f"{len(spots)} thin spot(s) where a province is narrower than 2 px "
                               f"(1-pixel strips, lone or diagonal pixels) at {sample}{more}.")
