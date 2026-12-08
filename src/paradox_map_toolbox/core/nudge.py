"""Nudge Fixer: checks for things HoI4 expects in the nudger files (map/buildings.txt etc.)
that the in-game nudger won't fix by itself, each with an automatic fix.

Every check is a NudgeCheck in CHECKS. A check looks at the current map (plus lines earlier
fixes added) and returns a NudgeReport; its fix is a set of lines to add to map files, which
export appends (with province IDs renumbered like everything else)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Callable

import numpy as np


@dataclass
class NudgeReport:
    summary: str
    html: str
    count: int = 0                                          # problems found
    add_lines: dict[str, list[str]] = field(default_factory=dict)  # map file (e.g. map/buildings.txt) -> new lines
    fix_text: str = ""                                      # what pressing Fix does ("" = nothing to fix)


@dataclass
class NudgeCheck:
    key: str
    title: str
    description: str
    run: Callable[["NudgeContext"], NudgeReport]


@dataclass
class NudgeContext:
    model: object
    files: object
    added: dict[str, list[str]]  # lines earlier fixes added (not exported yet); "replace:<file>" -> [new text]
    orig: object = None          # the map as loaded (OOB files refer to its province IDs)

    def file_lines(self, rel: str) -> list[str]:
        """The lines of a map file as export will write them: the mod/game file, plus added lines."""
        lines: list[str] = []
        key = Path(rel).stem
        path = None
        found = getattr(self.files, "found", {}) or {}
        if key in found and Path(found[key]).is_file():
            path = Path(found[key])
        else:
            hit = self.files.resolver.file(rel) if self.files is not None else None
            path = hit[0] if hit else None
        if path is not None:
            raw = path.read_bytes()
            for enc in ("utf-8-sig", "cp1252", "latin-1"):
                try:
                    lines = raw.decode(enc).splitlines()
                    break
                except UnicodeDecodeError:
                    continue
        return lines + list(self.added.get(rel, []))


def _ids(values, limit: int = 300) -> str:
    values = list(values)
    more = f" ... and {len(values) - limit} more" if len(values) > limit else ""
    return ", ".join(map(str, values[:limit])) + more


# ---- Coastal provinces without a naval base -----------------------------------------------------

def _heightmap(files):
    """Heightmap grey values (or None), cached on files."""
    cache = getattr(files, "_heightmap", False)
    if cache is not False:
        return cache
    hm = None
    try:
        path = (getattr(files, "found", {}) or {}).get("heightmap")
        if path:
            from PIL import Image
            hm = np.asarray(Image.open(path).convert("L"))
    except Exception:  # noqa: BLE001 - heights are only cosmetic here
        hm = None
    try:
        files._heightmap = hm
    except AttributeError:
        pass
    return hm


def _sea_contacts(model, diagonal: bool = False):
    """Per land/sea pixel pair along the coast: (land colour index, sea colour index, land row, land col,
    direction to the sea as (dx, dy) in pixels). 4-neighbours (or only the diagonal ones),
    wrapping round left/right."""
    inv = model.index.inverse
    h, w = inv.shape
    sea = np.array([(model.definitions.get(tuple(c)) or {}).get("type") == "sea" for c in model.index.colors.tolist()])
    out = []
    dirs = ((1, 1), (1, -1), (-1, 1), (-1, -1)) if diagonal else ((0, 1), (0, -1), (1, 0), (-1, 0))
    for dy, dx in dirs:
        nb = np.roll(inv, shift=(-dy, -dx), axis=(0, 1))
        ok = np.ones((h, w), dtype=bool)
        if dy == 1:
            ok[-1, :] = False
        if dy == -1:
            ok[0, :] = False
        m = ok & ~sea[inv] & sea[nb]
        ys, xs = np.nonzero(m)
        out.append((inv[ys, xs], nb[ys, xs], ys, xs, np.full(len(ys), dx), np.full(len(ys), dy)))
    cat = [np.concatenate(c) for c in zip(*out)]
    return cat, sea


def ports_on_map(ctx: NudgeContext) -> tuple[set[int], list[tuple[str, list[int]]], int]:
    """Provinces with a naval base in buildings.txt (as export will write it), by where the
    base stands on the map; plus bases on an ambiguous pixel edge and unreadable lines."""
    model = ctx.model
    h, w = model.index.inverse.shape
    pid = model.province_of
    has_port: set[int] = set()
    ambiguous: list[tuple[str, list[int]]] = []
    bad_lines = 0
    for line in ctx.file_lines("map/buildings.txt"):
        parts = line.split(";")
        if len(parts) < 7 or parts[1].strip() != "naval_base":
            continue
        try:
            x, z = float(parts[2]), float(parts[4])
        except ValueError:
            bad_lines += 1
            continue
        # Which pixel a position falls in is ambiguous on a pixel edge (e.g. z = 1061.00): only
        # count the port if every pixel it could be in is the same province, so a port the game
        # puts in the neighbour doesn't hide a missing one here.
        cols = {int(np.floor(x)), int(np.ceil(x)) - 1}
        rows = {int(np.floor(h - z)), int(np.ceil(h - z)) - 1}
        owners = {int(pid[model.index.inverse[min(max(r, 0), h - 1), c % w]]) for r in rows for c in cols}
        if len(owners) == 1:
            has_port |= owners
        else:
            ambiguous.append((line.strip(), sorted(owners)))
    return has_port, ambiguous, bad_lines


def check_ports(ctx: NudgeContext) -> NudgeReport:
    model, files = ctx.model, ctx.files
    rel = "map/buildings.txt"
    h, w = model.index.inverse.shape
    defs_by_color = model.definitions
    pid = model.province_of
    has_port, ambiguous, bad_lines = ports_on_map(ctx)
    (land_u, sea_u, ys, xs, dxs, dys), sea = _sea_contacts(model)
    touches = set(int(pid[u]) for u in np.unique(land_u).tolist())
    flagged = {info["id"] for info in defs_by_color.values() if info["type"] == "land" and info.get("coastal")}
    need = sorted((touches | flagged) - has_port)
    # Marked coastal but only touching the sea at a corner: HoI4 may still count it as coastal,
    # so give it a port at that corner too.
    corner = [p for p in need if p not in touches]
    if corner:
        (l2, s2, y2, x2, dx2, dy2), _ = _sea_contacts(model, diagonal=True)
        want = np.isin(pid[l2], corner)
        if want.any():
            land_u, sea_u = np.concatenate([land_u, l2[want]]), np.concatenate([sea_u, s2[want]])
            ys, xs = np.concatenate([ys, y2[want]]), np.concatenate([xs, x2[want]])
            dxs, dys = np.concatenate([dxs, dx2[want]]), np.concatenate([dys, dy2[want]])
            touches |= set(int(pid[u]) for u in np.unique(l2[want]).tolist())
    no_sea = sorted(p for p in need if p not in touches)       # flagged coastal but no sea next to it
    placeable = [p for p in need if p in touches]
    state_of_pid = {int(pid[u]): int(model.state_of[u]) for u in range(len(pid)) if pid[u] >= 0}
    no_state = [p for p in placeable if state_of_pid.get(p, -1) < 0]
    placeable = [p for p in placeable if state_of_pid.get(p, -1) >= 0]
    hm = _heightmap(files)
    lines = []
    order = np.argsort(land_u, kind="stable")
    land_sorted = land_u[order]
    u_of_pid = {int(pid[u]): u for u in range(len(pid)) if pid[u] >= 0}
    for p in placeable:
        u = u_of_pid[p]
        lo, hi = np.searchsorted(land_sorted, u), np.searchsorted(land_sorted, u, side="right")
        idx = order[lo:hi]
        seas, counts = np.unique(sea_u[idx], return_counts=True)
        s = int(seas[np.argmax(counts)])  # the sea it shares the longest coast with
        idx = idx[sea_u[idx] == s]
        py, px = ys[idx].astype(float), xs[idx].astype(float)
        k = int(np.argmin((py - py.mean()) ** 2 + (px - px.mean()) ** 2))  # middle of that coast
        row, col = int(py[k]), int(px[k])
        ddx, ddy = float(dxs[idx].mean()), float(dys[idx].mean())  # facing the sea
        rot = math.atan2(ddx, -ddy) % (2 * math.pi)
        y = float(hm[row, col]) / 10.0 if hm is not None and hm.shape == (h, w) else 10.0
        x_, z_ = col + 0.5, h - row - 0.5
        lines.append(f"{state_of_pid[p]};naval_base;{x_:.2f};{y:.2f};{z_:.2f};{rot:.2f};{int(pid[s])}")
    parts = []
    if placeable:
        parts.append(f"<h3>{len(placeable)} coastal province(s) have no naval base position</h3>"
                     f"<p>{_ids(placeable)}</p><p>HoI4 logs <i>Province N is setup as coastal but has no port "
                     "building in the nudger. This will likely crash the game.</i> Fix adds a naval_base line to "
                     "map/buildings.txt for each: on the middle of its longest coast, facing the sea, with that "
                     "sea province as the port's sea province. Fine-tune them in the nudger if you like.</p>")
    if no_sea:
        parts.append(f"<h3>{len(no_sea)} province(s) are marked coastal but don't touch the sea</h3>"
                     f"<p>{_ids(no_sea)}</p><p>No port can go there: fix their coastal flag with "
                     "Validate coastal flags instead.</p>")
    if no_state:
        parts.append(f"<h3>{len(no_state)} coastal province(s) aren't in any state</h3><p>{_ids(no_state)}</p>"
                     "<p>A building line needs a state, so these are skipped.</p>")
    if ambiguous:
        parts.append(f"<p>{len(ambiguous)} existing naval base(s) sit exactly on a pixel edge between provinces, "
                     "so which province the game gives them to isn't certain; those provinces are treated as "
                     "having no port yet: " + escape("; ".join(f"{l} ({'/'.join(map(str, o))})" for l, o in ambiguous[:20]))
                     + "</p>")
    if bad_lines:
        parts.append(f"<p>{bad_lines} naval_base line(s) in buildings.txt couldn't be read.</p>")
    n = len(placeable) + len(no_sea) + len(no_state)
    return NudgeReport(
        f"{len(placeable)} coastal province(s) without a naval base position." if n
        else "Every coastal province has a naval base position.",
        "".join(parts),
        n, {rel: lines} if lines else {}, f"Add {len(lines)} naval base position(s)" if lines else "")


# ---- Lines HoI4 can't read in buildings.txt --------------------------------------------------------

def check_building_lines(ctx: NudgeContext) -> NudgeReport:
    rel = "map/buildings.txt"
    src = ctx.file_lines(rel)
    n_added = len(ctx.added.get(rel, []))
    n_src = len(src) - n_added
    bad = []
    for i, line in enumerate(src):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        fields = stripped.split(";") if stripped else []
        problem = ""
        if not stripped:
            if i < n_src - 1 or n_added:  # a blank line before other lines
                problem = "blank line"
        elif len(fields) != 7:
            problem = f"{len(fields)} fields instead of 7"
        else:
            try:
                int(fields[0]), float(fields[2]), float(fields[3]), float(fields[4]), float(fields[5]), int(fields[6])
            except ValueError:
                problem = "a number that isn't a number"
        if problem:
            where = f"line {i + 1}" if i < n_src else f"added line {i - n_src + 1}"
            bad.append(f"<li>{where}: {problem}: <code>{escape(stripped[:120])}</code></li>")
    if not bad:
        return NudgeReport("Every line of buildings.txt has the 7 fields HoI4 expects.", "", 0)
    html = (f"<h3>{len(bad)} line(s) HoI4 will reject with \"invalid arguments count\"</h3><ul>"
            + "".join(bad[:300]) + "</ul><p>Export leaves these lines out (and says so), since the game can't "
            "read them anyway.</p>")
    return NudgeReport(f"{len(bad)} line(s) in buildings.txt HoI4 can't read.", html, len(bad))


CHECKS: list[NudgeCheck] = [
    NudgeCheck("ports", "Coastal provinces without a port",
               "\"Province N is setup as coastal but has no port building in the nudger.\" Adds the missing "
               "naval base positions to map/buildings.txt.", check_ports),
    NudgeCheck("building_lines", "Unreadable lines in buildings.txt",
               "\"map/buildings.txt error at line N: invalid arguments count.\" Lists lines without the 7 fields "
               "state;building;x;y;z;rotation;sea province (export leaves them out).", check_building_lines),
]


def remap_added_line(rel: str, line: str, rid) -> str:
    """Province IDs in lines a fix added, renumbered like the rest of the export."""
    if rel == "map/buildings.txt":
        parts = line.split(";")
        if len(parts) >= 7 and parts[6].strip().isdigit():
            parts[6] = str(rid(int(parts[6])))
            return ";".join(parts)
    return line


def report_title(check: NudgeCheck, report: NudgeReport) -> str:
    return f"<h2>{escape(check.title)}</h2><p><b>{escape(report.summary)}</b></p>"


from .oob import check_oob  # noqa: E402 - oob builds on this module

CHECKS.append(NudgeCheck(
    "oob", "Validate OOB",
    "Fleets, task forces and divisions in history/units whose province doesn't exist, isn't theirs or has "
    "no naval base: these crash the game while loading. Fix moves them to the nearest valid province.",
    check_oob))
