"""Validate OOB (history/units): fleets need a naval base province the country owns, with a
naval base in buildings.txt; task forces need a sea province or such a base; divisions need a
land province. Bad ones crash the game while loading. The fix moves them to the nearest valid
province of the same country."""
from __future__ import annotations

import re
from html import escape
from pathlib import Path

import numpy as np

from .nudge import NudgeContext, NudgeReport, ports_on_map
from .pdx_script import Block, parse

KEY_RE = re.compile(r"\b(location|naval_base|base)(\s*=\s*)(\d+)")
OOB_KEYS = ("oob", "set_oob", "set_naval_oob", "naval_oob", "load_oob", "set_air_oob")


def _text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def oob_owners(files) -> dict[str, str]:
    """OOB name (file stem) -> country tag, from history/countries (oob = "...", set_naval_oob...)."""
    owners: dict[str, str] = {}

    def walk(block: Block, tag: str) -> None:
        for k, v in block:
            if isinstance(v, Block):
                walk(v, tag)
            elif k in OOB_KEYS and isinstance(v, str):
                owners.setdefault(v.strip('"'), tag)

    for path in files.resolver.directory_files("history/countries"):
        tag = path.name[:3].upper()
        try:
            walk(parse(_text(path)), tag)
        except Exception:  # noqa: BLE001 - one broken file shouldn't stop the check
            continue
    return owners


class _Map:
    """Province facts on the current map, and old (as loaded) -> current province IDs."""

    def __init__(self, ctx: NudgeContext) -> None:
        m = ctx.model
        self.model = m
        pid = m.province_of
        n = len(pid)
        self.type = {info["id"]: info["type"] for info in m.definitions.values()}
        self.owner: dict[int, str | None] = {}
        for u in range(n):
            if pid[u] >= 0:
                sid = int(m.state_of[u])
                self.owner[int(pid[u])] = m.states[sid].owner if sid >= 0 and sid in m.states else None
        inv = m.index.inverse
        h, w = inv.shape
        cnt = np.bincount(inv.ravel(), minlength=n).astype(float)
        ys, xs = np.indices(inv.shape)
        cy = np.bincount(inv.ravel(), weights=ys.ravel(), minlength=n) / np.maximum(cnt, 1)
        cx = np.bincount(inv.ravel(), weights=xs.ravel(), minlength=n) / np.maximum(cnt, 1)
        self.center = {int(pid[u]): (cx[u], cy[u]) for u in range(n) if pid[u] >= 0}
        self.ports, _, _ = ports_on_map(ctx)
        self._cur: dict[int, int | None] = {}
        self.orig = ctx.orig if ctx.orig is not None and ctx.orig is not m else None
        self.old_center: dict[int, tuple[float, float]] = {}

    def cur(self, p: int) -> int | None:
        """The current province an ID in the loaded files now means (None if nothing covers it)."""
        if p in self.type:
            return p
        if p in self._cur:
            return self._cur[p]
        out = None
        o = self.orig
        if o is not None:
            us = np.nonzero(o.province_of == p)[0]
            if len(us):
                mask = o.index.inverse == us[0]
                vals, counts = np.unique(self.model.province_of[self.model.index.inverse[mask]], return_counts=True)
                ok = vals >= 0
                if ok.any():
                    out = int(vals[ok][np.argmax(counts[ok])])
        self._cur[p] = out
        return out

    def nearest(self, near: tuple[float, float] | None, candidates: list[int]) -> int | None:
        if not candidates:
            return None
        if near is None:
            return candidates[0]
        cx, cy = near
        w = self.model.index.inverse.shape[1]

        def dist(p):
            x, y = self.center[p]
            dx = abs(x - cx)
            dx = min(dx, w - dx)  # the map wraps round left/right
            return dx * dx + (y - cy) ** 2
        return min(candidates, key=dist)


def _units(root: Block):
    """(kind, block) for every fleet / legacy navy / division in an OOB file."""
    for k, v in root:
        if k == "units" and isinstance(v, Block):
            for k2, v2 in v:
                if k2 in ("fleet", "navy", "division") and isinstance(v2, Block):
                    yield k2, v2


def check_oob(ctx: NudgeContext) -> NudgeReport:
    files = ctx.files
    try:
        paths = files.resolver.directory_files("history/units")
    except Exception:  # noqa: BLE001
        paths = []
    if not paths:
        return NudgeReport("No OOB files found (history/units in the mod or the game).", "", 0)
    owners = oob_owners(files)
    mp = _Map(ctx)
    tag_ports: dict[str, list[int]] = {}
    tag_land: dict[str, list[int]] = {}
    for p, t in mp.owner.items():
        if t and mp.type.get(p) == "land":
            tag_land.setdefault(t, []).append(p)
            if p in mp.ports:
                tag_ports.setdefault(t, []).append(p)
    issues: list[str] = []
    unfixable: list[str] = []
    replaced: dict[str, str] = {}
    n_bad = 0
    for path in paths:
        stem = path.stem
        tag = owners.get(stem) or (stem[:3].upper() if re.match(r"^[A-Za-z]{3}(_|$)", stem) else None)
        rel = "history/units/" + path.name
        done = ctx.added.get("replace:" + rel)
        text = done[0] if done else _text(path)  # an earlier fix's version (current IDs)
        try:
            root = parse(text)
        except Exception as exc:  # noqa: BLE001
            unfixable.append(f"<li>{escape(path.name)}: couldn't be read ({escape(str(exc))})</li>")
            continue
        fix_base: dict[int, int] = {}
        fix_tf: dict[int, int] = {}
        fix_div: dict[int, int] = {}
        file_issues: list[str] = []

        def num(v):
            return int(v) if isinstance(v, str) and v.strip().isdigit() else None

        def center_of(p):
            c = mp.cur(p)
            return mp.center.get(c) if c is not None else None

        def base_ok(c):
            return c is not None and mp.type.get(c) == "land" and c in mp.ports and (tag is None or mp.owner.get(c) == tag)

        for kind, b in _units(root):
            name = escape(str(b.get("name", "")).strip('"')) or "(no name)"
            if kind in ("fleet", "navy"):
                key = "naval_base" if kind == "fleet" else "base"
                raw = num(b.get(key))
                c = mp.cur(raw) if raw is not None else None
                problem = ""
                if raw is None:
                    problem = f"has no {key}"
                elif c is None:
                    problem = f"{key} {raw} doesn't exist"
                elif mp.type.get(c) != "land":
                    problem = f"{key} {raw} is a {mp.type.get(c)} province"
                elif c not in mp.ports:
                    problem = f"{key} {raw} has no naval base in buildings.txt"
                elif tag is not None and mp.owner.get(c) != tag:
                    problem = f"{key} {raw} belongs to {mp.owner.get(c) or 'nobody'}, not {tag}"
                new_base = c
                if problem:
                    n_bad += 1
                    new_base = mp.nearest(center_of(raw) if raw is not None else None, tag_ports.get(tag or "", []))
                    if new_base is None or raw is None:
                        unfixable.append(f"<li>{escape(path.name)}: fleet {name}: {problem}; "
                                         f"{tag or 'its country'} has no naval base to move it to (run Coastal provinces without a port first).</li>")
                    else:
                        fix_base[raw] = new_base
                        file_issues.append(f"<li>fleet {name}: {problem}. Fix: {key} = {new_base}.</li>")
                tfs = list(b.get_all("task_force")) if kind == "fleet" else [b]
                for tf in tfs:
                    if not isinstance(tf, Block):
                        continue
                    loc = num(tf.get("location"))
                    if loc is None:
                        continue
                    lc = mp.cur(loc)
                    ok = lc is not None and (mp.type.get(lc) == "sea" or base_ok(lc))
                    if not ok:
                        n_bad += 1
                        target = new_base if base_ok(new_base) else None
                        tname = escape(str(tf.get("name", "")).strip('"')) or name
                        why = "doesn't exist" if lc is None else (
                            "is a lake" if mp.type.get(lc) == "lake" else "is land without a naval base of " + (tag or "its country"))
                        if target is None:
                            unfixable.append(f"<li>{escape(path.name)}: task force {tname}: location {loc} {why}.</li>")
                        else:
                            fix_tf[loc] = target
                            file_issues.append(f"<li>task force {tname}: location {loc} {why}. Fix: location = {target}.</li>")
            else:  # division
                loc = num(b.get("location"))
                if loc is None:
                    continue
                lc = mp.cur(loc)
                if lc is None or mp.type.get(lc) != "land":
                    n_bad += 1
                    why = "doesn't exist" if lc is None else f"is a {mp.type.get(lc)} province"
                    target = mp.nearest(center_of(loc), tag_land.get(tag or "", []))
                    if target is None:
                        unfixable.append(f"<li>{escape(path.name)}: division {name}: location {loc} {why}.</li>")
                    else:
                        fix_div[loc] = target
                        file_issues.append(f"<li>division {name}: location {loc} {why}. Fix: location = {target}.</li>")
        if file_issues:
            issues.append(f"<li><b>{escape(path.name)}</b> ({escape(tag or 'country unknown')})<ul>"
                          + "".join(file_issues) + "</ul></li>")

            def sub(m, fix_base=fix_base, fix_tf=fix_tf, fix_div=fix_div):
                key, eq, v = m.group(1), m.group(2), int(m.group(3))
                if key in ("naval_base", "base") and v in fix_base:
                    new = fix_base[v]
                elif key == "location" and v in fix_tf:
                    new = fix_tf[v]
                elif key == "location" and v in fix_div:
                    new = fix_div[v]
                else:
                    new = mp.cur(v)
                    new = v if new is None else new  # every ID in a fixed file is a current ID
                return f"{key}{eq}{new}"
            replaced["replace:" + rel] = [KEY_RE.sub(sub, text)]
    parts = []
    if issues:
        parts.append(f"<h3>Fixable</h3><ul>{''.join(issues)}</ul>")
    if unfixable:
        parts.append(f"<h3>Needs a hand fix</h3><ul>{''.join(unfixable[:200])}</ul>")
    if n_bad:
        parts.append("<p>Fix moves each fleet to the nearest naval base its country owns (task forces at a "
                     "bad location go with it), and each division to the nearest land province its country "
                     "owns. The changed OOB files are written when you export.</p>")
    summary = (f"{n_bad} problem(s) in {len(paths)} OOB file(s)." if n_bad
               else f"All {len(paths)} OOB file(s) point at valid provinces.")
    return NudgeReport(summary, "".join(parts), n_bad, replaced,
                       f"Fix {len(replaced)} OOB file(s)" if replaced else "")
