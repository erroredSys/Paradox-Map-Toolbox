"""Checks for what the Tools tab edits, so an export doesn't hand HoI4 something that crashes it
or that it silently ignores. Every check returns Issue entries (error = HoI4 crashes or refuses
it, warning = it loads but probably isn't what you want)."""
from __future__ import annotations

from dataclasses import dataclass

from .map_extras import AdjRow, province_adjacency


@dataclass
class Issue:
    level: str        # "error" or "warning"
    text: str
    row: int | None = None        # adjacency row (index in the list) it belongs to
    province: int | None = None   # where to look on the map


def _kind(model, p: int) -> str | None:
    info = model.province_info.get(p)
    return None if info is None else info.get("type")


def _touch(adj: set, a: int, b: int) -> bool:
    return (min(a, b), max(a, b)) in adj


ADJ_KNOWN = {"": "land", "sea": "sea", "impassable": "impassable", "lake": "lake"}


def check_adjacency(model, row: AdjRow, i: int | None, rules: dict, adj: set | None = None) -> list[Issue]:
    adj = province_adjacency(model) if adj is None else adj
    out: list[Issue] = []
    err = lambda t: out.append(Issue("error", t, i, row.frm))   # noqa: E731
    warn = lambda t: out.append(Issue("warning", t, i, row.frm))  # noqa: E731
    name = f"{row.frm} -> {row.to}"
    for label, p in (("From", row.frm), ("To", row.to)):
        if p < 0 or _kind(model, p) is None:
            err(f"{name}: {label} province {p} isn't in definition.csv (HoI4 crashes on unknown province IDs).")
    if row.through >= 0 and _kind(model, row.through) is None:
        err(f"{name}: Through province {row.through} isn't in definition.csv.")
    if row.frm == row.to and row.frm >= 0:
        err(f"{name}: From and To are the same province.")
    if row.kind not in ADJ_KNOWN:
        err(f"{name}: unknown type {row.kind!r} (use sea, impassable, lake or empty for land).")
    for text, label in ((row.rule, "rule name"), (row.comment, "comment")):
        if ";" in text or "\n" in text:
            err(f"{name}: the {label} contains ';' or a line break, which breaks the CSV columns.")
    if row.rule and row.rule not in rules:
        err(f"{name}: adjacency rule {row.rule!r} isn't defined in adjacency_rules.txt (HoI4 crashes on it).")
    if out and any(x.level == "error" for x in out):
        return out
    kf, kt = _kind(model, row.frm), _kind(model, row.to)
    if row.kind in ("sea", "lake"):
        kth = _kind(model, row.through) if row.through >= 0 else None
        canal = kf in ("sea", "lake") and kt in ("sea", "lake")
        if row.through < 0:
            err(f"{name}: a {row.kind} adjacency needs a Through province (the water crossed, or for a canal "
                "between two sea provinces, the land province of the canal).")
        elif canal:
            if kth != "land":
                warn(f"{name}: a canal between two sea provinces usually goes through a land province; "
                     f"{row.through} is {kth}.")
        else:
            if kf != "land" or kt != "land":
                warn(f"{name}: one end is land and the other water; a crossing joins two land provinces "
                     "(or two sea provinces for a canal).")
            if kth not in ("sea", "lake") and kf == "land" and kt == "land":
                err(f"{name}: Through province {row.through} is {kth}; a crossing between two land provinces "
                    "must go over a sea or lake province.")
            elif kth not in ("sea", "lake"):
                warn(f"{name}: Through province {row.through} is {kth}; a crossing goes over a sea or lake province.")
            for label, p in (("From", row.frm), ("To", row.to)):
                if not _touch(adj, p, row.through):
                    warn(f"{name}: {label} province {p} doesn't touch Through province {row.through}; the "
                         "crossing's arrow will span extra provinces.")
    elif row.kind == "impassable":
        if not _touch(adj, row.frm, row.to):
            warn(f"{name}: impassable, but the two provinces don't touch, so it changes nothing.")
        if row.through >= 0:
            warn(f"{name}: impassable borders don't use a Through province (use -1).")
    elif row.kind == "" and kf != kt:
        warn(f"{name}: joins a {kf} and a {kt} province.")
    pts = [row.start_x, row.start_y, row.stop_x, row.stop_y]
    if any(v != -1 for v in pts):
        w, h = model.size
        if (row.start_x == -1) != (row.start_y == -1) or (row.stop_x == -1) != (row.stop_y == -1):
            err(f"{name}: set both x and y of a position, or neither (-1).")
        for label, x, y in (("start", row.start_x, row.start_y), ("stop", row.stop_x, row.stop_y)):
            if (x, y) != (-1, -1) and not (0 <= x < w and 0 <= y < h):
                err(f"{name}: {label} position ({x}, {y}) is outside the map.")
    return out


def check_adjacencies(model, rows, rules: dict, source_lines=None) -> list[Issue]:
    adj = province_adjacency(model)
    out: list[Issue] = []
    seen: dict[tuple, int] = {}
    for i, r in enumerate(rows):
        out += check_adjacency(model, r, i, rules, adj)
        key = (min(r.frm, r.to), max(r.frm, r.to), r.kind)
        if key in seen:
            out.append(Issue("warning", f"{r.frm} -> {r.to}: same as row {seen[key] + 1}.", i, r.frm))
        else:
            seen[key] = i
    for name, rule in rules.items():
        for p in rule.required_provinces:
            if _kind(model, p) is None:
                out.append(Issue("error", f"adjacency_rules.txt: rule {name} requires province {p}, which isn't in "
                                          "definition.csv (not changed by export: fix it in the rule file)."))
        if rule.icon is not None and _kind(model, rule.icon) is None:
            out.append(Issue("error", f"adjacency_rules.txt: rule {name} has icon = {rule.icon}, which isn't in "
                                      "definition.csv."))
    if source_lines is not None:
        body = [ln.strip() for ln in source_lines if ln.strip() and not ln.lstrip().startswith("#")]
        if not any(ln.startswith("-1;") for ln in body):
            out.append(Issue("warning", "The mod's adjacencies.csv has no -1;-1;... end line. The Tools tab always "
                                        "writes one when it exports adjacencies."))
    return out


def check_rails(model, edges: dict, hubs) -> list[Issue]:
    adj = province_adjacency(model)
    out: list[Issue] = []
    bad_step = []
    for (a, b), lv in edges.items():
        ka, kb = _kind(model, a), _kind(model, b)
        if ka is None or kb is None:
            out.append(Issue("error", f"Railway {a} - {b}: province {a if ka is None else b} doesn't exist.", province=a))
        elif ka != "land" or kb != "land":
            out.append(Issue("error", f"Railway {a} - {b} runs over water.", province=a))
        elif not _touch(adj, a, b):
            bad_step.append((a, b))
        if not 1 <= lv <= 5:
            out.append(Issue("warning", f"Railway {a} - {b} has level {lv} (HoI4 uses 1 to 5).", province=a))
    if bad_step:
        out.append(Issue("warning", f"{len(bad_step)} railway step(s) join provinces that don't touch: "
                         + ", ".join(f"{a}-{b}" for a, b in bad_step[:10]) + ("..." if len(bad_step) > 10 else ""),
                         province=bad_step[0][0]))
    for p in hubs:
        k = _kind(model, p)
        if k is None:
            out.append(Issue("error", f"Supply hub on province {p}, which doesn't exist.", province=p))
        elif k != "land":
            out.append(Issue("error", f"Supply hub on {k} province {p}.", province=p))
    on_rail = {p for e in edges for p in e}
    lonely = [p for p in hubs if p not in on_rail]
    if lonely and edges:
        out.append(Issue("warning", f"{len(lonely)} supply hub(s) aren't on a railway: "
                         + ", ".join(map(str, lonely[:10])) + ("..." if len(lonely) > 10 else ""), province=lonely[0]))
    return out


def check_states(model, tags: list[str], buildings: list) -> list[Issue]:
    out: list[Issue] = []
    known = set(tags)
    defs = {b.name: b for b in buildings}
    coastal = {i["id"] for i in model.definitions.values() if i.get("coastal")}
    for st in sorted(model.states.values(), key=lambda s: s.id):
        if st.owner and known and st.owner not in known:
            out.append(Issue("error", f"State {st.id}: owner {st.owner} isn't a country tag in common/country_tags.",
                             province=st.provinces[0] if st.provinces else None))
        provs = set(st.provinces)
        for p in st.victory_points:
            if p not in provs:
                out.append(Issue("warning", f"State {st.id}: victory points on province {p}, which isn't in the state.",
                                 province=p))
        for name, level in st.buildings.items():
            d = defs.get(name)
            if d is not None and d.max_level and level > d.max_level:
                out.append(Issue("warning", f"State {st.id}: {name} level {level} is above its maximum {d.max_level}.",
                                 province=st.provinces[0] if st.provinces else None))
        for p, blds in st.province_buildings.items():
            for name, level in blds.items():
                d = defs.get(name)
                if d is not None and d.coastal_only and p not in coastal:
                    out.append(Issue("error", f"State {st.id}: {name} on province {p}, which isn't coastal.", province=p))
                if d is not None and d.max_level and level > d.max_level:
                    out.append(Issue("warning", f"State {st.id}: {name} level {level} on province {p} is above "
                                                f"its maximum {d.max_level}.", province=p))
    return out
