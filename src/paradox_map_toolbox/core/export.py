"""Export the edited map to a separate folder, laid out like a mod (map/, history/states/...).

Only files that changed are written. Province IDs are compacted (HoI4 needs 1..N without gaps)
by moving the highest IDs into the gaps, and every file that refers to provinces by ID is
updated to match: states, strategic regions, supply nodes, railways, adjacencies, buildings,
unit stacks, airports and rocket sites.
"""
from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .contiguity import fragment_counts, thick_mask, x_crossings
from .map_data import State
from .map_files import MapFiles
from .map_model import MapModel
from .nudge import remap_added_line
from .pdx_script import Block, dump, parse, parse_file


@dataclass
class ExportResult:
    written: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Dry run only (out_dir=None): relative path -> new text (None for binary files like the bmp).
    contents: dict[str, str | None] = field(default_factory=dict)


# ---- Helpers --------------------------------------------------------------------

def write_bmp24(path: Path, rgb: np.ndarray) -> None:
    """24-bit uncompressed BMP (what HoI4 expects for provinces.bmp)."""
    h, w, _ = rgb.shape
    row = (w * 3 + 3) & ~3
    data = np.zeros((h, row), dtype=np.uint8)
    data[:, : w * 3] = rgb[::-1, :, ::-1].reshape(h, w * 3)  # bottom-up, BGR
    size = 54 + data.size
    header = b"BM" + size.to_bytes(4, "little") + b"\0\0\0\0" + (54).to_bytes(4, "little")
    info = (
        (40).to_bytes(4, "little") + w.to_bytes(4, "little") + h.to_bytes(4, "little", signed=True)
        + (1).to_bytes(2, "little") + (24).to_bytes(2, "little") + b"\0" * 4
        + data.size.to_bytes(4, "little") + (2835).to_bytes(4, "little") * 2 + b"\0" * 8
    )
    path.write_bytes(header + info + data.tobytes())


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def _set(block: Block, key: str, value) -> None:
    for i, (k, _) in enumerate(block):
        if k == key:
            block[i] = (k, value)
            return
    block.append((key, value))


def _num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _remap_state(st: State, rid) -> State:
    st = copy.deepcopy(st)
    st.provinces = [rid(p) for p in st.provinces]
    st.victory_points = {rid(p): v for p, v in st.victory_points.items()}
    st.province_buildings = {rid(p): b for p, b in st.province_buildings.items()}
    return st


def _update_state_block(b: Block, st: State) -> None:
    _set(b, "id", str(st.id))
    _set(b, "manpower", str(st.manpower))
    if st.category:
        _set(b, "state_category", st.category)
    _set(b, "provinces", Block((None, str(p)) for p in sorted(st.provinces)))
    hist = b.get("history")
    if not isinstance(hist, Block):
        hist = Block()
        _set(b, "history", hist)
    if st.owner:
        _set(hist, "owner", st.owner)
    if st.controller and hist.get("controller") is not None:
        _set(hist, "controller", st.controller)
    old_cores = [str(v) for v in hist.get_all("add_core_of") if isinstance(v, str)]
    if old_cores != list(st.cores):
        hist[:] = [(k, v) for k, v in hist if k != "add_core_of"]
        for tag in st.cores:
            hist.append(("add_core_of", tag))
    hist[:] = [(k, v) for k, v in hist if k != "victory_points"]
    at = next((i + 1 for i, (k, _) in enumerate(hist) if k == "owner"), 0)
    for p, v in sorted(st.victory_points.items()):
        hist.insert(at, ("victory_points", Block([(None, str(p)), (None, _num(v))])))
        at += 1
    bl = hist.get("buildings")
    if not isinstance(bl, Block):
        bl = Block()
        hist.append(("buildings", bl))
    # Keep anything we don't model (e.g. conditional blocks), replace levels and province buildings.
    # Block-valued province entries (landmarks with level/allowed...) are kept as they were.
    complex_ = {}
    for k, v in bl:
        if k is not None and str(k).isdigit() and isinstance(v, Block):
            kept = [(a, b) for a, b in v if isinstance(b, Block)]
            if kept:
                complex_.setdefault(int(k), []).extend(kept)
    bl[:] = [(k, v) for k, v in bl if not (k is not None and (str(k).isdigit() or isinstance(v, str)))]
    for name, level in st.buildings.items():  # (level 0 entries are kept too: nothing is dropped)
        bl.append((name, str(level)))
    provs = set(st.provinces)
    for p in sorted(set(st.province_buildings) | {q for q in complex_ if q in provs}):
        entries = [(k, str(v)) for k, v in st.province_buildings.get(p, {}).items()] + complex_.get(p, [])
        if entries:
            bl.append((str(p), Block(entries)))


# ---- Export ---------------------------------------------------------------------

def shape_warnings(model: MapModel, orig: MapModel | None = None, max_listed: int = 10) -> list[str]:
    """Province shapes HoI4 can't handle: thin parts, X-crossings, provinces in pieces. With the
    original map, problems that were already there are counted separately."""
    from scipy import ndimage

    inv = model.index.inverse
    rgb = model.index.colors[inv]
    if orig is not None and orig.index.inverse.shape == inv.shape:
        changed = (orig.index.colors[orig.index.inverse] != rgb).any(axis=2)
        old_thin = ~thick_mask(orig.index.inverse)
        old_x = {tuple(p) for p in x_crossings(orig.index.inverse).tolist()}
    else:
        changed, old_thin, old_x = np.ones(inv.shape, bool), np.zeros(inv.shape, bool), set()
    out = []

    thin = ~thick_mask(inv)
    new = thin & (changed | ~old_thin)
    old = thin & ~new
    lab, n_new = ndimage.label(new, structure=np.ones((3, 3), bool))
    if n_new:
        pts = [(sl[1].start, sl[0].start) for sl in ndimage.find_objects(lab)[:max_listed]]
        more = f" and {n_new - max_listed} more" if n_new > max_listed else ""
        out.append(f"{n_new} thin spot(s) narrower than 2 px in edited provinces (HoI4 needs every part 2x2) at "
                   + ", ".join(f"({x}, {y})" for x, y in pts) + more
                   + ". Add a Filter Thin Parts node and regenerate those areas.")
    if old.any():
        _, n_old = ndimage.label(old, structure=np.ones((3, 3), bool))
        out.append(f"{n_old} thin spot(s) narrower than 2 px were already in the original map (left as they were).")

    xs = [tuple(p) for p in x_crossings(inv).tolist()]
    new_x = [p for p in xs if p not in old_x]
    if new_x:
        sample = ", ".join(f"({x}, {y})" for x, y in new_x[:max_listed])
        more = f" and {len(new_x) - max_listed} more" if len(new_x) > max_listed else ""
        out.append(f"{len(new_x)} new X-crossing(s) at {sample}{more}.")
    if len(xs) > len(new_x):
        out.append(f"{len(xs) - len(new_x)} X-crossing(s) were already in the original map.")

    frags = fragment_counts(inv.astype(np.int64))
    if frags:
        out.append(f"{len(frags)} province(s) are made of several separate pieces.")
    return out


@dataclass
class ProvinceMatch:
    remap: dict[int, int]          # current ID -> gap-free ID (only the ones that move)
    fin_of_u: np.ndarray           # unique colour -> final ID
    fin: np.ndarray                # final ID per pixel (flat)
    orig_to_final: dict[int, int]  # original ID -> final ID covering most of it
    unchanged_old: set[int]        # original IDs whose province is exactly the same
    old_size: dict

    def rid(self, p: int) -> int:
        return self.remap.get(p, p)

    def ref(self, p: int) -> int | None:
        """New ID for a reference to old province p (None if it no longer exists)."""
        f = self.orig_to_final.get(p)
        return None if f is None or f < 0 else int(f)


def province_match(model: MapModel, orig: MapModel) -> ProvinceMatch:
    """Gap-free final IDs (highest IDs move into the gaps; HoI4 needs 1..N) and which final
    province covers each original one."""
    ids = sorted(info["id"] for info in model.definitions.values())
    n = len(ids)
    gaps = sorted(set(range(1, n + 1)) - set(ids))
    extra = sorted(i for i in ids if i > n)
    remap = dict(zip(extra, gaps))
    if model.index.inverse.shape != orig.index.inverse.shape:
        raise ValueError("The map size changed; can't match provinces to the original map.")
    fin_of_u = np.array([remap.get(int(p), int(p)) if p >= 0 else -1 for p in model.province_of.tolist()],
                        dtype=np.int64)
    fin = fin_of_u[model.index.inverse].ravel()
    # Pairs of (final, original) province per pixel, counted on the (few) pairs of unique
    # colours instead of every pixel: much faster on big maps.
    ou = orig.province_of.astype(np.int64)
    k = len(orig.index.colors)
    cell, cell_n = np.unique(model.index.inverse.ravel().astype(np.int64) * k + orig.index.inverse.ravel(),
                             return_counts=True)
    f_of, o_of = fin_of_u[cell // k], ou[cell % k]
    span = int(max(o_of.max(initial=0), 0)) + 2
    key, inv = np.unique((f_of + 1) * span + (o_of + 1), return_inverse=True)
    pc = np.bincount(inv, cell_n)
    pf, po = key // span - 1, key % span - 1
    fin_size: dict[int, int] = {}
    old_size: dict[int, int] = {}
    best: dict[int, tuple[int, int]] = {}
    for f, o, c in zip(pf.tolist(), po.tolist(), pc.astype(np.int64).tolist()):
        fin_size[f] = fin_size.get(f, 0) + c
        old_size[o] = old_size.get(o, 0) + c
        if o not in best or c > best[o][1] or (c == best[o][1] and f < best[o][0]):
            best[o] = (f, c)
    orig_to_final = {o: f for o, (f, _) in best.items()}
    unchanged_old = {o for f, o, c in zip(pf.tolist(), po.tolist(), pc.astype(np.int64).tolist())
                     if c == fin_size[f] == old_size[o] and o >= 0}
    return ProvinceMatch(remap, fin_of_u, fin, orig_to_final, unchanged_old, old_size)


def export_map(model: MapModel, orig: MapModel, files: MapFiles, out_dir: str | Path | None,
               added_lines: dict[str, list[str]] | None = None) -> ExportResult:
    """Write the edited map and every file that refers to provinces/states into out_dir.
    With out_dir=None nothing is written: the would-be files are returned in .contents."""
    out = Path(out_dir) if out_dir is not None else None
    res = ExportResult()
    resolver = files.resolver

    def write(rel: str, text: str | None = None, data: bytes | None = None) -> None:
        if out is None:
            res.contents[rel] = text
            res.written.append(rel)
            return
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if data is not None:
            path.write_bytes(data)
        else:
            path.write_text(text, encoding="utf-8")
        res.written.append(rel)

    if out is not None:  # (slow on big maps; not needed for a dry run)
        res.warnings.extend(shape_warnings(model, orig))

    # 1. Compact IDs: move the highest IDs into the gaps.  2. Match final and original provinces.
    m = province_match(model, orig)
    remap, rid, fin_of_u, fin, ref = m.remap, m.rid, m.fin_of_u, m.fin, m.ref
    unchanged_old, old_size = m.unchanged_old, m.old_size

    if remap:
        touched = sorted({sid for sid, st in model.states.items() if any(p in remap for p in st.provinces)})
        also = (f" Their states ({', '.join(map(str, touched[:10]))}{'...' if len(touched) > 10 else ''}) are rewritten "
                "too, but only the province numbers change there." if touched else "")
        res.warnings.append(f"Renumbered {len(remap)} province(s) to close ID gaps "
                            f"({', '.join(f'{a}->{b}' for a, b in list(remap.items())[:6])}{'...' if len(remap) > 6 else ''}): "
                            "the regenerated area has fewer provinces than before, and HoI4 needs IDs 1..N "
                            "without gaps, so the highest IDs move into the gaps." + also)

    # 3. provinces.bmp and definition.csv
    map_rel = "map/"
    if not np.array_equal(model.layers["provinces"], orig.layers["provinces"]):
        if out is None:
            res.contents[map_rel + files.provinces.name] = None
        else:
            bmp = out / (map_rel + files.provinces.name)
            bmp.parent.mkdir(parents=True, exist_ok=True)
            write_bmp24(bmp, model.layers["provinces"])
        res.written.append(map_rel + files.provinces.name)
    defs_name = files.found["definitions"].name if "definitions" in files.found else "definition.csv"
    if model.definitions != orig.definitions or remap:
        rows = ["0;0;0;0;land;false;unknown;0"]
        for (r, g, b), info in sorted(model.definitions.items(), key=lambda kv: rid(kv[1]["id"])):
            rows.append(f"{rid(info['id'])};{r};{g};{b};{info['type']};{'true' if info['coastal'] else 'false'};"
                        f"{info['terrain']};{info['continent']}")
        write(map_rel + defs_name, "\n".join(rows) + "\n")

    # 4. States: rewrite the files of states that changed; split-off states get new files.
    final_states = {sid: _remap_state(st, rid) for sid, st in model.states.items()}
    changed = {sid for sid, st in final_states.items() if orig.states.get(sid) != st}
    by_file: dict[Path, list[int]] = {}
    new_states = []
    for sid in sorted(changed):
        st = final_states[sid]
        if sid in orig.states and Path(orig.states[sid].file).is_file():
            by_file.setdefault(Path(orig.states[sid].file), []).append(sid)
        else:
            new_states.append(sid)
    for path, sids in by_file.items():
        root = parse_file(path)
        for key, block in root:
            if key == "state" and isinstance(block, Block):
                try:
                    sid = int(block.get("id", ""))
                except ValueError:
                    continue
                if sid in sids:
                    _update_state_block(block, final_states[sid])
        write(f"history/states/{path.name}", dump(root))
    loc = []
    for sid in new_states:
        st = final_states[sid]
        src = orig.states.get(st.source_id or -1)
        block = None
        if src is not None and Path(src.file).is_file():
            for key, b in parse_file(src.file):
                if key == "state" and isinstance(b, Block) and str(b.get("id")) == str(src.id):
                    block = copy.deepcopy(b)
        if block is None:
            block = parse(f"id={sid} history={{ owner={st.owner or 'XXX'} }}")
        block[:] = [(k, v) for k, v in block if k != "resources"]  # resources stay with the original state
        _set(block, "name", st.name)
        _update_state_block(block, st)
        write(f"history/states/{sid}-{st.name}.txt", dump(Block([("state", block)])))
        loc.append(f' {st.name}:0 "New state {sid}"')
    if loc:
        rel = "localisation/english/pmt_new_states_l_english.yml"
        text = "l_english:\n" + "\n".join(loc) + "\n"
        if out is None:
            res.contents[rel] = text
        else:
            path = out / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8-sig")
        res.written.append(rel)
        res.warnings.append(f"{len(loc)} new state(s) got placeholder names in localisation/english/pmt_new_states_l_english.yml.")
        if any(final_states[s].source_id for s in new_states):
            res.warnings.append("Resources stay with the original state when splitting; move them by hand if needed.")

    # 4b. Update all References: the mod's scripts get the split-off states next to their source.
    from .references import KINDS, split_targets, update_references
    splits = split_targets(final_states, orig.states)
    if splits:
        mod_root = files.mod_root
        if mod_root is None or not Path(mod_root).is_dir():
            res.warnings.append("Update all References was on for some splits, but the map isn't loaded from a mod "
                                "folder, so no references were updated.")
        else:
            refs = update_references(Path(mod_root), splits)
            for rel, text in sorted(refs.files.items()):
                write(rel, text)
            done = ", ".join(f"{n} {KINDS[k][0].lower()}" for k, n in sorted(refs.counts.items())) or "none found"
            res.warnings.append(f"Update all References: rewrote {len(refs.files)} mod file(s) for split state(s) "
                                f"{', '.join(map(str, sorted(splits)))} ({done}). Review them before using the export.")
            if refs.left_alone:
                res.warnings.append(f"Update all References left {len(refs.left_alone)} single-state field(s) pointing at "
                                    "the original state; check them by hand: " + " | ".join(refs.left_alone[:8])
                                    + (" ..." if len(refs.left_alone) > 8 else ""))

    # 5. Strategic regions: each province goes to the region of the old province it mostly
    # covers, or to the region its state was moved to by "Validate strategic regions" -> Fix.
    from .strategic_regions import load_regions, region_per_color
    region_files = resolver.directory_files("map/strategicregions")
    if region_files:
        rid_of_u = region_per_color(model, orig, load_regions(files))
        members: dict[int, list[int]] = {}
        homeless = []
        for u, f in enumerate(fin_of_u.tolist()):
            if f < 0:
                continue
            r = int(rid_of_u[u])
            if r < 0:
                homeless.append(f)
            else:
                members.setdefault(r, []).append(f)
        for path in region_files:
            root = parse_file(path)
            touched = False
            for key, b in root:
                if key == "strategic_region" and isinstance(b, Block) and isinstance(b.get("provinces"), Block):
                    try:
                        r = int(str(b.get("id", "")))
                    except ValueError:
                        continue
                    new = sorted(set(members.get(r, [])))
                    if [int(v) for v in b.get("provinces").values() if str(v).isdigit()] != new:
                        _set(b, "provinces", Block((None, str(p)) for p in new))
                        touched = True
            if touched:
                write(f"map/strategicregions/{path.name}", dump(root))
        if homeless:
            res.warnings.append(f"{len(homeless)} province(s) aren't in any strategic region: {sorted(homeless)[:10]}")

    # 6. Other files that refer to provinces by ID.
    def source(key: str, rel: str) -> Path | None:
        if key in files.found and Path(files.found[key]).is_file():
            return Path(files.found[key])
        hit = resolver.file(rel)
        return hit[0] if hit else None

    def rewrite_lines(key: str, rel: str, fix) -> None:
        path = source(key, rel)
        extra = [remap_added_line(rel, x, rid) for x in (added_lines or {}).get(rel, [])]  # Nudge Fixer lines
        if path is None:
            if extra:
                write(rel, "\n".join(extra) + ("" if rel == "map/buildings.txt" else "\n"))
            return
        text = _read_text(path)
        lines = text.splitlines()
        new = [x for x in (fix(line) for line in lines) if x is not None] + extra
        # buildings.txt: no newline after the last line, or HoI4 reads an empty line there and
        # logs "invalid arguments count" for it.
        end = "" if rel == "map/buildings.txt" else "\n"
        if new != lines or (end == "" and text.endswith(("\n", "\r"))):
            write(f"map/{path.name}", "\n".join(new) + end)

    dropped = {"adj": 0, "stack": 0, "bad_building": []}

    # Railways must run between land provinces that touch: gaps are re-routed (core/railways.py).
    from .railways import RailFixer
    rails = RailFixer(model, fin.reshape(model.index.inverse.shape), rid, ref, unchanged_old)
    extras = getattr(model, "extras", None)

    def map_name(key: str, rel: str) -> str:
        path = source(key, rel)
        return f"map/{path.name}" if path is not None else rel

    # Railways / supply hubs / adjacencies edited in the Tools tab are in current province IDs.
    if extras is not None and extras.supply_nodes is not None:
        write(map_name("supply_nodes", "map/supply_nodes.txt"),
              "".join(f"1 {rid(p)}\n" for p in sorted(extras.supply_nodes)))
    else:
        rewrite_lines("supply_nodes", "map/supply_nodes.txt", rails.fix_supply)
    if extras is not None and extras.rail_edges is not None:
        from .railways import _chains, rail_line
        track = {(min(rid(a), rid(b)), max(rid(a), rid(b))): lv for (a, b), lv in extras.rail_edges.items()}
        hubs = {rid(p) for p in (extras.supply_nodes if extras.supply_nodes is not None else [])}
        lines = []
        for chain in _chains(track, hubs):
            level = min(track[(min(u, v), max(u, v))] for u, v in zip(chain, chain[1:]))
            lines.append(rail_line(level, chain))
        write(map_name("railways", "map/railways.txt"), "".join(x + "\n" for x in sorted(lines)))
    else:
        rewrite_lines("railways", "map/railways.txt", rails.fix_rail)

    def fix_adj(line: str):
        parts = line.split(";")
        if len(parts) < 4 or not parts[0].lstrip("-").isdigit() or parts[0] == "-1":
            return line
        out_ = []
        for i, p in enumerate(parts):
            if i in (0, 1, 3) and p.lstrip("-").isdigit() and int(p) >= 0:
                q = ref(int(p))
                if q is None:
                    dropped["adj"] += 1
                    return None
                p = str(q)
            out_.append(p)
        return ";".join(out_)
    if extras is not None and extras.adjacencies is not None:
        from .map_extras import adjacencies_text
        write(map_name("adjacencies", "map/adjacencies.csv"), adjacencies_text(extras.adjacencies, rid))
    else:
        rewrite_lines("adjacencies", "map/adjacencies.csv", fix_adj)

    # terrain.bmp / trees.bmp painted or generated in the Tools tab (8-bit indexed BMPs).
    if extras is not None:
        from .map_extras import indexed_bmp_bytes
        for key, rel, idx, pal in (("terrain", "map/terrain.bmp", extras.terrain_idx, extras.terrain_palette),
                                   ("tree_definition", "map/trees.bmp", extras.trees_idx, extras.trees_palette)):
            if idx is None:
                continue
            name = map_name(key, rel)
            if out is None:
                res.contents[name] = None
                res.written.append(name)
            else:
                write(name, data=indexed_bmp_bytes(idx, pal))
        if extras.vp_names:
            rel = "localisation/english/pmt_victory_points_l_english.yml"
            text = "l_english:\n" + "".join(f' VICTORY_POINTS_{rid(p)}:0 "{n.replace(chr(34), chr(39))}"\n'
                                              for p, n in sorted(extras.vp_names.items()))
            if out is None:
                res.contents[rel] = text
            else:
                path = out / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8-sig")
            res.written.append(rel)

    def fix_buildings(line: str):
        # HoI4 reads every line as state;building;x;y;z;rotation;sea province and logs "invalid
        # arguments count" for anything else, blank lines included: those are left out.
        if not line.strip():
            return None
        if not line.lstrip().startswith("#") and len(line.split(";")) != 7:
            dropped["bad_building"].append(line.strip()[:80])
            return None
        parts = line.split(";")
        if len(parts) >= 7 and parts[6].strip().isdigit() and int(parts[6]) > 0:
            q = ref(int(parts[6]))
            parts[6] = str(q if q is not None else 0)
            return ";".join(parts)
        return line
    rewrite_lines("buildings", "map/buildings.txt", fix_buildings)

    def fix_stacks(line: str):
        parts = line.split(";")
        if len(parts) >= 2 and parts[0].isdigit():
            o = int(parts[0])
            if o not in unchanged_old:
                dropped["stack"] += 1
                return None
            parts[0] = str(ref(o))
            return ";".join(parts)
        return line
    rewrite_lines("unitstacks", "map/unitstacks.txt", fix_stacks)

    # OOB (history/units): province IDs of fleets, task forces and divisions follow the map.
    # Files the Nudge Fixer changed already use current IDs; the others use the loaded map's.
    from .oob import KEY_RE
    try:
        unit_files = resolver.directory_files("history/units")
    except Exception:  # noqa: BLE001
        unit_files = []
    for path in unit_files:
        rel = "history/units/" + path.name
        fixed = (added_lines or {}).get("replace:" + rel)
        text = fixed[0] if fixed else _read_text(path)
        if fixed:
            new_text = KEY_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{rid(int(m.group(3)))}", text)
        else:
            new_text = KEY_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{ref(int(m.group(3))) or m.group(3)}", text)
        if fixed or new_text != text:
            write(rel, new_text)

    def fix_state_province(line: str):
        return re.sub(r"(\d+)(\s*=\s*\{\s*)(\d+)", lambda m: f"{m.group(1)}{m.group(2)}{ref(int(m.group(3))) or m.group(3)}", line)
    rewrite_lines("airports", "map/airports.txt", fix_state_province)
    rewrite_lines("rocketsites", "map/rocketsites.txt", fix_state_province)

    if dropped["bad_building"]:
        bad = dropped["bad_building"]
        res.warnings.append(f"Left out {len(bad)} line(s) of buildings.txt that don't have the 7 fields HoI4 expects "
                            f"(state;building;x;y;z;rotation;sea province): " + " | ".join(bad[:5]))
    res.warnings.extend(rails.warnings())
    if dropped["adj"]:
        res.warnings.append(f"Dropped {dropped['adj']} adjacency row(s) on removed provinces.")
    if dropped["stack"]:
        changed_count = len(set(old_size) - unchanged_old - {-1})
        res.warnings.append(
            f"Removed unit stack positions of {changed_count} changed province(s). Regenerate them in the "
            "game's Nudger (or HoI4 will log missing positions). Building positions in edited states "
            "should be checked there too."
        )
    return res
