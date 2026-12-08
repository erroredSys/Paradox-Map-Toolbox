"""Project files (.pmtproj): the edited map plus the node graph, so work can be resumed later.

A project is a zip with project.json (paths, settings, graph), map.npz (provinces.bmp pixels),
definitions.json and states.json. The original mod files are only read, never written.
"""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .map_data import State

EXT = ".pmtproj"
FORMAT = 1


@dataclass
class Project:
    provinces_bmp: str                      # the original provinces.bmp the project was started from
    rgb: np.ndarray                         # edited provinces.bmp pixels
    definitions: dict                       # rgb tuple -> info
    states: dict[int, State]
    graph: dict = field(default_factory=dict)
    preset: str = ""
    graph_dirty: bool = False
    export_dir: str = ""
    nudge_added: dict = field(default_factory=dict)  # Nudge Fixer: map file -> lines to add on export
    extras: object = None  # Tools tab edits (core.map_extras.MapExtras)


def _extras_json(ex) -> dict:
    if ex is None:
        return {}
    out: dict = {}
    if ex.rail_edges is not None:
        out["rail_edges"] = [[a, b, lv] for (a, b), lv in sorted(ex.rail_edges.items())]
    if ex.supply_nodes is not None:
        out["supply_nodes"] = list(ex.supply_nodes)
    if ex.adjacencies is not None:
        out["adjacencies"] = [asdict(r) for r in ex.adjacencies]
    if ex.vp_names:
        out["vp_names"] = {str(k): v for k, v in ex.vp_names.items()}
    return out


def _extras_from(meta: dict, arrays: dict):
    from .map_extras import AdjRow, MapExtras
    kw: dict = {}
    if "rail_edges" in meta:
        kw["rail_edges"] = {(int(a), int(b)): int(lv) for a, b, lv in meta["rail_edges"]}
    if "supply_nodes" in meta:
        kw["supply_nodes"] = tuple(int(p) for p in meta["supply_nodes"])
    if "adjacencies" in meta:
        kw["adjacencies"] = tuple(AdjRow(**r) for r in meta["adjacencies"])
    if "vp_names" in meta:
        kw["vp_names"] = {int(k): v for k, v in meta["vp_names"].items()}
    for key in ("terrain_idx", "terrain_palette", "trees_idx", "trees_palette"):
        if key in arrays:
            kw[key] = arrays[key]
    return MapExtras(**kw)


def save_project(path: str | Path, project: Project) -> None:
    meta = {
        "format": FORMAT,
        "provinces_bmp": project.provinces_bmp,
        "graph": project.graph,
        "preset": project.preset,
        "graph_dirty": project.graph_dirty,
        "export_dir": project.export_dir,
        "nudge_added": project.nudge_added,
        "extras": _extras_json(project.extras),
    }
    defs = [[list(rgb), info] for rgb, info in project.definitions.items()]
    states = []
    for st in project.states.values():
        d = asdict(st)
        d["file"] = str(st.file)
        d["province_buildings"] = {str(k): v for k, v in st.province_buildings.items()}
        d["victory_points"] = {str(k): v for k, v in st.victory_points.items()}
        states.append(d)
    buf = io.BytesIO()
    np.savez_compressed(buf, rgb=project.rgb)
    tmp = Path(str(path) + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("project.json", json.dumps(meta, indent=2))
        z.writestr("definitions.json", json.dumps(defs))
        z.writestr("states.json", json.dumps(states))
        z.writestr("map.npz", buf.getvalue())
        ex = project.extras
        arrays = {k: getattr(ex, k) for k in ("terrain_idx", "terrain_palette", "trees_idx", "trees_palette")
                  if ex is not None and getattr(ex, k) is not None}
        if arrays:
            ebuf = io.BytesIO()
            np.savez_compressed(ebuf, **arrays)
            z.writestr("extras.npz", ebuf.getvalue())
    tmp.replace(path)  # only replace the old file once the new one is complete


def load_project(path: str | Path) -> Project:
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read("project.json"))
        if meta.get("format", 1) > FORMAT:
            raise ValueError("This project was saved by a newer version of the toolbox.")
        defs = {tuple(rgb): info for rgb, info in json.loads(z.read("definitions.json"))}
        states = {}
        for d in json.loads(z.read("states.json")):
            d["file"] = Path(d["file"])
            d["province_buildings"] = {int(k): v for k, v in d.get("province_buildings", {}).items()}
            d["victory_points"] = {int(k): v for k, v in d.get("victory_points", {}).items()}
            known = {k: v for k, v in d.items() if k in State.__dataclass_fields__}
            st = State(**known)
            states[st.id] = st
        rgb = np.load(io.BytesIO(z.read("map.npz")))["rgb"]
        arrays = {}
        if "extras.npz" in z.namelist():
            with np.load(io.BytesIO(z.read("extras.npz"))) as npz:
                arrays = {k: npz[k] for k in npz.files}
        extras = _extras_from(meta.get("extras") or {}, arrays)
    return Project(meta["provinces_bmp"], rgb, defs, states, meta.get("graph") or {}, meta.get("preset", ""),
                   bool(meta.get("graph_dirty")), meta.get("export_dir", ""), meta.get("nudge_added") or {},
                   extras)
