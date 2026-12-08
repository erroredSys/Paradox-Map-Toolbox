"""Preview images for the properties panel: regenerated provinces and state splits."""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import numpy as np

from .map_data import State
from .map_model import MapModel, Selection
from .nodes.graph import Graph, combine_zones
from .contiguity import (clean_provinces, cut_along_lines, fix_x_crossings, fragment_counts, quantize_ids,
                         split_fragments, split_zones, thick_mask, thin_spots, x_crossings)
from .nodes.types import EvalContext
from .province_colors import allocate_colors
from .split import split_state

DIM = 0.3
GROUP_COLORS = np.array(
    [(230, 159, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66), (0, 114, 178),
     (213, 94, 0), (204, 121, 167), (150, 220, 120), (180, 140, 255), (255, 120, 120)],
    dtype=np.float64,
)


def _borders(labels: np.ndarray) -> np.ndarray:
    b = np.zeros(labels.shape, dtype=bool)
    b[:, 1:] |= labels[:, 1:] != labels[:, :-1]
    b[1:, :] |= labels[1:, :] != labels[:-1, :]
    return b


@dataclass
class GeneratedRegion:
    ids: np.ndarray          # new province index per sample, -1 outside the region
    colors: np.ndarray       # (count, 3) uint8 unique colours, one per new province
    x0: int
    y0: int
    step: int                # 1 = full resolution
    issues: list[str]
    warnings: list[str] = field(default_factory=list)  # advice, not errors in this result

    @property
    def count(self) -> int:
        return len(self.colors)


def _province_majority(ids: np.ndarray, st: np.ndarray) -> np.ndarray:
    """Per pixel, the label (e.g. state) most of its province has (-1 outside the provinces)."""
    out = np.full(ids.shape, -1, dtype=np.int64)
    valid = ids >= 0
    if not valid.any():
        return out
    pairs, counts = np.unique(np.stack([ids[valid], st[valid]], axis=1), axis=0, return_counts=True)
    best = np.full(int(ids.max()) + 1, -1, dtype=np.int64)
    order = np.lexsort((counts, pairs[:, 0]))  # per province, its biggest share last
    best[pairs[order, 0]] = pairs[order, 1]
    out[valid] = best[ids[valid]]
    return out


def _stable_seed(selection: Selection) -> int:
    return zlib.crc32(f"{selection.kind}:{selection.key}".encode())


def generate_region(model: MapModel, selection: Selection, graph: Graph,
                    max_pixels: float = 4_000_000, on_node=None, cancelled=None,
                    preview: bool = False, previous: GeneratedRegion | None = None) -> GeneratedRegion | None:
    """Run the node graph over the selection and check the result like HoI4 would."""
    cropped = model.mask(selection, pad=2)
    if cropped is None:
        return None
    mask, x0, y0 = cropped
    h, w = mask.shape
    step = max(1, int(np.ceil(np.sqrt(h * w / max_pixels))))
    region = mask[::step, ::step]
    inv = model.index.inverse[y0 : y0 + h : step, x0 : x0 + w : step]
    water = model.water_of[inv]
    gy, gx = np.meshgrid(np.arange(0, h, step) + y0 + 0.5, np.arange(0, w, step) + x0 + 0.5, indexing="ij")
    ctx = EvalContext(gx, gy, region, water, inv, float(step * step), model.density_stats(), on_node, cancelled, preview,
                      model=model)
    result = graph.evaluate(ctx)
    if on_node is not None:
        on_node("checks")
    ctx.check()
    ids = quantize_ids(result["cells"], region)
    # Bounds (regions and drawn cut lines): no province may end up across one, here either.
    zones, lines = graph.output_bounds(ctx)
    if selection.kind in ("country", "countries", "states"):
        # New provinces must not cross state borders: split them along the existing states.
        st = model.state_of[inv].astype(np.int64)
        pair = np.where(region, ids * (int(st.max()) + 2) + st + 1, -1)
        ids = split_fragments(quantize_ids(pair.astype(np.float64), region))
        # Cutting along state borders can create X-crossings (a cell border meeting a diagonal
        # state border); moving single pixels fixes them and only nudges the state border.
        ids = cut_along_lines(split_fragments(fix_x_crossings(ids, region, inv)), lines, region)
        zones = st if zones is None else combine_zones(zones, st)
    if zones is not None:
        # From here on, the clean-up below must not move pixels across a state border or Bounds
        # region either. Each province counts as lying where most of it is, so single pixels
        # nudged over a border (to fix X-crossings) stay with their province.
        zones = _province_majority(ids, zones)
    if selection.kind in ("country", "countries", "states") or lines:
        thin_node = next((n for n in graph.nodes_feeding() if n.type.type_id == "filter_thin"), None)
        if thin_node is not None and not (preview and thin_node.params.get("skip_in_preview")):  # the cut can also leave thin slivers along state and drawn borders
            k = max(1, int(round(int(thin_node.params["min_width"]) / step)))
            ids = clean_provinces(ids, region, inv, k, int(np.ceil(int(thin_node.params["min_size"]) / step ** 2)),
                                  bool(thin_node.params["fix_x_crossings"]), lines=lines,
                                  allow_bumps=int(thin_node.params.get("allow_bumps", 0)) if step == 1 else 0,
                                  zones=zones)
    if zones is not None:
        ids = split_zones(ids, zones, region)
    if lines:
        ids = cut_along_lines(ids, lines, region)
    count = int(ids.max()) + 1 if (ids >= 0).any() else 0

    issues: list[str] = []
    warnings = graph.output_warnings()
    if preview and any(n.type.type_id == "filter_thin" and n.params.get("skip_in_preview") for n in graph.nodes_feeding()):
        warnings.append("Filter Thin Parts is set to skip live previews: this preview shows the provinces "
                        "before filtering. It runs when you Generate/Regenerate.")
    frags = fragment_counts(ids)
    if frags:
        issues.append(
            f"{len(frags)} new province(s) are split into several pieces with the same ID "
            "(add a Make Contiguous node before the output)."
        )
    if step == 1:
        composite = np.where(region, ids + len(model.index.colors), inv.astype(np.int64))
        pts = x_crossings(composite)
        if len(pts):
            # Only report crossings this generation creates, not ones already in the map.
            already = {tuple(p) for p in x_crossings(inv).tolist()}
            touching = [
                (x + x0, y + y0) for x, y in pts.tolist()
                if (x, y) not in already and region[max(y - 1, 0) : y + 1, max(x - 1, 0) : x + 1].any()
            ]
            if touching:
                sample = ", ".join(f"({x}, {y})" for x, y in touching[:10])
                more = f" and {len(touching) - 10} more" if len(touching) > 10 else ""
                issues.append(f"{len(touching)} X-crossing(s) in the generated provinces at {sample}{more}.")
        # Where the selected area itself is thinner than 2 px (its existing border), no
        # generated province can fit; that's reported separately, as it can't be fixed here.
        shape_only = np.where(region, len(model.index.colors) * 2, inv.astype(np.int64))
        thin_here = region & ~thick_mask(composite)
        inherent = thin_here & ~thick_mask(shape_only)
        wedged = np.zeros_like(region)
        if lines:
            # A drawn line running within 2 px of the area's border leaves no room for a 2x2
            # province between them: that's the drawing, not something generation can fix.
            from scipy import ndimage
            edge = ndimage.binary_dilation(~region, iterations=2)
            for touch, _ in lines:
                wedged |= thin_here & edge & ndimage.binary_dilation(touch, iterations=2)
            wedged &= ~inherent
        spots = thin_spots(composite, region & ~inherent & ~wedged)
        squeezed = thin_spots(composite, wedged) if wedged.any() else []
        if squeezed:
            at = ", ".join(f"({x + x0}, {y + y0})" for x, y in squeezed[:6]) + (" ..." if len(squeezed) > 6 else "")
            warnings.append(f"A drawn cut line runs within 2 px of the area's border at {at}, so the province "
                            "squeezed between them is thinner than 2 px there; move the line a little to fix it.")
        own = thin_spots(shape_only, region)
        if own:
            at = ", ".join(f"({x + x0}, {y + y0})" for x, y in own[:6]) + (" ..." if len(own) > 6 else "")
            warnings.append(f"The selected area's own border is narrower than 2 px in {len(own)} spot(s) at {at}, "
                            "so provinces there can't be made 2x2; fix those by hand.")
        if spots:
            sample = ", ".join(f"({x + x0}, {y + y0})" for x, y in spots[:10])
            more = f" and {len(spots) - 10} more" if len(spots) > 10 else ""
            fix = "" if any(n.type.type_id == "filter_thin" for n in graph.nodes_feeding()) else " (add a Filter Thin Parts node)"
            issues.append(f"{len(spots)} thin spot(s) narrower than 2 px (HoI4 needs 2x2) at {sample}{more}{fix}.")
    else:
        issues.append(f"Preview is downsampled {step}x, so X-crossings and thin parts aren't checked.")

    colors = stable_colors(ids, count, x0, y0, step, previous, model.used_colors(), _stable_seed(selection))
    return GeneratedRegion(ids, colors, x0, y0, step, issues, warnings)


def stable_colors(ids: np.ndarray, count: int, x0: int, y0: int, step: int,
                  previous: GeneratedRegion | None, used: set[int], seed: int) -> np.ndarray:
    """Colours for the new provinces. With the previous result for the same selection, each new
    province keeps the colour of the previous province it overlaps most (one to one, biggest
    overlaps first), so a small graph change only recolours the provinces that really changed."""
    if previous is None or previous.x0 != x0 or previous.y0 != y0 or count == 0:
        return allocate_colors(count, used, seed)
    h, w = ids.shape
    py = np.minimum(np.arange(h) * step // previous.step, previous.ids.shape[0] - 1)
    px = np.minimum(np.arange(w) * step // previous.step, previous.ids.shape[1] - 1)
    prev = previous.ids[np.ix_(py, px)]
    ok = (ids >= 0) & (prev >= 0)
    colors = np.zeros((count, 3), dtype=np.uint8)
    assigned = np.zeros(count, dtype=bool)
    if ok.any():
        pairs, counts = np.unique(np.stack([ids[ok], prev[ok]], axis=1), axis=0, return_counts=True)
        taken: set[int] = set()
        for i in np.argsort(-counts, kind="stable").tolist():
            k, j = int(pairs[i, 0]), int(pairs[i, 1])
            if not assigned[k] and j not in taken and j < len(previous.colors):
                colors[k] = previous.colors[j]
                assigned[k] = True
                taken.add(j)
    rest = int((~assigned).sum())
    if rest:
        c = previous.colors.astype(np.int64)
        reserved = set(used) | set(((c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]).tolist())
        colors[~assigned] = allocate_colors(rest, reserved, seed + 1)
    return colors


def regenerate_preview(model: MapModel, region: GeneratedRegion, layer: np.ndarray) -> np.ndarray:
    """The generated provinces in their real (unique) colours; the rest of the crop dimmed.
    No outlines or blending: what you see is exactly what would be written to provinces.bmp."""
    s = region.step
    h, w = region.ids.shape
    background = layer[region.y0 : region.y0 + h * s : s, region.x0 : region.x0 + w * s : s][:h, :w]
    out = (background.astype(np.float64) * DIM).astype(np.uint8)
    inside = region.ids >= 0
    out[inside] = region.colors[region.ids[inside]]
    return out


def split_preview_many(model: MapModel, states: list[State], weights: list[float]):
    """split_preview for several states at once (each split with the same shares), over the
    area they cover together. Every resulting state gets its own colour and a dark outline.
    Returns (RGB image, provinces per share summed over the states, provinces per new state)."""
    if len(states) == 1:
        result = split_preview(model, states[0], weights)
        return None if result is None else (result[0], result[1], result[1])
    sel = Selection("states", tuple(s.id for s in states))
    cropped = model.mask(sel, pad=2)
    if cropped is None:
        return None
    mask, X0, Y0 = cropped
    H, W = mask.shape
    group_img = np.full((H, W), -1, dtype=np.int64)
    pid_all = np.full((H, W), -1, dtype=np.int64)
    per_share: list[int] = []
    per_state: list[int] = []
    for st in states:
        result = split_state(model, st, weights)
        if result is None:
            continue
        groups, pid_img, x0, y0 = result
        h, w = pid_img.shape
        ox, oy = x0 - X0, y0 - Y0
        win = (slice(max(oy, 0), min(oy + h, H)), slice(max(ox, 0), min(ox + w, W)))
        sub = pid_img[win[0].start - oy : win[0].stop - oy, win[1].start - ox : win[1].stop - ox]
        inside = sub >= 0
        lut_ids = np.array(list(groups.keys()), dtype=np.int64)
        lut_groups = np.array(list(groups.values()), dtype=np.int64)
        order = np.argsort(lut_ids)
        pos = np.clip(np.searchsorted(lut_ids[order], np.where(inside, sub, lut_ids.min())), 0, len(order) - 1)
        g = lut_groups[order][pos]
        group_img[win][inside] = (g + len(per_state))[inside]  # a unique number per new state
        pid_all[win][inside] = sub[inside]
        k = max(groups.values()) + 1 if groups else 0
        for i in range(k):
            n = sum(1 for v in groups.values() if v == i)
            per_state.append(n)
            if i < len(per_share):
                per_share[i] += n
            else:
                per_share.append(n)
    inside = group_img >= 0
    # Colour new states so touching ones differ: greedy colouring over their adjacency.
    n = len(per_state)
    adj: list[set[int]] = [set() for _ in range(n)]
    for a, b in ((group_img[:, :-1], group_img[:, 1:]), (group_img[:-1, :], group_img[1:, :])):
        d = (a != b) & (a >= 0) & (b >= 0)
        for p, q in set(zip(a[d].tolist(), b[d].tolist())):
            adj[p].add(q)
            adj[q].add(p)
    color_of = np.zeros(max(n, 1), dtype=np.int64)
    for i in range(n):
        taken = {int(color_of[j]) for j in adj[i] if j < i}
        color_of[i] = next(c for c in range(len(GROUP_COLORS) + n) if c not in taken) % len(GROUP_COLORS)
    img = GROUP_COLORS[color_of[np.clip(group_img, 0, None)]]
    img[_borders(pid_all) & inside] *= 0.75
    edge = _borders(group_img) & inside
    edge[1:, :] |= edge[:-1, :] & inside[1:, :]  # 2 px outline between new states
    edge[:, 1:] |= edge[:, :-1] & inside[:, 1:]
    img[edge] = (25, 25, 25)
    background = model.layers["states"][Y0 : Y0 + H, X0 : X0 + W].astype(np.float64) * DIM
    out = np.where(inside[..., None], img, background)
    return out.astype(np.uint8), per_share, per_state


def split_preview(model: MapModel, state: State, weights: list[float]) -> tuple[np.ndarray, list[int]] | None:
    """Colour each province of the state by the new state it would go to.
    Returns (RGB image, provinces per new state)."""
    result = split_state(model, state, weights)
    if result is None:
        return None
    groups, pid_img, x0, y0 = result
    mask = pid_img >= 0
    k = max(groups.values()) + 1 if groups else 0
    lut_ids = np.array(list(groups.keys()), dtype=np.int64)
    lut_groups = np.array(list(groups.values()), dtype=np.int64)
    order = np.argsort(lut_ids)
    pos = np.searchsorted(lut_ids[order], np.where(mask, pid_img, lut_ids.min()))
    group_img = np.where(mask, lut_groups[order][np.clip(pos, 0, len(order) - 1)], -1)

    img = GROUP_COLORS[np.clip(group_img, 0, None) % len(GROUP_COLORS)]
    prov_border = _borders(pid_img) & mask
    group_border = _borders(group_img) & mask
    img[prov_border] *= 0.75
    img[group_border] = (25, 25, 25)

    h, w = mask.shape
    background = model.layers["states"][y0 : y0 + h, x0 : x0 + w].astype(np.float64) * DIM
    out = np.where(mask[..., None], img, background)
    counts = [sum(1 for g in groups.values() if g == i) for i in range(k)]
    return out.astype(np.uint8), counts
