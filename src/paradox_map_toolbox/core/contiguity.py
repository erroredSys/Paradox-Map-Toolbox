"""Connected-component helpers: making regions contiguous and finding fragments."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def quantize_ids(cells: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Turn a float ID field into integer region IDs 0..n-1 inside `region`, -1 outside."""
    ids = np.full(region.shape, -1, dtype=np.int64)
    if region.any():
        _, inv = np.unique(np.round(np.broadcast_to(cells, region.shape)[region], 6), return_inverse=True)
        ids[region] = inv
    return ids


def _padded(sl: tuple[slice, slice], pad: int, shape) -> tuple[slice, slice]:
    return tuple(slice(max(s.start - pad, 0), min(s.stop + pad, n)) for s, n in zip(sl, shape))


def split_fragments(ids: np.ndarray, water: np.ndarray | None = None, bridge_gap: int = 0) -> np.ndarray:
    """Give every 4-connected piece of each ID its own ID. With `water` and bridge_gap > 0,
    pieces of the same ID separated by at most bridge_gap pixels of water stay together."""
    out = np.full(ids.shape, -1, dtype=np.int64)
    next_id = 0
    bridging = water is not None and bridge_gap > 0
    for v, sl in enumerate(ndimage.find_objects(ids + 1)):
        if sl is None:
            continue
        if bridging:
            sl = _padded(sl, bridge_gap, ids.shape)
        sub = ids[sl] == v
        if bridging:
            reach = ndimage.binary_dilation(sub, iterations=bridge_gap) & water[sl]
            lab, n = ndimage.label(sub | reach)
            lab = np.where(sub, lab, 0)
        else:
            lab, n = ndimage.label(sub)
        if n == 0:
            continue
        used = np.unique(lab[lab > 0])
        remap = np.zeros(n + 1, dtype=np.int64)
        remap[used] = np.arange(next_id, next_id + len(used))
        target = out[sl]
        target[sub] = remap[lab[sub]]
        next_id += len(used)
    return out


def merge_small(ids: np.ndarray, min_size: int, passes: int = 4, barriers: list | None = None,
                zones: np.ndarray | None = None, max_size: float = 0) -> np.ndarray:
    """Merge regions smaller than min_size pixels into the neighbour they share the most border with.
    With barriers ((near, side) per drawn line), a region never merges across a line; with zones
    (a Bounds region per pixel), only into a neighbour in its own zone.

    With max_size > 0 (balanced merging), a region instead joins its smallest neighbour that it
    shares a real stretch of border with, and only if the result stays within max_size pixels,
    so small regions pair up rather than all piling onto one big neighbour. A region with a
    single neighbour (an enclave) still joins it."""
    out = ids.copy()
    if min_size <= 1:
        return out
    for _ in range(passes):  # a few passes, since merging can leave new small regions
        sizes = np.bincount(out[out >= 0]) if (out >= 0).any() else np.zeros(0, int)
        small = [int(i) for i in np.argsort(sizes) if 0 < sizes[i] < min_size]
        if not small:
            break
        slices = ndimage.find_objects(out + 1)
        changed = False
        live = sizes.astype(np.int64).copy()  # sizes as merges happen during this pass
        for v in small:
            if v >= len(slices) or slices[v] is None:
                continue
            sl = _padded(slices[v], 1, out.shape)
            sub = out[sl]
            me = sub == v
            if not me.any():
                continue
            ring = ndimage.binary_dilation(me) & ~me & (sub >= 0)
            for near, side in barriers or ():
                nb, sd = near[sl], side[sl]
                mine = me & nb
                if mine.any():
                    ring &= ~(nb & (sd != (sd[mine].mean() > 0.5)))
            if zones is not None and ring.any():
                zsub = zones[sl]
                zv, zc = np.unique(zsub[me], return_counts=True)
                ring &= zsub == zv[np.argmax(zc)]
            if not ring.any():
                continue  # isolated (e.g. island) or walled in by a line: nothing to merge into
            neighbours, counts = np.unique(sub[ring], return_counts=True)
            if max_size > 0 and len(neighbours) > 1:
                if live[v] >= min_size:
                    continue  # already grown past the cutoff by a merge earlier in this pass
                real = counts >= max(2, 0.25 * counts.max())  # not just a corner touch
                if not real.any():  # only 1-pixel touches (e.g. a 1-pixel province): take any
                    real = counts == counts.max()
                cand = neighbours[real]
                result = live[cand] + live[v]
                if result.min() > max_size:
                    continue  # every merge would make an oversized province: let it grow instead
                into = int(cand[np.argmin(result)])
            else:
                into = int(neighbours[np.argmax(counts)])
            sub[me] = into
            if into < len(live):
                live[into] += live[v]
            live[v] = 0
            changed = True
        if not changed:
            break
    # Renumber 0..n-1
    valid = out >= 0
    if valid.any():
        _, inv = np.unique(out[valid], return_inverse=True)
        out[valid] = inv
    return out


def fragment_counts(ids: np.ndarray) -> dict[int, int]:
    """IDs (>= 0) that consist of more than one 4-connected piece -> number of pieces."""
    result = {}
    for v, sl in enumerate(ndimage.find_objects(ids + 1)):
        if sl is None:
            continue
        _, n = ndimage.label(ids[sl] == v)
        if n > 1:
            result[v] = n
    return result


def x_crossings(labels: np.ndarray) -> np.ndarray:
    """Points (x, y) where four different provinces meet at one pixel corner, which HoI4 rejects."""
    a, b = labels[:-1, :-1], labels[:-1, 1:]
    c, d = labels[1:, :-1], labels[1:, 1:]
    m = (a != b) & (a != c) & (a != d) & (b != c) & (b != d) & (c != d)
    ys, xs = np.nonzero(m)
    return np.stack([xs + 1, ys + 1], axis=1)


_PAIRS = (((0, 0), (0, 1)), ((0, 0), (1, 0)), ((0, 1), (1, 1)), ((1, 0), (1, 1)))


def fix_x_crossings(ids: np.ndarray, region: np.ndarray, existing: np.ndarray | None = None, max_iter: int = 8,
                    zones: np.ndarray | None = None) -> np.ndarray:
    """Remove X-crossings by giving one generated pixel of each crossing the ID of its generated
    neighbour in the same 2x2 block. Existing provinces outside the region are never changed.
    With zones (a Bounds region per pixel), a pixel only takes the ID of a neighbour in its zone."""
    out = ids.copy()
    for _ in range(max_iter):
        top = int(out.max()) + 1 if (out >= 0).any() else 0
        outside = existing.astype(np.int64) + top if existing is not None else np.full(out.shape, -1, np.int64)
        composite = np.where(region, out, outside)
        pts = x_crossings(composite)
        if not len(pts):
            break
        changed = False
        for x, y in pts.tolist():
            by, bx = y - 1, x - 1
            for (ay, ax), (cy, cx) in _PAIRS:
                p, q = (by + ay, bx + ax), (by + cy, bx + cx)
                if region[p] and region[q] and out[p] != out[q] and (zones is None or zones[p] == zones[q]):
                    out[p] = out[q]
                    changed = True
                    break
        if not changed:
            break
    return out


# ---- Thin parts -----------------------------------------------------------------
# HoI4 needs every bit of a province to be at least 2x2 pixels: 1-pixel-wide strips, single
# pixels and pixels touching their province only diagonally break its border/adjacency maths.


def thick_mask(labels: np.ndarray, k: int = 2) -> np.ndarray:
    """True where a pixel lies inside at least one k x k block of pixels with its own label."""
    h, w = labels.shape
    ok = np.zeros((h, w), dtype=bool)
    if k <= 1:
        ok[:] = True
        return ok
    if h < k or w < k:
        return ok
    hh, ww = h - k + 1, w - k + 1
    base = labels[:hh, :ww]
    uniform = np.ones((hh, ww), dtype=bool)
    for i in range(k):
        for j in range(k):
            if i or j:
                uniform &= labels[i : i + hh, j : j + ww] == base
    for i in range(k):
        for j in range(k):
            ok[i : i + hh, j : j + ww] |= uniform
    return ok


def thin_spots(labels: np.ndarray, where: np.ndarray | None = None, k: int = 2) -> list[tuple[int, int]]:
    """One (x, y) point per connected patch of thin pixels (inside `where`, if given)."""
    thin = ~thick_mask(labels, k)
    if where is not None:
        thin &= where
    if not thin.any():
        return []
    lab, n = ndimage.label(thin, structure=np.ones((3, 3), bool))
    spots = []
    for sl in ndimage.find_objects(lab):
        spots.append((sl[1].start, sl[0].start))
    return spots


def _composite(ids: np.ndarray, region: np.ndarray, existing: np.ndarray | None) -> np.ndarray:
    top = int(ids.max()) + 1 if (ids >= 0).any() else 0
    outside = existing.astype(np.int64) + top if existing is not None else np.full(ids.shape, -1, np.int64)
    return np.where(region, ids, outside)


_N4 = ((0, 1), (0, -1), (1, 0), (-1, 0))


def _nb(a: np.ndarray, dy: int, dx: int, fill) -> np.ndarray:
    """out[y, x] = a[y + dy, x + dx], `fill` outside the array."""
    out = np.full_like(a, fill)
    h, w = a.shape
    out[max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)] = a[max(0, dy) : h + min(0, dy), max(0, dx) : w + min(0, dx)]
    return out


def _thick_at(comp: np.ndarray, ys: np.ndarray, xs: np.ndarray, k: int) -> np.ndarray:
    """thick_mask(comp, k)[ys, xs], computed only at those pixels."""
    h, w = comp.shape
    me = comp[ys, xs]
    ok = np.zeros(len(ys), dtype=bool)
    for oy in range(k):
        for ox in range(k):
            y0, x0 = ys - oy, xs - ox
            uniform = (y0 >= 0) & (x0 >= 0) & (y0 + k <= h) & (x0 + k <= w)
            cy0, cx0 = np.clip(y0, 0, h - k), np.clip(x0, 0, w - k)
            for i in range(k):
                for j in range(k):
                    uniform &= comp[cy0 + i, cx0 + j] == me
            ok |= uniform
    return ok


def small_bumps(comp: np.ndarray, thick: np.ndarray, max_run: int) -> np.ndarray:
    """Thin pixels that may stay: runs of at most max_run directly (4-)connected thin pixels of
    one province that hang off a thick part of that same province, like a 1-pixel bump on a
    border. Removing them is what flattens borders into straight, blocky edges."""
    out = np.zeros(comp.shape, dtype=bool)
    if max_run <= 0:
        return out
    thin = ~thick & (comp >= 0)
    if not thin.any():
        return out
    pieces = split_fragments(np.where(thin, comp, -1))
    sizes = np.bincount(pieces[pieces >= 0])
    attached = np.zeros(len(sizes), dtype=bool)
    for dy, dx in _N4:
        m = thin & _nb(thick, dy, dx, False) & (_nb(comp, dy, dx, -1) == comp)
        attached[pieces[m]] = True
    keep = (sizes <= max_run) & attached
    out[pieces >= 0] = keep[pieces[pieces >= 0]]
    return out


def remove_thin(ids: np.ndarray, region: np.ndarray, existing: np.ndarray | None = None,
                k: int = 2, max_iter: int = 40, sides: tuple | None = None, allow_bumps: int = 0) -> np.ndarray:
    """Make every generated pixel part of a k x k block of its own province.

    First, thin pixels join the neighbouring generated province most of their 'thick'
    neighbours belong to (thick pixels never turn thin by this, so it only shrinks the
    problem). Pixels that stay stuck (e.g. a lone pixel wedged between three provinces) get a
    whole k x k block painted around them with the province that already owns most of it.
    Existing provinces outside the region are never changed.

    Only the thin pixels and their surroundings are looked at after the first pass, so the
    cost depends on how many thin pixels there are, not on the size of the area.

    sides = (code, care) from side_codes: pixels never move to a province across a drawn line.
    allow_bumps: runs of up to this many thin pixels hanging off their province are left alone
    (see small_bumps), so borders keep small irregularities."""
    out = ids.copy()
    if k <= 1:
        return out
    h, w = out.shape
    comp = _composite(out, region, existing)
    thick = thick_mask(comp, k)
    allowed = small_bumps(comp, thick, allow_bumps)
    ys, xs = np.nonzero(region & ~thick & ~allowed & (out >= 0))
    last_bad = None
    span = np.arange(-(k - 1), k)
    for _ in range(max_iter):
        n_bad = len(ys)
        if not n_bad:
            break
        if last_bad is not None and n_bad >= last_bad:
            bad = np.zeros(out.shape, dtype=bool)
            bad[ys, xs] = True
            painted = _paint_blocks(out, bad, region, k, sides)
            if not painted:
                break
            # Painting can thin out pixels next to the painted blocks: recheck around them.
            py, px = np.array(painted).T
            box = np.arange(-(k - 1), 2 * k - 1)
            ay = (py[:, None, None] + box[None, :, None]).repeat(len(box), axis=2).ravel()
            ax = (px[:, None, None] + box[None, None, :]).repeat(len(box), axis=1).ravel()
            keep = (ay >= 0) & (ax >= 0) & (ay < h) & (ax < w)
            flat = np.unique(np.concatenate([ay[keep] * w + ax[keep], ys * w + xs]))
            ay, ax = flat // w, flat % w
            comp[ay, ax] = np.where(region[ay, ax], out[ay, ax], comp[ay, ax])
            thick[ay, ax] = _thick_at(comp, ay, ax, k)
            sel = region[ay, ax] & ~thick[ay, ax] & ~allowed[ay, ax] & (out[ay, ax] >= 0)
            ys, xs = ay[sel], ax[sel]
            last_bad = None
            continue
        last_bad = n_bad
        labs, oks = [], []
        me = out[ys, xs]
        for dy, dx in _N4:
            ny, nx = ys + dy, xs + dx
            inb = (ny >= 0) & (nx >= 0) & (ny < h) & (nx < w)
            ny, nx = np.clip(ny, 0, h - 1), np.clip(nx, 0, w - 1)
            lab = np.where(inb, out[ny, nx], -1)
            labs.append(lab)
            ok = inb & region[ny, nx] & thick[ny, nx] & (lab >= 0) & (lab != me)
            if sides is not None:
                code, care = sides
                ok &= ((code[ys, xs] ^ code[ny, nx]) & care[ys, xs] & care[ny, nx]) == 0
            oks.append(ok)
        score = np.stack([sum((o2 & (l2 == l1)).astype(np.int8) for o2, l2 in zip(oks, labs)) * o1
                          for o1, l1 in zip(oks, labs)])
        move = score.max(axis=0) > 0
        if not move.any():
            last_bad = n_bad  # nothing to vote for: go straight to painting next time
            continue
        new = np.choose(score.argmax(axis=0), labs)
        my, mx = ys[move], xs[move]
        out[my, mx] = new[move]
        comp[my, mx] = new[move]
        # Thickness can only change near moved pixels: update it there.
        ay = (my[:, None, None] + span[None, :, None]).repeat(len(span), axis=2).ravel()
        ax = (mx[:, None, None] + span[None, None, :]).repeat(len(span), axis=1).ravel()
        keep = (ay >= 0) & (ax >= 0) & (ay < h) & (ax < w)
        flat = np.unique(ay[keep] * w + ax[keep])
        ay, ax = flat // w, flat % w
        thick[ay, ax] = _thick_at(comp, ay, ax, k)
        still = ~thick[ys, xs]
        ys, xs = ys[still], xs[still]
    return out


def _paint_blocks(out: np.ndarray, bad: np.ndarray, region: np.ndarray, k: int,
                  sides: tuple | None = None) -> list[tuple[int, int]]:
    """For each stuck thin pixel, paint the k x k block around it (fully inside the region)
    that is already most one province with that province. Works in place; returns the
    top-left corners of the painted blocks."""
    h, w = out.shape
    changed = []
    for y, x in zip(*np.nonzero(bad)):
        if out[y, x] < 0:
            continue
        best = None
        for oy in range(k):
            for ox in range(k):
                y0, x0 = y - oy, x - ox
                if y0 < 0 or x0 < 0 or y0 + k > h or x0 + k > w:
                    continue
                if not region[y0 : y0 + k, x0 : x0 + k].all():
                    continue
                if sides is not None and not _one_side(sides, y0, x0, k):
                    continue  # a drawn line runs through this block
                vals, counts = np.unique(out[y0 : y0 + k, x0 : x0 + k], return_counts=True)
                i = int(np.argmax(counts))
                if counts[i] == k * k:
                    best = None  # already thick (an earlier paint fixed it)
                    break
                if best is None or counts[i] > best[0]:
                    best = (counts[i], vals[i], y0, x0)
            else:
                continue
            break
        if best is not None:
            _, v, y0, x0 = best
            out[y0 : y0 + k, x0 : x0 + k] = v
            changed.append((y0, x0))
    return changed


def fix_x_crossings_thick(ids: np.ndarray, region: np.ndarray, existing: np.ndarray | None = None,
                          k: int = 2, sides: tuple | None = None) -> np.ndarray:
    """Like fix_x_crossings, but instead of moving one pixel (which leaves a 1-pixel bump) it
    extends a neighbouring province over a whole k x k block in one corner of the crossing,
    so the fix doesn't create a thin part. With sides (side_codes), never across a drawn line."""
    out = ids.copy()
    h, w = out.shape
    comp = _composite(out, region, existing)
    for x, y in x_crossings(comp).tolist():
        cy, cx = y, x  # the corner between rows cy-1/cy and columns cx-1/cx
        quads = {(-1, -1): (cy - k, cx - k), (-1, 0): (cy - k, cx), (0, -1): (cy, cx - k), (0, 0): (cy, cx)}
        px = {q: (cy + q[0], cx + q[1]) for q in quads}
        if not any(region[p] for p in px.values()):
            continue
        vals = [comp[p] for p in px.values()]
        if len(set(vals)) < 4:
            continue  # an earlier fix already removed this one
        best = None
        for q, (y0, x0) in quads.items():
            if y0 < 0 or x0 < 0 or y0 + k > h or x0 + k > w or not region[y0 : y0 + k, x0 : x0 + k].all():
                continue
            if sides is not None and not _one_side(sides, y0, x0, k):
                continue
            for nq in ((q[0], -1 - q[1]), (-1 - q[0], q[1])):  # horizontal and vertical neighbour
                if not region[px[nq]]:
                    continue
                if sides is not None:
                    code, care = sides
                    if (code[px[nq]] ^ code[y0, x0]) & care[px[nq]] & care[y0, x0]:
                        continue  # that neighbour is across a drawn line
                v = out[px[nq]]
                cost = int((out[y0 : y0 + k, x0 : x0 + k] != v).sum())
                if best is None or cost < best[0]:
                    best = (cost, v, y0, x0)
        if best is None:
            continue  # wedged against existing provinces: fall back to a single-pixel move
        _, v, y0, x0 = best
        out[y0 : y0 + k, x0 : x0 + k] = v
        comp[y0 : y0 + k, x0 : x0 + k] = v
    return out


def _resplit(out: np.ndarray, before: np.ndarray) -> np.ndarray:
    """split_fragments, but only for the provinces that changed since `before` (much faster
    when a fix touched a few hundred pixels of a big area). New pieces get new IDs."""
    diff = out != before
    if not diff.any():
        return out
    touched = np.unique(np.concatenate([out[diff], before[diff]]))
    touched = touched[touched >= 0]
    res = out.copy()
    next_id = int(out.max()) + 1
    objects = ndimage.find_objects(out + 1)
    for v in touched.tolist():
        if v >= len(objects) or objects[v] is None:
            continue
        sl = objects[v]
        sub = out[sl] == v
        lab, n = ndimage.label(sub)
        if n <= 1:
            continue
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        keep = int(sizes.argmax())  # the biggest piece keeps the ID
        target = res[sl]
        for piece in range(1, n + 1):
            if piece != keep:
                target[lab == piece] = next_id
                next_id += 1
    return res


def clean_provinces(ids: np.ndarray, region: np.ndarray, existing: np.ndarray | None = None,
                    k: int = 2, min_size: int = 8, fix_x: bool = True, rounds: int = 6,
                    lines: list | None = None, allow_bumps: int = 0, zones: np.ndarray | None = None) -> np.ndarray:
    """Remove thin parts, re-split detached pieces, merge tiny ones, and (optionally) fix
    X-crossings, repeating while one fix creates work for the other. With lines (line_sides
    of drawn cut lines), every fix is re-cut along the lines so no province ends up across one.
    allow_bumps: leave runs of up to this many thin pixels that hang off their province.
    zones: a Bounds region per pixel; no pixel ever moves to a province in another zone."""
    size = max(min_size, k * k)
    barriers = line_barriers(lines) if lines else None
    codes = side_codes(barriers, zones) if (barriers or zones is not None) else None

    def recut(o):
        if zones is not None:
            o = split_zones(o, zones, region)
        if lines:
            o = cut_along_lines(o, lines, region)
        return merge_small(o, size, barriers=barriers, zones=zones) if (lines or zones is not None) else o

    out = recut(split_fragments(ids))
    best = None
    for i in range(rounds):
        prev = out
        out = recut(_resplit(remove_thin(out, region, existing, k, sides=codes, allow_bumps=allow_bumps), prev))
        out = merge_small(out, size, barriers=barriers, zones=zones)
        if fix_x:
            prev = out
            out = fix_x_crossings_thick(out, region, existing, max(k, 1), sides=codes)
            if i == rounds - 1:  # last resort for crossings no block fits around
                out = fix_x_crossings(out, region, existing, max_iter=16, zones=zones)
            out = recut(_resplit(out, prev))
        comp = _composite(out, region, existing)
        thick = thick_mask(comp, k)
        problems = int((region & ~thick & ~small_bumps(comp, thick, allow_bumps) & (out >= 0)).sum())
        if fix_x:
            problems += _crossings_touch(comp, region)
        # Stop when clean, or when a round no longer helps (what's left is usually wedged
        # against the area's own border, where nothing generated can fix it).
        if problems == 0 or (best is not None and problems >= best):
            break
        best = problems
    return out


def _crossings_touch(comp: np.ndarray, region: np.ndarray) -> int:
    """Number of X-crossings with at least one generated pixel around them."""
    return sum(1 for x, y in x_crossings(comp).tolist() if region[y - 1 : y + 1, x - 1 : x + 1].any())


def line_barriers(lines: list, reach: int = 2) -> list:
    """(pixels within reach of the line, side of the line) per drawn line, for merge_small."""
    return [(ndimage.binary_dilation(touch, iterations=reach), side) for touch, side in lines]


def cut_along_lines(ids: np.ndarray, lines: list, region: np.ndarray, reach: int = 2) -> np.ndarray:
    """Split every province that lies on both sides of a drawn line (line_sides output), near
    the line itself. Beyond a line's end the cut carries straight on, but only through the
    provinces that really cross the line, so a dangling line doesn't cut anything past its end."""
    if not lines:
        return ids
    out = np.where(region, ids, -1).astype(np.int64)
    n = int(out.max()) + 1
    if n <= 0:
        return out
    bits = np.zeros(out.shape, dtype=np.int64)
    valid = out >= 0
    for l, (touch, side) in enumerate(lines[:62]):
        near = ndimage.binary_dilation(touch, iterations=reach) & valid
        on = np.bincount(out[near & side], minlength=n) > 0
        off = np.bincount(out[near & ~side], minlength=n) > 0
        cross = on & off
        if cross.any():
            bits |= (cross[np.maximum(out, 0)] & side & valid).astype(np.int64) << l
    if not bits.any():
        return ids
    return split_fragments(quantize_ids((out * (int(bits.max()) + 1) + bits).astype(np.float64), region))


def side_codes(barriers: list | None, zones: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel: which side of each line it is on (bit per line) and near which lines it is.
    With zones (a Bounds region per pixel), the low bits hold the zone and always count, so two
    pixels in different zones look like pixels on two sides of a line everywhere."""
    shape = barriers[0][0].shape if barriers else np.shape(zones)
    code = np.zeros(shape, dtype=np.int64)
    care = np.zeros_like(code)
    zb = 0
    if zones is not None:
        _, z = np.unique(zones, return_inverse=True)
        z = z.reshape(shape).astype(np.int64)
        zb = max(1, int(z.max()).bit_length())
        code |= z
        care |= (1 << zb) - 1
    for l, (near, side) in enumerate((barriers or [])[:max(0, 62 - zb)]):
        code |= side.astype(np.int64) << (l + zb)
        care |= near.astype(np.int64) << (l + zb)
    return code, care


def split_zones(ids: np.ndarray, zones: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Give every piece of a province in a different Bounds zone its own ID (renumbers)."""
    valid = (ids >= 0) & region
    if not valid.any():
        return ids
    _, z = np.unique(zones[valid], return_inverse=True)
    pair = np.full(ids.shape, -1.0)
    pair[valid] = ids[valid].astype(np.float64) * (int(z.max()) + 1) + z
    return split_fragments(quantize_ids(pair, valid))


def _one_side(sides: tuple, y0: int, x0: int, k: int) -> bool:
    code, care = sides
    c, m = code[y0 : y0 + k, x0 : x0 + k], care[y0 : y0 + k, x0 : x0 + k]
    ones = np.bitwise_or.reduce((c & m).ravel())
    zeros = np.bitwise_or.reduce((~c & m).ravel())
    return not (ones & zeros)
