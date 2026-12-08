"""Bounds: regions that Cell IDs may not cross (states, countries, or drawn regions)."""
from __future__ import annotations

import numpy as np

BOUND_MODES = ("By state", "By country", "By input")


def _grid(x, y):
    h, w = x.shape
    x0, y0 = float(x[0, 0]), float(y[0, 0])
    # Mean spacing: thumbnail samples are picked by rounding down, so neighbouring samples
    # can be e.g. 2 or 3 pixels apart; the first gap alone would drift lines off course.
    sx = abs(float(x[0, -1] - x[0, 0])) / (w - 1) if w > 1 else 1.0
    sy = abs(float(y[-1, 0] - y[0, 0])) / (h - 1) if h > 1 else 1.0
    return x0, y0, sx or 1.0, sy or 1.0


def _reach(x, y) -> float:
    """Half-width that keeps a painted line 8-connected, even where samples are unevenly spaced."""
    gx = np.abs(np.diff(x[0])).max() if x.shape[1] > 1 else 1.0
    gy = np.abs(np.diff(y[:, 0])).max() if y.shape[0] > 1 else 1.0
    return 0.75 * max(float(gx) or 1.0, float(gy) or 1.0)


def rasterize_lines(lines: list, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The cut lines on a regular grid of map coordinates: True where a line is. Lines are
    8-connected at the grid's resolution, so nothing 4-connected can slip through them."""
    h, w = x.shape
    barrier = np.zeros((h, w), dtype=np.float64)
    if h == 0 or w == 0:
        return barrier > 0
    x0, y0, sx, sy = _grid(x, y)
    r = _reach(x, y)
    for line in lines or []:
        pts = np.asarray(line.get("points", []) if isinstance(line, dict) else line, dtype=np.float64).reshape(-1, 2)
        if len(pts) < 2:
            continue
        if np.hypot(*(pts[0] - pts[-1])) > 2 * r:
            # Open line: overshoot both ends a little, so a line drawn up to (not exactly onto)
            # the edge of the area still cuts it. A dangling overshoot inside cuts nothing.
            ext = 3 * max(sx, sy) + 8.0
            def tip(a, b):
                d = a - b
                n = np.hypot(*d)
                return a + d / n * ext if n > 0 else a
            pts = np.vstack([tip(pts[0], pts[1]), pts, tip(pts[-1], pts[-2])])
        for p, q in zip(pts[:-1], pts[1:]):
            paint_segment(barrier, x0, y0, sx, sy, p, q, r, 1.0, x[0], y[:, 0])
    return barrier > 0


def line_regions(lines: list, x: np.ndarray, y: np.ndarray, region: np.ndarray | None = None) -> np.ndarray:
    """Bound regions made by cut lines: the area (inside `region`) on each side of the lines is
    one region, numbered 1, 2, ... A line only cuts where it runs from edge to edge or closes a
    loop; the line's own pixels join the nearest side."""
    from scipy import ndimage
    h, w = x.shape
    inside = np.ones((h, w), dtype=bool) if region is None else np.broadcast_to(region, (h, w))
    barrier = rasterize_lines(lines, x, y)
    lab, _ = ndimage.label(inside & ~barrier)
    if barrier.any() and lab.max() > 0:
        idx = ndimage.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)
        lab = np.where(inside, lab[idx[0], idx[1]], 0)
    return lab.astype(np.float64)


def trace_river(river: np.ndarray, p, q, margin: int = 40, max_steps: int = 300_000) -> list | None:
    """Map-pixel path along river pixels from p to q (both (x, y)), or None if they aren't
    connected by river within a box around them. Simplified to every few pixels."""
    from collections import deque
    h, w = river.shape
    (px, py), (qx, qy) = (int(np.floor(p[0])), int(np.floor(p[1]))), (int(np.floor(q[0])), int(np.floor(q[1])))
    x0, x1 = max(0, min(px, qx) - margin), min(w, max(px, qx) + margin + 1)
    y0, y1 = max(0, min(py, qy) - margin), min(h, max(py, qy) + margin + 1)
    if (x1 - x0) * (y1 - y0) > 4_000_000:
        return None  # points too far apart to follow a river between them; go straight
    sub = river[y0:y1, x0:x1]
    start, goal = (py - y0, px - x0), (qy - y0, qx - x0)
    if not (0 <= start[0] < sub.shape[0] and 0 <= start[1] < sub.shape[1] and sub[start]
            and 0 <= goal[0] < sub.shape[0] and 0 <= goal[1] < sub.shape[1] and sub[goal]):
        return None
    prev = {start: None}
    dq = deque([start])
    steps = 0
    while dq:
        c = dq.popleft()
        steps += 1
        if steps > max_steps:
            return None
        if c == goal:
            path = []
            while c is not None:
                path.append([c[1] + x0 + 0.5, c[0] + y0 + 0.5])
                c = prev[c]
            path = path[::-1]
            return path[::3] + ([path[-1]] if (len(path) - 1) % 3 else [])
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                n = (c[0] + dy, c[1] + dx)
                if (dy or dx) and 0 <= n[0] < sub.shape[0] and 0 <= n[1] < sub.shape[1] and sub[n] and n not in prev:
                    prev[n] = c
                    dq.append(n)
    return None


def snap_to_river(river: np.ndarray, x: float, y: float, distance: float):
    """The nearest river pixel centre within `distance` of (x, y), or None."""
    h, w = river.shape
    d = int(np.ceil(distance))
    xi, yi = int(x), int(y)
    x0, x1, y0, y1 = max(0, xi - d), min(w, xi + d + 1), max(0, yi - d), min(h, yi + d + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    ys, xs = np.nonzero(river[y0:y1, x0:x1])
    if not len(xs):
        return None
    cx, cy = xs + x0 + 0.5, ys + y0 + 0.5
    d2 = (cx - x) ** 2 + (cy - y) ** 2
    i = int(np.argmin(d2))
    return (float(cx[i]), float(cy[i])) if d2[i] <= distance * distance else None


def paint_segment(lab, x0, y0, sx, sy, p, q, r, label, xs=None, ys=None) -> None:
    """Set lab to label within r of segment p-q. xs/ys: the samples' real coordinates per
    column/row (when the grid isn't perfectly even); otherwise x0 + j * sx."""
    h, w = lab.shape
    pad = 2 if xs is not None else 0
    lo_x, hi_x = min(p[0], q[0]) - r, max(p[0], q[0]) + r
    lo_y, hi_y = min(p[1], q[1]) - r, max(p[1], q[1]) + r
    j0 = max(0, int(np.floor((lo_x - x0) / sx)) - pad)
    j1 = min(w, int(np.ceil((hi_x - x0) / sx)) + 1 + pad)
    i0 = max(0, int(np.floor((lo_y - y0) / sy)) - pad)
    i1 = min(h, int(np.ceil((hi_y - y0) / sy)) + 1 + pad)
    if j0 >= j1 or i0 >= i1:
        return
    gx = xs[j0:j1] if xs is not None else x0 + np.arange(j0, j1) * sx
    gy = ys[i0:i1] if ys is not None else y0 + np.arange(i0, i1) * sy
    px, py = gx[None, :] - p[0], gy[:, None] - p[1]
    dx, dy = q[0] - p[0], q[1] - p[1]
    ll = dx * dx + dy * dy
    t = np.clip((px * dx + py * dy) / ll, 0, 1) if ll > 0 else 0.0
    d2 = (px - t * dx) ** 2 + (py - t * dy) ** 2
    lab[i0:i1, j0:j1][d2 <= r * r] = label


def bound_labels(mode: str, ctx, field=None) -> np.ndarray | None:
    """Integer region per sample, or None when the bounds can't be known (no map loaded)."""
    shape = ctx.shape
    if mode == "By input":
        if field is None:
            return None
        return np.round(np.broadcast_to(np.asarray(field, dtype=np.float64), shape)).astype(np.int64)
    model = ctx.model
    if model is None or ctx.existing is None:
        return None
    ex = np.broadcast_to(ctx.existing, shape)
    sid = model.state_of[ex].astype(np.int64)
    if mode == "By state":
        return sid
    tags = {t: i for i, t in enumerate(model.tags)}
    per_state = np.array([tags.get(model.states[int(s)].owner, -1) if s >= 0 and int(s) in model.states else -1
                          for s in model.state_of.tolist()], dtype=np.int64)
    return per_state[ex]


def split_by(ids, labels: np.ndarray, shape) -> np.ndarray:
    """Cell IDs made unique per bound region: a cell crossing a bound becomes one cell per side."""
    ids = np.broadcast_to(np.asarray(ids, dtype=np.float64), shape)
    _, inv = np.unique(np.round(ids, 6), return_inverse=True)
    _, linv = np.unique(labels, return_inverse=True)
    k = int(linv.max()) + 1 if linv.size else 1
    return (inv.reshape(shape).astype(np.int64) * k + linv.reshape(shape)).astype(np.float64)


def line_sides(lines: list, x: np.ndarray, y: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """For each line: (where the line is, which side of it every sample is on). The side comes
    from the nearest segment, with the end segments extended straight on, so a line that ends
    inside a cell still divides that whole cell in two."""
    from scipy import ndimage
    h, w = x.shape
    out = []
    if h == 0 or w == 0:
        return out
    x0, y0, sx, sy = _grid(x, y)
    r = _reach(x, y)
    for line in lines or []:
        pts = np.asarray(line.get("points", []) if isinstance(line, dict) else line, dtype=np.float64).reshape(-1, 2)
        keep = np.ones(len(pts), dtype=bool)
        keep[1:] = np.hypot(*(pts[1:] - pts[:-1]).T) > 1e-6
        pts = pts[keep]
        if len(pts) < 2:
            continue
        seg = np.zeros((h, w), dtype=np.float64)
        for i, (p, q) in enumerate(zip(pts[:-1], pts[1:])):
            paint_segment(seg, x0, y0, sx, sy, p, q, r, float(i + 1), x[0], y[:, 0])
        touch = seg > 0
        if not touch.any():
            continue
        idx = ndimage.distance_transform_edt(~touch, return_distances=False, return_indices=True)
        si = seg[idx[0], idx[1]].astype(np.int64) - 1
        a, b = pts[:-1][si], pts[1:][si]
        d = b - a
        px, py = x - a[..., 0], y - a[..., 1]
        cross = d[..., 0] * py - d[..., 1] * px
        # Near a corner the nearest segment's own line can give the wrong side: use the
        # corner's pseudo-normal (sum of both segments' normals) where the projection falls past it.
        ll = (d ** 2).sum(-1)
        t = (px * d[..., 0] + py * d[..., 1]) / np.where(ll > 0, ll, 1)
        nseg = len(pts) - 1
        normals = np.stack([-(pts[1:, 1] - pts[:-1, 1]), pts[1:, 0] - pts[:-1, 0]], 1)
        normals /= np.maximum(np.hypot(*normals.T), 1e-12)[:, None]
        side = cross > 0
        for past, other, vert in ((t > 1, si + 1, si + 1), (t < 0, si - 1, si)):
            fix = past & (other >= 0) & (other < nseg)
            if fix.any():
                v = pts[vert[fix]]
                n = normals[si[fix]] + normals[other[fix]]
                side[fix] = ((x[fix] - v[:, 0]) * n[:, 0] + (y[fix] - v[:, 1]) * n[:, 1]) > 0
        out.append((touch, side))
    return out


def split_by_lines(ids, sides: list, shape) -> np.ndarray:
    """Cut every cell that lies on both sides of a line, near the line, along that line (the
    cut carries straight on past a line's end, but only through those cells). Cells that
    only touch a line from one side stay whole."""
    from scipy import ndimage
    ids = np.broadcast_to(np.asarray(ids, dtype=np.float64), shape)
    _, q = np.unique(np.round(ids, 6), return_inverse=True)
    q = q.reshape(shape).astype(np.int64)
    n = int(q.max()) + 1
    bits = np.zeros(shape, dtype=np.int64)
    for l, (touch, side) in enumerate(sides[:62]):
        near = ndimage.binary_dilation(touch, iterations=2)
        cross = (np.bincount(q[near & side], minlength=n) > 0) & (np.bincount(q[near & ~side], minlength=n) > 0)
        bits |= (cross[q] & side).astype(np.int64) << l
    if not bits.any():
        return ids
    k = int(bits.max()) + 1
    return (q * k + bits).astype(np.float64)
