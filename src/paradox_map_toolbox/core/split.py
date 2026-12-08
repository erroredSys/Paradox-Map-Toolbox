"""Group a state's provinces into N contiguous new states with areas close to the given shares."""
from __future__ import annotations

import heapq

import numpy as np

from .map_data import State
from .map_model import MapModel, Selection


def split_state(model: MapModel, state: State, weights: list[float]) -> tuple[dict[int, int], np.ndarray, int, int] | None:
    """Returns ({province id: group}, cropped province-id image, x0, y0), or None if the state isn't on the map."""
    cropped = model.mask(Selection("state", state.id), pad=2)
    if cropped is None:
        return None
    mask, x0, y0 = cropped
    h, w = mask.shape
    pid_img = np.where(mask, model.province_of[model.index.inverse[y0 : y0 + h, x0 : x0 + w]], -1)

    ids, inv, area = np.unique(pid_img[mask], return_inverse=True, return_counts=True)
    ys, xs = np.nonzero(mask)
    cx = np.bincount(inv, weights=xs) / area
    cy = np.bincount(inv, weights=ys) / area
    n_prov = len(ids)
    k = max(1, min(len(weights), n_prov))
    weights = list(weights[:k]) or [1.0]

    # Province adjacency from horizontally/vertically touching pixels.
    lookup = {int(p): i for i, p in enumerate(ids)}
    neighbours: list[set[int]] = [set() for _ in range(n_prov)]
    for a, b in ((pid_img[:, :-1], pid_img[:, 1:]), (pid_img[:-1, :], pid_img[1:, :])):
        diff = (a != b) & (a >= 0) & (b >= 0)
        for p, q in set(zip(a[diff].tolist(), b[diff].tolist())):
            neighbours[lookup[p]].add(lookup[q])
            neighbours[lookup[q]].add(lookup[p])

    # Seeds: farthest-point sampling from the westernmost province.
    seeds = [int(np.argmin(cx))]
    dist = np.hypot(cx - cx[seeds[0]], cy - cy[seeds[0]])
    while len(seeds) < k:
        nxt = int(np.argmax(dist))
        seeds.append(nxt)
        dist = np.minimum(dist, np.hypot(cx - cx[nxt], cy - cy[nxt]))

    total = float(area.sum())
    wsum = float(sum(weights)) or 1.0
    target = [total * wi / wsum for wi in weights]
    group = np.full(n_prov, -1, dtype=np.int32)
    grown = [0.0] * k
    frontiers: list[list[tuple[float, int]]] = [[] for _ in range(k)]

    def claim(g: int, i: int) -> None:
        group[i] = g
        grown[g] += area[i]
        sx, sy = cx[seeds[g]], cy[seeds[g]]
        for j in neighbours[i]:
            if group[j] < 0:
                heapq.heappush(frontiers[g], (float(np.hypot(cx[j] - sx, cy[j] - sy)), j))

    for g, s in enumerate(seeds):
        if group[s] < 0:
            claim(g, s)

    # Balanced growth: the group furthest below its target share takes its closest free neighbour.
    while (group < 0).any():
        progressed = False
        for g in sorted(range(k), key=lambda g: grown[g] / target[g] if target[g] else 1e9):
            while frontiers[g] and group[frontiers[g][0][1]] >= 0:
                heapq.heappop(frontiers[g])
            if frontiers[g]:
                claim(g, heapq.heappop(frontiers[g])[1])
                progressed = True
                break
        if not progressed:
            # Disconnected leftovers (islands): give each to the nearest seed.
            for i in np.flatnonzero(group < 0):
                g = int(np.argmin([np.hypot(cx[i] - cx[s], cy[i] - cy[s]) for s in seeds]))
                claim(g, int(i))

    return {int(ids[i]): int(group[i]) for i in range(n_prov)}, pid_img, x0, y0
