"""Province colours: each province's colour is its ID in provinces.bmp, so it must be unique."""
from __future__ import annotations

import numpy as np


def used_colors(model) -> set[int]:
    """Every colour already on the map or in definition.csv, packed as 0xRRGGBB."""
    used = {(r << 16) | (g << 8) | b for (r, g, b) in model.definitions}
    c = model.index.colors.astype(np.int64)
    used.update(((c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]).tolist())
    used.add(0x000000)  # id 0 / black is reserved
    return used


def allocate_colors(count: int, used: set[int], seed: int = 0) -> np.ndarray:
    """`count` new colours not in `used` and not repeated, as an (count, 3) uint8 array."""
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    taken = set(used)
    while len(chosen) < count:
        for c in rng.integers(1, 0xFFFFFF, size=max(16, (count - len(chosen)) * 2)).tolist():
            if c not in taken:
                taken.add(c)
                chosen.append(c)
                if len(chosen) == count:
                    break
    packed = np.array(chosen, dtype=np.int64)
    return np.stack([(packed >> 16) & 255, (packed >> 8) & 255, packed & 255], axis=1).astype(np.uint8)
