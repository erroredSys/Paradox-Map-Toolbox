"""rivers.bmp: which pixels are rivers (HoI4's river colours) and an overlay image of them."""
from __future__ import annotations

import numpy as np

# HoI4 rivers.bmp colours: source, flow-in, flow-out, then the river widths (light to dark blue).
RIVER_COLORS = np.array([(0, 255, 0), (255, 0, 0), (255, 252, 0), (0, 225, 255), (0, 200, 255), (0, 150, 255),
                         (0, 100, 255), (0, 0, 255), (0, 0, 225), (0, 0, 200), (0, 0, 150), (0, 0, 100)])


def load_rivers(model) -> tuple[np.ndarray | None, np.ndarray | None, str]:
    """(river mask, rivers.bmp RGB, why) for the loaded map, read once and cached on the model.
    Both are None (and `why` says why) when there's no usable rivers.bmp."""
    cache = getattr(model, "_rivers", None)
    if cache is not None:
        return cache
    mask, rgb, why = None, None, ""
    try:
        path = model.files.found.get("rivers") if getattr(model, "files", None) is not None else None
        if not path:
            why = "no rivers.bmp found in the mod or the game"
        else:
            from PIL import Image
            rgb = np.asarray(Image.open(path).convert("RGB"))
            if rgb.shape[:2] != model.index.inverse.shape:
                rgb, why = None, "rivers.bmp isn't the same size as provinces.bmp"
            else:
                c = rgb.astype(np.int32)
                key = (c[..., 0] << 16) | (c[..., 1] << 8) | c[..., 2]
                cols = (RIVER_COLORS[:, 0] << 16) | (RIVER_COLORS[:, 1] << 8) | RIVER_COLORS[:, 2]
                mask = np.isin(key, cols)
                if mask.mean() > 0.05:  # rivers are thin lines; this isn't a river map
                    mask, rgb, why = None, None, "rivers.bmp doesn't look like a HoI4 river map"
                elif not mask.any():
                    mask, rgb, why = None, None, "rivers.bmp has no river pixels"
    except Exception as exc:  # noqa: BLE001 - a broken file must not take the program down
        mask, rgb, why = None, None, f"rivers.bmp couldn't be read ({exc})"
    result = (mask, rgb, why)
    try:
        model._rivers = result
    except AttributeError:
        pass
    return result


def river_overlay(model) -> tuple[np.ndarray | None, str]:
    """RGBA image of the rivers in their rivers.bmp colours (transparent elsewhere), or (None, why)."""
    mask, rgb, why = load_rivers(model)
    if mask is None:
        return None, why
    out = np.zeros(mask.shape + (4,), dtype=np.uint8)
    out[mask, :3] = rgb[mask]
    out[mask, 3] = 255
    return out, ""
