"""Locate the highlighted discard that a call/ron prompt refers to."""

from __future__ import annotations

from typing import Iterable, Sequence

import cv2
import numpy as np

from mahjong_v2.vision.layout import TileBox

_HIGHLIGHT_MIN_SCORE = 50.0


def _base_code(code: str) -> str:
    if code.endswith("r") and len(code) == 3:
        return code[:2]
    if len(code) == 2 and code[0] == "0":
        return "5" + code[1]
    return code


def highlight_mask(rgb: np.ndarray) -> np.ndarray:
    """Return a binary mask for the green/cyan glow around a called tile."""

    red = rgb[:, :, 0].astype(np.int16)
    green = rgb[:, :, 1].astype(np.int16)
    blue = rgb[:, :, 2].astype(np.int16)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    return (
        (hue >= 35)
        & (hue <= 95)
        & (saturation >= 45)
        & (value >= 120)
        & (green >= red + 25)
        & (green >= blue - 10)
    ).astype(np.uint8)


def _ring_glow(mask: np.ndarray, box: tuple[int, int, int, int], margin: int) -> int:
    height, width = mask.shape
    x, y, tile_width, tile_height = box
    x0 = max(0, x - margin)
    y0 = max(0, y - margin)
    x1 = min(width, x + tile_width + margin)
    y1 = min(height, y + tile_height + margin)
    roi = mask[y0:y1, x0:x1].copy()
    inner_x0 = max(0, x - x0)
    inner_y0 = max(0, y - y0)
    inner_x1 = min(roi.shape[1], inner_x0 + tile_width)
    inner_y1 = min(roi.shape[0], inner_y0 + tile_height)
    roi[inner_y0:inner_y1, inner_x0:inner_x1] = 0
    return int(roi.sum())


def find_highlighted_discard(
    rgb: np.ndarray,
    rivers: Sequence[Sequence[TileBox]],
    seats: Iterable[int] | None = None,
    candidate_bases: Iterable[str] | None = None,
) -> tuple[int, TileBox, float] | None:
    """Return (seat, tile, score) for the strongest highlighted river tail.

    Only the last discard of opponents is considered: for a chi/pon/kan/ron
    prompt the called tile is the newest visible discard in its river.  The
    score is the count of green/cyan glow pixels in a small ring around the
    tile, normalised by the image scale.  Frames without a prompt normally
    have no such ring; a strong single highlight is treated as the target.
    When *candidate_bases* is given only tails whose tile can actually complete
    an advertised action are considered, so a brighter glow on an unrelated
    opponent's last discard cannot mask the real call target.
    """

    if len(rivers) != 4:
        return None
    height, width = rgb.shape[:2]
    scale = (width * height) ** 0.5 / (1364 * 767) ** 0.5
    margin = max(6, round(12 * scale))
    mask = highlight_mask(rgb)
    best: tuple[int, TileBox, float] | None = None
    allowed = (1, 2, 3) if seats is None else tuple(seats)
    allowed_bases = (
        {_base_code(code) for code in candidate_bases}
        if candidate_bases is not None
        else None
    )
    for seat in allowed:
        if seat not in (1, 2, 3):
            raise ValueError(f"invalid opponent seat: {seat}")
        if not rivers[seat]:
            continue
        tile = rivers[seat][-1]
        if allowed_bases is not None and _base_code(tile.code) not in allowed_bases:
            continue
        score = _ring_glow(mask, tile.box, margin) / (scale * scale)
        if score < _HIGHLIGHT_MIN_SCORE:
            continue
        if best is None or score > best[2]:
            best = (seat, tile, score)
    return best
