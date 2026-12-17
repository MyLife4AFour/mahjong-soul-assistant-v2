"""Detect accepted riichi declarations for all four seats.

Mahjong Soul shows each accepted riichi deposit as a white bar with a red dot
in front of the declaring seat.  The four fixed zones are measured on a
1366x768 client and scaled to the captured frame.  The red dot is required so
that the light-coloured border of the centre widget is not mistaken for a
stick.

Our own riichi stick can use a different cosmetic (for example a coloured
baton), so our own state is additionally read from the sideways riichi
declaration discard in our river.  ``detect_rivers`` marks that tile with a
quarter-turn in ``TileBox.rotation``; :func:`detect_riichi` combines both
signals.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import cv2
import numpy as np

_BASE_WIDTH = 1366.0
_BASE_HEIGHT = 768.0
_ZONES: dict[str, tuple[int, int, int, int]] = {
    "self": (600, 345, 170, 43),
    "right": (758, 250, 50, 110),
    # The top stick sits visibly above the top of the centre widget; starting
    # at y=232 clipped it completely on real 1364x767 captures.
    "top": (600, 220, 170, 62),
    "left": (558, 250, 50, 110),
}
_ORDER = ("self", "right", "top", "left")

_MIN_LONG = 45.0
_MIN_SHORT = 8.0
_MIN_ELONGATION = 3.5
_MIN_FILL = 0.5
_MIN_RED_AREA = 8.0


def _red_dot_pixels(sub_hsv: np.ndarray) -> int:
    red = (
        ((sub_hsv[:, :, 0] <= 10) | (sub_hsv[:, :, 0] >= 170))
        & (sub_hsv[:, :, 1] >= 120)
        & (sub_hsv[:, :, 2] >= 120)
    )
    return int(red.sum())


def detect_riichi_sticks(rgb: np.ndarray) -> tuple[bool, bool, bool, bool]:
    """Return riichi-stick presence for (self, right, top, left)."""

    height, width = rgb.shape[:2]
    sx = width / _BASE_WIDTH
    sy = height / _BASE_HEIGHT
    scale = (sx + sy) / 2.0
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    found: list[bool] = []

    for name in _ORDER:
        x, y, w, h = _ZONES[name]
        x0 = max(0, int(round(x * sx)))
        y0 = max(0, int(round(y * sy)))
        x1 = min(width, int(round((x + w) * sx)))
        y1 = min(height, int(round((y + h) * sy)))
        present = False
        if x1 > x0 and y1 > y0:
            zone = hsv[y0:y1, x0:x1]
            white = (
                (zone[:, :, 1] <= 50) & (zone[:, :, 2] >= 200)
            ).astype(np.uint8)
            count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
                white
            )
            for index in range(1, count):
                bx, by, bw, bh, area = (
                    int(value) for value in stats[index]
                )
                long_side = max(bw, bh)
                short_side = min(bw, bh)
                if short_side <= 0:
                    continue
                if (
                    long_side < _MIN_LONG * scale
                    or short_side < _MIN_SHORT * scale
                    or long_side < _MIN_ELONGATION * short_side
                    or area < _MIN_FILL * bw * bh
                ):
                    continue
                pad = max(1, int(round(2 * scale)))
                sub = zone[
                    max(0, by - pad) : min(zone.shape[0], by + bh + pad),
                    max(0, bx - pad) : min(zone.shape[1], bx + bw + pad),
                ]
                if _red_dot_pixels(sub) < max(
                    4, int(_MIN_RED_AREA * scale * scale)
                ):
                    continue
                present = True
                break
        found.append(present)
    return tuple(found)  # type: ignore[return-value]


def own_riichi_from_river(river: Iterable[Any]) -> bool:
    """Whether our own river contains a sideways riichi declaration tile.

    ``detect_rivers`` sets ``TileBox.rotation`` to 90 or 270 only for an
    own-river tile whose white body has the wide sideways shape; upright
    tiles keep rotation 0.
    """

    return any(
        int(getattr(tile, "rotation", 0) or 0) in (90, 270) for tile in river
    )


def detect_riichi(
    rgb: np.ndarray,
    rivers: Sequence[Sequence[Any]] | None = None,
) -> tuple[bool, bool, bool, bool]:
    """Return riichi state for (self, right, top, left).

    Opponents are read only from the red-dotted sticks on the centre board.
    Our own state is true when either our stick is visible or our own river
    holds a sideways declaration tile.  Passing ``rivers=None`` keeps the
    stick-only behaviour of :func:`detect_riichi_sticks`.
    """

    found = list(detect_riichi_sticks(rgb))
    if rivers and not found[0]:
        found[0] = own_riichi_from_river(rivers[0])
    return tuple(found)  # type: ignore[return-value]


def reconcile_riichi_with_melds(
    flags: Sequence[bool],
    melds: Sequence[Sequence[dict[str, Any]]],
) -> tuple[bool, bool, bool, bool]:
    """Drop impossible riichi flags for players with exposed melds.

    A riichi declaration requires a closed hand.  After riichi a player may
    only make a concealed kan, never chi/pon or an added/open kan.  Fixed
    stick zones or a mis-shaped own-river tile can therefore produce a false
    positive when the same seat visibly has an exposed meld.  Keep ankan as
    compatible with riichi, but suppress the flag for every other meld type.
    """

    if len(flags) != 4 or len(melds) != 4:
        raise ValueError("expected riichi flags and melds for four seats")
    reconciled: list[bool] = []
    for seat in range(4):
        exposed = any(
            str(meld.get("type") or "") != "ankan"
            for meld in melds[seat]
            if isinstance(meld, dict)
        )
        reconciled.append(bool(flags[seat]) and not exposed)
    return tuple(reconciled)  # type: ignore[return-value]
