"""Fast screenshot geometry and HUD reading for the v2 recognizer.

The tile classifier lives in :mod:`mahjong_v2.vision.pjura`; this module only
finds tile bodies, orders the rivers, reads the HUD with RapidOCR and detects
the coloured call banners.  All geometry is expressed relative to the client
area so 1364x767 and 1920x1080 screenshots use the same code.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image

from mahjong_v2.vision.pjura import (
    RED_FIVE_THRESHOLD,
    PjuraModel,
    TilePrediction,
    _red_fraction as _bgr_red_fraction,
)
from mahjong_v2.vision.screen_glyph import classify_glyph_box


class VisionError(RuntimeError):
    """A screenshot does not contain a state we can read reliably."""


@dataclass(frozen=True, slots=True)
class TileBox:
    """One classified visible tile."""

    code: str
    confidence: float
    box: tuple[int, int, int, int]
    rotation: int = 0


@dataclass(frozen=True, slots=True)
class HudReading:
    """Visible table information read from the HUD."""

    round_wind: str  # E / S / W / N
    kyoku: int
    remaining: int
    scores: tuple[int, int, int, int]  # self, right, top, left
    dealer_offset: int  # 0 self, 1 right, 2 top, 3 left
    honba: int = 0
    kyotaku: int = 0
    action_seconds: int | None = None
    match_type: str = "hanchan"


# Tile faces are near-white in the default blue table theme, but some table
# themes render them noticeably darker.  The board itself is dark/saturated
# enough that 170 still selects tile faces and excludes the table and yellow
# tile backs.  Standard tables use the higher threshold because it keeps the
# river clean; dark themes fall back to the lower one.
_WHITE_MIN = 245
_DARK_WHITE_MIN = 170
_DORA_MIN_CONFIDENCE = 0.35
_DRAWN_GAP_RATIO = 0.012
_DEFAULT_MIN_SCORE = 0.20
_RIVER_ROTATIONS = {0: 0, 1: 270, 2: 180, 3: 90}
_RIVER_GRIDS: dict[int, dict[str, Any]] = {
    0: {
        "rect": (0.3806735, 0.4947917, 0.6207906, 0.7669271),
        "rotation": 0,
        "origin": (49.0, 28.0),
        "columns": (44.5, 0.0),
        "rows": (-3.0, 49.0),
        "rows_count": 4,
        "columns_count": 6,
    },
    1: {
        "rect": (0.590044, 0.235677, 0.768668, 0.513021),
        "rotation": 270,
        "origin": (26.0, 42.0),
        "columns": (28.8, -2.2),
        "rows": (0.0, 56.0),
        "rows_count": 4,
        "columns_count": 6,
    },
    2: {
        "rect": (0.396779, 0.085938, 0.587116, 0.286459),
        "rotation": 180,
        "origin": (23.0, 25.5),
        "columns": (38.0, 0.0),
        "rows": (1.5, 35.0),
        "rows_count": 4,
        "columns_count": 6,
    },
    3: {
        "rect": (0.245242, 0.265625, 0.40776, 0.53776),
        "rotation": 90,
        "origin": (15.5, 30.0),
        "columns": (30.0, 2.5),
        "rows": (0.0, 53.0),
        "rows_count": 4,
        "columns_count": 6,
    },
}
_RIVER_REF_WIDTH = 1366.0
_RIVER_REF_HEIGHT = 768.0
_GRID_CROP_SCALE = 0.55
_GRID_RED_CROP_SCALE = 0.75
_GRID_OCCUPANCY = 0.35
# Own-river sideways riichi tile: see ``_is_own_sideways_box``.
_OWN_SIDEWAYS_MIN_WIDTH_PITCH = 1.15
_OWN_SIDEWAYS_MIN_ASPECT = 1.19
_OWN_SIDEWAYS_MAX_HEIGHT_PITCH = 0.98

_HONORS = {"1z": "E", "2z": "S", "3z": "W", "4z": "N", "5z": "P", "6z": "F", "7z": "C"}


def to_mjai(code: str) -> str:
    """Convert the classifier's tile code to mjai notation."""

    if code in _HONORS:
        return _HONORS[code]
    if len(code) == 2 and code[0] == "0" and code[1] in "mps":
        return f"5{code[1]}r"
    if len(code) == 2 and code[0] in "123456789" and code[1] in "mps":
        return code
    if code in {"E", "S", "W", "N", "P", "F", "C", "5mr", "5pr", "5sr"}:
        return code
    raise ValueError(f"unsupported tile code: {code!r}")


def _rect(rect: Sequence[float], width: int, height: int) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = rect
    return (
        round(float(x0) * width),
        round(float(y0) * height),
        round(float(x1) * width),
        round(float(y1) * height),
    )


def _white_components(
    rgb: np.ndarray,
    rect: Sequence[float],
    *,
    min_width: int,
    max_width: int,
    min_height: int,
    max_height: int,
    min_fill: float,
    pixel_min: int = _WHITE_MIN,
) -> list[tuple[int, int, int, int]]:
    height, width = rgb.shape[:2]
    x0, y0, x1, y1 = _rect(rect, width, height)
    crop = rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return []
    mask = np.all(crop >= pixel_min, axis=2).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes: list[tuple[int, int, int, int]] = []
    for index in range(1, count):
        x, y, box_width, box_height, area = (int(v) for v in stats[index])
        if not (min_width <= box_width <= max_width):
            continue
        if not (min_height <= box_height <= max_height):
            continue
        if area < box_width * box_height * min_fill:
            continue
        boxes.append((x + x0, y + y0, box_width, box_height))
    boxes.sort()
    return boxes


def tile_white_min(rgb: np.ndarray) -> int:
    """Pick the tile-face brightness threshold for the current table theme."""

    if hand_boxes(rgb, pixel_min=_WHITE_MIN):
        return _WHITE_MIN
    return _DARK_WHITE_MIN


def hand_boxes(
    rgb: np.ndarray, *, pixel_min: int = _WHITE_MIN
) -> list[tuple[int, int, int, int]]:
    height, width = rgb.shape[:2]
    return _white_components(
        rgb,
        (0.06, 0.82, 0.90, 1.0),
        min_width=max(20, int(0.032 * width)),
        max_width=max(30, int(0.062 * width)),
        min_height=max(30, int(0.10 * height)),
        max_height=max(40, int(0.18 * height)),
        min_fill=0.35,
        pixel_min=pixel_min,
    )


def dora_boxes(
    rgb: np.ndarray, *, pixel_min: int = _WHITE_MIN
) -> list[tuple[int, int, int, int]]:
    height, width = rgb.shape[:2]
    return _white_components(
        rgb,
        (0.0, 0.02, 0.18, 0.125),
        min_width=max(12, int(0.018 * width)),
        max_width=max(18, int(0.05 * width)),
        min_height=max(18, int(0.04 * height)),
        max_height=max(24, int(0.10 * height)),
        min_fill=0.35,
        pixel_min=pixel_min,
    )


def _rotate_bgr(bgr: np.ndarray, degrees: int) -> np.ndarray:
    if degrees == 0:
        return bgr
    if degrees == 90:
        return cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if degrees == 180:
        return cv2.rotate(bgr, cv2.ROTATE_180)
    if degrees == 270:
        return cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
    raise ValueError(f"unsupported rotation: {degrees}")


def _crop_bgr(rgb: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, width, height = box
    return cv2.cvtColor(rgb[y : y + height, x : x + width], cv2.COLOR_RGB2BGR)


def _predict_rotations(
    model: PjuraModel,
    rgb: np.ndarray,
    box: tuple[int, int, int, int],
    rotations: Iterable[int],
) -> dict[int, TilePrediction]:
    crop = _crop_bgr(rgb, box)
    result: dict[int, TilePrediction] = {}
    for rotation in rotations:
        prediction = model.predict([_rotate_bgr(crop, rotation)])[0]
        result[rotation] = prediction
    return result


def classify_upright(
    rgb: np.ndarray,
    model: PjuraModel,
    boxes: Sequence[tuple[int, int, int, int]],
) -> tuple[TileBox, ...]:
    """Classify tiles that are displayed upright (hand and dora)."""

    tiles: list[TileBox] = []
    for box in boxes:
        prediction = _predict_rotations(model, rgb, box, (0,))[0]
        tiles.append(
            TileBox(
                code=prediction.code,
                confidence=prediction.confidence,
                box=box,
                rotation=0,
            )
        )
    return tuple(tiles)


def detect_hand(
    rgb: np.ndarray, model: PjuraModel, *, pixel_min: int = _WHITE_MIN
) -> tuple[TileBox, ...]:
    return classify_upright(rgb, model, hand_boxes(rgb, pixel_min=pixel_min))


def detect_dora(
    rgb: np.ndarray, model: PjuraModel, *, pixel_min: int = _WHITE_MIN
) -> tuple[TileBox, ...]:
    # Dora panels may show unrevealed tiles as bright-but-not-white backs.
    # The classifier assigns those backs a very low confidence, while the
    # actually revealed indicator is classified with high confidence.
    # For the very small revealed dora faces pjura can also be uncertain even
    # on a normal theme; low-confidence number tiles get a narrow glyph
    # fallback.  Honor-tile backs are rejected instead of being treated as a
    # blank white dragon.
    boxes = dora_boxes(rgb, pixel_min=pixel_min)
    tiles: list[TileBox] = []
    for box, prediction in zip(
        boxes, classify_upright(rgb, model, boxes)
    ):
        if prediction.confidence >= _DORA_MIN_CONFIDENCE:
            tiles.append(prediction)
            continue
        if len(prediction.code) != 2 or prediction.code[1] not in "mps":
            continue
        code, score, ink = classify_glyph_box(
            rgb, box, rotations=(0,), pixel_min=pixel_min
        )
        if score >= 0.35 and ink >= 50:
            tiles.append(
                TileBox(
                    code=code,
                    confidence=score,
                    box=box,
                    rotation=0,
                )
            )
    return tuple(tiles)


def _river_components(
    rgb: np.ndarray, *, pixel_min: int = _WHITE_MIN
) -> list[tuple[int, int, int, int]]:
    height, width = rgb.shape[:2]
    return _white_components(
        rgb,
        (0.33, 0.14, 0.68, 0.69),
        min_width=max(16, int(0.011 * width)),
        max_width=max(50, int(0.11 * width)),
        min_height=max(16, int(0.020 * height)),
        max_height=max(55, int(0.12 * height)),
        min_fill=0.20,
        pixel_min=pixel_min,
    )


def _bucket_river(
    boxes: Sequence[tuple[int, int, int, int]], width: int, height: int
) -> dict[int, list[tuple[int, int, int, int]]]:
    buckets: dict[int, list[tuple[int, int, int, int]]] = {0: [], 1: [], 2: [], 3: []}
    for box in boxes:
        x, y, box_width, box_height = box
        cx, cy = x + box_width / 2, y + box_height / 2
        if cy < 0.30 * height and 0.39 * width < cx < 0.65 * width:
            bucket = 2
        elif cx < 0.45 * width and 0.24 * height < cy < 0.45 * height:
            bucket = 3
        elif cx > 0.585 * width and 0.29 * height < cy < 0.53 * height:
            bucket = 1
        elif cy > 0.48 * height and 0.33 * width < cx < 0.63 * width:
            bucket = 0
        else:
            continue
        buckets[bucket].append(box)
    return buckets


def _detect_rivers_components(
    rgb: np.ndarray, model: PjuraModel, *, pixel_min: int = _WHITE_MIN
) -> tuple[tuple[TileBox, ...], ...]:
    """Detect and classify the four river buckets in player order.

    Buckets are ``self, right, top, left``.  A highlighted call tile is one
    oversized white component; the model is allowed to choose the rotation
    with the highest confidence for those low-confidence/merged boxes.
    """

    height, width = rgb.shape[:2]
    buckets = _bucket_river(
        _river_components(rgb, pixel_min=pixel_min), width, height
    )
    rivers: list[tuple[TileBox, ...]] = []
    for offset in range(4):
        boxes = buckets[offset]
        if offset in (1, 3):
            boxes = sorted(boxes, key=lambda b: (b[1], b[0]))
        else:
            boxes = sorted(boxes, key=lambda b: (b[0], b[1]))
        tiles: list[TileBox] = []
        for box in boxes:
            preferred = _RIVER_ROTATIONS[offset]
            predictions = _predict_rotations(model, rgb, box, (preferred,))
            prediction = predictions[preferred]
            rotation = preferred
            if prediction.confidence < 0.50:
                all_predictions = _predict_rotations(model, rgb, box, (0, 90, 180, 270))
                best_rotation, best = max(
                    all_predictions.items(), key=lambda item: item[1].confidence
                )
                if best.confidence >= prediction.confidence + 0.08:
                    prediction = best
                    rotation = best_rotation
            if prediction.confidence < _DEFAULT_MIN_SCORE:
                continue
            tiles.append(
                TileBox(
                    code=prediction.code,
                    confidence=prediction.confidence,
                    box=box,
                    rotation=rotation,
                )
            )
        rivers.append(tuple(tiles))
    return tuple(rivers)


def _map_rotated_roi_point(
    rx: float, ry: float, roi_width: int, roi_height: int, rotation: int
) -> tuple[float, float]:
    """Inverse of :func:`_rotate_bgr` for a point in the rotated ROI."""

    if rotation == 0:
        return rx, ry
    if rotation == 90:  # ROTATE_90_COUNTERCLOCKWISE
        return roi_width - 1 - ry, rx
    if rotation == 180:
        return roi_width - 1 - rx, roi_height - 1 - ry
    if rotation == 270:  # ROTATE_90_CLOCKWISE
        return ry, roi_height - 1 - rx
    raise ValueError(f"unsupported rotation: {rotation}")


def _map_rotated_roi_box(
    box: tuple[int, int, int, int],
    roi_width: int,
    roi_height: int,
    rotation: int,
) -> tuple[int, int, int, int]:
    x, y, width, height = box
    corners = (
        (x, y),
        (x + width, y),
        (x, y + height),
        (x + width, y + height),
    )
    mapped = [
        _map_rotated_roi_point(rx, ry, roi_width, roi_height, rotation)
        for rx, ry in corners
    ]
    xs = [point[0] for point in mapped]
    ys = [point[1] for point in mapped]
    return round(min(xs)), round(min(ys)), round(max(xs) - min(xs)), round(max(ys) - min(ys))


def _refine_grid_crop(
    rotated: np.ndarray,
    center_x: float,
    center_y: float,
    half_width: float,
    half_height: float,
    pixel_min: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Center a grid slot crop on the actual white tile component.

    Grid slot centers are fitted to the reference UI and can be off by a
    fraction of a tile (more so near the clipped edges of a river).  Classify
    the connected white component nearest the slot instead of a fixed crop;
    fall back to the fixed crop when the component is clearly a glow-merged
    group or otherwise implausible.
    """
    height, width = rotated.shape[:2]
    search_half_width = half_width * 1.65
    search_half_height = half_height * 1.25
    sx0 = max(0, round(center_x - search_half_width))
    sx1 = min(width, round(center_x + search_half_width))
    sy0 = max(0, round(center_y - search_half_height))
    sy1 = min(height, round(center_y + search_half_height))
    if sx1 <= sx0 or sy1 <= sy0:
        return None
    window = rotated[sy0:sy1, sx0:sx1]
    mask = np.all(window >= pixel_min, axis=2).astype(np.uint8)
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    slot_area = (2.0 * half_width) * (2.0 * half_height)
    best: tuple[float, tuple[int, int, int, int]] | None = None
    for label in range(1, count):
        x, y, component_width, component_height, area = stats[label]
        if area < max(24.0, slot_area * 0.35):
            continue
        if component_width > 2.0 * half_width * 1.6:
            continue
        if component_height > 2.0 * half_height * 1.6:
            continue
        distance = float(
            ((sx0 + centroids[label][0] - center_x) ** 2
             + (sy0 + centroids[label][1] - center_y) ** 2) ** 0.5
        )
        if best is None or distance < best[0]:
            best = (distance, (sx0 + int(x), sy0 + int(y), int(component_width), int(component_height)))
    if best is None:
        return None
    x, y, component_width, component_height = best[1]
    pad = 2
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(width, x + component_width + pad)
    y1 = min(height, y + component_height + pad)
    if (x1 - x0) > 2.0 * half_width * 1.8:
        return None
    if (y1 - y0) > 2.0 * half_height * 1.8:
        return None
    return rotated[y0:y1, x0:x1], (x0, y0, x1 - x0, y1 - y0)


def _is_own_sideways_box(
    box: tuple[int, int, int, int], pitch: float, row_pitch: float
) -> bool:
    """Whether a refined own-river component is a sideways riichi tile.

    A riichi declaration discard lies on its side in the declaring player's
    river.  In the unrotated seat-0 grid its white body is therefore about
    one normal tile *height* wide (roughly 1.2 column pitches) and only one
    tile *width* tall, whereas an upright tile is about one pitch wide and
    not wider than tall.  Measurements in the real 1920x1080 game fixtures:
    upright self-river components are 58-65 px wide at a 62.55 px pitch
    (<= 1.04 pitch) with aspect <= 1.07.  Bottom-panel UI tiles clipped by
    the refinement window overlap empty own-river rows in the left-kan
    fixtures as 78x72 (aspect 1.08, height 1.05 row pitches) and 78x68
    (aspect 1.15, height 0.99 row pitches); the pitch/aspect/height floors
    keep those out.  The closest one (78x68) sits at aspect 1.147, 3.6%
    below the 1.19 floor, while the widest upright component is at 1.07.
    The reference own-riichi measurement is 57 px at a 44.5 px pitch
    (1.28 pitch, aspect 1.27, height 0.92 row pitches); our
    clearly-SYNTHETIC rotated 1920 tile is 76x60 at pitch 62.55 / row
    68.87 (aspect 1.27, height 0.87 row pitches).  Both pass with margin.

    ``box`` is the padded box returned by :func:`_refine_grid_crop` (2 px
    padding per side); the padding is removed before comparing.
    """

    width = box[2] - 4
    height = box[3] - 4
    return (
        width >= _OWN_SIDEWAYS_MIN_WIDTH_PITCH * pitch
        and width >= _OWN_SIDEWAYS_MIN_ASPECT * height
        and height <= _OWN_SIDEWAYS_MAX_HEIGHT_PITCH * row_pitch
    )


def detect_rivers(
    rgb: np.ndarray,
    model: PjuraModel,
    *,
    pixel_min: int = _WHITE_MIN,
    min_confidence: float = _DEFAULT_MIN_SCORE,
    used_counts: Mapping[str, int] | None = None,
) -> tuple[tuple[TileBox, ...], ...]:
    """Read the four rivers from the normalized Mahjong Soul slot grids.

    A connected-component detector cannot reliably recover the order of
    opponents' multi-row rivers and can miss a highlighted discard when its
    glow merges with the tile.  The game's own layout is a regular grid per
    seat, so slot centers are derived from the reference 1366x768 grid and
    scaled to the current client size.  Every occupied slot is classified
    upright after rotating the seat ROI to face the viewer.  Our own river
    also recognises a sideways riichi declaration tile by its wide white
    body, reads it after a quarter turn and records that turn in
    ``TileBox.rotation`` (90 or 270); all other tiles keep rotation 0.
    """

    height, width = rgb.shape[:2]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    rivers: list[list[TileBox]] = [[], [], [], []]
    constrain = used_counts is not None
    local_counts = dict(used_counts or {})
    for seat in range(4):
        config = _RIVER_GRIDS[seat]
        roi_x0, roi_y0, roi_x1, roi_y1 = _rect(config["rect"], width, height)
        if roi_x1 <= roi_x0 or roi_y1 <= roi_y0:
            continue
        roi_bgr = bgr[roi_y0:roi_y1, roi_x0:roi_x1]
        rotation = int(config["rotation"])
        rotated = _rotate_bgr(roi_bgr, rotation)
        rotated_height, rotated_width = rotated.shape[:2]

        # The reference grid is authored in the rotated 1366x768 ROI.
        ref_roi_width = (roi_x1 - roi_x0) * _RIVER_REF_WIDTH / width
        ref_roi_height = (roi_y1 - roi_y0) * _RIVER_REF_HEIGHT / height
        if rotation in (90, 270):
            ref_rotated_width, ref_rotated_height = (
                ref_roi_height,
                ref_roi_width,
            )
        else:
            ref_rotated_width, ref_rotated_height = (
                ref_roi_width,
                ref_roi_height,
            )
        if ref_rotated_width <= 0 or ref_rotated_height <= 0:
            continue
        scale_x = rotated_width / ref_rotated_width
        scale_y = rotated_height / ref_rotated_height

        origin_x, origin_y = config["origin"]
        columns_x, columns_y = config["columns"]
        rows_x, rows_y = config["rows"]
        origin_x *= scale_x
        origin_y *= scale_y
        columns_x *= scale_x
        columns_y *= scale_y
        rows_x *= scale_x
        rows_y *= scale_y

        half_width = max(4.0, abs(columns_x) * _GRID_CROP_SCALE)
        half_height = max(4.0, abs(rows_y) * _GRID_CROP_SCALE)
        red_half_width = max(4.0, abs(columns_x) * _GRID_RED_CROP_SCALE)
        red_half_height = max(4.0, abs(rows_y) * _GRID_RED_CROP_SCALE)

        occupied: list[
            tuple[
                np.ndarray,
                np.ndarray | None,
                np.ndarray,
                tuple[int, int, int, int],
                tuple[int, int, int, int] | None,
                float,
            ]
        ] = []
        for row in range(int(config["rows_count"])):
            for column in range(int(config["columns_count"])):
                center_x = origin_x + column * columns_x + row * rows_x
                center_y = origin_y + column * columns_y + row * rows_y
                x0 = max(0, round(center_x - half_width))
                x1 = min(rotated_width, round(center_x + half_width))
                y0 = max(0, round(center_y - half_height))
                y1 = min(rotated_height, round(center_y + half_height))
                if x1 <= x0 or y1 <= y0:
                    continue
                crop = rotated[y0:y1, x0:x1]
                if crop.size == 0:
                    continue
                occupancy = float(
                    np.all(crop >= pixel_min, axis=2).mean()
                )
                if occupancy < _GRID_OCCUPANCY:
                    continue
                red_x0 = max(0, round(center_x - red_half_width))
                red_x1 = min(rotated_width, round(center_x + red_half_width))
                red_y0 = max(0, round(center_y - red_half_height))
                red_y1 = min(rotated_height, round(center_y + red_half_height))
                red_crop = rotated[red_y0:red_y1, red_x0:red_x1]
                refined = _refine_grid_crop(
                    rotated,
                    center_x,
                    center_y,
                    half_width,
                    half_height,
                    pixel_min,
                )
                slot_box = (x0, y0, x1 - x0, y1 - y0)
                if refined is None:
                    refined_crop = None
                    refined_box = None
                else:
                    refined_crop, refined_box = refined
                occupied.append(
                    (crop, refined_crop, red_crop, slot_box, refined_box, occupancy)
                )
        if not occupied:
            continue

        # Our own riichi declaration discard lies sideways in our river.  In
        # the unrotated seat-0 grid its white face is about one tile pitch
        # wide and about one tile width tall; upright tiles never are.  Only
        # our own river uses this shape signal: opponent riichi is reported
        # from the centre sticks, and their river labels keep the old path.
        own_sideways: set[int] = set()
        if seat == 0:
            for item in occupied:
                if item[4] is not None and _is_own_sideways_box(
                    item[4], abs(columns_x), abs(rows_y)
                ):
                    own_sideways.add(id(item))

        top_k = 8 if constrain else 1
        slot_predictions = model.predict_topk(
            [item[0] for item in occupied], top_k=top_k
        )
        refined_items = [item for item in occupied if item[1] is not None]
        upright_items = [
            item for item in refined_items if id(item) not in own_sideways
        ]
        sideways_items = [
            item for item in refined_items if id(item) in own_sideways
        ]
        # Maps id(item) -> (rotation applied to the refined crop, predictions).
        refined_by_id: dict[int, tuple[int, list[TilePrediction]]] = {}
        if upright_items:
            upright_predictions = model.predict_topk(
                [item[1] for item in upright_items], top_k=top_k
            )
            for item, options in zip(upright_items, upright_predictions):
                refined_by_id[id(item)] = (0, options)
        # pjura remains fairly confident on a rotated tile read upright, so
        # only the sideways shape flag decides that the tile is rotated; the
        # upright 0-degree path must not win for those slots.  Try both
        # quarter turns and keep whichever reads the tile better.
        sideways_predictions: dict[int, dict[int, list[TilePrediction]]] = {
            id(item): {} for item in sideways_items
        }
        for tile_rotation in (90, 270):
            if not sideways_items:
                break
            rotated_predictions = model.predict_topk(
                [_rotate_bgr(item[1], tile_rotation) for item in sideways_items],
                top_k=top_k,
            )
            for item, options in zip(sideways_items, rotated_predictions):
                sideways_predictions[id(item)][tile_rotation] = options
        for item in sideways_items:
            by_rotation = sideways_predictions[id(item)]
            best_rotation = max(
                (90, 270),
                key=lambda rotation: (
                    by_rotation[rotation][0].confidence
                    if by_rotation[rotation]
                    else -1.0
                ),
            )
            refined_by_id[id(item)] = (
                best_rotation,
                by_rotation[best_rotation],
            )

        for item, slot_options in zip(occupied, slot_predictions):
            refined = refined_by_id.get(id(item))
            refined_options: list[TilePrediction] = (
                refined[1] if refined is not None else []
            )
            refined_rotation = refined[0] if refined is not None else 0
            sideways = id(item) in own_sideways
            if not constrain:
                if sideways:
                    # The fixed slot crop clips the wide tile; only the
                    # rotated refined component is a trustworthy face.
                    prediction = refined_options[0]
                    local_box = item[4]
                    local_rotation = refined_rotation
                else:
                    prediction = slot_options[0]
                    local_box = item[3]
                    if (
                        refined_options
                        and refined_options[0].confidence > prediction.confidence
                    ):
                        prediction = refined_options[0]
                        local_box = item[4]
                    local_rotation = 0
                fallback = False
            else:
                def select(options: Sequence[TilePrediction]) -> tuple[TilePrediction, int] | None:
                    for rank, option in enumerate(options):
                        if local_counts.get(_base_code(option.code), 0) < 4:
                            return option, rank
                    return None

                candidates: list[tuple[TilePrediction, int, tuple[int, int, int, int]]] = []
                if not sideways:
                    slot_choice = select(slot_options)
                    if slot_choice is not None:
                        candidates.append((slot_choice[0], slot_choice[1], item[3]))
                refined_choice = select(refined_options)
                if refined_choice is not None:
                    candidates.append((refined_choice[0], refined_choice[1], item[4]))
                if not candidates:
                    continue
                prediction, rank, local_box = max(
                    candidates, key=lambda candidate: candidate[0].confidence
                )
                local_rotation = refined_rotation if sideways else 0
                fallback = rank > 0
                if fallback and prediction.confidence < min(min_confidence, 0.05):
                    continue
            code = prediction.base_code
            if code in {"5m", "5p", "5s"}:
                if _bgr_red_fraction(item[2]) >= RED_FIVE_THRESHOLD:
                    code = "0" + code[1]
            if prediction.confidence < min_confidence:
                if not (constrain and fallback):
                    continue
            if constrain:
                counted = _base_code(code)
                local_counts[counted] = local_counts.get(counted, 0) + 1
            original_box = _map_rotated_roi_box(
                local_box,
                roi_x1 - roi_x0,
                roi_y1 - roi_y0,
                rotation,
            )
            rivers[seat].append(
                TileBox(
                    code=code,
                    confidence=prediction.confidence,
                    box=(
                        original_box[0] + roi_x0,
                        original_box[1] + roi_y0,
                        original_box[2],
                        original_box[3],
                    ),
                    rotation=local_rotation,
                )
            )
    return tuple(tuple(river) for river in rivers)


def _base_code(code: str) -> str:
    if len(code) == 2 and code[0] == "0":
        return "5" + code[1]
    return code


def _is_chi(codes: Sequence[str]) -> bool:
    normalised = [_base_code(code) for code in codes]
    if any(len(code) != 2 or code[1] not in "mps" for code in normalised):
        return False
    suits = {code[1] for code in normalised}
    if len(suits) != 1:
        return False
    ranks = sorted(int(code[0]) for code in normalised)
    return len(set(ranks)) == 3 and ranks == [ranks[0], ranks[0] + 1, ranks[0] + 2]


def _group_melds(tiles: Sequence[TileBox]) -> tuple[tuple[TileBox, ...], ...]:
    """Partition meld tiles, left to right, into valid melds.

    Each coloured call group is laid out left to right.  A merged mask may
    contain several tiles, so the split boxes are already individual tiles
    by the time they reach this function.  Four identical tiles form a kan;
    other groups of three are chi or pon.
    """

    def search(start: int) -> tuple[tuple[TileBox, ...], ...] | None:
        if start == len(tiles):
            return ()
        if start + 4 <= len(tiles):
            group = tuple(tiles[start : start + 4])
            if len({_base_code(tile.code) for tile in group}) == 1:
                rest = search(start + 4)
                if rest is not None:
                    return (group,) + rest
        group = tuple(tiles[start : start + 3])
        if len(group) == 3:
            codes = [tile.code for tile in group]
            if len(set(_base_code(code) for code in codes)) == 1 or _is_chi(codes):
                rest = search(start + 3)
                if rest is not None:
                    return (group,) + rest
        return None

    if not tiles:
        return ()
    grouped = search(0)
    if grouped is None:
        raise VisionError("无法解析己方副露牌型")
    return grouped


def _meld_components(
    rgb: np.ndarray,
    hand_geometry: Sequence[tuple[int, int, int, int]] | None = None,
    *,
    pixel_min: int = _WHITE_MIN,
) -> list[tuple[int, int, int, int]]:
    height, width = rgb.shape[:2]
    if hand_geometry:
        hand_right = max(x + box_width for x, _, box_width, _ in hand_geometry)
        # The own hand and meld tray are laid out as one centred row.  With
        # several open melds the concealed hand is short and the tray starts
        # well left of 0.47w (for example four melds leave only two tiles in
        # hand, with the first meld starting around 0.45w).  Hand tiles are
        # ~145px tall at 1920 whereas meld faces are ~70-90px tall, and the
        # height filter below already excludes the hand, so the old x floor
        # is unnecessarily aggressive.
        x0 = max(int(0.25 * width), hand_right + int(0.015 * width))
    else:
        x0 = int(0.25 * width)
    boxes = _white_components(
        rgb,
        (x0 / width, 0.82, 0.99, 0.985),
        min_width=max(18, int(0.015 * width)),
        max_width=max(80, int(0.25 * width)),
        min_height=max(20, int(0.035 * height)),
        max_height=max(50, int(0.11 * height)),
        min_fill=0.20,
        pixel_min=pixel_min,
    )
    # A pinzu tile (especially 1p) has bright white dots inside its glyph.
    # When those dots are large enough to pass the component filter they look
    # like a small extra tile nested inside the real tile face and make the
    # meld partition impossible.  Drop any component that is mostly contained
    # in a larger component; real neighbouring tiles only overlap at an edge.
    def area(box: tuple[int, int, int, int]) -> int:
        return box[2] * box[3]

    def mostly_inside(
        inner: tuple[int, int, int, int], outer: tuple[int, int, int, int]
    ) -> bool:
        ix1 = max(inner[0], outer[0])
        iy1 = max(inner[1], outer[1])
        ix2 = min(inner[0] + inner[2], outer[0] + outer[2])
        iy2 = min(inner[1] + inner[3], outer[1] + outer[3])
        if ix2 <= ix1 or iy2 <= iy1:
            return False
        overlap = (ix2 - ix1) * (iy2 - iy1)
        return overlap >= area(inner) * 0.6 and area(outer) > area(inner) * 1.15

    return [
        box
        for index, box in enumerate(boxes)
        if not any(
            index != other_index and mostly_inside(box, other)
            for other_index, other in enumerate(boxes)
        )
    ]


def _split_meld_boxes(
    boxes: Sequence[tuple[int, int, int, int]], width: int
) -> list[tuple[int, int, int, int]]:
    # One upright meld tile is a little narrower than a hand tile.  The
    # ratio is stable across the supported 16:9 client sizes.  A component
    # spanning two or more overlapping tiles is split into equal chunks;
    # this is enough for the 127px two-tile component seen at 1364px.
    pitch = max(18, int(round(0.046 * width)))
    result: list[tuple[int, int, int, int]] = []
    for x, y, box_width, box_height in boxes:
        count = max(1, min(4, int(round(box_width / pitch))))
        for index in range(count):
            chunk_left = x + index * box_width // count
            chunk_right = x + (index + 1) * box_width // count
            result.append((chunk_left, y, chunk_right - chunk_left, box_height))
    return result


def _split_meld_boxes_by_pitch(
    boxes: Sequence[tuple[int, int, int, int]], pitch: int
) -> list[tuple[int, int, int, int]]:
    """Split merged opponent tile faces into roughly one-tile-wide chunks."""

    result: list[tuple[int, int, int, int]] = []
    for x, y, box_width, box_height in boxes:
        count = max(1, min(4, int(round(box_width / pitch))))
        for index in range(count):
            chunk_left = x + index * box_width // count
            chunk_right = x + (index + 1) * box_width // count
            result.append((chunk_left, y, chunk_right - chunk_left, box_height))
    return result


def detect_self_melds(
    rgb: np.ndarray,
    model: PjuraModel,
    *,
    hand_geometry: Sequence[tuple[int, int, int, int]] | None = None,
    pixel_min: int = _WHITE_MIN,
) -> tuple[tuple[TileBox, ...], ...]:
    """Read the player's own meld tray (chi/pon/kan)."""

    height, width = rgb.shape[:2]
    if hand_geometry is None:
        hand_geometry = hand_boxes(rgb, pixel_min=pixel_min)
    boxes = _split_meld_boxes(
        _meld_components(rgb, hand_geometry, pixel_min=pixel_min), width
    )
    tiles: list[TileBox] = []
    for box in boxes:
        predictions = _predict_rotations(model, rgb, box, (0, 90, 180, 270))
        rotation, prediction = max(
            predictions.items(), key=lambda item: item[1].confidence
        )
        if prediction.confidence < 0.15:
            continue
        tiles.append(
            TileBox(
                code=prediction.code,
                confidence=prediction.confidence,
                box=box,
                rotation=rotation,
            )
        )
    return _group_melds(tiles)


_OPPONENT_MELD_REGIONS = {
    1: ((0.75988, 0.0, 0.89165, 0.44531), 270),
    # The top player's open melds are rendered upright in the original frame
    # (they are not rotated 180 degrees like the left tray).
    2: ((0.17570, 0.0, 0.37848, 0.10156), 0),
    # A player with three or four melds (especially pon + kan) reaches
    # farther upward than the original reference rectangle allowed.
    3: ((0.02196, 0.48, 0.15007, 0.92838), 90),
}


def _low_confidence_kan_tiles(
    rgb: np.ndarray,
    model: PjuraModel,
    low_predictions: Sequence[TileBox],
) -> list[TileBox]:
    """Recover a kan whose four faces are partially occluded while animating.

    A freshly completed kan can be drawn under the game's gloss/overlay for
    a few frames.  All four faces then have similar but weak top-k support;
    their top-1 labels can even differ.  Only when four consecutive upright
    boxes all contain the same label in their top-k do we accept them as a
    kan.  Ordinary tray noise is not consecutive, and the recovered boxes
    still have to pass ``_group_melds`` together with the confident tiles.
    """

    candidates = [tile for tile in low_predictions if tile.rotation == 0]
    recovered: list[TileBox] = []
    index = 0
    while index + 4 <= len(candidates):
        run = candidates[index : index + 4]
        predictions = [
            model.predict_topk([_crop_bgr(rgb, tile.box)], top_k=5)[0]
            for tile in run
        ]
        best_code: str | None = None
        best_confidence = 0.0
        for first in predictions[0]:
            values: list[float] = []
            for row in predictions:
                matching = next(
                    (item.confidence for item in row if item.code == first.code),
                    None,
                )
                if matching is None:
                    break
                values.append(matching)
            else:
                average = sum(values) / len(values)
                if (
                    average > best_confidence
                    and average >= 0.08
                    and min(values) >= 0.05
                ):
                    best_code = first.code
                    best_confidence = average
        if best_code is not None:
            recovered.extend(
                TileBox(
                    code=best_code,
                    confidence=best_confidence,
                    box=tile.box,
                    rotation=0,
                )
                for tile in run
            )
            index += 4
        else:
            index += 1
    return recovered


def detect_opponent_melds(
    rgb: np.ndarray,
    model: PjuraModel,
    *,
    pixel_min: int = _WHITE_MIN,
) -> tuple[tuple[TileBox, ...], ...]:
    """Read open melds of the three opponents from the standard table layout.

    The meld trays are rotated so that every tile is upright for the
    classifier.  Chi, pon and four-identical-tile kans are supported.  The
    regions are shared by the 1366x768 and 1920x1080 client layouts.
    """

    height, width = rgb.shape[:2]
    result: list[tuple[TileBox, ...]] = [(), (), (), ()]
    # The relaxed right/top tray geometry below was measured on the standard
    # (bright) table theme.  The dark/galaxy theme renders the right player's
    # *closed* hand as white tile faces instead of yellow backs, so the same
    # box thresholds would read those hand tiles as melds.  Keep that theme
    # on the originally validated thresholds and top-tray rotation.
    standard_theme = pixel_min >= _WHITE_MIN
    for seat in (1, 2, 3):
        rect, rotation = _OPPONENT_MELD_REGIONS[seat]
        if seat == 2 and not standard_theme:
            rotation = 180
        x0, y0, x1, y1 = _rect(rect, width, height)
        crop = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2BGR)
        rotated = _rotate_bgr(crop, rotation)
        rotated_rgb = cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB)
        all_predictions: list[TileBox] = []
        if seat == 1 and standard_theme:
            # Right player: small, slightly diagonal tiles in a portrait
            # tray.  A called tile is turned sideways inside its own
            # portrait box, so every face is classified over all rotations.
            boxes = _white_components(
                rotated_rgb,
                (0.0, 0.0, 1.0, 1.0),
                min_width=max(20, int(0.018 * width)),
                max_width=max(64, int(0.09 * width)),
                min_height=max(30, int(0.035 * height)),
                max_height=max(60, int(0.145 * height)),
                min_fill=0.35,
                pixel_min=pixel_min,
            )
            pitch = max(18, int(round(0.020 * width)))
            for box in _split_meld_boxes_by_pitch(boxes, pitch):
                rotation_predictions = _predict_rotations(
                    model, rotated_rgb, box, (0, 90, 270, 180)
                )
                best_rotation, prediction = max(
                    rotation_predictions.items(),
                    key=lambda item: item[1].confidence,
                )
                all_predictions.append(
                    TileBox(
                        code=prediction.code,
                        confidence=prediction.confidence,
                        box=box,
                        rotation=best_rotation,
                    )
                )
        elif seat == 2 and standard_theme:
            # Top player: foreshortened upright faces that overlap into
            # horizontal strips.  Split each strip by the tile pitch, then
            # classify a pitch-wide crop lifted upward so the glyph is
            # centred like an upright tile instead of sitting at the top of
            # the white face.
            boxes = _white_components(
                rotated_rgb,
                (0.0, 0.0, 1.0, 1.0),
                min_width=max(20, int(0.018 * width)),
                max_width=max(80, int(0.09 * width)),
                min_height=max(16, int(0.03 * height)),
                max_height=max(40, int(0.10 * height)),
                min_fill=0.35,
                pixel_min=pixel_min,
            )
            pitch = max(18, int(round(0.028 * width)))
            frame_height, frame_width = rotated_rgb.shape[:2]
            for box in _split_meld_boxes_by_pitch(boxes, pitch):
                box_x, box_y, box_width, box_height = box
                crop_width = min(frame_width, pitch)
                centre = box_x + box_width / 2.0
                crop_x = max(
                    0,
                    min(
                        frame_width - crop_width,
                        int(round(centre - crop_width / 2.0)),
                    ),
                )
                crop_y = max(0, box_y - int(round(0.28 * box_height)))
                crop_height = min(frame_height - crop_y, box_height)
                rotation_predictions = _predict_rotations(
                    model,
                    rotated_rgb,
                    (crop_x, crop_y, crop_width, crop_height),
                    (0, 90, 180, 270),
                )
                best_rotation, prediction = max(
                    rotation_predictions.items(),
                    key=lambda item: item[1].confidence,
                )
                all_predictions.append(
                    TileBox(
                        code=prediction.code,
                        confidence=prediction.confidence,
                        box=box,
                        rotation=best_rotation,
                    )
                )
        else:
            # Seat 3 on every theme, plus the legacy path for seats 1 and 2
            # on non-standard (dark) themes.
            # The opponent trays contain full-size tile faces.  Their vertical
            # size is much larger than the own-hand meld rail; filter UI sparkles
            # and card backs by shape first, then by the model's confidence.
            upright_boxes = _white_components(
                rotated_rgb,
                (0.0, 0.0, 1.0, 1.0),
                # Tiles in a tall left tray can be slightly narrower than a
                # single open tile; excluding them breaks a pon + kan group.
                min_width=max(16, int(0.025 * width)),
                max_width=max(48, int(0.08 * width)),
                min_height=max(30, int(0.065 * height)),
                max_height=max(60, int(0.13 * height)),
                min_fill=0.35,
                pixel_min=pixel_min,
            )
            # An open kan / added kan has one sideways tile whose face has the
            # upright tile's width and height swapped.  A second pass catches
            # those landscape components; duplicate boxes are removed by set().
            sideways_boxes = _white_components(
                rotated_rgb,
                (0.0, 0.0, 1.0, 1.0),
                min_width=max(48, int(0.065 * height)),
                max_width=max(80, int(0.13 * height)),
                min_height=max(24, int(0.025 * width)),
                max_height=max(54, int(0.08 * width)),
                min_fill=0.35,
                pixel_min=pixel_min,
            )
            # A component caught by the sideways pass must really be landscape.
            # Otherwise a clipped hand tile next to the tray (wide and short
            # white component) is pulled in and breaks a valid meld partition.
            landscape_boxes = [
                box for box in sideways_boxes if box[2] > box[3] * 1.2
            ]
            boxes = sorted(
                set(upright_boxes) | set(landscape_boxes), key=lambda box: box[0]
            )
            for box in boxes:
                # A sideways tile needs a 90-degree turn before classification.
                # Upright tiles keep the existing zero-rotation fast path.
                if box[2] > box[3] * 1.2:
                    rotation_predictions = _predict_rotations(
                        model, rotated_rgb, box, (90, 270)
                    )
                    best_rotation, prediction = max(
                        rotation_predictions.items(),
                        key=lambda item: item[1].confidence,
                    )
                    prediction = TileBox(
                        code=prediction.code,
                        confidence=prediction.confidence,
                        box=box,
                        rotation=best_rotation,
                    )
                else:
                    prediction = classify_upright(rotated_rgb, model, [box])[0]
                all_predictions.append(prediction)
        all_predictions.sort(key=lambda tile: tile.box[0])
        # These regions also contain avatars, tile backs and UI fragments that
        # can occasionally be classified as a single honour tile.  Accept only
        # a clean partition into complete melds.
        candidates: list[tuple[tuple[TileBox, ...], ...]] = []
        high = [tile for tile in all_predictions if tile.confidence >= 0.35]
        relaxed = [
            tile for tile in all_predictions if tile.confidence >= 0.10
        ]
        for tile_set in (high, relaxed):
            if not tile_set:
                continue
            try:
                candidates.append(_group_melds(tile_set))
            except VisionError:
                continue
        if (seat == 3 or not standard_theme) and high != all_predictions:
            low_predictions = [
                tile for tile in all_predictions if tile.confidence < 0.35
            ]
            recovered = _low_confidence_kan_tiles(
                rotated_rgb, model, low_predictions
            )
            if recovered:
                try:
                    candidates.append(
                        _group_melds(
                            sorted(
                                high + recovered, key=lambda tile: tile.box[0]
                            )
                        )
                    )
                except VisionError:
                    pass
        if candidates:
            result[seat] = max(
                candidates,
                key=lambda groups: sum(len(group) for group in groups),
            )
    return tuple(result)


def drawn_index(
    hand: Sequence[TileBox],
    *,
    height: int,
    expected_without_draw: int = 13,
) -> int | None:
    """Return the index of the fresh tile in a 14-tile hand.

    Mahjong Soul normally keeps the drawn tile at the far right.  Depending
    on the player's auto-sort setting it can instead be raised inside the
    sorted hand (seen in ``game-live-first-turn.png`` where 1z is drawn).
    """

    if len(hand) != expected_without_draw + 1:
        return None
    baseline = sorted(tile.box[1] for tile in hand)[len(hand) // 2]
    threshold = max(8, round(0.015 * height))
    raised = [
        index
        for index, tile in enumerate(hand)
        if tile.box[1] < baseline - threshold
    ]
    if raised:
        return raised[-1]
    # With auto-sort the drawn tile can remain at the right edge without
    # being raised; it is then separated from the previous tile by a wider
    # gap than the regular hand spacing.  No raised tile and no edge gap
    # usually means a call-discard frame rather than a draw.  Treating that
    # as a draw would invent a tile and mislead the decision engine.
    if len(hand) >= 2:
        gaps = [
            hand[i].box[0] - (hand[i - 1].box[0] + hand[i - 1].box[2])
            for i in range(1, len(hand))
        ]
        typical = sorted(gaps[:-1])[len(gaps[:-1]) // 2] if len(gaps) > 1 else 0
        gap_threshold = max(10, round(0.012 * height * 16 / 9))
        if gaps[-1] > max(gap_threshold, typical + 8):
            return len(hand) - 1
    return None


_CALL_BANNER_BOX = (0.2933, 0.6389, 0.6598, 0.8083)  # 400,490,900,620 at 1364x767
_CALL_BANNER_COLOURS: dict[str, tuple[tuple[int, int], int, int]] = {
    "chi": ((65, 90), 120, 70),
    "pon": ((92, 106), 170, 80),
    # Red/orange banners: hue 0 is a win (和) banner, hue ~12 is reach (立直).
    # The hue is disambiguated per connected component below.
    "win": ((172, 18), 170, 110),
    "prompt": ((125, 155), 150, 80),
}
_CALL_BANNER_MIN_AREA = 1500.0
_CALL_BANNER_SIZE = ((100, 260), (35, 100))
_ACTION_TIMER_BOX = (0.70, 0.60, 0.86, 0.82)
_KYOTAKU_COUNTER_BOX = (0.02, 0.10, 0.11, 0.18)
_HONBA_COUNTER_BOX = (0.11, 0.10, 0.20, 0.18)

# Recognition-only HUD crops.  These harvest the geometry from the reference
# Majan 1366 layout (scaled relative to the client area) and are deliberately
# tighter than the detection-backed fallback crops.  Direct PP-OCR recognition
# on these crops is ~50-100x faster than running the detection model for every
# HUD field.  The old detection-backed reader remains as a correctness net.
_FAST_ROUND_BOX = (0.47584, 0.359375, 0.52708, 0.391925)
_FAST_REMAINING_BOX = (0.471, 0.394, 0.531, 0.424)
_FAST_SCORE_RECTS = (
    (0.472, 0.432, 0.530, 0.462, 0),
    (0.534, 0.351, 0.559, 0.429, 270),
    (0.472, 0.321, 0.530, 0.351, 180),
    (0.445, 0.351, 0.470, 0.429, 90),
)
_FAST_KYOTAKU_BOX = (0.06003, 0.125, 0.07906, 0.16276)
_FAST_HONBA_BOX = (0.13177, 0.125, 0.15227, 0.16276)
_FAST_MATCH_BOXES = (
    (0.010, 0.170, 0.200, 0.230),
    (0.010, 0.170, 0.190, 0.230),
    (0.008, 0.168, 0.200, 0.232),
)
_FAST_TIMER_BOX = (0.732, 0.707, 0.900, 0.822)
_FAST_MATCH_MIN_SCORE = 0.70
_FAST_TIMER_MAX_SECONDS = 360


class HudReader:
    """RapidOCR-backed HUD reader with a process-wide lazy engine."""

    def __init__(self) -> None:
        self._engine: Any | None = None
        self._lock = threading.RLock()

    def _get_engine(self) -> Any:
        if self._engine is None:
            with self._lock:
                if self._engine is None:
                    try:
                        from rapidocr_onnxruntime import RapidOCR
                    except ImportError as exc:
                        raise RuntimeError(
                            "rapidocr_onnxruntime is not installed in this interpreter"
                        ) from exc
                    engine = RapidOCR()
                    self._engine = engine
        return self._engine

    def _texts_scored(
        self,
        rgb: np.ndarray,
        rect: Sequence[float],
        *,
        rotation: int = 0,
        scale: int = 4,
    ) -> list[tuple[str, float]]:
        height, width = rgb.shape[:2]
        box = _rect(rect, width, height)
        image = Image.fromarray(rgb[:, :, :3]).crop(box)
        if rotation:
            image = image.rotate(rotation, expand=True)
        if scale > 1:
            image = image.resize(
                (image.width * scale, image.height * scale),
                Image.Resampling.LANCZOS,
            )
        with self._lock:
            engine = self._get_engine()
            result, _ = engine(np.asarray(image), text_score=0.05)
        texts: list[tuple[str, float]] = []
        for entry in result or []:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                score = float(entry[2]) if len(entry) >= 3 else 0.0
                texts.append(
                    (unicodedata.normalize("NFKC", str(entry[1])).strip(), score)
                )
        return texts

    def _texts(
        self,
        rgb: np.ndarray,
        rect: Sequence[float],
        *,
        rotation: int = 0,
        scale: int = 4,
    ) -> list[str]:
        return [
            text
            for text, _score in self._texts_scored(
                rgb, rect, rotation=rotation, scale=scale
            )
        ]

    def _rec_image(self, image: Image.Image) -> list[tuple[str, float]]:
        """Run PP-OCR recognition only on an already cropped image."""

        with self._lock:
            engine = self._get_engine()
            result, _ = engine(
                np.asarray(image),
                use_det=False,
                use_cls=False,
                use_rec=True,
            )
        texts: list[tuple[str, float]] = []
        for entry in result or []:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            if isinstance(entry[0], str):
                text, score = entry[0], entry[1]
            elif len(entry) >= 3 and isinstance(entry[1], str):
                text, score = entry[1], entry[2]
            else:
                continue
            texts.append(
                (unicodedata.normalize("NFKC", str(text)).strip(), float(score))
            )
        return texts

    def _texts_rec(
        self,
        rgb: np.ndarray,
        rect: Sequence[float],
        *,
        rotation: int = 0,
    ) -> list[tuple[str, float]]:
        """Recognition-only OCR on a tight, fixed HUD crop."""

        height, width = rgb.shape[:2]
        x0, y0, x1, y1 = _rect(rect, width, height)
        image = Image.fromarray(rgb[:, :, :3]).crop((x0, y0, x1, y1))
        if rotation:
            image = image.rotate(rotation, expand=True)
        return self._rec_image(image)

    def read_action_timer(self, rgb: np.ndarray) -> int | None:
        """Return the countdown value when the decision timer is visible.

        The large timer sits below the hand area.  A real countdown is
        recognised with high confidence; low-confidence OCR fragments on
        lobby/replay frames must not be mistaken for a decision phase.
        """

        for text, score in self._texts_rec(rgb, _FAST_TIMER_BOX):
            if score < 0.60:
                continue
            compact = re.sub(r"\s+", "", text)
            # Long-thinking rooms show values well above 60 seconds, and the
            # nearby "+N" bonus digits can be glued to the timer by OCR (for
            # example "4+16" in a 5+20 room).  The number before "+" is the
            # live countdown; the reserve digits must not leak into it.
            if "+" in compact:
                compact = compact.split("+", 1)[0]
            if not compact:
                continue
            # OCR may include a neighbouring button glyph (e.g. "過10").
            for number in re.findall(r"\d{1,3}", compact):
                value = int(number)
                if 1 <= value <= _FAST_TIMER_MAX_SECONDS:
                    return value
        return None

    def has_away_dialog(self, rgb: np.ndarray) -> bool:
        """Return True when the game's auto-play/away modal covers the table.

        Mahjong Soul dims the table and displays a large dialog when the
        player is away.  OCR is noisy on the dialog text, so accept only the
        stable keyword combination (检测 + 离开/病开 + 自动/动模).
        """

        tokens = self._texts_rec(rgb, (0.26, 0.34, 0.74, 0.50))
        compact = "".join(text for text, score in tokens if score >= 0.25)
        if "检测" not in compact:
            return False
        leave = any(word in compact for word in ("离开", "病开", "离状", "于离"))
        auto = any(word in compact for word in ("自动", "目动", "动模", "动摸", "启动"))
        return leave and auto

    def _read_counter_fast(
        self, rgb: np.ndarray, rect: Sequence[float]
    ) -> int | None:
        """Recognition-only read of one xN counter; None means no token."""

        for text, score in self._texts_rec(rgb, rect):
            if score < 0.30:
                continue
            compact = re.sub(r"\s+", "", text)
            match = re.fullmatch(r"[xX×](\d{1,3})", compact)
            if match is None:
                match = re.fullmatch(r"(\d{1,3})", compact)
            if match is not None:
                return int(match.group(1))
        return None

    def _read_counter(self, rgb: np.ndarray, rect: Sequence[float]) -> int:
        """Read one of the top-left riichi-stick / honba counters.

        The counter is drawn as "xN"; RapidOCR sometimes splits the x and
        the digit into separate tokens (and occasionally emits unrelated
        low-confidence fragments from the icon).  Prefer a token that starts
        with x/×; otherwise accept a high-confidence standalone number.
        Zero is also the safe default when the HUD hides the counter.
        """

        numeric: list[tuple[int, float]] = []
        for text, score in self._texts_scored(rgb, rect, scale=4):
            if score < 0.50:
                continue
            compact = re.sub(r"\s+", "", text)
            match = re.fullmatch(r"[xX×](\d{1,3})", compact)
            if match is not None:
                return int(match.group(1))
            match = re.fullmatch(r"(\d{1,3})", compact)
            if match is not None and score >= 0.70:
                numeric.append((int(match.group(1)), score))
        if not numeric:
            return 0
        return max(numeric, key=lambda item: item[1])[0]

    def read_counters(self, rgb: np.ndarray) -> tuple[int, int]:
        """Return (kyotaku, honba) visible below the dora indicators."""

        kyotaku = self._read_counter_fast(rgb, _FAST_KYOTAKU_BOX)
        if kyotaku is None:
            kyotaku = self._read_counter(rgb, _KYOTAKU_COUNTER_BOX)
        honba = self._read_counter_fast(rgb, _FAST_HONBA_BOX)
        if honba is None:
            honba = self._read_counter(rgb, _HONBA_COUNTER_BOX)
        return kyotaku, honba

    def read_match_type(self, rgb: np.ndarray, round_wind: str) -> str:
        """Read 四人东/四人南 from the room label below the dora HUD.

        The Korean/Chinese room name is not needed; only the game-length
        token is used.  Fall back to hanchan for unreadable labels to keep
        the previous behaviour.
        """

        # A single-pixel crop difference can flip 南 to 中 in the compact
        # recognition model, so try a couple of slightly different crops.
        for rect in _FAST_MATCH_BOXES:
            for token, score in self._texts_rec(rgb, rect):
                if score < _FAST_MATCH_MIN_SCORE:
                    continue
                compact = re.sub(r"\s+", "", token)
                if re.search(r"[四4]人(?:南|南場|南场)", compact):
                    return "hanchan"
                if re.search(r"[四4]人(?:东|東|一局)", compact):
                    return "tonpuu"
        return "hanchan"

    def _parse_round(
        self, tokens: Iterable[tuple[str, float]]
    ) -> tuple[str, int] | None:
        mapping = {
            "東": "E",
            "东": "E",
            "束": "E",
            "南": "S",
            "西": "W",
            "北": "N",
        }
        for token, score in tokens:
            if score < 0.55:
                continue
            compact = re.sub(r"\s+", "", token)
            match = re.search(r"([東东束南西西北])([1-4])局", compact)
            if match is not None:
                return mapping[match.group(1)], int(match.group(2))
        for token, score in tokens:
            if score < 0.55 or "局" not in token:
                continue
            compact = re.sub(r"\s+", "", token)
            round_char: str | None = None
            for char in compact:
                round_char = mapping.get(char)
                if round_char is not None:
                    break
            digit = re.search(r"([1-4])", compact)
            if round_char is not None:
                return round_char, int(digit.group(1)) if digit is not None else 1
        return None

    def _parse_remaining(
        self, tokens: Iterable[tuple[str, float]]
    ) -> int | None:
        for token, score in tokens:
            if score < 0.70:
                continue
            compact = re.sub(r"\s+", "", token)
            match = re.search(r"余\D*(\d{1,3})", compact)
            if match is None and score >= 0.90:
                match = re.search(r"(\d{1,3})", compact)
            if match is not None:
                value = int(match.group(1))
                if 0 <= value <= 70:
                    return value
        return None

    def _read_scores_fast(self, rgb: np.ndarray) -> tuple[int, int, int, int] | None:
        scores: list[int] = []
        for x0, y0, x1, y1, rotation in _FAST_SCORE_RECTS:
            found: int | None = None
            for token, score in self._texts_rec(
                rgb, (x0, y0, x1, y1), rotation=rotation
            ):
                if score < 0.60:
                    continue
                compact = re.sub(r"\s+", "", token)
                match = re.search(r"\d{2,7}", compact)
                if match is not None:
                    found = int(match.group())
                    break
            if found is None:
                return None
            scores.append(found)
        return tuple(scores)  # type: ignore[return-value]

    def read_fast(self, rgb: np.ndarray) -> HudReading | None:
        """Read the HUD with recognition-only OCR.

        Returns None for any unreadable core field or dealer marker; callers
        then fall back to the slower detection-backed reader.
        """

        round_info = self._parse_round(self._texts_rec(rgb, _FAST_ROUND_BOX))
        if round_info is None:
            return None
        round_char, kyoku = round_info
        remaining = self._parse_remaining(self._texts_rec(rgb, _FAST_REMAINING_BOX))
        if remaining is None:
            return None
        scores = self._read_scores_fast(rgb)
        if scores is None:
            return None
        dealer = _dealer_offset(rgb)
        if dealer is None:
            return None
        kyotaku, honba = self.read_counters(rgb)
        return HudReading(
            round_wind=round_char,
            kyoku=kyoku,
            remaining=remaining,
            scores=scores,
            dealer_offset=dealer,
            honba=honba,
            kyotaku=kyotaku,
            action_seconds=self.read_action_timer(rgb),
            match_type=self.read_match_type(rgb, round_char),
        )

    def read(self, rgb: np.ndarray) -> HudReading:
        fast = self.read_fast(rgb)
        if fast is not None:
            return fast
        return self._read_slow(rgb)

    def _read_slow(self, rgb: np.ndarray) -> HudReading:
        height, width = rgb.shape[:2]
        center_tokens = self._texts(rgb, (0.43, 0.31, 0.58, 0.45), scale=3)
        # Round wind and kyoku are in one label e.g. 東1局.  RapidOCR often
        # reads 東 as 束; normalise both before extracting the value.  Parse
        # per-token because OCR also emits unrelated nearby numeric tokens.
        round_char: str | None = None
        kyoku = 1
        mapping = {
            "東": "E",
            "东": "E",
            "束": "E",
            "南": "S",
            "西": "W",
            "北": "N",
        }
        for token in center_tokens:
            compact = re.sub(r"\s+", "", token)
            match = re.search(r"([東东束南西西北])([1-4])局", compact)
            if match is None:
                continue
            round_char = mapping.get(match.group(1))
            kyoku = int(match.group(2))
            break
        if round_char is None:
            for token in center_tokens:
                if "局" not in token:
                    continue
                for char in token:
                    round_char = mapping.get(char)
                    if round_char is not None:
                        break
                digit = re.search(r"([1-4])", token)
                if digit is not None:
                    kyoku = int(digit.group(1))
                break

        remaining: int | None = None
        for token in center_tokens:
            compact = re.sub(r"\s+", "", token)
            match = re.search(r"余\D*(\d{1,3})", compact)
            if match is not None:
                remaining = int(match.group(1))
                break
        if remaining is None:
            raise VisionError("无法读取余牌")
        if not 0 <= remaining <= 70:
            raise VisionError(f"余牌数值异常: {remaining}")
        if round_char is None:
            raise VisionError("无法读取场风")

        score_rects = (
            (0.464, 0.420, 0.536, 0.474, 0),
            (0.520, 0.335, 0.566, 0.430, 90),
            (0.464, 0.307, 0.536, 0.361, 180),
            (0.433, 0.335, 0.479, 0.430, 270),
        )
        scores: list[int] = []
        for x0, y0, x1, y1, rotation in score_rects:
            values = self._texts(rgb, (x0, y0, x1, y1), rotation=rotation, scale=4)
            found: int | None = None
            for value in values:
                match = re.fullmatch(r"\d{2,7}", re.sub(r"\s+", "", value))
                if match is None:
                    match = re.search(r"\d{2,7}", value)
                if match is not None:
                    found = int(match.group())
                    break
            if found is None:
                raise VisionError("无法读取分数")
            scores.append(found)

        dealer = _dealer_offset(rgb)
        if dealer is None:
            raise VisionError("无法识别庄家标记")
        kyotaku, honba = self.read_counters(rgb)
        match_type = self.read_match_type(rgb, round_char)
        return HudReading(
            round_wind=round_char,
            kyoku=kyoku,
            remaining=remaining,
            scores=tuple(scores),
            dealer_offset=dealer,
            honba=honba,
            kyotaku=kyotaku,
            action_seconds=self.read_action_timer(rgb),
            match_type=match_type,
        )

    def call_actions(self, rgb: np.ndarray) -> tuple[str, ...]:
        """Read the coloured call prompt above the hand."""

        height, width = rgb.shape[:2]
        x0, y0, x1, y1 = _rect(_CALL_BANNER_BOX, width, height)
        crop = rgb[y0:y1, x0:x1, :3]
        if crop.size == 0:
            return ()
        hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)
        hue, saturation, value = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        sx, sy = width / 1364.0, height / 767.0
        found: set[str] = set()
        for label, ((low, high), min_saturation, min_value) in _CALL_BANNER_COLOURS.items():
            hues = (hue >= low) & (hue <= high) if low <= high else (hue >= low) | (hue <= high)
            mask = hues & (saturation >= min_saturation) & (value >= min_value)
            joined = cv2.morphologyEx(
                mask.astype(np.uint8) * 255,
                cv2.MORPH_CLOSE,
                np.ones((5, 9), dtype=np.uint8),
            )
            count, _, stats, _ = cv2.connectedComponentsWithStats(joined)
            for index in range(1, count):
                x, y, banner_width, banner_height, area = (
                    int(value_) for value_ in stats[index]
                )
                if area < _CALL_BANNER_MIN_AREA * sx * sy:
                    continue
                (min_w, max_w), (min_h, max_h) = _CALL_BANNER_SIZE
                if not (min_w * sx <= banner_width <= max_w * sx):
                    continue
                if not (min_h * sy <= banner_height <= max_h * sy):
                    continue
                # The Pom banner can be partially covered by the Chi banner or
                # its glow; a real frame shows a fill ratio of ~0.27.  A 0.30
                # gate silently dropped it and removed an available call.
                if area < 0.25 * banner_width * banner_height:
                    continue
                if label == "win":
                    piece = mask[y : y + banner_height, x : x + banner_width]
                    wrapped = hue[y : y + banner_height, x : x + banner_width][piece].astype(int)
                    wrapped = np.where(wrapped >= 90, wrapped - 180, wrapped)
                    banner_hue = float(np.median(wrapped)) if wrapped.size else None
                    found.add(
                        "reach"
                        if banner_hue is not None and banner_hue >= 7
                        else "win"
                    )
                else:
                    found.add(label)
                break
        return tuple(sorted(found))


def _red_fraction(crop: np.ndarray) -> float:
    r = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    b = crop[:, :, 2].astype(np.int16)
    mask = (r - g > 40) & (r - b > 30) & (r > 120)
    return float(mask.mean()) if mask.size else 0.0


def _dealer_offset(rgb: np.ndarray) -> int | None:
    height, width = rgb.shape[:2]
    markers = {
        3: (0.423, 0.296, 0.448, 0.326),
        2: (0.556, 0.296, 0.582, 0.326),
        1: (0.556, 0.458, 0.585, 0.494),
        0: (0.414, 0.459, 0.444, 0.495),
    }
    best_offset: int | None = None
    best_score = 0.25
    for offset, (x0, y0, x1, y1) in markers.items():
        crop = rgb[
            int(y0 * height) : int(y1 * height),
            int(x0 * width) : int(x1 * width),
        ]
        score = _red_fraction(crop)
        if score > best_score:
            best_score = score
            best_offset = offset
    return best_offset


def estimate_score(rgb: np.ndarray, model: PjuraModel) -> dict[str, Any]:
    """Small diagnostic helper for interactive checks."""

    pixel_min = tile_white_min(rgb)
    return {
        "hand": [
            t.code for t in detect_hand(rgb, model, pixel_min=pixel_min)
        ],
        "dora": [
            t.code for t in detect_dora(rgb, model, pixel_min=pixel_min)
        ],
        "rivers": [
            [t.code for t in river]
            for river in detect_rivers(rgb, model, pixel_min=pixel_min)
        ],
    }
