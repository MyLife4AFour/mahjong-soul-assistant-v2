"""Compact screen-glyph fallback classifier.

The pjura model is very accurate on hand-sized tiles, but the tiny dora
indicator faces are drawn differently and can fall outside its training
distribution.  This module reuses the screen-derived 72x72 glyph templates
from v1 as a narrow fallback for low-confidence number-tile predictions.
It is deliberately not used for full hands or rivers.
"""

from __future__ import annotations

from pathlib import Path
from functools import lru_cache
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

GLYPH_TEMPLATE_DIR = Path(__file__).resolve().parent / "screen_tiles"

_GLYPH_SIZE = 72
_GLYPH_INNER = 64
_GLYPH_SHIFT = 4
_GLYPH_BLANK = 10
_GLYPH_BLANK_SCORE = 0.55
_GLYPH_COLOR_WEIGHT = 0.75
_GLYPH_GREEN_GATE = 0.05
_RED_FIVE_THRESHOLD = 0.11
_WHITE_MIN = 245

GlyphColorProfile = tuple[float, float, float]
GlyphTemplates = tuple[tuple[str, np.ndarray, GlyphColorProfile], ...]


def _glyph_color_profile(rgb: np.ndarray) -> GlyphColorProfile:
    red = rgb[..., 0].astype(np.int16)
    green = rgb[..., 1].astype(np.int16)
    blue = rgb[..., 2].astype(np.int16)
    red_mask = (
        (red > 120)
        & (green < 150)
        & (red - green > 40)
        & (red - blue > 30)
    )
    green_mask = (green > 60) & (green - red > 15) & (green - blue > 15)
    high = rgb.max(axis=2).astype(np.int16)
    low = rgb.min(axis=2).astype(np.int16)
    black_mask = (high < 100) & (high - low < 45)
    return (
        float(red_mask.mean()),
        float(green_mask.mean()),
        float(black_mask.mean()),
    )


def _glyph_color_similarity(
    query: GlyphColorProfile, template: GlyphColorProfile
) -> float:
    return 1.0 - 0.5 * sum(
        abs(left - right) for left, right in zip(query, template)
    )


@lru_cache(maxsize=1)
def load_glyph_templates(
    directory: Path = GLYPH_TEMPLATE_DIR,
) -> GlyphTemplates:
    paths = sorted(directory.glob("*.png"))
    if not paths:
        raise RuntimeError(f"no screen glyph templates: {directory}")
    templates: list[tuple[str, np.ndarray, GlyphColorProfile]] = []
    for path in paths:
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        if rgb.shape[:2] != (_GLYPH_SIZE, _GLYPH_SIZE):
            raise RuntimeError(
                f"unexpected screen glyph size {rgb.shape[:2]}: {path}"
            )
        templates.append(
            (
                path.stem,
                cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY),
                _glyph_color_profile(rgb),
            )
        )
    return tuple(templates)


def _red_fraction(rgb: np.ndarray) -> float:
    red = rgb[:, :, 0].astype(np.int16)
    green = rgb[:, :, 1].astype(np.int16)
    blue = rgb[:, :, 2].astype(np.int16)
    mask = (red - green > 40) & (red - blue > 30) & (red > 120)
    return float(mask.mean()) if mask.size else 0.0


def _glyph_from_face(
    face: np.ndarray,
    *,
    size: int = _GLYPH_SIZE,
    inner: int = _GLYPH_INNER,
    pixel_min: int = _WHITE_MIN,
) -> tuple[np.ndarray, int]:
    mask = np.all(face >= pixel_min, axis=2).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        return np.full((size, size, 3), 255, dtype=np.uint8), 0
    index = 1 + int(np.argmax(stats[1:, 4]))
    component = (labels == index).astype(np.uint8)
    contours, _ = cv2.findContours(
        component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    solid = np.zeros_like(mask)
    cv2.drawContours(solid, contours, -1, 1, thickness=-1)
    rgb = face.astype(np.int16)
    red = rgb[..., 0]
    green = rgb[..., 1]
    blue = rgb[..., 2]
    edge_blue = (blue > red + 25) & (blue > green + 15) & (blue > 80)
    yellow = (
        (red > 170)
        & (green > 140)
        & (blue < 130)
        & (red - blue > 60)
        & (green - blue > 50)
    )
    dark = (face.max(axis=2) < 100) & (
        face.max(axis=2).astype(np.int16)
        - face.min(axis=2).astype(np.int16)
        < 45
    )
    red_ink = (
        (red > 120)
        & (green < 150)
        & (red - green > 40)
        & (red - blue > 30)
    )
    green_ink = (green > 60) & (green - red > 15) & (green - blue > 15)
    candidate = (dark | red_ink | green_ink) & ~edge_blue
    near_face = cv2.dilate(
        solid, np.ones((3, 3), dtype=np.uint8), iterations=1
    )
    ink_count, ink_labels, _, _ = cv2.connectedComponentsWithStats(
        candidate.astype(np.uint8), connectivity=8
    )
    colored_ink = np.zeros_like(candidate)
    for index in range(1, ink_count):
        component_mask = ink_labels == index
        if np.any(component_mask & near_face):
            colored_ink |= component_mask
    ink = (
        (solid > 0)
        & (face.min(axis=2) < 240)
        & ~edge_blue
        & ~yellow
    ) | colored_ink
    ys, xs = np.where(ink)
    if len(xs) == 0:
        return np.full((size, size, 3), 255, dtype=np.uint8), 0
    clean = np.full_like(face, 255)
    clean[ink] = face[ink]
    crop = clean[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    height, width = crop.shape[:2]
    scale = inner / max(width, height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    resized = cv2.resize(
        crop, (new_width, new_height), interpolation=cv2.INTER_AREA
    )
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    x = (size - new_width) // 2
    y = (size - new_height) // 2
    canvas[y : y + new_height, x : x + new_width] = resized
    return canvas, len(xs)


def _glyph_score(query: np.ndarray, template: np.ndarray) -> float:
    padded = cv2.copyMakeBorder(
        query,
        _GLYPH_SHIFT,
        _GLYPH_SHIFT,
        _GLYPH_SHIFT,
        _GLYPH_SHIFT,
        cv2.BORDER_CONSTANT,
        value=255,
    )
    return float(
        cv2.matchTemplate(
            padded, template, cv2.TM_CCOEFF_NORMED
        ).max()
    )


def classify_glyph_box(
    rgb: np.ndarray,
    box: tuple[int, int, int, int],
    *,
    rotations: Sequence[int] = (0,),
    pixel_min: int = _WHITE_MIN,
) -> tuple[str, float, int]:
    """Return ``(code, score, ink_area)`` for one upright tile face."""

    x, y, width, height = box
    face = rgb[y : y + height, x : x + width]
    canvas, ink_area = _glyph_from_face(face, pixel_min=pixel_min)
    if ink_area < _GLYPH_BLANK:
        return "5z", _GLYPH_BLANK_SCORE, ink_area
    query_profile = _glyph_color_profile(canvas)
    color_weight = (
        _GLYPH_COLOR_WEIGHT if query_profile[1] > _GLYPH_GREEN_GATE else 0.0
    )
    gray = cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY)
    templates = load_glyph_templates()
    best_score = -1.0
    best_code = "?"
    for rotation in rotations:
        if rotation not in (0, 90, 180, 270):
            raise ValueError("glyph rotation must be 0, 90, 180 or 270")
        rotated = np.ascontiguousarray(np.rot90(gray, rotation // 90))
        for code, template, template_profile in templates:
            score = _glyph_score(rotated, template)
            if color_weight:
                score += color_weight * _glyph_color_similarity(
                    query_profile, template_profile
                )
            if score > best_score:
                best_score = score
                best_code = code
    if best_code in {"5m", "5p", "5s", "0m", "0p", "0s"}:
        suffix = best_code[-1]
        red_fraction = _red_fraction(face)
        best_code = (
            "0" if red_fraction >= _RED_FIVE_THRESHOLD else "5"
        ) + suffix
    return best_code, best_score, ink_area
