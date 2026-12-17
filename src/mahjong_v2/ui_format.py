"""Small, testable formatting helpers for the desktop UI."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

SEAT_NAMES = ("自家", "下家", "对家", "上家")
HONOR_NAMES = {"E": "东", "S": "南", "W": "西", "N": "北", "P": "白", "F": "发", "C": "中"}
HONOR_ASSETS = {"E": "1z", "S": "2z", "W": "3z", "N": "4z", "P": "5z", "F": "6z", "C": "7z"}
SUIT_NAMES = {"m": "万", "p": "筒", "s": "索"}
NUMERALS = "一二三四五六七八九"
IMAGE_HONOR_NAMES = {"1z": "东", "2z": "南", "3z": "西", "4z": "北", "5z": "白", "6z": "发", "7z": "中"}


def _is_ui_tile(token: str) -> bool:
    return bool(
        re.fullmatch(r"[ESWNPFC]", token)
        or re.fullmatch(r"[1-9][mps]", token)
        or re.fullmatch(r"0[mps]", token)
        or re.fullmatch(r"5[mps]r", token)
    )


def tile_asset(code: str) -> str:
    """Map a classifier/mjai tile code to a face sprite asset name."""

    if code in HONOR_ASSETS:
        return HONOR_ASSETS[code]
    red = re.fullmatch(r"5([mps])r", code)
    if red:
        return f"0{red.group(1)}"
    if re.fullmatch(r"0[mps]", code):
        return code
    if re.fullmatch(r"[1-9][mps]", code):
        return code
    return code


def tile_text(code: str) -> str:
    """Human-readable Chinese tile name used for rivers and action text."""

    if code in IMAGE_HONOR_NAMES:
        return IMAGE_HONOR_NAMES[code]
    if code in HONOR_NAMES:
        return HONOR_NAMES[code]
    m = re.fullmatch(r"5([mps])r", code)
    if m:
        return f"赤五{SUIT_NAMES[m.group(1)]}"
    m = re.fullmatch(r"0([mps])", code)
    if m:
        return f"赤五{SUIT_NAMES[m.group(1)]}"
    m = re.fullmatch(r"([1-9])([mps])", code)
    if m:
        return f"{NUMERALS[int(m.group(1)) - 1]}{SUIT_NAMES[m.group(2)]}"
    return code


def action_text(label: str) -> str:
    """Translate tile tokens embedded in Mortal action labels."""

    parts: list[str] = []
    for token in label.split():
        if _is_ui_tile(token):
            parts.append(tile_text(token))
        else:
            parts.append(token)
    return " ".join(parts)


def seat_text(seat: int) -> str:
    return SEAT_NAMES[seat] if 0 <= seat < len(SEAT_NAMES) else f"座位{seat}"


def wind_text(letter: str) -> str:
    return {"E": "东", "S": "南", "W": "西", "N": "北"}.get(letter, letter)


def match_text(match_type: str) -> str:
    return {"hanchan": "半庄战", "tonpuu": "东风战"}.get(match_type, match_type)


def meld_text(event: dict[str, object]) -> str:
    kind = str(event.get("type", ""))
    if kind == "chi":
        return f"吃 {tile_text(str(event.get('pai', '')))}"
    if kind == "pon":
        return f"碰 {tile_text(str(event.get('pai', '')))}"
    if kind == "ankan":
        consumed = event.get("consumed") or []
        return f"暗杠 {tile_text(str(consumed[0]))}" if consumed else "暗杠"
    if kind == "kakan":
        return f"加杠 {tile_text(str(event.get('pai', '')))}"
    if kind == "daiminkan":
        return f"大明杠 {tile_text(str(event.get('pai', '')))}"
    return kind or "副露"


def relative_scores(q_values: Sequence[float]) -> list[float]:
    """Softmax-normalized scores for display; 0 for an empty input."""

    if not q_values:
        return []
    highest = max(q_values)
    exps = [math.exp(q - highest) for q in q_values]
    total = sum(exps)
    return [value / total for value in exps]


def percent_text(value: float) -> str:
    if value >= 0.9995:
        return "100%"
    if value < 0.0005:
        return "<0.1%"
    return f"{value * 100:.1f}%"
