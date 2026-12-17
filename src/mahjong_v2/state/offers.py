"""Infer which discard a call/ron prompt can refer to.

The game's highlighted tile is the authoritative answer, but the highlight
is not always attached to a tile box that our single-frame river detector
recognises.  The action banners and our concealed hand provide hard
constraints that can validate or disambiguate a candidate discard.
"""

from __future__ import annotations

from typing import Iterable, Sequence

_BASE_TILES = tuple(
    f"{rank}{suit}" for suit in "mps" for rank in range(1, 10)
) + ("E", "S", "W", "N", "P", "F", "C")
_INDEX = {code: index for index, code in enumerate(_BASE_TILES)}
_ORPHANS = {_INDEX[code] for code in ("1m", "9m", "1p", "9p", "1s", "9s", "E", "S", "W", "N", "P", "F", "C")}


def base_code(code: str) -> str:
    """Normalise red fives and two-character codes to a base mjai code."""

    if code.endswith("r") and len(code) == 3:
        return code[:2]
    if len(code) == 2 and code[0] == "0":
        return "5" + code[1]
    return code


def _counts(codes: Iterable[str]) -> list[int]:
    counts = [0] * 34
    for code in codes:
        normalized = base_code(code)
        if normalized not in _INDEX:
            raise ValueError(f"unsupported tile code: {code!r}")
        counts[_INDEX[normalized]] += 1
    return counts


def _can_form_sets(counts: list[int], sets_needed: int) -> bool:
    if sets_needed == 0:
        return not any(counts)
    try:
        first = next(i for i, count in enumerate(counts) if count)
    except StopIteration:
        return False
    # Triplet
    if counts[first] >= 3:
        counts[first] -= 3
        if _can_form_sets(counts, sets_needed - 1):
            counts[first] += 3
            return True
        counts[first] += 3
    # Sequence inside one suit
    if first < 27 and first % 9 <= 6:
        if counts[first + 1] and counts[first + 2]:
            counts[first] -= 1
            counts[first + 1] -= 1
            counts[first + 2] -= 1
            if _can_form_sets(counts, sets_needed - 1):
                counts[first] += 1
                counts[first + 1] += 1
                counts[first + 2] += 1
                return True
            counts[first] += 1
            counts[first + 1] += 1
            counts[first + 2] += 1
    return False


def is_agari(counts: Sequence[int], open_melds: int) -> bool:
    """Return True if *counts* form a complete hand with *open_melds* calls."""

    total = sum(counts)
    if total != 14 - 3 * open_melds:
        return False
    # Seven pairs and thirteen orphans are only possible on a closed hand.
    if open_melds == 0 and total == 14:
        if sum(1 for count in counts if count == 2) == 7:
            return True
        if (
            all(counts[index] >= 1 for index in _ORPHANS)
            and sum(counts[index] for index in _ORPHANS) == 14
            and sum(counts) == 14
        ):
            return True
    working = list(counts)
    for pair in range(34):
        if working[pair] < 2:
            continue
        working[pair] -= 2
        if _can_form_sets(working, 4 - open_melds):
            working[pair] += 2
            return True
        working[pair] += 2
    return False


def win_candidates(concealed: Sequence[str], open_melds: int) -> frozenset[str]:
    """Tiles which would complete the concealed part of the hand."""

    base_counts = _counts(concealed)
    result: set[str] = set()
    for index, code in enumerate(_BASE_TILES):
        if base_counts[index] >= 4:
            continue
        candidate = list(base_counts)
        candidate[index] += 1
        if is_agari(candidate, open_melds):
            result.add(code)
    return frozenset(result)


def chi_candidates(concealed: Sequence[str]) -> frozenset[str]:
    """Tiles that can complete a sequence using two concealed tiles."""

    counts = _counts(concealed)
    result: set[str] = set()
    for suit_offset, suit in enumerate("mps"):
        base = suit_offset * 9
        for rank in range(7):
            indexes = [base + rank, base + rank + 1, base + rank + 2]
            for missing in range(3):
                others = [index for index in indexes if index != indexes[missing]]
                if all(counts[index] > 0 for index in others):
                    if counts[indexes[missing]] < 4:
                        result.add(f"{rank + missing + 1}{suit}")
    return frozenset(result)


def pon_candidates(concealed: Sequence[str]) -> frozenset[str]:
    counts = _counts(concealed)
    return frozenset(
        code for code, count in zip(_BASE_TILES, counts) if count >= 2
    )


def kan_candidates(concealed: Sequence[str]) -> frozenset[str]:
    counts = _counts(concealed)
    return frozenset(
        code for code, count in zip(_BASE_TILES, counts) if count >= 3
    )


def reaction_candidates(
    concealed: Sequence[str],
    open_melds: int,
    actions: Sequence[str],
) -> frozenset[str]:
    """Intersect the tile constraints implied by the visible prompt buttons."""

    constraints: list[frozenset[str]] = []
    for action in actions:
        label = action.lower()
        if label == "chi":
            constraints.append(chi_candidates(concealed))
        elif label == "pon":
            constraints.append(pon_candidates(concealed))
        elif label == "kan":
            constraints.append(kan_candidates(concealed))
        elif label in {"prompt", "call"}:
            # Some call banners (notably kan) have no measured hue and are
            # exposed as a generic "prompt" by the vision layer.  Treat them
            # as any call: the engine's legal-action mask decides whether a
            # chi, pon or daiminkan is actually available.
            constraints.append(
                chi_candidates(concealed)
                | pon_candidates(concealed)
                | kan_candidates(concealed)
            )
        elif label in {"win", "ron", "tsumo"}:
            constraints.append(win_candidates(concealed, open_melds))
    if not constraints:
        return frozenset()
    result = set(constraints[0])
    for constraint in constraints[1:]:
        result &= constraint
    return frozenset(result)


def reaction_allowed_semantics(
    phase: str,
    actions: Sequence[str],
) -> frozenset[str] | None:
    """Return engine semantics that are actually available on this frame.

    The engine's legal-action mask does not know about information that is
    absent from the camera snapshot, most importantly temporary furiten after
    a passed ron.  Restricting reaction frames to buttons that are visibly
    present (plus pass) keeps the displayed recommendation consistent with
    what the player can actually click.  Draw frames are left unfiltered
    because a missing button detection must not hide a legal reach/kan/tsumo
    recommendation.
    """

    if phase == "reaction":
        allowed = {"pass"}
        for action in actions:
            label = action.lower()
            if label == "chi":
                allowed.add("chi")
            elif label == "pon":
                allowed.add("pon")
            elif label == "kan":
                allowed.add("daiminkan")
            elif label in {"win", "ron"}:
                allowed.add("ron")
            elif label in {"prompt", "call"}:
                allowed.update({"chi", "pon", "daiminkan", "ron"})
            elif label in {"ankan", "kakan", "daiminkan"}:
                allowed.add(label)
        return frozenset(allowed)
    if phase == "call_discard":
        return frozenset({"discard"})
    return None
