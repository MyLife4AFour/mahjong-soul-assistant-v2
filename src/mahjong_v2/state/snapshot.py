"""Build Mortal's visible-state snapshot from a single Mahjong Soul frame.

Only information visible in the captured frame is used: the hand, drawn
tile, dora indicators, rivers, HUD and coloured call banners.  Hidden
opponent hands and unobservable event history are never invented.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from typing import Any, Sequence

import cv2
import numpy as np

from mahjong_v2.vision.layout import (
    HudReader,
    HudReading,
    TileBox,
    VisionError,
    detect_dora,
    detect_hand,
    detect_opponent_melds,
    detect_rivers,
    detect_self_melds,
    drawn_index,
    tile_white_min,
    to_mjai,
)
from mahjong_v2.vision.pjura import PjuraModel
from mahjong_v2.vision.reaction import find_highlighted_discard
from mahjong_v2.vision.riichi import (
    detect_riichi,
    reconcile_riichi_with_melds,
)
from .offers import base_code, reaction_candidates


@dataclass(frozen=True, slots=True)
class VisibleState:
    """A readable frame plus the snapshot handed to libriichi/Mortal."""

    snapshot: dict[str, Any]
    hud: HudReading
    hand: tuple[TileBox, ...]
    dora: tuple[TileBox, ...]
    rivers: tuple[tuple[TileBox, ...], ...]
    melds: tuple[tuple[TileBox, ...], ...]
    actions: tuple[str, ...]


def _river_items(tiles: Sequence[TileBox]) -> list[dict[str, Any]]:
    return [{"tile": to_mjai(tile.code)} for tile in tiles]


def _peak_tile(tiles: Sequence[TileBox]) -> dict[str, Any]:
    if not tiles:
        raise VisionError("鸣牌提示缺少被鸣出的牌")
    return {"tile": to_mjai(tiles[-1].code)}


def _deaka_mjai(code: str) -> str:
    return {
        "5mr": "5m",
        "5pr": "5p",
        "5sr": "5s",
    }.get(code, code)


def _is_open_kan(group: Sequence[TileBox], *, seat: int | None = None) -> bool:
    """Whether a four-tile group contains a sideways (called/added) tile.

    A closed kan is displayed as four upright tiles.  An added kan or an
    open kan has one sideways tile.  A single frame cannot reliably tell
    kakan from daiminkan, so the structurally valid ``kakan`` event (no
    target required) is used for both; both represent the same open kan.
    """

    if any(tile.box[2] > tile.box[3] * 1.2 for tile in group):
        return True
    # Left-seat melds are read in the rotated ROI.  Normal tiles are portrait
    # there, while the called/added tile of a kakan is displayed upright to
    # the camera and becomes a distinctly squatter, landscape face.  Some
    # tiles (notably 3s) make pjura report the upright rotation for both
    # orientations, so fall back to the first box's geometry in that seat.
    # An ankan has four upright tiles with a consistent aspect ratio.
    if seat == 3 and len(group) == 4:
        first = group[0]
        first_ratio = first.box[2] / max(1, first.box[3])
        other_ratios = sorted(
            tile.box[2] / max(1, tile.box[3]) for tile in group[1:]
        )
        median_other = other_ratios[len(other_ratios) // 2]
        return first_ratio >= 0.72 and first_ratio > median_other * 1.12
    return False


def _meld_event(group: Sequence[TileBox]) -> dict[str, Any]:
    codes = [to_mjai(tile.code) for tile in group]
    if len(codes) == 4:
        if len({_deaka_mjai(code) for code in codes}) != 1:
            raise VisionError("四张副露牌型异常")
        if _is_open_kan(group):
            return {"type": "kakan", "actor": 0, "pai": codes[0], "consumed": codes[1:]}
        return {"type": "ankan", "actor": 0, "consumed": codes}
    if len(codes) == 3:
        kind = "pon" if len({_deaka_mjai(code) for code in codes}) == 1 else "chi"
        # Our own chi can only come from the left player.  For pon the exact
        # source does not affect the concealed hand, scoring or future
        # legality; use the left player until per-frame source tracking is
        # added.  The snapshot validator only requires target != actor.
        return {
            "type": kind,
            "actor": 0,
            "target": 3,
            "pai": codes[0],
            "consumed": codes[1:],
        }
    raise VisionError("四张副露（杠）暂未支持")


def _opponent_meld_event(seat: int, group: Sequence[TileBox]) -> dict[str, Any]:
    codes = [to_mjai(tile.code) for tile in group]
    if len(codes) == 4:
        if len({_deaka_mjai(code) for code in codes}) != 1:
            raise VisionError("对手四张副露牌型异常")
        if _is_open_kan(group, seat=seat):
            return {"type": "kakan", "actor": seat, "pai": codes[0], "consumed": codes[1:]}
        return {"type": "ankan", "actor": seat, "consumed": codes}
    if len(codes) != 3:
        raise VisionError("对手四张副露（杠）暂未支持")
    kind = "pon" if len({_deaka_mjai(code) for code in codes}) == 1 else "chi"
    # Chi always comes from the player on the caller's left.  For a pon the
    # called player cannot be identified from the single frame yet; pick the
    # next seat cyclically so the event is structurally valid.  It does not
    # change the concealed hand or the visible tile set.
    target = (seat - 1) % 4 if kind == "chi" else (seat + 1) % 4
    return {
        "type": kind,
        "actor": seat,
        "target": target,
        "pai": codes[0],
        "consumed": codes[1:],
    }


def _pon_candidates(
    hand: Sequence[TileBox],
    rivers: Sequence[Sequence[TileBox]],
) -> list[tuple[int, str]]:
    """Opponent river tails that complete a pair in our concealed hand.

    A real pon prompt has exactly one discard behind it.  If more than one
    opponent's last tile matches a pair, the single frame does not identify
    which discard is being highlighted; we refuse to guess instead of handing
    the engine an invented target.
    """

    counts = Counter(
        _deaka_mjai(to_mjai(tile.code)) for tile in hand
    )
    found: list[tuple[int, str]] = []
    for seat in (1, 2, 3):
        if not rivers[seat]:
            continue
        tile = rivers[seat][-1]
        code = to_mjai(tile.code)
        if counts[_deaka_mjai(code)] >= 2:
            found.append((seat, code))
    return found


def _candidate_matches(
    river: Sequence[TileBox], candidates: frozenset[str]
) -> list[tuple[int, str]]:
    matches: list[tuple[int, str]] = []
    for index, tile in enumerate(river):
        code = to_mjai(tile.code)
        if base_code(code) in candidates:
            matches.append((index, code))
    return matches


def _highlighted_candidate(
    highlighted: tuple[int, TileBox, float] | None,
    candidates: frozenset[str],
    target_seat: int | None = None,
) -> tuple[int | None, str | None]:
    """Keep a highlighted tile only when the prompt constraints allow it."""

    if highlighted is None or not candidates:
        return target_seat, None
    seat, tile, _score = highlighted
    code = to_mjai(tile.code)
    if target_seat is not None and seat != target_seat:
        return target_seat, None
    if base_code(code) not in candidates:
        return target_seat, None
    return seat, code


def _reaction_resolution(
    hand: Sequence[TileBox],
    concealed: Sequence[TileBox],
    rivers: Sequence[Sequence[TileBox]],
    actions: Sequence[str],
    highlighted: tuple[int, TileBox, float] | None,
    open_melds: int,
) -> tuple[int, str]:
    """Resolve seat and tile of a call/ron prompt.

    Action buttons and the concealed hand constrain the tile.  The glow is
    deliberately not trusted when it points at a tile that cannot complete
    any advertised action: our single-frame river detector can attach the
    glow to an oversized halo component rather than to the actual tile.
    """

    concealed_codes = [to_mjai(tile.code) for tile in concealed]
    candidates = reaction_candidates(concealed_codes, open_melds, actions)
    if not candidates:
        raise VisionError(
            "无法根据暗手与提示推断被鸣出的牌: " + ",".join(actions)
        )
    lowered = {action.lower() for action in actions}
    if "chi" in lowered:
        target: int | None = 3
    else:
        target = None

    highlight_seat, highlight_code = _highlighted_candidate(
        highlighted, candidates, target
    )
    if target is None:
        target = highlight_seat

    if target is None:
        located: list[tuple[int, list[tuple[int, str]]]] = []
        for seat in (1, 2, 3):
            matches = _candidate_matches(rivers[seat], candidates)
            if matches:
                located.append((seat, matches))
        if len(located) == 1:
            target = located[0][0]
        elif "pon" in lowered and "win" not in lowered:
            pon = _pon_candidates(hand, rivers)
            if len(pon) == 1:
                return pon[0]
            raise VisionError(
                f"无法唯一确定碰牌来源: {len(pon)} 个候选"
            )
        elif len(located) > 1:
            raise VisionError(
                "多个对手的河牌都包含候选被鸣牌，且未定位到高亮弃牌"
            )
        else:
            raise VisionError(
                "当前鸣牌提示需要目标推断，且未定位到高亮弃牌: "
                + ",".join(actions)
            )

    if highlight_code is not None:
        return target, highlight_code

    matches = _candidate_matches(rivers[target], candidates)
    matching_bases = {base_code(code) for _index, code in matches}
    if len(matching_bases) == 1:
        _index, code = matches[-1]
        return target, code
    if len(matching_bases) > 1:
        raise VisionError(
            f"{target} 家河牌中有多个候选被鸣牌，且未定位到高亮弃牌"
        )
    if len(candidates) == 1:
        return target, next(iter(candidates))
    raise VisionError(
        "未在目标河牌或高亮区域中定位到被鸣出的牌: " + ",".join(actions)
    )


def _reaction_river_items(
    river_items: list[dict[str, Any]],
    reaction_tile: str,
) -> list[dict[str, Any]]:
    """Put the called tile last for libriichi's reaction validation.

    A single-frame detector can append a glow-halo fragment after the real
    tile.  libriichi requires the reaction tile to be the last tile in the
    target river, so cut any trailing fragments once the tile is found.
    """

    target_base = base_code(reaction_tile)
    for index in range(len(river_items) - 1, -1, -1):
        if base_code(str(river_items[index]["tile"])) == target_base:
            return river_items[: index + 1]
    return river_items + [{"tile": reaction_tile}]


def _reclassify_reaction_tails(
    rgb: np.ndarray,
    rivers: Sequence[Sequence[TileBox]],
    model: PjuraModel,
    candidates: frozenset[str],
    target_seat: int | None,
) -> tuple[tuple[TileBox, ...], ...] | None:
    """Recover a low-confidence highlighted tail with the hand constraints.

    A glowing call tile is sometimes classified as a different tile with very
    low confidence (for example 8p -> 2p at ~0.15).  Re-trying the four
    upright orientations and accepting only tiles allowed by the prompt's
    action + hand constraints resolves those frames without inventing a
    non-candidate discard.
    """

    seats = (target_seat,) if target_seat is not None else (1, 2, 3)
    updated = [list(river) for river in rivers]
    changed = False
    for seat in seats:
        river = updated[seat]
        if not river:
            continue
        tile = river[-1]
        if base_code(to_mjai(tile.code)) in candidates:
            continue
        if tile.confidence >= 0.40:
            continue
        x, y, width, height = tile.box
        crop = rgb[y : y + height, x : x + width]
        if crop.size == 0:
            continue
        rotations = (
            crop,
            cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE),
            cv2.rotate(crop, cv2.ROTATE_180),
            cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE),
        )
        predictions = model.predict(
            [cv2.cvtColor(item, cv2.COLOR_RGB2BGR) for item in rotations]
        )
        allowed = [
            prediction
            for prediction in predictions
            if base_code(to_mjai(prediction.code)) in candidates
        ]
        if not allowed:
            continue
        best = max(allowed, key=lambda prediction: prediction.confidence)
        if best.confidence < 0.09 or best.confidence < tile.confidence * 0.5:
            continue
        river[-1] = replace(
            tile,
            code=best.code,
            confidence=best.confidence,
        )
        changed = True
    if not changed:
        return None
    return tuple(tuple(river) for river in updated)


def _normalize_five_counts(snapshot: dict[str, Any]) -> None:
    """Make visible five-tile counts satisfy libriichi's physical invariants.

    ``PlayerState.from_snapshot`` requires, per suit, at most four fives in
    total, at most one red five, and at most three ordinary fives.  Two
    vision-only edge cases violate that even when the board is real:

    * bright or glowing melds make pjura label several ordinary fives as red
      fives (for example a pon containing two ``5mr`` tiles);
    * a red five is read as an ordinary five, leaving four ordinary fives
      and no red five in the snapshot.

    The first case is fixed by keeping the earliest red five and demoting
    duplicates.  The second is fixed by promoting the last ordinary five
    to red when all four copies are visible and none was seen as red.
    """

    slots: list[tuple[Any, Any]] = []

    def add(container: Any, key: Any) -> None:
        slots.append((container, key))

    for index in range(len(snapshot["hand"])):
        add(snapshot["hand"], index)
    if snapshot.get("draw") is not None:
        add(snapshot, "draw")
    for index in range(len(snapshot["dora"])):
        add(snapshot["dora"], index)
    for meld in snapshot["melds"][0]:
        if meld.get("pai"):
            add(meld, "pai")
        for index in range(len(meld.get("consumed", []))):
            add(meld["consumed"], index)
    for river in snapshot["rivers"]:
        for item in river:
            add(item, "tile")
    for player_melds in snapshot["melds"][1:]:
        for meld in player_melds:
            if meld.get("pai"):
                add(meld, "pai")
            for index in range(len(meld.get("consumed", []))):
                add(meld["consumed"], index)
    if snapshot.get("reaction_tile"):
        add(snapshot, "reaction_tile")

    kept_red: set[str] = set()
    for container, key in slots:
        code = container[key]
        if code not in ("5mr", "5pr", "5sr"):
            continue
        suit = code[1]
        if suit in kept_red:
            container[key] = f"5{suit}"
        else:
            kept_red.add(suit)

    for suit in ("m", "p", "s"):
        ordinary = [
            (container, key)
            for container, key in slots
            if container[key] == f"5{suit}"
        ]
        has_red = any(container[key] == f"5{suit}r" for container, key in slots)
        if len(ordinary) >= 4 and not has_red:
            container, key = ordinary[-1]
            container[key] = f"5{suit}r"


class SnapshotBuilder:
    """Caches the pjura model and RapidOCR HUD reader."""

    def __init__(
        self,
        model: PjuraModel | None = None,
        hud: HudReader | None = None,
    ) -> None:
        self.model = model or PjuraModel()
        self.hud = hud or HudReader()

    def read(self, rgb: np.ndarray) -> VisibleState:
        height, width = rgb.shape[:2]
        # Smaller 16:9 windows (for example 1280x720 or 1882x1059 from a
        # slightly scaled desktop) lose enough tile pixel alignment that a
        # highlighted tile can fall into a different low-confidence class.
        # Normalize those captures to the 1920-wide training scale before
        # geometry, OCR and tile classification.  Keep genuinely different
        # aspect ratios (for example an oversized window capture) untouched.
        if width < 1920 and abs(width / height - 1920 / 1080) < 0.01:
            target_width = 1920
            target_height = round(height * target_width / width)
            rgb = cv2.resize(
                rgb,
                (target_width, target_height),
                interpolation=cv2.INTER_CUBIC,
            )
            height, width = rgb.shape[:2]
        if self.hud.has_away_dialog(rgb):
            raise VisionError("未到己方回合：画面处于离开/自动摸切提示")
        pixel_min = tile_white_min(rgb)
        hand = detect_hand(rgb, self.model, pixel_min=pixel_min)
        dora = detect_dora(rgb, self.model, pixel_min=pixel_min)
        if not dora:
            # Lobby, room, loading and result screens have no table at all.
            # They can contain enough bright UI elements to trigger false hand
            # detections, so the absence of the dora-indicator panel is the
            # reliable table signal.
            raise VisionError("未识别到对局牌桌")
        if not 1 <= len(dora) <= 5:
            raise VisionError(f"宝牌指示牌数量异常: {len(dora)}")
        hud = self.hud.read(rgb)

        self_melds = detect_self_melds(
            rgb,
            self.model,
            hand_geometry=[tile.box for tile in hand],
            pixel_min=pixel_min,
        )
        opponent_melds = detect_opponent_melds(
            rgb, self.model, pixel_min=pixel_min
        )
        visible_counts: Counter[str] = Counter()
        for tile in hand:
            visible_counts[base_code(to_mjai(tile.code))] += 1
        for tile in dora:
            visible_counts[base_code(to_mjai(tile.code))] += 1
        for group in self_melds:
            for tile in group:
                visible_counts[base_code(to_mjai(tile.code))] += 1
        for seat in (1, 2, 3):
            for group in opponent_melds[seat]:
                for tile in group:
                    visible_counts[base_code(to_mjai(tile.code))] += 1
        melds: list[list[dict[str, Any]]] = [
            [_meld_event(group) for group in self_melds],
        ] + [
            [
                _opponent_meld_event(seat, group)
                for group in opponent_melds[seat]
            ]
            for seat in (1, 2, 3)
        ]
        drawn = drawn_index(
            hand,
            height=height,
            expected_without_draw=13 - 3 * len(self_melds),
        )
        draw: TileBox | None = hand[drawn] if drawn is not None else None
        concealed = (
            tuple(tile for index, tile in enumerate(hand) if index != drawn)
            if drawn is not None
            else hand
        )
        actions = self.hud.call_actions(rgb)
        rivers = detect_rivers(
            rgb,
            self.model,
            pixel_min=pixel_min,
            # A highlighted call tile can lower the classifier confidence a
            # lot.  Only reaction frames need the relaxed threshold; the
            # candidate set from buttons + hand validates the tile.
            min_confidence=0.05 if actions else 0.20,
            used_counts=visible_counts,
        )
        # Opponents come from the centre sticks; own riichi also accepts a
        # sideways riichi declaration discard in our river (our own stick can
        # use a different cosmetic).
        riichi = reconcile_riichi_with_melds(
            detect_riichi(rgb, rivers),
            melds,
        )
        concealed_count = 13 - 3 * len(self_melds)

        if draw is not None:
            if len(concealed) != concealed_count:
                raise VisionError(
                    f"手牌张数异常: 摸牌后暗手 {len(concealed)} 张"
                    f"（应有 {concealed_count} 张）"
                )
            phase = "draw"
            target: int | None = None
            reaction_tile: str | None = None
            if actions:
                # A kan prompt on our own turn is still a draw-phase decision.
                pass
        else:
            if actions:
                if len(hand) != concealed_count:
                    raise VisionError(
                        f"手牌张数异常: 暗手 {len(hand)} 张"
                        f"（应有 {concealed_count} 张）"
                    )
                # Chi can only come from the left player.  A non-candidate
                # highlight on another seat's river (for example a later
                # pon/ron prompt) must not mask the left player's glowing
                # chi tile.  For prompts with multiple action types keep the
                # global scan so that a ron highlight on another seat can
                # still validate the reaction.
                single_chi = set(actions) == {"chi"}
                candidate_bases = reaction_candidates(
                    [to_mjai(tile.code) for tile in concealed],
                    len(self_melds),
                    actions,
                )
                target_seat_hint = 3 if single_chi else None
                try:
                    highlighted = find_highlighted_discard(
                        rgb,
                        rivers,
                        seats=(3,) if single_chi else None,
                        candidate_bases=candidate_bases,
                    )
                    if highlighted is None and len(candidate_bases) == 1:
                        # The button/hand constraints leave exactly one
                        # possible called tile, but the highlighted tail was
                        # misclassified (for example a glowing 8p read as
                        # 2s).  Trust the glow's seat and the unique
                        # candidate instead of losing the whole prompt.
                        raw_highlight = find_highlighted_discard(
                            rgb,
                            rivers,
                            seats=(3,) if single_chi else None,
                        )
                        if raw_highlight is not None:
                            seat, tile, score = raw_highlight
                            highlighted = (
                                seat,
                                replace(tile, code=next(iter(candidate_bases))),
                                score,
                            )
                    target, reaction_tile = _reaction_resolution(
                        hand,
                        concealed,
                        rivers,
                        actions,
                        highlighted,
                        len(self_melds),
                    )
                except VisionError:
                    refined = _reclassify_reaction_tails(
                        rgb,
                        rivers,
                        self.model,
                        candidate_bases,
                        target_seat_hint,
                    )
                    if refined is None:
                        raise
                    rivers = refined
                    highlighted = find_highlighted_discard(
                        rgb,
                        rivers,
                        seats=(3,) if single_chi else None,
                        candidate_bases=candidate_bases,
                    )
                    target, reaction_tile = _reaction_resolution(
                        hand,
                        concealed,
                        rivers,
                        actions,
                        highlighted,
                        len(self_melds),
                    )
                phase = "reaction"
            elif (
                melds[0]
                and len(hand) == concealed_count + 1
            ):
                # After our own chi/pon we hold 13-3n tiles with no draw and
                # one extra tile; a call leaves us with 14-3n concealed tiles
                # (the extra tile came from the call, not a draw).  Do not
                # require the countdown OCR here: transient overlays can hide
                # it, and treating a valid call-discard frame as a hand-count
                # error was worse than the small risk of analysing a stale
                # post-call frame.
                phase = "call_discard"
                target = None
                reaction_tile = None
            else:
                if len(hand) != concealed_count:
                    raise VisionError(
                        f"手牌张数异常: 暗手 {len(hand)} 张"
                        f"（应有 {concealed_count} 张）"
                    )
                raise VisionError("未到己方回合或未检测到可用鸣牌")

        snapshot_rivers = [_river_items(river) for river in rivers]
        if phase == "reaction" and target is not None and reaction_tile is not None:
            snapshot_rivers[target] = _reaction_river_items(
                snapshot_rivers[target], reaction_tile
            )

        snapshot: dict[str, Any] = {
            "player_id": 0,
            "oya": hud.dealer_offset,
            "bakaze": hud.round_wind,
            "kyoku": hud.kyoku,
            "match_type": hud.match_type,
            "honba": hud.honba,
            "kyotaku": hud.kyotaku,
            "scores": list(hud.scores),
            "remaining": hud.remaining,
            "hand": [to_mjai(tile.code) for tile in concealed],
            "draw": to_mjai(draw.code) if draw is not None else None,
            "dora": [to_mjai(tile.code) for tile in dora],
            "rivers": snapshot_rivers,
            "melds": melds,
            "riichi": list(riichi),
            "phase": phase,
            "target": target,
            "reaction_tile": reaction_tile,
            "last_call": (
                melds[0][0] if phase == "call_discard" else None
            ),
        }
        _normalize_five_counts(snapshot)
        return VisibleState(
            snapshot=snapshot,
            hud=hud,
            hand=hand,
            dora=dora,
            rivers=rivers,
            melds=self_melds,
            actions=actions,
        )


def build_snapshot(rgb: np.ndarray) -> VisibleState:
    """Convenience function for one-off scripts and tests."""

    return SnapshotBuilder().read(rgb)
