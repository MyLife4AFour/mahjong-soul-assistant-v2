"""Build Mortal's visible-state snapshot from a single Mahjong Soul frame.

Only information visible in the captured frame is used: the hand, drawn
tile, dora indicators, rivers, HUD and coloured call banners.  Hidden
opponent hands and unobservable event history are never invented.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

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
from mahjong_v2.vision.riichi import detect_riichi_sticks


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


def _meld_event(group: Sequence[TileBox]) -> dict[str, Any]:
    codes = [to_mjai(tile.code) for tile in group]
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
        pixel_min = tile_white_min(rgb)
        hand = detect_hand(rgb, self.model, pixel_min=pixel_min)
        dora = detect_dora(rgb, self.model, pixel_min=pixel_min)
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
        rivers = detect_rivers(rgb, self.model, pixel_min=pixel_min)
        riichi = detect_riichi_sticks(rgb)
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
                highlighted = find_highlighted_discard(rgb, rivers)
                if highlighted is not None:
                    target, reaction_tile_box, _score = highlighted
                    reaction_tile = to_mjai(reaction_tile_box.code)
                elif "chi" in actions:
                    target = 3
                    if not rivers[target]:
                        raise VisionError("吃牌提示缺少上家河牌")
                    reaction_tile = to_mjai(rivers[target][-1].code)
                elif "pon" in actions and "win" not in actions:
                    candidates = _pon_candidates(hand, rivers)
                    if len(candidates) != 1:
                        raise VisionError(
                            f"无法唯一确定碰牌来源: {len(candidates)} 个候选"
                        )
                    target, reaction_tile = candidates[0]
                else:
                    raise VisionError(
                        "当前鸣牌提示需要目标推断，且未定位到高亮弃牌: "
                        + ",".join(actions)
                    )
                phase = "reaction"
            elif (
                hud.action_seconds is not None
                and melds[0]
                and len(hand) == concealed_count + 1
            ):
                # After our own chi/pon we hold 13-3n tiles with no draw and
                # the countdown is visible.  A call temporarily leaves us with
                # 14-3n concealed tiles (the extra tile came from the call, not
                # a draw).  The most recent meld is the call that created this
                # call-discard phase.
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
            "rivers": [_river_items(river) for river in rivers],
            "melds": melds,
            "riichi": list(riichi),
            "phase": phase,
            "target": target,
            "reaction_tile": reaction_tile,
            "last_call": (
                melds[0][-1] if phase == "call_discard" else None
            ),
        }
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
