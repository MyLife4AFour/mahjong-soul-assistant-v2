"""Real-frame regression tests for right-seat (1) and top-seat (2) melds.

Seat mapping: ``melds[1]`` is the right player, ``melds[2]`` the top player
and ``melds[3]`` the left player.  The right player's open melds sit in the
top-right corner, the top player's in the top-left corner and the left
player's in the bottom-left corner.

Geometry notes (measured at 1920x1080, scaled by region in layout.py):

* Right seat: the tray is rotated 270 degrees.  Faces there are only about
  37-49 px wide and 58-72 px tall, so the old white-box filter (min 48x70)
  rejected almost all of them.  The called tile may be turned sideways inside
  its own portrait box (e.g. the 7p in a 5p6p7p chi), and a stacked pon (three
  East tiles in the 1364x767 fixture) can merge into one 75x57 white strip
  that must be split by the tile pitch (~25 px at 1364).
* Top seat: the top player's open melds are rendered upright in the original
  frame (rotation 0), not 180 degrees.  At 1920 the faces are foreshortened
  strips about 47 px tall; adjacent tiles can merge into a ~101-113 px wide
  component that has to be split into two faces before classification.

Known limitation: the 5p6p7p chi of the right player in
``game-live-real-right-567p-top-345s-1920.png`` is still not detected.  Those
pinzu faces are tiny, strongly foreshortened and extremely bright; pjura
reads the 6p as 3s and the 7p as 1s even after padding/stretching/deskewing,
so no stable pinzu fallback was added (a fragile heuristic would risk
misclassifying other tiles).  The test below is marked xfail (non-strict) so
it flips to XPASS if a future model or classifier handles it.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from mahjong_v2.engine import MortalSnapshotEngine
from mahjong_v2.state.snapshot import SnapshotBuilder
from mahjong_v2.vision.layout import detect_opponent_melds, tile_white_min
from mahjong_v2.vision.pjura import PjuraModel

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def model() -> PjuraModel:
    return PjuraModel()


@pytest.fixture(scope="module")
def builder() -> SnapshotBuilder:
    return SnapshotBuilder()


@pytest.fixture(scope="module")
def engine() -> MortalSnapshotEngine:
    return MortalSnapshotEngine()


def _load_rgb(name: str) -> np.ndarray:
    image = cv2.imread(str(FIXTURES / name), cv2.IMREAD_COLOR)
    assert image is not None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _opponent_melds(model: PjuraModel, name: str):
    rgb = _load_rgb(name)
    return detect_opponent_melds(rgb, model, pixel_min=tile_white_min(rgb))


def _codes(group) -> list[str]:
    return sorted(tile.code for tile in group)


def _meld_codes(meld: dict) -> list[str]:
    return sorted([meld["pai"], *meld["consumed"]])


def test_top_seat_chi_345s_is_read_upright_and_left_pon_is_kept(
    model: PjuraModel,
) -> None:
    # 1920x1080: seat2 has chi 3s4s5s at the top-left in the unrotated frame
    # (its 3s4s faces merge into one 101 px strip); seat3 still has pon 8s.
    seat1, seat2, seat3 = _opponent_melds(
        model, "game-live-real-right-567p-top-345s-1920.png"
    )[1:]
    assert seat1 == ()  # known pinzu limitation, see module docstring
    assert len(seat2) == 1
    assert _codes(seat2[0]) == ["3s", "4s", "5s"]
    assert len(seat3) == 1
    assert _codes(seat3[0]) == ["8s", "8s", "8s"]


def test_right_pon_7m_top_pon_8m_with_existing_left_melds(
    model: PjuraModel,
) -> None:
    # 1920x1080: three small right-seat 7m faces (~41x72) and a merged top-seat
    # 8m strip (113 px wide -> two faces) plus a single 8m face.
    seat1, seat2, seat3 = _opponent_melds(
        model, "game-live-real-right-7m-top-8m-left-melds-1920.png"
    )[1:]
    assert len(seat1) == 1
    assert _codes(seat1[0]) == ["7m", "7m", "7m"]
    assert len(seat2) == 1
    assert _codes(seat2[0]) == ["8m", "8m", "8m"]
    assert len(seat3) == 2
    assert sorted(_codes(group) for group in seat3) == [
        ["2p", "3p", "4p"],
        ["3s", "3s", "3s"],
    ]


def test_right_seat_pon_east_from_merged_strip_at_1364(model: PjuraModel) -> None:
    # 1364x767: the three East tiles overlap into a single white component;
    # splitting the strip by the ~25 px tile pitch recovers pon East.
    seat1, seat2, seat3 = _opponent_melds(
        model, "game-live-real-right-tonpon-1364.png"
    )[1:]
    assert len(seat1) == 1
    assert _codes(seat1[0]) == ["1z", "1z", "1z"]
    assert seat2 == ()
    assert seat3 == ()


def test_top_riichi_frame_has_no_spurious_right_or_top_meld(
    model: PjuraModel,
) -> None:
    # The top riichi stick at y~225 is handled by riichi.py; the meld reader
    # must not turn the top river / yellow hand tiles into melds at 1364.
    seat1, seat2, _seat3 = _opponent_melds(
        model, "game-live-real-top-riichi-6m-1364.png"
    )[1:]
    assert seat1 == ()
    assert seat2 == ()


def test_top_seat_pon_red_dragon_at_1882_without_right_meld(
    model: PjuraModel,
) -> None:
    # 1882x1059: the top player has a pon of red dragons (three separate
    # upright 7z faces); the right player has no meld and its small white
    # yellow-hand edges must stay below the seat-1 geometry filter.
    seat1, seat2, seat3 = _opponent_melds(
        model, "game-live-real-left-riichi-top-chunpon-self-2meld-1882.png"
    )[1:]
    assert seat1 == ()
    assert len(seat2) == 1
    assert _codes(seat2[0]) == ["7z", "7z", "7z"]
    assert seat3 == ()


def test_self_pon_frame_has_no_spurious_right_or_top_meld_at_1882(
    model: PjuraModel,
) -> None:
    seat1, seat2, seat3 = _opponent_melds(
        model, "game-live-self-pon-1p-hand10-111106-1882.png"
    )[1:]
    assert seat1 == ()
    assert seat2 == ()
    assert seat3 == ()


@pytest.mark.xfail(
    reason=(
        "right-seat 5p6p7p faces are tiny, over-bright pinzu tiles that pjura "
        "misreads as 3s/1s; no stable fallback heuristic was added"
    ),
    strict=False,
)
def test_right_seat_chi_567p_known_limitation(model: PjuraModel) -> None:
    seat1 = _opponent_melds(
        model, "game-live-real-right-567p-top-345s-1920.png"
    )[1]
    assert len(seat1) == 1
    assert _codes(seat1[0]) == ["5p", "6p", "7p"]


def test_snapshot_melds_map_right_and_top_seats(builder: SnapshotBuilder) -> None:
    # End-to-end: the detected groups are mapped onto the physical seats.
    # Right seat chi 5s4s3s is reported as actor 2; left pon 8s stays on seat 3.
    state = builder.read(
        _load_rgb("game-live-real-right-567p-top-345s-1920.png")
    )
    melds = state.snapshot["melds"]
    assert melds[1] == []
    assert [(m["type"], m["actor"]) for m in melds[2]] == [("chi", 2)]
    assert _meld_codes(melds[2][0]) == ["3s", "4s", "5s"]
    assert [(m["type"], m["actor"]) for m in melds[3]] == [("pon", 3)]
    assert _meld_codes(melds[3][0]) == ["8s", "8s", "8s"]

    # Right seat pon East at 1364x767.
    state = builder.read(_load_rgb("game-live-real-right-tonpon-1364.png"))
    melds = state.snapshot["melds"]
    assert [(m["type"], m["actor"]) for m in melds[1]] == [("pon", 1)]
    assert _meld_codes(melds[1][0]) == ["E", "E", "E"]
    assert melds[2] == []
    assert melds[3] == []

    # Right pon 7m, top pon 8m and the unchanged left melds together.
    state = builder.read(
        _load_rgb("game-live-real-right-7m-top-8m-left-melds-1920.png")
    )
    melds = state.snapshot["melds"]
    assert [(m["type"], m["actor"]) for m in melds[1]] == [("pon", 1)]
    assert _meld_codes(melds[1][0]) == ["7m", "7m", "7m"]
    assert [(m["type"], m["actor"]) for m in melds[2]] == [("pon", 2)]
    assert _meld_codes(melds[2][0]) == ["8m", "8m", "8m"]
    assert [(m["type"], m["actor"]) for m in melds[3]] == [
        ("pon", 3),
        ("chi", 3),
    ]
    assert sorted(_meld_codes(meld) for meld in melds[3]) == [
        ["2p", "3p", "4p"],
        ["3s", "3s", "3s"],
    ]

    # Top riichi frame at 1364x767: no right/top meld leaks in.
    state = builder.read(_load_rgb("game-live-real-top-riichi-6m-1364.png"))
    melds = state.snapshot["melds"]
    assert melds[1] == []
    assert melds[2] == []


def test_left_open_kan_3s_is_emitted_as_kakan(
    builder: SnapshotBuilder, engine: MortalSnapshotEngine
) -> None:
    # The called 3s is upright to the camera and becomes the squatter first
    # face in the rotated left tray; the other three are normal portrait
    # tiles.  A closed kan has four consistent portrait faces.
    state = builder.read(_load_rgb("game-live-real-left-kakan-3s-1920.png"))
    melds = state.snapshot["melds"][3]
    assert len(melds) == 1
    assert melds[0]["type"] == "kakan"
    assert melds[0]["actor"] == 3
    assert _meld_codes(melds[0]) == ["3s", "3s", "3s", "3s"]
    evaluation = engine.evaluate(state.snapshot)
    assert evaluation.legal_count >= 1


def test_duplicate_red_fives_are_demoted_before_evaluation(
    builder: SnapshotBuilder, engine: MortalSnapshotEngine
) -> None:
    # A bright right-seat pon can make pjura report two red five-mans in the
    # same meld.  libriichi rejects that as a physical tile conflict; the
    # builder must keep at most one red five per suit before evaluation.
    state = builder.read(_load_rgb("game-live-red-five-conflict-1920.png"))
    assert state.actions == ("chi",)
    assert state.snapshot["phase"] == "reaction"
    pon = next(m for m in state.snapshot["melds"][1] if m["type"] == "pon")
    assert pon["pai"] == "5mr"
    assert pon["consumed"] == ["5m", "5m"]
    evaluation = engine.evaluate(state.snapshot)
    assert evaluation.legal_count >= 1
    assert any(c.semantic == "pass" for c in evaluation.candidates)
