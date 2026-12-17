"""Tests for our own (seat 0) riichi detection.

No real own-riichi frame exists in the local screenshots/fixtures (only the
reach *prompt* before declaration and opponent riichi).  The own-riichi frame
used below is therefore **SYNTHETIC**: it is derived at test time from the
real 1920x1080 fixture ``game-live-reference-discard-1920.png`` (closed hand,
our draw, a single self-river tile 1m) by rotating that 1m tile 90 degrees in
place and adding a 2 px dark tile outline.  Everything else in the frame is
untouched.  This exercises the geometry, rotated classification, snapshot
flag and Mortal legality plumbing, but it does **not** prove real-world
own-riichi accuracy: real own-riichi frames should still be checked before
relying on this in live play (see limitations in the task report).
"""

from __future__ import annotations

import copy
from pathlib import Path

import cv2
import numpy as np
import pytest

from mahjong_v2.engine import MortalSnapshotEngine
from mahjong_v2.state.snapshot import SnapshotBuilder
from mahjong_v2.vision.layout import (
    _RIVER_GRIDS,
    _is_own_sideways_box,
    _rect,
    TileBox,
    detect_rivers,
    tile_white_min,
)
from mahjong_v2.vision.riichi import (
    detect_riichi,
    detect_riichi_sticks,
    own_riichi_from_river,
    reconcile_riichi_with_melds,
)

FIXTURES = Path(__file__).parent / "fixtures"
SOURCE = "game-live-reference-discard-1920.png"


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


def _synthetic_own_riichi_rgb() -> np.ndarray:
    """Build the clearly-SYNTHETIC own-riichi frame described in the module docstring."""

    rgb = _load_rgb(SOURCE)
    height, width = rgb.shape[:2]
    pixel_min = tile_white_min(rgb)
    x0, y0, x1, y1 = _rect(_RIVER_GRIDS[0]["rect"], width, height)
    roi = rgb[y0:y1, x0:x1].copy()
    rh, rw = roi.shape[:2]
    mask = np.all(roi >= pixel_min, axis=2).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    # The only self-river tile body: 1m at row 0, column 0 of our river.
    big = [i for i in range(1, count) if stats[i][4] > 1500]
    target = min(
        big,
        key=lambda i: abs(stats[i][0] + stats[i][2] / 2 - 68.0)
        + abs(stats[i][1] + stats[i][3] / 2 - 48.0),
    )
    bx, by, bw, bh, _area = (int(v) for v in stats[target])
    filled = np.zeros((rh, rw), np.uint8)
    contours, _ = cv2.findContours(
        (labels == target).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)

    out = roi.copy()
    # Erase the old upright tile (plus its dark edge) with clean table
    # sampled from the empty own-river area to its right.
    ex0, ey0 = max(0, bx - 5), max(0, by - 2)
    ex1, ey1 = min(rw, bx + bw + 6), min(rh, by + bh + 5)
    ew, eh = ex1 - ex0, ey1 - ey0
    sx0, sy0 = ex0 + 180, ey0
    out[ey0:ey1, ex0:ex1] = roi[sy0 : sy0 + eh, sx0 : sx0 + ew]

    face = roi[by : by + bh, bx : bx + bw].copy()
    fm = filled[by : by + bh, bx : bx + bw].copy()
    rface = cv2.rotate(face, cv2.ROTATE_90_CLOCKWISE)
    rmask = cv2.rotate(fm, cv2.ROTATE_90_CLOCKWISE)
    rh2, rw2 = rmask.shape
    px = int(round(bx + bw / 2.0 - rw2 / 2.0))
    py = int(round(by + bh / 2.0 - rh2 / 2.0))
    assert 2 <= px and 2 <= py
    assert px + rw2 + 2 <= rw and py + rh2 + 2 <= rh

    # 2 px dark border like the game's tile outline so the sideways tile is
    # still a separate white component from the surrounding table.
    rmask_p = np.pad(rmask, 2)
    ring = cv2.dilate(rmask_p, np.ones((5, 5), np.uint8)) - rmask_p
    region = out[py - 2 : py + rh2 + 2, px - 2 : px + rw2 + 2]
    region[ring > 0] = (58, 74, 104)
    out[py - 2 : py + rh2 + 2, px - 2 : px + rw2 + 2] = region
    region = out[py : py + rh2, px : px + rw2]
    region[rmask > 0] = rface[rmask > 0]
    out[py : py + rh2, px : px + rw2] = region

    full = rgb.copy()
    full[y0:y1, x0:x1] = out
    return full


def test_own_sideways_shape_thresholds() -> None:
    """Pin the wide/short shape rule against measured normal and UI tiles."""

    cases = [
        # (white-body width, height), pitch, row pitch, expected sideways
        ((63, 79), 62.55, 68.87, False),  # normal upright self tile (1920)
        ((59, 76), 62.55, 68.87, False),  # normal upright self tile (1920)
        ((63, 59), 62.55, 68.87, False),  # upright tile, widest aspect (1.07)
        ((65, 67), 62.55, 68.87, False),  # upright tile at edge (pitch 1.04)
        ((63, 65), 62.55, 68.87, False),  # short top-left component (1920)
        ((76, 60), 62.55, 68.87, True),  # SYNTHETIC rotated 1m (1920)
        ((57, 45), 44.5, 49.0, True),  # reference measured own riichi (1366)
        ((78, 72), 62.55, 68.87, False),  # bottom UI panel tile, left-kan frame
        ((78, 68), 62.55, 68.87, False),  # bottom UI panel tile, left-kan frame
    ]
    for (width, height), pitch, row_pitch, expected in cases:
        # _refine_grid_crop adds 2 px padding on each side.
        box = (0, 0, width + 4, height + 4)
        assert _is_own_sideways_box(box, pitch, row_pitch) is expected


def test_own_riichi_from_river_uses_sideways_rotation() -> None:
    upright = TileBox("1m", 0.96, (0, 0, 64, 80), 0)
    sideways_ccw = TileBox("1m", 0.96, (0, 0, 80, 64), 90)
    sideways_cw = TileBox("1m", 0.96, (0, 0, 80, 64), 270)
    assert own_riichi_from_river([upright]) is False
    assert own_riichi_from_river([]) is False
    assert own_riichi_from_river([upright, sideways_ccw]) is True
    assert own_riichi_from_river([sideways_cw]) is True


def test_riichi_flags_are_reconciled_with_exposed_melds() -> None:
    flags = (True, True, True, True)
    melds = [
        [{"type": "chi"}],
        [{"type": "ankan"}],
        [{"type": "pon"}, {"type": "chi"}],
        [{"type": "kakan"}],
    ]
    assert reconcile_riichi_with_melds(flags, melds) == (
        False,
        True,
        False,
        False,
    )
    # A closed hand keeps its flag; a concealed kan is legal both before and
    # after riichi, whereas every exposed meld type makes riichi impossible.
    assert reconcile_riichi_with_melds(
        (True, False, True, False),
        [[], [{"type": "ankan"}], [], []],
    ) == (True, False, True, False)


def test_synthetic_own_riichi_is_rotated_in_place_without_changing_river_order(
    builder: SnapshotBuilder,
) -> None:
    original = _load_rgb(SOURCE)
    synthetic = _synthetic_own_riichi_rgb()
    base = detect_rivers(
        original, builder.model, pixel_min=tile_white_min(original)
    )
    turned = detect_rivers(
        synthetic, builder.model, pixel_min=tile_white_min(synthetic)
    )

    # SYNTHETIC: still exactly the same river label and order, just sideways.
    assert [tile.code for tile in base[0]] == ["1m"]
    assert [tile.code for tile in turned[0]] == ["1m"]
    assert base[0][0].rotation == 0
    assert base[0][0].box[3] > base[0][0].box[2]
    tile = turned[0][0]
    assert tile.rotation in (90, 270)
    assert tile.box[2] > tile.box[3]
    assert tile.confidence >= 0.90
    # Only our own tile changed; the other three rivers are untouched.
    for seat in (1, 2, 3):
        assert [t.code for t in base[seat]] == [t.code for t in turned[seat]]


def test_synthetic_own_riichi_uses_river_signal_and_opponent_sticks_still_work(
    builder: SnapshotBuilder,
) -> None:
    synthetic = _synthetic_own_riichi_rgb()
    # SYNTHETIC frame carries no own stick: the existing self-stick cosmetic
    # path stays false, so the river signal is what resolves our riichi.
    assert detect_riichi_sticks(synthetic) == (False, False, False, False)
    rivers = detect_rivers(
        synthetic, builder.model, pixel_min=tile_white_min(synthetic)
    )
    assert detect_riichi(synthetic, rivers) == (True, False, False, False)
    # Stick-only helper / rivers=None keeps its original contract.
    assert detect_riichi(synthetic) == (False, False, False, False)

    # Real opponent-riichi fixture: right seat true from its red-dotted stick,
    # our own seat false, and no river tile is marked sideways.
    opponent = _load_rgb("game-live-reference-opponent-riichi-1920.png")
    assert detect_riichi_sticks(opponent) == (False, True, False, False)
    opponent_rivers = detect_rivers(
        opponent, builder.model, pixel_min=tile_white_min(opponent)
    )
    assert detect_riichi(opponent, opponent_rivers) == (
        False,
        True,
        False,
        False,
    )
    assert all(
        tile.rotation == 0
        for river in opponent_rivers
        for tile in river
    )

    # Clean real frame: no sticks and no sideways own-river tile.
    turn = _load_rgb("game-live-1920-turn.png")
    assert detect_riichi_sticks(turn) == (False, False, False, False)


@pytest.mark.parametrize(
    "name",
    [
        "game-live-1920-turn.png",
        "game-live-reference-reaction-1920.png",
        "game-live-reference-opponent-riichi-1920.png",
        # Bottom-panel UI tiles overlap empty own-river rows in these two;
        # their 78x68 / 78x72 white bodies must not be taken for riichi tiles.
        "game-live-left-kan-lowconf-1920.png",
        "game-live-left-kan-partial-1920.png",
    ],
)
def test_normal_rivers_are_not_marked_as_own_riichi(
    builder: SnapshotBuilder, name: str
) -> None:
    state = builder.read(_load_rgb(name))
    assert state.snapshot["riichi"][0] is False
    assert all(
        tile.rotation == 0
        for river in state.rivers
        for tile in river
    )


def test_own_riichi_flows_into_snapshot_and_mortal_legality(
    builder: SnapshotBuilder, engine: MortalSnapshotEngine
) -> None:
    synthetic = _synthetic_own_riichi_rgb()
    state = builder.read(synthetic)

    assert state.snapshot["riichi"] == [True, False, False, False]
    assert state.snapshot["phase"] == "draw"
    assert state.snapshot["draw"] == "4s"
    assert [tile.code for tile in state.rivers[0]] == ["1m"]
    assert state.rivers[0][0].rotation in (90, 270)

    # With our riichi visible to libriichi, the only legal action is
    # tsumogiri of the drawn 4s: no reach, no hand discard.
    evaluation = engine.evaluate(state.snapshot)
    assert evaluation.legal_count == 1
    assert evaluation.best.action_id == 21
    assert evaluation.best.semantic == "discard"
    assert evaluation.best.event == {
        "type": "dahai",
        "actor": 0,
        "pai": "4s",
        "tsumogiri": True,
    }

    # Counterfactual: without our riichi flag the same visible frame allows
    # the full hand-discard set, including non-tsumogiri discards.
    baseline = copy.deepcopy(state.snapshot)
    baseline["riichi"][0] = False
    base_evaluation = engine.evaluate(baseline)
    assert base_evaluation.legal_count == 12
    assert base_evaluation.legal_count > evaluation.legal_count
    assert any(
        candidate.semantic == "discard"
        and not candidate.event.get("tsumogiri", False)
        for candidate in base_evaluation.candidates
    )

    # The untouched real source frame still reads as no riichi at all.
    original = builder.read(_load_rgb(SOURCE))
    assert original.snapshot["riichi"] == [False, False, False, False]
