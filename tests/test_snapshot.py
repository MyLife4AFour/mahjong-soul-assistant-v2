from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from mahjong_v2.engine import MortalSnapshotEngine
from mahjong_v2.state.offers import reaction_allowed_semantics
from mahjong_v2.state.snapshot import (
    SnapshotBuilder,
    _meld_event,
    _normalize_five_counts,
    _opponent_meld_event,
)
from mahjong_v2.vision.layout import (
    TileBox,
    VisionError,
    detect_rivers,
    tile_white_min,
    to_mjai,
)
from mahjong_v2.vision.reaction import find_highlighted_discard
from mahjong_v2.vision.riichi import detect_riichi_sticks

FIXTURES = Path(__file__).parent / "fixtures"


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


def _expected(name: str) -> list[str]:
    meta = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    return list(meta["expected"])


def test_to_mjai() -> None:
    assert to_mjai("1m") == "1m"
    assert to_mjai("0p") == "5pr"
    assert to_mjai("1z") == "E"
    assert to_mjai("7z") == "C"


def test_lobby_frame_is_reported_as_no_table(builder: SnapshotBuilder) -> None:
    with pytest.raises(VisionError, match="未识别到对局牌桌"):
        builder.read(_load_rgb("game-live-friendlobby-1920.png"))


def test_first_turn_snapshot_and_evaluation(
    builder: SnapshotBuilder, engine: MortalSnapshotEngine
) -> None:
    state = builder.read(_load_rgb("game-live-first-turn.png"))
    expected = _expected("game-live-first-turn.png")
    assert [tile.code for tile in state.hand] == expected
    assert state.hud.round_wind == "E"
    assert state.hud.kyoku == 1
    assert state.hud.remaining == 67
    assert state.hud.dealer_offset == 2
    assert state.hud.scores == (25000, 25000, 25000, 25000)
    assert (state.hud.kyotaku, state.hud.honba) == (0, 0)
    assert state.hud.match_type == "hanchan"
    assert [tile.code for tile in state.dora] == ["8p"]
    assert [[tile.code for tile in river] for river in state.rivers] == [
        [],
        [],
        ["4z"],
        ["9m"],
    ]
    assert state.actions == ()
    # 1z (East) is raised in the middle of this hand, not at the right edge.
    assert state.snapshot["phase"] == "draw"
    assert state.snapshot["draw"] == "E"
    assert state.snapshot["hand"] == [
        "1p",
        "1p",
        "3p",
        "5p",
        "4s",
        "6s",
        "8s",
        "8s",
        "W",
        "F",
        "F",
        "C",
        "7p",
    ]
    evaluation = engine.evaluate(state.snapshot)
    assert evaluation.provider in {"CUDAExecutionProvider", "CPUExecutionProvider"}
    assert evaluation.best.semantic == "discard"
    assert evaluation.best.label == "打 E"
    assert evaluation.legal_count == 11


def test_1920_turn_snapshot_and_evaluation(
    builder: SnapshotBuilder, engine: MortalSnapshotEngine
) -> None:
    state = builder.read(_load_rgb("game-live-1920-turn.png"))
    assert [tile.code for tile in state.hand] == _expected(
        "game-live-1920-turn.png"
    )
    assert state.hud.remaining == 66
    assert state.hud.dealer_offset == 1
    assert (state.hud.kyotaku, state.hud.honba) == (0, 0)
    assert state.hud.match_type == "hanchan"
    assert [tile.code for tile in state.dora] == ["3p"]
    assert [[tile.code for tile in river] for river in state.rivers] == [
        [],
        ["8s"],
        ["4z"],
        ["5z"],
    ]
    assert state.actions == ()
    assert state.snapshot["phase"] == "draw"
    assert state.snapshot["draw"] == "5m"
    assert "5mr" in state.snapshot["hand"]
    evaluation = engine.evaluate(state.snapshot)
    assert evaluation.best.semantic == "discard"
    assert evaluation.best.label == "打 W"
    assert evaluation.legal_count == 13


def test_1920_chi_snapshot_and_evaluation(
    builder: SnapshotBuilder, engine: MortalSnapshotEngine
) -> None:
    state = builder.read(_load_rgb("game-live-1920-chi.png"))
    expected = _expected("game-live-1920-chi.png")
    assert [tile.code for tile in state.hand] == expected
    assert state.hud.remaining == 67
    assert state.hud.dealer_offset == 1
    assert (state.hud.kyotaku, state.hud.honba) == (0, 0)
    assert state.hud.match_type == "hanchan"
    assert [tile.code for tile in state.dora] == ["6z"]
    assert [[tile.code for tile in river] for river in state.rivers] == [
        [],
        ["3z"],
        ["2p"],
        ["5p"],
    ]
    assert state.actions == ("chi",)
    assert state.snapshot["phase"] == "reaction"
    assert state.snapshot["target"] == 3
    assert state.snapshot["reaction_tile"] == "5p"
    assert state.snapshot["draw"] is None
    assert state.snapshot["hand"] == [to_mjai(code) for code in expected]
    evaluation = engine.evaluate(state.snapshot)
    assert evaluation.legal_count == 2
    assert {candidate.semantic for candidate in evaluation.candidates} == {
        "pass",
        "chi",
    }
    assert evaluation.best.semantic == "pass"
    assert evaluation.best.label == "跳过"


def test_self_melds_and_drawn_tile_are_decoded(builder: SnapshotBuilder) -> None:
    state = builder.read(_load_rgb("game-step-now.png"))
    assert state.hud.match_type == "tonpuu"
    assert [tile.code for tile in state.hand] == [
        "6m",
        "8m",
        "5p",
        "6p",
        "7p",
        "3s",
        "3s",
        "1s",
    ]
    assert [[tile.code for tile in group] for group in state.melds] == [
        ["3p", "2p", "4p"],
        ["2s", "2s", "2s"],
    ]
    assert state.snapshot["melds"][0] == [
        {
            "type": "chi",
            "actor": 0,
            "target": 3,
            "pai": "3p",
            "consumed": ["2p", "4p"],
        },
        {
            "type": "pon",
            "actor": 0,
            "target": 3,
            "pai": "2s",
            "consumed": ["2s", "2s"],
        },
    ]
    assert state.snapshot["phase"] == "draw"
    assert state.snapshot["draw"] == "1s"
    assert state.snapshot["hand"] == [
        "6m",
        "8m",
        "5p",
        "6p",
        "7p",
        "3s",
        "3s",
    ]


def test_no_prompt_and_non_decision_frame_raises(builder: SnapshotBuilder) -> None:
    with pytest.raises(VisionError, match="未到己方回合"):
        builder.read(_load_rgb("game-replay2.png"))


def test_action_timer_is_read_only_for_real_decision_frames(
    builder: SnapshotBuilder,
) -> None:
    assert builder.hud.read_action_timer(_load_rgb("game-live-first-turn.png")) == 19
    assert builder.hud.read_action_timer(_load_rgb("game-live-1920-turn.png")) == 15
    assert builder.hud.read_action_timer(_load_rgb("game-live-1920-chi.png")) == 10
    # Replay frames show no countdown; stray digits in that region are
    # low-confidence OCR fragments and must not start a decision phase.
    assert builder.hud.read_action_timer(_load_rgb("game-replay2.png")) is None
    assert builder.hud.read_action_timer(_load_rgb("game-step-now.png")) is None


def test_synthetic_call_discard_frame_is_decoded(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
) -> None:
    state = builder.read(_load_rgb("game-step-now-call-discard.png"))
    assert state.hud.action_seconds == 19
    assert state.snapshot["phase"] == "call_discard"
    assert state.snapshot["draw"] is None
    assert state.snapshot["last_call"] is not None
    # Own melds are stored newest-first; this fixture's newest call is the
    # chi, not the older pon at the end of the meld list.
    assert state.snapshot["last_call"]["type"] == "chi"
    assert state.snapshot["hand"] == [
        "6m", "8m", "5p", "6p", "7p", "3s", "3s", "1s",
    ]
    # The source screenshot is from the "dora double blade" event, so it
    # carries two extra indicators.  Keep one to exercise the standard
    # call-discard engine path (this synthetic frame is not an event fixture).
    standard = dict(state.snapshot)
    standard["dora"] = standard["dora"][:1]
    evaluation = engine.evaluate(standard)
    assert evaluation.legal_count > 0
    assert evaluation.best.semantic == "discard"


def test_red_five_normalization_restores_missing_red_copies() -> None:
    snapshot = {
        "hand": ["5m", "5m", "5m"],
        "draw": "5m",
        "dora": [],
        "melds": [[], [], [], []],
        "rivers": [[], [], [], []],
        "reaction_tile": None,
    }
    _normalize_five_counts(snapshot)
    assert snapshot["hand"] == ["5m", "5m", "5m"]
    assert snapshot["draw"] == "5mr"


def test_red_five_normalization_keeps_one_red_copy() -> None:
    snapshot = {
        "hand": ["5pr"],
        "draw": "5pr",
        "dora": [],
        "melds": [[], [], [], []],
        "rivers": [[], [], [], []],
        "reaction_tile": None,
    }
    _normalize_five_counts(snapshot)
    assert snapshot["hand"] == ["5pr"]
    assert snapshot["draw"] == "5p"


def test_missing_red_five_normalization_avoids_engine_physical_conflict(
    builder: SnapshotBuilder, engine: MortalSnapshotEngine
) -> None:
    image = np.array(
        Image.open(
            FIXTURES / "game-live-self-four-melds-north-kakan-1920.png"
        ).convert("RGB")
    )
    state = builder.read(image)
    snapshot = json.loads(json.dumps(state.snapshot))
    snapshot["melds"][0][0]["consumed"] = ["3m", "5m"]
    snapshot["hand"] = ["5m", "5m"]
    snapshot["dora"] = ["5m", "6p"]
    with pytest.raises(RuntimeError, match="physical tile conflict"):
        engine.evaluate(snapshot)

    _normalize_five_counts(snapshot)
    assert sum(
        code in ("5m", "5mr")
        for code in [
            *snapshot["hand"],
            *snapshot["dora"],
            *snapshot["melds"][0][0]["consumed"],
        ]
    ) == 4
    assert any(
        code == "5mr"
        for code in [
            *snapshot["hand"],
            *snapshot["dora"],
            *snapshot["melds"][0][0]["consumed"],
        ]
    )
    evaluation = engine.evaluate(snapshot)
    assert evaluation.legal_count >= 1


def test_nonzero_kyotaku_and_honba_are_read(builder: SnapshotBuilder) -> None:
    # Screenshot from v1 live testing: 1 riichi stick, 3 honba, plus an
    # away-from-keyboard overlay (only the HUD counters matter here).
    assert builder.hud.read_counters(
        _load_rgb("hud-honba-kyotaku-1364.png")
    ) == (1, 3)


def test_left_opponent_pon_and_own_reaction_are_both_decoded(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
) -> None:
    state = builder.read(
        _load_rgb("game-live-reference-reaction-1920.png")
    )
    assert state.actions == ("chi",)
    assert state.snapshot["phase"] == "reaction"
    assert state.snapshot["target"] == 3
    assert state.snapshot["melds"][0] == []
    assert state.snapshot["melds"][1] == []
    assert state.snapshot["melds"][2] == []
    assert state.snapshot["melds"][3] == [
        {
            "type": "pon",
            "actor": 3,
            "target": 0,
            "pai": "F",
            "consumed": ["F", "F"],
        }
    ]
    evaluation = engine.evaluate(state.snapshot)
    assert evaluation.legal_count > 0
    assert evaluation.best.semantic in {"pass", "chi"}


def test_riichi_sticks_ignore_bright_borders_and_decode_opponent_riichi(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
) -> None:
    # The bright border around the centre widget is elongated and white, but
    # has no red dot.  These frames must not produce phantom riichi markers.
    assert detect_riichi_sticks(_load_rgb("game-live-first-turn.png")) == (
        False,
        False,
        False,
        False,
    )
    assert detect_riichi_sticks(_load_rgb("game-live-1920-turn.png")) == (
        False,
        False,
        False,
        False,
    )

    state = builder.read(
        _load_rgb("game-live-reference-opponent-riichi-1920.png")
    )
    assert state.snapshot["riichi"] == [False, True, False, False]
    assert state.snapshot["melds"][0]
    evaluation = engine.evaluate(state.snapshot)
    assert evaluation.legal_count > 0


def test_pon_prompt_infers_the_discarder_from_river_tail(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
) -> None:
    state = builder.read(_load_rgb("game-live-pon-1364.png"))
    assert state.actions == ("pon",)
    assert state.snapshot["phase"] == "reaction"
    assert state.snapshot["target"] == 2
    assert state.snapshot["reaction_tile"] == "P"
    assert state.snapshot["melds"][2] == []
    assert [tile.code for tile in state.rivers[2]] == ["5z"]
    evaluation = engine.evaluate(state.snapshot)
    assert evaluation.legal_count > 0
    assert evaluation.best.semantic in {"pass", "pon"}


def test_generic_call_prompt_uses_engine_legal_actions(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        builder.hud, "call_actions", lambda _rgb: ("prompt",)
    )
    state = builder.read(_load_rgb("game-live-pon-1364.png"))
    assert state.actions == ("prompt",)
    assert state.snapshot["phase"] == "reaction"
    assert state.snapshot["target"] == 2
    assert state.snapshot["reaction_tile"] == "P"
    evaluation = engine.evaluate(state.snapshot)
    assert evaluation.legal_count > 0
    assert evaluation.best.semantic in {"pass", "pon"}


def test_highlighted_discard_matches_the_visible_prompt_target(
    builder: SnapshotBuilder,
) -> None:
    expected = {
        "game-live-1920-chi.png": (3, "5p"),
        "game-live-pon-1364.png": (2, "5z"),
        "game-live-reference-reaction-1920.png": (3, "3s"),
    }
    for name, wanted in expected.items():
        rgb = _load_rgb(name)
        rivers = detect_rivers(rgb, builder.model, pixel_min=tile_white_min(rgb))
        highlighted = find_highlighted_discard(rgb, rivers)
        assert highlighted is not None, name
        seat, tile, score = highlighted
        assert (seat, tile.code) == wanted
        assert score > 0

    rgb = _load_rgb("game-live-first-turn.png")
    rivers = detect_rivers(rgb, builder.model, pixel_min=tile_white_min(rgb))
    assert find_highlighted_discard(rgb, rivers) is None


def test_reach_prompt_is_not_reported_as_a_win_prompt(
    builder: SnapshotBuilder,
) -> None:
    assert builder.hud.call_actions(
        _load_rgb("game-live-reference-riichi-1920.png")
    ) == ("reach",)


def test_partly_covered_pon_banner_is_detected(
    builder: SnapshotBuilder,
) -> None:
    # The Pon banner is partly covered by the Chi banner / its glow; its fill
    # ratio is ~0.27.  Dropping it removes a legal, often best, call.
    assert builder.hud.call_actions(
        _load_rgb("game-live-pon-chi-banner-1920.png")
    ) == ("chi", "pon")


def test_top_seat_riichi_stick_is_detected() -> None:
    # The top stick lies above the old top-zone y0=232 crop on 1364x767.
    assert detect_riichi_sticks(
        _load_rgb("game-live-real-top-riichi-6m-1364.png")
    ) == (False, False, True, False)


def test_user_riichi_frame_reports_concrete_followup_discard(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
) -> None:
    # Real 1920x1080 frame supplied by the user: declaring riichi still leaves
    # two legal discards (2s and 3s).  The snapshot recommendation must include
    # the best one instead of stopping at an abstract "立直".
    state = builder.read(_load_rgb("game-live-user-riichi-multi-1920.png"))
    assert state.snapshot["phase"] == "draw"
    assert state.snapshot["draw"] == "9p"
    evaluation = engine.evaluate(state.snapshot)
    assert evaluation.best.semantic == "riichi"
    assert evaluation.best.label == "立直 打 3s"
    assert evaluation.best.follow_up is not None
    assert evaluation.best.follow_up.event["pai"] == "3s"


def test_own_pon_uses_unique_candidate_when_highlighted_tail_is_misread(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
) -> None:
    # The glowing 8p at the right river tail is classified as 2s at ~0.40.
    # The pon button plus a single 8p pair in hand leaves exactly one
    # possible called tile; the glow says seat 1.  Keep the prompt instead
    # of failing with "0 candidates" and appending a wrong tile.
    state = builder.read(_load_rgb("game-live-self-pon-west-1364.png"))
    assert state.actions == ("pon",)
    assert state.snapshot["phase"] == "reaction"
    assert state.snapshot["target"] == 1
    assert state.snapshot["reaction_tile"] == "8p"
    evaluation = engine.evaluate(state.snapshot)
    assert evaluation.legal_count > 0
    assert {candidate.semantic for candidate in evaluation.candidates} == {
        "pass",
        "pon",
    }


def test_chi_win_prompt_disambiguates_highlight_artifact_with_hand_constraints(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
) -> None:
    # The left river detector sees the glow halo as an extra tile after the
    # real 6m discard.  The hand and the chi+win buttons constrain the tile
    # to {3m, 6m}; only 6m is in the target river, so it must be the new tail.
    state = builder.read(_load_rgb("game-live-ron-chi-1920.png"))
    assert state.actions == ("chi", "win")
    assert state.snapshot["phase"] == "reaction"
    assert state.snapshot["target"] == 3
    assert state.snapshot["reaction_tile"] == "6m"
    assert state.snapshot["rivers"][3][-1] == {"tile": "6m"}
    evaluation = engine.evaluate(state.snapshot)
    assert {candidate.semantic for candidate in evaluation.candidates} == {
        "pass",
        "chi",
        "ron",
    }
    assert evaluation.best.semantic == "ron"


def test_chi_only_response_excludes_unavailable_ron_candidates(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
) -> None:
    state = builder.read(_load_rgb("game-live-chi-live-1920.png"))
    allowed = reaction_allowed_semantics(
        str(state.snapshot["phase"]),
        state.actions,
    )
    assert allowed == frozenset({"chi", "pass"})
    evaluation = engine.evaluate(state.snapshot, allowed_semantics=allowed)
    assert evaluation.candidates
    assert all(candidate.semantic in allowed for candidate in evaluation.candidates)
    assert evaluation.best.semantic in allowed


def test_bonus_timer_keeps_call_discard_after_our_meld(
    builder: SnapshotBuilder,
) -> None:
    # A 5+20 room renders the live countdown with a "+16" reserve suffix.
    # That plus sign must not hide an otherwise valid call-discard frame.
    state = builder.read(
        _load_rgb("game-live-reference-call-discard-1920.png")
    )
    assert state.hud.action_seconds == 4
    assert state.snapshot["phase"] == "call_discard"
    assert state.snapshot["target"] is None
    assert state.snapshot["melds"][0]


def test_live_chi_prompt_uses_only_the_left_seat_highlight(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
) -> None:
    # A captured live chi prompt where another seat's river tail has a
    # brighter glow than the left player's actual call tile.  The chi target
    # is constrained to seat 3, so the resolver must not let the other
    # seat's highlight hide the valid left-river tail.
    state = builder.read(_load_rgb("game-live-chi-live-1920.png"))
    assert state.actions == ("chi",)
    assert state.snapshot["phase"] == "reaction"
    assert state.snapshot["target"] == 3
    assert state.snapshot["reaction_tile"] == "6p"
    assert state.snapshot["rivers"][3][-1] == {"tile": "6p"}
    evaluation = engine.evaluate(state.snapshot)
    assert {candidate.semantic for candidate in evaluation.candidates} == {
        "pass",
        "chi",
    }
    assert evaluation.best.semantic in {"pass", "chi"}


def test_low_confidence_highlighted_tail_uses_prompt_candidates(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
) -> None:
    # The glowing left-river 8p is classified as 2p at very low confidence.
    # A highlighted tail that is not in the prompt's action/hand constraints
    # is retried in upright orientations, restricted to valid candidates.
    state = builder.read(_load_rgb("game-live-reference-chi-0010-1920.png"))
    assert state.actions == ("chi",)
    assert state.snapshot["phase"] == "reaction"
    assert state.snapshot["target"] == 3
    assert state.snapshot["reaction_tile"] == "8p"
    assert state.snapshot["rivers"][3][-1] == {"tile": "8p"}
    evaluation = engine.evaluate(state.snapshot)
    assert {candidate.semantic for candidate in evaluation.candidates} == {
        "pass",
        "chi",
    }


def test_small_capture_is_normalized_to_training_scale(
    builder: SnapshotBuilder,
) -> None:
    # A 1280x720 capture has fewer glyph pixels; the builder upscales small
    # clients to the 1920-wide recognition scale before classifying tiles.
    image = Image.open(FIXTURES / "game-live-chi-live-1920.png").convert("RGB")
    small = np.asarray(
        image.resize((1280, 720), Image.Resampling.LANCZOS)
    )
    state = builder.read(small)
    assert state.actions == ("chi",)
    assert state.snapshot["phase"] == "reaction"
    assert state.snapshot["target"] == 3
    assert state.snapshot["reaction_tile"] == "6p"

    # The 5+20 call-discard fixture is also reliable after a 1600x900 capture
    # is normalized before the small meld/glow components are classified.
    image = Image.open(
        FIXTURES / "game-live-reference-call-discard-1920.png"
    ).convert("RGB")
    mid = np.asarray(
        image.resize((1600, 900), Image.Resampling.LANCZOS)
    )
    state = builder.read(mid)
    assert state.snapshot["phase"] == "call_discard"


def test_win_only_prompt_resolves_ron_target(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Real ron+chi frame with the action label narrowed to a win-only prompt.
    # This checks the branch used when the game offers just a red 和 button.
    monkeypatch.setattr(
        builder.hud,
        "call_actions",
        lambda _rgb: ("win",),
    )
    state = builder.read(_load_rgb("game-live-ron-chi-1920.png"))
    assert state.actions == ("win",)
    assert state.snapshot["phase"] == "reaction"
    assert state.snapshot["target"] == 3
    assert state.snapshot["reaction_tile"] == "6m"
    evaluation = engine.evaluate(state.snapshot)
    assert evaluation.best.semantic == "ron"


def test_result_screen_is_reported_as_no_table(
    builder: SnapshotBuilder,
) -> None:
    # Lobby, room, result and other non-table screens must be treated as
    # waiting instead of flashing a read error in the monitor UI.
    with pytest.raises(VisionError, match="未识别到对局牌桌"):
        builder.read(_load_rgb("game-live-result-1364.png"))


def test_opponent_ankan_is_emitted_and_visible_counts_stay_physical(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
) -> None:
    # Left opponent has an ankan of 2p and two dora indicators.  All four
    # copies are consumed by the kan, so a 2p in the river must be re-read as
    # a different visible tile instead of producing a fifth copy.
    state = builder.read(_load_rgb("game-live-left-ankan-1920.png"))
    assert state.actions == ("chi",)
    assert state.snapshot["phase"] == "reaction"
    assert state.snapshot["melds"][3] == [
        {
            "type": "ankan",
            "actor": 3,
            "consumed": ["2p", "2p", "2p", "2p"],
        }
    ]
    assert [item["tile"] for item in state.snapshot["rivers"][3]] == [
        "F",
        "4p",
        "S",
        "2m",
        "3p",
    ]
    evaluation = engine.evaluate(state.snapshot)
    assert evaluation.legal_count == 2
    assert evaluation.best.semantic == "pass"


def test_left_pon_and_kan_are_grouped_together(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
) -> None:
    # The enlarged left-tray region also covers a third 1s tile which is
    # slightly narrower than the old component filter allowed.
    state = builder.read(_load_rgb("game-live-left-pon-kan-1920.png"))
    assert state.snapshot["phase"] == "draw"
    left_melds = state.snapshot["melds"][3]
    assert [meld["type"] for meld in left_melds] == ["pon", "ankan"]
    assert left_melds[0]["pai"] == "1s"
    assert left_melds[1]["consumed"] == ["2p", "2p", "2p", "2p"]
    evaluation = engine.evaluate(state.snapshot)
    assert evaluation.legal_count > 0


def test_low_confidence_occluded_kan_is_recovered(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
) -> None:
    # During the open-kan animation the four 2p faces in the left tray are
    # washed out; their top-1 labels are weak and one is even wrong.  All four
    # still share 2p among their top-k labels and must be recovered as a kan,
    # otherwise the snapshot has two dora indicators but no kan and the engine
    # rejects it with "dora/kan mismatch".
    state = builder.read(_load_rgb("game-live-left-kan-lowconf-1920.png"))
    assert state.snapshot["phase"] == "draw"
    left_melds = state.snapshot["melds"][3]
    assert [meld["type"] for meld in left_melds] == ["pon", "ankan"]
    assert left_melds[1]["consumed"] == ["2p", "2p", "2p", "2p"]
    evaluation = engine.evaluate(state.snapshot)
    assert evaluation.legal_count > 0


def test_partially_confident_kan_is_recovered(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
) -> None:
    # The next retry of the same animation has two upright 2p faces above
    # the normal confidence floor and two below it.  All four tiles still
    # have 2p as their top-1 label.  They must be grouped as one kan; simply
    # lowering the threshold also pulled in a clipped hand tile unless the
    # sideways pass keeps only genuinely landscape boxes.
    state = builder.read(_load_rgb("game-live-left-kan-partial-1920.png"))
    assert state.snapshot["phase"] == "draw"
    left_melds = state.snapshot["melds"][3]
    assert [meld["type"] for meld in left_melds] == ["pon", "ankan"]
    assert left_melds[1]["consumed"] == ["2p", "2p", "2p", "2p"]
    evaluation = engine.evaluate(state.snapshot)
    assert evaluation.legal_count > 0


def test_sideways_fourth_tile_is_an_open_kan_event() -> None:
    upright = (60, 90)
    upright_tiles = [
        TileBox("2p", 0.95, (i * 70, 0, upright[0], upright[1]), 0)
        for i in range(3)
    ]
    sideways_tile = TileBox("2p", 0.95, (240, 10, 90, 60), 90)
    group = tuple([*upright_tiles, sideways_tile])

    own = _meld_event(group)
    assert own == {
        "type": "kakan",
        "actor": 0,
        "pai": "2p",
        "consumed": ["2p", "2p", "2p"],
    }
    opponent = _opponent_meld_event(3, group)
    assert opponent == {
        "type": "kakan",
        "actor": 3,
        "pai": "2p",
        "consumed": ["2p", "2p", "2p"],
    }


def test_upright_fourth_tile_still_emits_ankan() -> None:
    group = tuple(
        TileBox("2p", 0.95, (i * 70, 0, 60, 90), 0)
        for i in range(4)
    )
    assert _meld_event(group) == {
        "type": "ankan",
        "actor": 0,
        "consumed": ["2p", "2p", "2p", "2p"],
    }
    assert _opponent_meld_event(2, group)["type"] == "ankan"


def test_kakan_event_is_accepted_by_engine(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
) -> None:
    state = builder.read(_load_rgb("game-live-left-pon-kan-1920.png"))
    snapshot = state.snapshot
    group = (
        TileBox("2p", 0.95, (0, 0, 60, 90), 0),
        TileBox("2p", 0.95, (70, 0, 60, 90), 0),
        TileBox("2p", 0.95, (140, 0, 60, 90), 0),
        TileBox("2p", 0.95, (210, 10, 90, 60), 90),
    )
    event = _opponent_meld_event(3, group)
    assert event["type"] == "kakan"
    left = snapshot["melds"][3]
    left[next(i for i, meld in enumerate(left) if meld["type"] == "ankan")] = event
    evaluation = engine.evaluate(snapshot)
    assert evaluation.legal_count > 0


def test_away_auto_play_dialog_is_reported_as_not_our_turn(
    builder: SnapshotBuilder,
) -> None:
    with pytest.raises(VisionError, match="未到己方回合"):
        builder.read(_load_rgb("game-live-away-1920.png"))


def test_call_discard_uses_the_newest_own_meld_as_last_call(
    builder: SnapshotBuilder,
) -> None:
    state = builder.read(_load_rgb("game-step-now-call-discard.png"))
    assert state.snapshot["phase"] == "call_discard"
    assert len(state.snapshot["melds"][0]) >= 2
    assert state.snapshot["last_call"] == state.snapshot["melds"][0][0]


def test_self_pon_1p_ignores_nested_white_dot_components_and_evaluates(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
) -> None:
    # The white dots inside a 1p face pass the meld-component size filter as
    # separate children of the real white tile.  They must not split the tile
    # into extra "tiles" and break the meld partition.
    state = builder.read(
        _load_rgb("game-live-self-pon-1p-hand10-111106-1882.png")
    )
    snapshot = state.snapshot
    assert snapshot["phase"] == "call_discard"
    assert len(snapshot["hand"]) == 11
    assert snapshot["melds"][0] == [
        {
            "type": "pon",
            "actor": 0,
            "target": 3,
            "pai": "1p",
            "consumed": ["1p", "1p"],
        }
    ]
    evaluation = engine.evaluate(snapshot)
    assert evaluation.legal_count > 0
    assert evaluation.best.semantic == "discard"


def test_self_four_melds_with_kakan_are_parsed_and_evaluated(
    builder: SnapshotBuilder,
    engine: MortalSnapshotEngine,
) -> None:
    # A real 1920x1080 decisive frame from an orange/dark theme game.  The
    # player has four open melds (two chi, one pon, one added kan) and only
    # eight and nine man in hand.  The tray therefore starts far left of
    # 0.47w; previously its first sideways called tile was clipped and read
    # as a zero (red five) instead of 4m.
    state = builder.read(
        _load_rgb("game-live-self-four-melds-north-kakan-1920.png")
    )
    snapshot = state.snapshot
    assert snapshot["phase"] == "call_discard"
    assert snapshot["hand"] == ["8m", "9m"]
    assert snapshot["draw"] is None
    # Open melds make riichi impossible; this frame must not inherit a false
    # self-riichi flag from a mis-shaped river tile or a fixed stick zone.
    assert snapshot["riichi"][0] is False
    own = snapshot["melds"][0]
    assert [meld["type"] for meld in own] == [
        "chi", "pon", "chi", "kakan",
    ]
    assert own[0] == {
        "type": "chi",
        "actor": 0,
        "target": 3,
        "pai": "4m",
        "consumed": ["3m", "5mr"],
    }
    assert own[1] == {
        "type": "pon",
        "actor": 0,
        "target": 3,
        "pai": "7p",
        "consumed": ["7p", "7p"],
    }
    assert own[2] == {
        "type": "chi",
        "actor": 0,
        "target": 3,
        "pai": "2s",
        "consumed": ["1s", "3s"],
    }
    assert own[3] == {
        "type": "kakan",
        "actor": 0,
        "pai": "N",
        "consumed": ["N", "N", "N"],
    }
    assert snapshot["last_call"] == own[0]
    evaluation = engine.evaluate(snapshot)
    assert evaluation.legal_count > 0
    assert evaluation.best.semantic == "discard"
