from __future__ import annotations

import json
from pathlib import Path

import pytest

from mahjong_v2.engine.mortal import (
    MJAI_TILES,
    MortalSnapshotEngine,
    mjai_tile,
)


def initial_snapshot() -> dict:
    return {
        "player_id": 0,
        "oya": 0,
        "bakaze": "E",
        "kyoku": 1,
        "honba": 0,
        "kyotaku": 0,
        "scores": [25000, 25000, 25000, 25000],
        "remaining": 69,
        "hand": [
            "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
            "1p", "2p", "3p", "4p",
        ],
        "draw": "5p",
        "dora": ["1s"],
        "rivers": [[], [], [], []],
        "melds": [[], [], [], []],
        "riichi": [False, False, False, False],
        "phase": "draw",
        "target": None,
        "reaction_tile": None,
        "last_call": None,
    }


def test_tile_mapping() -> None:
    assert mjai_tile("0m") == "5mr"
    assert mjai_tile("0p") == "5pr"
    assert mjai_tile("0s") == "5sr"
    assert mjai_tile("5m") == "5m"
    assert mjai_tile("1z") == "E"
    assert mjai_tile("7z") == "C"
    assert mjai_tile("5mr") == "5mr"
    assert len(MJAI_TILES) == 37
    assert MJAI_TILES[34:37] == ("5mr", "5pr", "5sr")


@pytest.fixture(scope="module")
def engine() -> MortalSnapshotEngine:
    return MortalSnapshotEngine()


def test_evaluates_visible_initial_snapshot(engine: MortalSnapshotEngine) -> None:
    result = engine.evaluate(initial_snapshot())
    assert result.legal_count > 0
    assert result.best.action_id in range(46)
    assert result.best.q == max(item.q for item in result.candidates)
    assert result.provider in {"CUDAExecutionProvider", "CPUExecutionProvider"}
    # The initial synthetic hand has a legal riichi; whatever Mortal chooses
    # must carry a concrete event and semantic label.
    assert result.best.semantic in {
        "discard", "riichi", "kan", "pass",
    }
    assert result.best.label
    assert result.best.event["type"]


def test_can_restrict_to_discards_after_riichi_recommendation(
    engine: MortalSnapshotEngine,
) -> None:
    result = engine.evaluate(initial_snapshot(), allowed_semantics={"discard"})
    assert result.best.semantic == "discard"
    assert result.best.event["type"] == "dahai"
    assert all(item.semantic == "discard" for item in result.candidates)
    assert result.best.event["pai"] in MJAI_TILES


def test_reach_action_decodes_to_mjai_event(engine: MortalSnapshotEngine) -> None:
    result = engine.evaluate(initial_snapshot())
    if result.best.action_id == 37:
        assert result.best.event == {"type": "reach", "actor": 0}
        assert result.best.semantic == "riichi"


def _reach_ready_snapshot() -> dict:
    snapshot = initial_snapshot()
    snapshot["hand"] = [
        "1m", "2m", "3m", "1p", "2p", "3p", "1s", "2s", "3s",
        "4m", "5m", "5m", "E",
    ]
    snapshot["draw"] = "E"
    return snapshot


def test_reach_recommendation_names_followup_discard(
    engine: MortalSnapshotEngine,
) -> None:
    result = engine.evaluate(_reach_ready_snapshot())
    reach = next(candidate for candidate in result.candidates if candidate.semantic == "riichi")
    assert reach.label == "立直 打 5m"
    assert reach.follow_up is not None
    assert reach.follow_up.semantic == "discard"
    assert reach.follow_up.label == "打 5m"
    assert reach.follow_up.event["type"] == "dahai"
    assert reach.follow_up.event["pai"] in {"1m", "4m", "5m"}


def test_chi_labels_distinguish_consumed_combinations(
    engine: MortalSnapshotEngine,
) -> None:
    snapshot = initial_snapshot()
    snapshot["draw"] = None
    snapshot["phase"] = "reaction"
    snapshot["target"] = 3
    snapshot["reaction_tile"] = "5m"
    snapshot["rivers"][3] = [{"tile": "5m"}]

    result = engine.evaluate(snapshot)
    chis = [candidate for candidate in result.candidates if candidate.semantic == "chi"]
    assert {candidate.label for candidate in chis} == {
        "吃 5m 用 3m 4m",
        "吃 5m 用 4m 6m",
        "吃 5m 用 6m 7m",
    }
    assert len({candidate.label for candidate in chis}) == len(chis)


def _melded_snapshot(kind: str) -> dict:
    snapshot = initial_snapshot()
    snapshot["draw"] = "E"
    snapshot["dora"] = ["1p"]
    snapshot["hand"] = [
        "1m", "1m", "1m", "5m", "5m", "6m", "6m", "7m", "9m", "9m",
    ]
    if kind == "chi":
        meld = {
            "type": "chi",
            "actor": 0,
            "target": 3,
            "pai": "2p",
            "consumed": ["3p", "4p"],
        }
    else:
        snapshot["hand"] = [
            "1m", "1m", "1m", "5m", "5m", "6m", "6m", "7m", "9m", "9m",
        ]
        meld = {
            "type": "pon",
            "actor": 0,
            "target": 3,
            "pai": "8m",
            "consumed": ["8m", "8m"],
        }
    snapshot["melds"][0] = [meld]
    return snapshot


@pytest.mark.parametrize("kind", ["chi", "pon"])
def test_visible_meld_snapshot_is_accepted(engine: MortalSnapshotEngine, kind: str) -> None:
    result = engine.evaluate(_melded_snapshot(kind))
    assert result.legal_count > 0
    assert result.best.semantic == "discard"
    assert result.best.label
