from __future__ import annotations

import pytest

from mahjong_v2.ui_format import (
    action_text,
    match_text,
    meld_text,
    percent_text,
    relative_scores,
    tile_asset,
    tile_text,
    wind_text,
)


def test_tile_asset_maps_mjai_and_image_codes() -> None:
    assert tile_asset("1m") == "1m"
    assert tile_asset("0m") == "0m"
    assert tile_asset("5mr") == "0m"
    assert tile_asset("5pr") == "0p"
    assert tile_asset("5sr") == "0s"
    assert tile_asset("E") == "1z"
    assert tile_asset("7z") == "7z"


def test_tile_text_is_human_readable() -> None:
    assert tile_text("1m") == "一万"
    assert tile_text("0m") == "赤五万"
    assert tile_text("5pr") == "赤五筒"
    assert tile_text("9s") == "九索"
    assert tile_text("E") == "东"
    assert tile_text("7z") == "中"


def test_action_text_translates_embedded_tiles() -> None:
    assert action_text("打 E") == "打 东"
    assert action_text("吃 5p") == "吃 五筒"
    assert action_text("吃 5m 用 3m 4m") == "吃 五万 用 三万 四万"
    assert action_text("立直 打 7p") == "立直 打 七筒"
    assert action_text("跳过") == "跳过"
    assert action_text("打 5mr") == "打 赤五万"


def test_meld_text_and_labels() -> None:
    assert meld_text({"type": "pon", "pai": "F"}) == "碰 发"
    assert meld_text({"type": "chi", "pai": "5pr"}) == "吃 赤五筒"
    assert meld_text({"type": "ankan", "consumed": ["E", "E", "E", "E"]}) == "暗杠 东"
    assert wind_text("W") == "西"
    assert match_text("hanchan") == "半庄战"


def test_relative_scores_are_normalised() -> None:
    weights = relative_scores([0.0, -10.0])
    assert weights[0] == pytest.approx(1.0, abs=0.001)
    assert weights[1] == pytest.approx(0.0, abs=0.001)
    assert relative_scores([]) == []
    assert percent_text(0.9999) == "100%"
    assert percent_text(0.0001) == "<0.1%"
    assert percent_text(0.5126) == "51.3%"
