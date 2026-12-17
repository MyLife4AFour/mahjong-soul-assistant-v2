from __future__ import annotations

from mahjong_v2.state.offers import (
    chi_candidates,
    kan_candidates,
    pon_candidates,
    reaction_allowed_semantics,
    reaction_candidates,
    win_candidates,
)


def test_reaction_allowed_semantics_follow_visible_buttons() -> None:
    assert reaction_allowed_semantics("reaction", ("chi",)) == frozenset(
        {"chi", "pass"}
    )
    assert reaction_allowed_semantics("reaction", ("chi", "win")) == frozenset(
        {"chi", "ron", "pass"}
    )
    assert reaction_allowed_semantics("reaction", ("kan",)) == frozenset(
        {"daiminkan", "pass"}
    )
    assert reaction_allowed_semantics("reaction", ("prompt",)) == frozenset(
        {"chi", "pon", "daiminkan", "ron", "pass"}
    )
    assert reaction_allowed_semantics("draw", ("reach",)) is None
    assert reaction_allowed_semantics("call_discard", ()) == frozenset(
        {"discard"}
    )


def test_chi_win_constraints_intersect_for_open_hand() -> None:
    hand = ["2m", "2m", "4m", "5mr", "2p", "2p", "2p"]
    assert chi_candidates(hand) == frozenset({"3m", "6m"})
    assert win_candidates(hand, 2) == frozenset({"3m", "6m"})
    assert reaction_candidates(hand, 2, ("chi", "win")) == frozenset(
        {"3m", "6m"}
    )


def test_closed_hand_special_wins_are_recognized() -> None:
    chiitoi_tenpai = [
        "1m", "1m", "2m", "2m", "3m", "3m", "4m", "4m",
        "5m", "5m", "6m", "6m", "E",
    ]
    assert "E" in win_candidates(chiitoi_tenpai, 0)
    kokushi_tenpai = [
        "1m", "9m", "1p", "9p", "1s", "9s", "E", "S", "W", "N", "P", "F", "C",
    ]
    assert win_candidates(kokushi_tenpai, 0) >= {
        "C",
        "1m",
        "9m",
        "1p",
        "9p",
        "1s",
        "9s",
        "E",
        "S",
        "W",
        "N",
        "P",
        "F",
    }


def test_generic_call_prompt_allows_chi_pon_and_kan_candidates() -> None:
    hand = ["2m", "2m", "3p", "3p", "3p", "4p", "5p"]
    expected = (
        chi_candidates(hand) | pon_candidates(hand) | kan_candidates(hand)
    )
    assert "3p" in expected  # pon/kan of the triplet
    assert "6p" in expected  # chi with 4p/5p
    assert reaction_candidates(hand, 2, ("prompt",)) == expected
