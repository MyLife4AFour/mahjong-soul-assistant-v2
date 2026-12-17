import cv2
import numpy as np

from mahjong_v2.vision.layout import TileBox
from mahjong_v2.vision.reaction import find_highlighted_discard


def _paint_glow(image: np.ndarray, box: tuple[int, int, int, int], thickness: int) -> None:
    x, y, width, height = box
    margin = 12
    cv2.rectangle(
        image,
        (x - margin, y - margin),
        (x + width + margin, y + height + margin),
        (0, 255, 0),
        thickness,
    )


def test_highlight_selection_can_be_limited_to_call_candidates() -> None:
    """A brighter non-candidate tail must not mask the real call target."""

    image = np.zeros((767, 1364, 3), dtype=np.uint8)
    other = TileBox("4z", 0.9, (200, 200, 40, 50))
    target = TileBox("0p", 0.4, (500, 200, 40, 50))
    _paint_glow(image, other.box, thickness=8)
    _paint_glow(image, target.box, thickness=2)
    rivers = (
        (),
        (other,),
        (),
        (target,),
    )

    unfiltered = find_highlighted_discard(image, rivers)
    assert unfiltered is not None and unfiltered[0] == 1

    filtered = find_highlighted_discard(
        image, rivers, candidate_bases={"5p"}
    )
    assert filtered is not None
    assert filtered[0] == 3
    assert filtered[1].code == "0p"
