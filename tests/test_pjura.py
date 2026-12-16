from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from mahjong_v2.vision.pjura import PjuraModel, map_base_label, preprocess_tile

FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE_NAMES = (
    "game-replay2.png",
    "game-live-first-turn.png",
    "game-live-1920-turn.png",
    "game-live-1920-chi.png",
)


def test_label_mapping() -> None:
    assert map_base_label("1n") == "1m"
    assert map_base_label("9b") == "9s"
    assert map_base_label("5p") == "5p"
    assert map_base_label("ew") == "1z"
    assert map_base_label("rd") == "7z"


def test_preprocess_shape() -> None:
    crop = np.zeros((100, 70, 3), dtype=np.uint8)
    tensor = preprocess_tile(crop)
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == np.float32
    assert np.allclose(tensor, -1.0)


def test_classifies_known_hand_crops() -> None:
    model = PjuraModel()
    total = 0
    for name in FIXTURE_NAMES:
        image = cv2.imread(str(FIXTURES / name), cv2.IMREAD_COLOR)
        assert image is not None
        meta = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
        crops = []
        for tile in meta["tiles"]:
            x, y, w, h = tile["box"]
            crops.append(image[y : y + h, x : x + w])
        predictions = model.predict(crops)
        assert len(predictions) == len(meta["expected"])
        for prediction, expected in zip(predictions, meta["expected"]):
            assert prediction.code == expected, (
                name,
                prediction.code,
                expected,
                prediction.confidence,
            )
            total += 1
    assert total == 54
    assert model.providers

