"""pjura/mahjong_soul_vision ONNX tile classifier.

The upstream model (Apache-2.0) exposes 34 base tile classes. Red fives are
recovered afterwards from the face colour, because the model has no red-five
classes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from PIL import Image

from mahjong_v2.runtime import prepare_nvidia_dll_paths, resource_root

PROJECT_ROOT = resource_root()
DEFAULT_MODEL_DIR = (
    PROJECT_ROOT / "third_party" / "pjura-mahjong-soul-vision"
)
MODEL_INPUT = "pixel_values"
MODEL_SIZE = 224
RED_FIVE_THRESHOLD = 0.11

_HONORS = {
    "ew": "1z",
    "sw": "2z",
    "ww": "3z",
    "nw": "4z",
    "wd": "5z",
    "gd": "6z",
    "rd": "7z",
}
_SUIT_SUFFIX = {"n": "m", "p": "p", "b": "s"}


@dataclass(frozen=True, slots=True)
class TilePrediction:
    """One classified tile face."""

    code: str
    base_code: str
    label: str
    red: bool
    confidence: float
    margin: float


def map_base_label(label: str) -> str:
    """Map an upstream class label to the project's base tile code."""

    if label in _HONORS:
        return _HONORS[label]
    if len(label) == 2 and label[0].isdigit() and label[1] in _SUIT_SUFFIX:
        return label[0] + _SUIT_SUFFIX[label[1]]
    raise ValueError(f"unknown pjura label: {label!r}")


def preprocess_tile(crop_bgr: np.ndarray) -> np.ndarray:
    """Preprocess one BGR tile crop exactly like the upstream processor."""

    if crop_bgr is None or crop_bgr.ndim != 3 or crop_bgr.shape[2] != 3:
        raise ValueError(f"expected a BGR image, got {None if crop_bgr is None else crop_bgr.shape}")
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb).resize(
        (MODEL_SIZE, MODEL_SIZE), Image.Resampling.BILINEAR
    )
    arr = np.asarray(image, dtype=np.float64)
    arr = arr * (1.0 / 255.0)
    arr = (arr - 0.5) / 0.5
    return arr.transpose(2, 0, 1).astype(np.float32)


def _red_fraction(crop_bgr: np.ndarray) -> float:
    """Fraction of strongly red pixels in a BGR tile face."""

    b = crop_bgr[:, :, 0].astype(np.int16)
    g = crop_bgr[:, :, 1].astype(np.int16)
    r = crop_bgr[:, :, 2].astype(np.int16)
    mask = (r - g > 40) & (r - b > 30) & (r > 120)
    return float(mask.mean()) if mask.size else 0.0


class PjuraModel:
    """Runs the pjura ONNX tile classifier."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        *,
        providers: Sequence[str] | None = None,
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
        self.model_path = self.model_dir / "model.onnx"
        manifest_path = self.model_dir / "manifest.json"
        if not self.model_path.is_file():
            raise FileNotFoundError(f"pjura model not found: {self.model_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.id2label = {int(key): value for key, value in manifest["id2label"].items()}
        self.manifest = manifest

        prepare_nvidia_dll_paths()
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError(
                "onnxruntime-gpu is not installed in this interpreter"
            ) from exc

        requested = list(
            providers
            or ["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        available = set(ort.get_available_providers())
        usable = [name for name in requested if name in available]
        if not usable:
            raise RuntimeError(
                f"no requested onnxruntime provider is available; requested={requested}, "
                f"available={sorted(available)}"
            )
        options = ort.SessionOptions()
        options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        options.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=options,
            providers=usable,
        )
        self.providers = list(self._session.get_providers())

    def predict(self, crops_bgr: Sequence[np.ndarray]) -> list[TilePrediction]:
        """Classify tile face crops in one batch."""

        return [options[0] for options in self.predict_topk(crops_bgr, top_k=1)]

    def predict_topk(
        self, crops_bgr: Sequence[np.ndarray], *, top_k: int = 5
    ) -> list[list[TilePrediction]]:
        """Classify crops and return the highest-probability tile options.

        Red-five recolouring is applied to every five option from the crop's
        own colour, so callers doing tile-count reasoning can keep the colour
        decision independent of the selected rank.
        """

        if not crops_bgr:
            return []
        if top_k < 1:
            raise ValueError("top_k must be positive")
        batch = np.stack([preprocess_tile(crop) for crop in crops_bgr], axis=0)
        logits = self._session.run(None, {MODEL_INPUT: batch})[0]
        logits = np.asarray(logits, dtype=np.float64)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=1, keepdims=True)
        order = np.argsort(probs, axis=1)
        results: list[list[TilePrediction]] = []
        k = min(top_k, probs.shape[1])
        for crop, row, ranked in zip(crops_bgr, probs, order):
            best = int(ranked[-1])
            second = int(ranked[-2])
            red = _red_fraction(crop) >= RED_FIVE_THRESHOLD
            options: list[TilePrediction] = []
            for position in range(k):
                index = int(ranked[-1 - position])
                label = self.id2label[index]
                base_code = map_base_label(label)
                is_five = base_code in {"5m", "5p", "5s"}
                code = ("0" + base_code[1]) if is_five and red else base_code
                options.append(
                    TilePrediction(
                        code=code,
                        base_code=base_code,
                        label=label,
                        red=bool(is_five and red),
                        confidence=float(row[index]),
                        margin=float(row[index] - row[second])
                        if index != second
                        else float(row[index] - row[best]),
                    )
                )
            results.append(options)
        return results
