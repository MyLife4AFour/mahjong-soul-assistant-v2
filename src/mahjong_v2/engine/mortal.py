"""Local Mortal3 ONNX decisions from a visible-state snapshot.

This module deliberately uses only the current-visible snapshot API provided
by the locally bundled libriichi extension.  It does not read event logs or
hidden opponent state.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Container, Sequence

import numpy as np

from mahjong_v2.runtime import prepare_nvidia_dll_paths, resource_root

PROJECT_ROOT = resource_root()
DEFAULT_MODEL_PATH = PROJECT_ROOT / "third_party" / "mortal" / "mortal.onnx"
LIBRIICHI_DIR = PROJECT_ROOT / "third_party" / "libriichi"

OBS_VERSION = 3
MJAI_TILES: tuple[str, ...] = tuple(
    [f"{rank}{suit}" for suit in "mps" for rank in range(1, 10)]
    + list("ESWNPFC")
    + ["5mr", "5pr", "5sr"]
)

_HONOR_CODES = {
    "1z": "E",
    "2z": "S",
    "3z": "W",
    "4z": "N",
    "5z": "P",
    "6z": "F",
    "7z": "C",
}
_MJAI_HONORS = frozenset("ESWNPFC")
_RED_SUITS = frozenset("mps")
_FIVE_BASES = frozenset({"5m", "5p", "5s"})


def mjai_tile(code: str) -> str:
    """Convert our image/classifier tile code to mjai's tile notation.

    Image classification uses ``0m``/``0p``/``0s`` for red fives and ``1z``
    through ``7z`` for honors.  Mortal's mjai engine uses ``5mr``/``5pr``/
    ``5sr`` and ``E S W N P F C`` instead.  Codes already in mjai notation are
    accepted unchanged.
    """

    if code in _MJAI_HONORS or code in MJAI_TILES:
        return code
    if code in _HONOR_CODES:
        return _HONOR_CODES[code]
    if len(code) == 2 and code[0] == "0" and code[1] in _RED_SUITS:
        return f"5{code[1]}r"
    if len(code) == 2 and code[0] in "123456789" and code[1] in _RED_SUITS:
        return code
    raise ValueError(f"unsupported tile code: {code!r}")


def base_tile(code: str) -> str:
    """Return the non-red mjai code for a tile."""

    if code.endswith("r") and code.startswith("5"):
        return code[:2]
    return code


@dataclass(frozen=True, slots=True)
class Candidate:
    """One legal model action with its local Q value."""

    action_id: int
    q: float
    semantic: str
    event: dict[str, Any]
    label: str
    follow_up: Candidate | None = None


@dataclass(frozen=True, slots=True)
class Evaluation:
    """Result of evaluating one visible snapshot."""

    provider: str
    best: Candidate
    candidates: tuple[Candidate, ...]
    legal_count: int


def _ensure_libriichi() -> Any:
    if LIBRIICHI_DIR.is_dir() and str(LIBRIICHI_DIR) not in sys.path:
        sys.path.insert(0, str(LIBRIICHI_DIR))
    from libriichi.state import PlayerState  # type: ignore[import-not-found]

    return PlayerState


def _semantic(event: dict[str, Any]) -> str:
    kind = event["type"]
    if kind == "hora":
        return "tsumo" if event["actor"] == event["target"] else "ron"
    return {
        "none": "pass",
        "ryukyoku": "kyushukyuhai",
        "reach": "riichi",
        "dahai": "discard",
    }.get(kind, kind)


def _label(event: dict[str, Any]) -> str:
    kind = event["type"]
    if kind == "dahai":
        return f"打 {event['pai']}"
    if kind == "reach":
        return "立直"
    if kind == "chi":
        consumed = sorted(str(tile) for tile in event.get("consumed", ()))
        if consumed:
            return f"吃 {event['pai']} 用 {' '.join(consumed)}"
        return f"吃 {event['pai']}"
    if kind in {"pon", "daiminkan"}:
        verb = {"pon": "碰", "daiminkan": "杠"}[kind]
        return f"{verb} {event['pai']}"
    if kind == "ankan":
        return f"暗杠 {event['consumed'][0]}"
    if kind == "kakan":
        return f"加杠 {event['pai']}"
    if kind == "hora":
        return "自摸" if event["actor"] == event["target"] else "荣和"
    if kind == "ryukyoku":
        return "九种九牌"
    if kind == "none":
        return "跳过"
    return kind


def _take_tile(pool: list[str], wanted_base: str) -> str:
    """Remove one physical tile from a hand pool.

    Red fives are consumed before normal fives, matching the usual convention
    for call events.  The caller guarantees the desired base tile exists.
    """

    if wanted_base in _FIVE_BASES:
        red = f"{wanted_base}r"
        if red in pool:
            pool.remove(red)
            return red
    if wanted_base in pool:
        pool.remove(wanted_base)
        return wanted_base
    raise ValueError(f"tile {wanted_base} is not available in the hand pool")


class MortalSnapshotEngine:
    """Runs Mortal3 on a complete current-visible snapshot."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        providers: Sequence[str] | None = None,
    ) -> None:
        model = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
        if not model.is_file():
            raise FileNotFoundError(f"Mortal model not found: {model}")
        self.model_path = model
        self._PlayerState = _ensure_libriichi()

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
            str(model),
            sess_options=options,
            providers=usable,
        )
        self.provider = self._session.get_providers()[0]
        input_names = [item.name for item in self._session.get_inputs()]
        if "obs" not in input_names or "mask" not in input_names:
            raise RuntimeError(
                f"unexpected Mortal inputs {input_names!r}; expected obs/mask"
            )
        self._input_names = input_names
        self._output_name = self._session.get_outputs()[0].name
        input_shapes = {
            item.name: tuple(item.shape) for item in self._session.get_inputs()
        }
        # ONNX Runtime exposes the leading dimension as the symbolic name
        # ``batch``; only the feature dimensions are fixed.
        obs_shape = input_shapes.get("obs", ())
        mask_shape = input_shapes.get("mask", ())
        if len(obs_shape) != 3 or tuple(obs_shape[1:]) != (934, 34):
            raise RuntimeError(
                f"unexpected Mortal obs shape {obs_shape}; expected (batch, 934, 34)"
            )
        if len(mask_shape) != 2 or mask_shape[1] != 46:
            raise RuntimeError(
                f"unexpected Mortal mask shape {mask_shape}; expected (batch, 46)"
            )

    def evaluate(
        self,
        snapshot: dict[str, Any],
        *,
        allowed_semantics: Container[str] | None = None,
    ) -> Evaluation:
        """Return ranked legal Mortal actions for one visible snapshot."""

        state = self._PlayerState.from_snapshot(
            json.dumps(snapshot, ensure_ascii=False, allow_nan=False)
        )
        evaluation = self._evaluate_state(
            state, snapshot, allowed_semantics=allowed_semantics
        )
        if any(candidate.semantic == "riichi" for candidate in evaluation.candidates):
            follow_up = self._discard_after_reach(state, snapshot)
            if follow_up is not None:
                candidates = tuple(
                    replace(
                        candidate,
                        label=f"{candidate.label} {follow_up.label}",
                        follow_up=follow_up,
                    )
                    if candidate.semantic == "riichi"
                    else candidate
                    for candidate in evaluation.candidates
                )
                evaluation = Evaluation(
                    provider=evaluation.provider,
                    best=candidates[0],
                    candidates=candidates,
                    legal_count=evaluation.legal_count,
                )
        return evaluation

    def _evaluate_state(
        self,
        state: Any,
        snapshot: dict[str, Any],
        *,
        allowed_semantics: Container[str] | None,
    ) -> Evaluation:
        obs, mask = state.encode_obs(OBS_VERSION, False)
        obs = np.asarray(obs, dtype=np.float32)
        mask = np.asarray(mask, dtype=bool)
        if obs.shape != (934, 34) or mask.shape != (46,):
            raise RuntimeError(
                f"unexpected libriichi observation shape {obs.shape}, mask {mask.shape}"
            )

        feed = {
            "obs": obs[None, :, :],
            "mask": mask[None, :],
        }
        q_values = np.asarray(
            self._session.run([self._output_name], feed)[0], dtype=np.float64
        )[0]
        if q_values.shape != (46,):
            raise RuntimeError(f"unexpected Mortal output shape {q_values.shape}")

        legal_ids = np.flatnonzero(mask & ~np.isneginf(q_values)).tolist()
        candidates: list[Candidate] = []
        for action_id in legal_ids:
            event = self._decode(state, snapshot, int(action_id))
            semantic = _semantic(event)
            if allowed_semantics is not None and semantic not in allowed_semantics:
                continue
            candidates.append(
                Candidate(
                    action_id=int(action_id),
                    q=float(q_values[action_id]),
                    semantic=semantic,
                    event=event,
                    label=_label(event),
                )
            )
        if not candidates:
            raise ValueError(
                "no legal Mortal action matches the requested semantics"
            )
        candidates.sort(key=lambda item: item.q, reverse=True)
        return Evaluation(
            provider=self.provider,
            best=candidates[0],
            candidates=tuple(candidates),
            legal_count=len(candidates),
        )

    def _discard_after_reach(
        self, state: Any, snapshot: dict[str, Any]
    ) -> Candidate | None:
        """Return the best discard that stays legal after declaring riichi.

        libriichi's state after the reach event masks out every discard that
        would not keep the hand tenpai.  Re-running Mortal on that state turns
        the abstract "reach" action into a concrete reach-plus-discard plan.
        """

        actor = int(snapshot["player_id"])
        try:
            state.update(json.dumps({"type": "reach", "actor": actor}))
            evaluation = self._evaluate_state(
                state, snapshot, allowed_semantics=frozenset({"discard"})
            )
        except (RuntimeError, ValueError):
            return None
        return evaluation.best

    def _decode(self, state: Any, snapshot: dict[str, Any], action_id: int) -> dict[str, Any]:
        actor = int(snapshot["player_id"])
        hand_pool = list(snapshot["hand"])
        draw = snapshot.get("draw")
        if draw is not None:
            hand_pool.append(draw)

        if 0 <= action_id <= 36:
            pai = MJAI_TILES[action_id]
            return {
                "type": "dahai",
                "actor": actor,
                "pai": pai,
                "tsumogiri": state.last_self_tsumo() == pai,
            }
        if action_id == 37:
            return {"type": "reach", "actor": actor}
        if action_id in (38, 39, 40, 41):
            cans = state.last_cans
            target = int(cans.target_actor)
            pai = state.last_kawa_tile()
            if pai is None:
                raise ValueError(f"action {action_id} needs a reaction discard")
            base = base_tile(pai)
            if action_id == 41:
                consumed = [
                    _take_tile(hand_pool, base),
                    _take_tile(hand_pool, base),
                ]
                return {
                    "type": "pon",
                    "actor": actor,
                    "target": target,
                    "pai": pai,
                    "consumed": consumed,
                }
            rank = int(base[0])
            suit = base[1]
            offsets = {38: (1, 2), 39: (-1, 1), 40: (-2, -1)}[action_id]
            needed = [f"{rank + delta}{suit}" for delta in offsets]
            consumed = [_take_tile(hand_pool, wanted) for wanted in needed]
            return {
                "type": "chi",
                "actor": actor,
                "target": target,
                "pai": pai,
                "consumed": consumed,
            }
        if action_id == 42:
            cans = state.last_cans
            if cans.can_daiminkan:
                target = int(cans.target_actor)
                pai = state.last_kawa_tile()
                if pai is None:
                    raise ValueError("daiminkan action needs a reaction discard")
                base = base_tile(pai)
                consumed = [
                    _take_tile(hand_pool, base),
                    _take_tile(hand_pool, base),
                    _take_tile(hand_pool, base),
                ]
                return {
                    "type": "daiminkan",
                    "actor": actor,
                    "target": target,
                    "pai": pai,
                    "consumed": consumed,
                }
            if cans.can_ankan:
                candidates = list(state.ankan_candidates())
                if candidates:
                    base = base_tile(str(candidates[0]))
                    consumed = [_take_tile(hand_pool, base) for _ in range(4)]
                    return {"type": "ankan", "actor": actor, "consumed": consumed}
            if cans.can_kakan:
                candidates = list(state.kakan_candidates())
                for candidate in candidates:
                    base = base_tile(str(candidate))
                    for meld in snapshot["melds"][actor]:
                        if meld.get("type") != "pon" or base_tile(meld.get("pai", "")) != base:
                            continue
                        added = _take_tile(hand_pool, base)
                        return {
                            "type": "kakan",
                            "actor": actor,
                            "pai": added,
                            "consumed": [meld["pai"], *meld["consumed"]],
                        }
            raise ValueError("kan action requested but no kan candidate is available")
        if action_id == 43:
            target = int(state.last_cans.target_actor)
            return {"type": "hora", "actor": actor, "target": target}
        if action_id == 44:
            return {"type": "ryukyoku"}
        if action_id == 45:
            return {"type": "none"}
        raise ValueError(f"unknown Mortal action id: {action_id}")
