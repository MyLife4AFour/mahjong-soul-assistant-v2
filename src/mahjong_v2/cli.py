"""Small command-line entry points for capture, recognition and advice."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from mahjong_v2.capture import CaptureError, capture_game_client
from mahjong_v2.engine import MortalSnapshotEngine
from mahjong_v2.state.offers import reaction_allowed_semantics
from mahjong_v2.state.snapshot import SnapshotBuilder
from mahjong_v2.vision.layout import VisionError


def _load_image(path: str) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    return np.asarray(image, dtype=np.uint8)


def _source(args: argparse.Namespace) -> tuple[np.ndarray, str]:
    screenshot = getattr(args, "screenshot", None)
    if screenshot:
        return _load_image(screenshot), screenshot
    capture = capture_game_client()
    return capture.image, f"{capture.title} ({capture.hwnd}, {capture.method})"


def _print_state(builder: SnapshotBuilder, image: np.ndarray) -> int:
    try:
        state = builder.read(image)
    except VisionError as exc:
        print(f"waiting/vision-error: {exc}")
        return 2
    snapshot = state.snapshot
    hud = state.hud
    print(
        f"HUD: {hud.round_wind}{hud.kyoku} remaining={hud.remaining} "
        f"scores={list(hud.scores)} kyotaku={hud.kyotaku} honba={hud.honba} "
        f"match={hud.match_type} dealer_offset={hud.dealer_offset} timer={hud.action_seconds}"
    )
    print(f"hand: {[tile.code for tile in state.hand]} draw={snapshot['draw']}")
    print(f"dora: {[tile.code for tile in state.dora]}")
    print(
        "rivers: "
        + str([[tile.code for tile in river] for river in state.rivers])
    )
    print(f"actions: {state.actions} phase={snapshot['phase']} target={snapshot['target']}")
    print(f"melds[0]: {snapshot['melds'][0]}")
    print(f"riichi: {snapshot['riichi']}")
    engine = MortalSnapshotEngine()
    evaluation = engine.evaluate(
        snapshot,
        allowed_semantics=reaction_allowed_semantics(
            str(snapshot.get("phase", "")),
            state.actions,
        ),
    )
    print(f"engine={evaluation.provider} legal={evaluation.legal_count} best={evaluation.best.label}")
    for candidate in evaluation.candidates[:5]:
        print(f"  {candidate.label}: q={candidate.q:.4f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mahjong-v2")
    subparsers = parser.add_subparsers(dest="command", required=True)

    capture_parser = subparsers.add_parser("capture", help="save a game-client screenshot")
    capture_parser.add_argument("--out", default="capture.png")

    analyze_parser = subparsers.add_parser("analyze", help="recognize and advise")
    analyze_parser.add_argument("--screenshot", help="use an image file instead of live capture")

    args = parser.parse_args(argv)
    try:
        image, source = _source(args)
    except CaptureError as exc:
        print(f"capture-error: {exc}", file=sys.stderr)
        return 3
    if args.command == "capture":
        image = np.ascontiguousarray(image)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        print(f"saved {out} ({image.shape[1]}x{image.shape[0]}) from {source}", file=sys.stderr)
        return 0
    if args.command == "analyze":
        builder = SnapshotBuilder()
        return _print_state(builder, image)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
