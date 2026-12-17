"""Evaluate the screenshot -> Mortal snapshot pipeline on a reference corpus.

The script scans a directory tree for Mahjong Soul animation/fixture frames
named like ``00-initial.png`` or ``01-retry-01.png`` (a two-digit frame index
followed by a dash), runs SnapshotBuilder and (by default) MortalSnapshotEngine,
and writes a machine-readable report plus a short summary.

Usage:
    python scripts/evaluate_reference_corpus.py PATH_TO_CORPUS
    python scripts/evaluate_reference_corpus.py PATH_TO_CORPUS --out scratch/report.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from mahjong_v2.engine.mortal import MortalSnapshotEngine  # noqa: E402
from mahjong_v2.state.snapshot import SnapshotBuilder  # noqa: E402

FRAME_RE = re.compile(r"^\d{2}-.*\.png$", re.IGNORECASE)


def frame_paths(corpus: Path) -> list[Path]:
    return sorted(
        path
        for path in corpus.rglob("*.png")
        if path.is_file() and FRAME_RE.match(path.name)
    )


def evaluate(
    corpus: Path,
    *,
    use_engine: bool = True,
    progress: bool = True,
) -> dict[str, Any]:
    frames = frame_paths(corpus)
    builder = SnapshotBuilder()
    engine = MortalSnapshotEngine() if use_engine else None
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, path in enumerate(frames):
        rec: dict[str, Any] = {"path": str(path)}
        try:
            rgb = np.asarray(Image.open(path).convert("RGB"))
            state = builder.read(rgb)
            snapshot = state.snapshot
            rec.update(
                read="ok",
                phase=snapshot.get("phase"),
                actions=list(state.actions),
                hand_count=len(snapshot.get("hand", ())),
                dora_count=len(snapshot.get("dora", ())),
                meld_types={
                    str(seat): [meld.get("type") for meld in groups]
                    for seat, groups in enumerate(snapshot.get("melds", ()))
                },
                riichi=snapshot.get("riichi"),
            )
            if engine is not None:
                try:
                    evaluation = engine.evaluate(snapshot)
                    rec.update(
                        engine="ok",
                        legal_count=evaluation.legal_count,
                        best=evaluation.best.label,
                    )
                except Exception as exc:  # noqa: BLE001 - report every failure
                    rec["engine"] = f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # noqa: BLE001 - report every failure
            rec["read"] = f"{type(exc).__name__}: {exc}"
        rows.append(rec)
        if progress and index % 25 == 0:
            print(
                f"  {index}/{len(frames)} elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )

    read_failures = Counter(
        row["read"] for row in rows if row.get("read") != "ok"
    )
    engine_failures = Counter(
        row["engine"]
        for row in rows
        if row.get("read") == "ok" and row.get("engine") != "ok"
    )
    summary = {
        "corpus": str(corpus),
        "frames": len(frames),
        "readable": sum(row.get("read") == "ok" for row in rows),
        "engine_checked": engine is not None,
        "engine_ok": sum(row.get("engine") == "ok" for row in rows),
        "read_failures": dict(read_failures),
        "engine_failures": dict(engine_failures),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    return {"summary": summary, "frames": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="directory tree containing frames")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("scratch/reference-eval.json"),
        help="JSON report path (default: scratch/reference-eval.json)",
    )
    parser.add_argument(
        "--no-engine",
        action="store_true",
        help="only check SnapshotBuilder; skip Mortal inference",
    )
    args = parser.parse_args(argv)
    corpus = args.corpus.resolve()
    if not corpus.is_dir():
        parser.error(f"not a directory: {corpus}")
    report = evaluate(corpus, use_engine=not args.no_engine)
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
