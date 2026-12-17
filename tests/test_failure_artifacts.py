from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np

from mahjong_v2 import app


def test_failure_artifacts_keep_frame_and_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "_failure_artifact_dir", lambda: tmp_path)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    state = SimpleNamespace(
        snapshot={"phase": "draw", "hand": ["1m"], "actions": []},
        actions=("reach",),
    )

    folder = app._save_failure_artifact(
        image,
        state,
        RuntimeError("physical tile conflict"),
        prefix="analysis-error",
    )

    assert folder == tmp_path
    frame = next(tmp_path.glob("analysis-error-*.png"))
    report = json.loads(next(tmp_path.glob("analysis-error-*.json")).read_text(encoding="utf-8"))
    assert "physical tile conflict" in report["error"]
    assert report["actions"] == ["reach"]
    assert report["snapshot"]["phase"] == "draw"
    assert frame.stat().st_size > 0
