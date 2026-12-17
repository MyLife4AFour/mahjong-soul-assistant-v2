from __future__ import annotations

from types import SimpleNamespace

import pytest

from mahjong_v2 import app as app_module
from mahjong_v2.vision.layout import VisionError


def _run_monitor(monkeypatch: pytest.MonkeyPatch, failures: list[str]):
    """Run MonitorThread synchronously against a scripted builder.

    Each entry in ``failures`` is raised as a VisionError for one read.  An
    empty string means the read succeeds and stops the monitor.
    """

    statuses: list[tuple[str, str, str, str]] = []
    analyses: list[object] = []

    class FakeState:
        snapshot: dict[str, object] = {}
        actions: tuple[str, ...] = ()

    class FakeBuilder:
        def __init__(self) -> None:
            pass

        def read(self, image: object) -> FakeState:
            if failures:
                message = failures.pop(0)
                if message:
                    if message == "STOP":
                        thread.stop()
                        raise VisionError("手牌张数异常")
                    raise VisionError(message)
            thread.stop()
            return FakeState()

    class FakeEngine:
        def __init__(self) -> None:
            pass

        def evaluate(
            self,
            snapshot: object,
            *,
            allowed_semantics: object = None,
        ) -> object:
            return object()

    monkeypatch.setattr(app_module, "SnapshotBuilder", FakeBuilder)
    monkeypatch.setattr(app_module, "MortalSnapshotEngine", FakeEngine)
    monkeypatch.setattr(
        app_module,
        "capture_game_client",
        lambda: SimpleNamespace(image=object()),
    )

    thread = app_module.MonitorThread()
    thread.status_changed.connect(lambda *args: statuses.append(args))
    thread.analysis_ready.connect(lambda payload: analyses.append(payload))
    thread.run()
    return statuses, analyses


def test_monitor_debounces_short_lived_vision_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statuses, analyses = _run_monitor(
        monkeypatch,
        [
            "手牌张数异常: 暗手 6 张（应有 10 张）",
            "手牌张数异常: 暗手 6 张（应有 10 张）",
            "",
        ],
    )
    assert [status[0] for status in statuses if status[0] == "error"] == []
    assert analyses


def test_monitor_reports_persistent_vision_error_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statuses, analyses = _run_monitor(
        monkeypatch,
        [
            "手牌张数异常: 暗手 6 张（应有 10 张）",
            "手牌张数异常: 暗手 6 张（应有 10 张）",
            "手牌张数异常: 暗手 6 张（应有 10 张）",
            "STOP",
        ],
    )
    errors = [status for status in statuses if status[0] == "error"]
    assert len(errors) == 1
    assert errors[0][2] == "当前牌局无法读取"
    assert not analyses


def test_monitor_treats_missing_table_as_waiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    statuses, analyses = _run_monitor(monkeypatch, ["未识别到对局牌桌"])
    assert [status[0] for status in statuses if status[0] == "error"] == []
    assert any(
        status[0] == "waiting" and "等待" in status[2]
        for status in statuses
    )
    assert analyses
