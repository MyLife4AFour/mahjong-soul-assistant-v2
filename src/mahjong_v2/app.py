"""Desktop window for the local Mahjong Soul assistant."""

from __future__ import annotations

import json
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from PySide6.QtCore import QPoint, QSettings, QSize, Qt, QThread, Signal
from PySide6.QtGui import QFont, QIcon, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from mahjong_v2.capture import CaptureError, capture_game_client
from mahjong_v2.engine import Evaluation, MortalSnapshotEngine
from mahjong_v2.state.offers import reaction_allowed_semantics
from mahjong_v2.state.snapshot import SnapshotBuilder, VisibleState
from mahjong_v2.ui_format import (
    SEAT_NAMES,
    action_text,
    match_text,
    meld_text,
    percent_text,
    relative_scores,
    seat_text,
    tile_asset,
    tile_text,
    wind_text,
)
from mahjong_v2.vision.layout import VisionError

ASSETS = Path(__file__).resolve().parent / "assets"
APP_TITLE = "雀魂助手"
APP_VERSION = "0.1"
TILE_WIDTH = 30
TILE_HEIGHT = 46

APP_QSS = """
QMainWindow, QWidget#Root { background: #0b1320; }
QWidget { color: #e8eef7; font-family: "Microsoft YaHei UI", "Segoe UI"; }
QWidget#ScrollBody { background: transparent; }
QScrollArea { background: transparent; border: none; }
QLabel { background: transparent; }
#HeaderTitle { font-size: 22px; font-weight: 700; color: #eef5ff; letter-spacing: 2px; }
#HeaderSubtitle { font-size: 11px; color: #8da0b8; }
#SectionTitle { font-size: 12px; font-weight: 600; color: #95aac2; }
#Muted { font-size: 11px; color: #8194aa; }
#Hint { font-size: 10px; color: #64788f; }
#HeroAction { font-size: 30px; font-weight: 700; color: #72ecdb; }
#HeroDetail { font-size: 12px; color: #a9bbd0; }
#EmptyTitle { font-size: 21px; font-weight: 700; color: #dce9f8; }
#EmptyDetail { font-size: 12px; color: #8fa4ba; }
QFrame#Card { background: #121e2e; border: 1px solid #22354d; border-radius: 12px; }
QFrame#ScoreCard { background: #0d1927; border: 1px solid #1e3047; border-radius: 8px; }
#ScoreName { font-size: 10px; color: #8da4bc; }
#ScoreValue { font-size: 16px; font-weight: 700; color: #edf5ff; }
#ScoreDealer { font-size: 9px; color: #ffd166; font-weight: 700; }
#HudMain { font-size: 17px; font-weight: 700; color: #e7f2ff; }
#HudSub { font-size: 11px; color: #94a8be; }
#BoardLine { font-size: 11px; color: #b7c8db; }
QPushButton { background: #1b2b40; border: 1px solid #314960; border-radius: 8px; padding: 6px 11px; font-size: 11px; color: #dbe8f6; }
QPushButton:hover { background: #243a53; }
QPushButton:pressed { background: #152334; }
QPushButton:checked { background: #2e4a62; border-color: #4b7395; color: #ffffff; }
QPushButton#PrimaryButton { background: #1fb6a5; border: none; color: #03211e; font-weight: 700; }
QPushButton#PrimaryButton:hover { background: #2bcebb; }
QPushButton:disabled { color: #667b90; background: #172536; }
#StatusPill { border-radius: 11px; padding: 4px 12px; font-size: 11px; font-weight: 700; }
#StatusPill[state="ok"] { background: #113e37; color: #7bf0de; border: 1px solid #1e6b5d; }
#StatusPill[state="waiting"] { background: #332d1d; color: #f2cf72; border: 1px solid #6c5a24; }
#StatusPill[state="loading"] { background: #1a2e46; color: #a7ceff; border: 1px solid #31557a; }
#StatusPill[state="error"] { background: #3b2026; color: #ff9ca9; border: 1px solid #69303a; }
#StatusPill[state="paused"] { background: #243244; color: #a6b9cf; border: 1px solid #40566f; }
QProgressBar { background: #0c1725; border: none; border-radius: 3px; height: 6px; }
QProgressBar::chunk { background: #43c9b9; border-radius: 3px; }
#CandidateLabel { font-size: 12px; color: #c6d6e8; }
#CandidateTop { font-size: 12px; font-weight: 700; color: #ffffff; }
#TileBadge { font-size: 10px; color: #7d93a9; }
"""


def _failure_artifact_dir() -> Path:
    """Directory for screenshots and snapshots captured when analysis fails."""
    if getattr(sys, "frozen", False):
        root = Path(sys.executable).resolve().parent
    else:
        root = Path(__file__).resolve().parents[2]
    directory = root / "logs"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _save_failure_artifact(
    image: np.ndarray | None,
    state: VisibleState | None,
    exc: BaseException,
    *,
    prefix: str,
) -> Path | None:
    """Persist the failing frame and parser state for later offline diagnosis."""
    try:
        directory = _failure_artifact_dir()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        stem = f"{prefix}-{stamp}"
        if image is not None:
            Image.fromarray(image).save(directory / f"{stem}.png")
        payload: dict[str, Any] = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }
        if state is not None:
            payload["actions"] = list(state.actions)
            payload["snapshot"] = state.snapshot
        (directory / f"{stem}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        return directory
    except Exception:
        return None


def _tile_pixmap(code: str) -> QPixmap:
    asset = tile_asset(code)
    path = ASSETS / "ui_tiles" / f"{asset}.png"
    pixmap = QPixmap(str(path))
    if pixmap.isNull():
        return QPixmap()
    return pixmap.scaled(
        TILE_WIDTH, TILE_HEIGHT, Qt.KeepAspectRatio, Qt.SmoothTransformation
    )


def _clear_layout(layout: Any) -> None:
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            widget.deleteLater()
        elif item.layout() is not None:
            _clear_layout(item.layout())


def _tile_label(code: str, width: int = TILE_WIDTH, height: int = TILE_HEIGHT) -> QLabel:
    label = QLabel()
    label.setFixedSize(width, height)
    label.setAlignment(Qt.AlignCenter)
    pixmap = QPixmap(str(ASSETS / "ui_tiles" / f"{tile_asset(code)}.png"))
    if not pixmap.isNull():
        label.setPixmap(
            pixmap.scaled(width, height, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )
    else:
        label.setText(tile_text(code))
        label.setStyleSheet("background:#e9eef5;color:#111;border-radius:4px;font-weight:700;")
    return label


class TileRow(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.tile_layout = QHBoxLayout(self)
        self.tile_layout.setContentsMargins(0, 0, 0, 0)
        self.tile_layout.setSpacing(2)

    def set_tiles(self, codes: list[str], *, draw: str | None = None) -> None:
        _clear_layout(self.tile_layout)
        for code in codes:
            self.tile_layout.addWidget(_tile_label(code))
        if draw is not None:
            spacer = QWidget()
            spacer.setFixedWidth(6)
            self.tile_layout.addWidget(spacer)
            badge = QLabel("摸")
            badge.setObjectName("TileBadge")
            badge.setFixedHeight(TILE_HEIGHT)
            badge.setAlignment(Qt.AlignCenter)
            self.tile_layout.addWidget(badge)
            self.tile_layout.addWidget(_tile_label(draw))
        self.tile_layout.addStretch(1)


@dataclass(frozen=True, slots=True)
class Analysis:
    state: VisibleState
    evaluation: Evaluation
    captured_at: str
    mode: str


class MonitorThread(QThread):
    analysis_ready = Signal(object)
    status_changed = Signal(str, str, str, str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def _status(self, kind: str, pill: str, title: str, detail: str) -> None:
        self.status_changed.emit(kind, pill, title, detail)

    def run(self) -> None:
        self._status("loading", "加载中", "正在加载本地模型…", "首次加载视觉模型和 Mortal 需要几秒。")
        try:
            builder = SnapshotBuilder()
            engine = MortalSnapshotEngine()
        except Exception as exc:  # noqa: BLE001 - report initialization failure
            self._status("error", "加载失败", "本地模型加载失败", str(exc))
            return
        self._status("waiting", "等待对局", "等待雀魂对局…", "正在等待雀魂窗口与对局画面。")
        transient_errors = 0
        error_reported = False
        while not self._stop.is_set():
            capture = None
            state = None
            try:
                capture = capture_game_client()
                state = builder.read(capture.image)
                evaluation = engine.evaluate(
                    state.snapshot,
                    allowed_semantics=reaction_allowed_semantics(
                        str(state.snapshot.get("phase", "")),
                        state.actions,
                    ),
                )
            except CaptureError as exc:
                message = str(exc)
                if "找不到雀魂" in message or "无法从雀魂窗口" in message or "窗口尚未显示" in message:
                    transient_errors = 0
                    error_reported = False
                    self._status(
                        "waiting",
                        "等待对局",
                        "等待雀魂对局…",
                        "未检测到对局画面，请确认雀魂窗口存在且未最小化。",
                    )
                else:
                    transient_errors += 1
                    if transient_errors >= 3 and not error_reported:
                        error_reported = True
                        self._status("error", "读取失败", "读取雀魂画面失败", message)
            except VisionError as exc:
                message = str(exc)
                if "未识别到对局牌桌" in message:
                    transient_errors = 0
                    error_reported = False
                    self._status(
                        "waiting",
                        "等待对局",
                        "等待雀魂对局…",
                        "未检测到对局画面，请确认雀魂窗口存在且未最小化。",
                    )
                elif "未到己方回合" in message:
                    transient_errors = 0
                    error_reported = False
                    self._status(
                        "waiting",
                        "等待中",
                        "等待你的回合…",
                        "自动监控会在出现吃、碰、杠、和牌或立直机会时更新建议。",
                    )
                else:
                    transient_errors += 1
                    if transient_errors >= 3 and not error_reported:
                        error_reported = True
                        saved = _save_failure_artifact(
                            capture.image if capture is not None else None,
                            state,
                            exc,
                            prefix="vision-error",
                        )
                        detail = message
                        if saved is not None:
                            detail += f"；失败画面已保存到 {saved}"
                        self._status("error", "读取失败", "当前牌局无法读取", detail)
            except Exception as exc:  # noqa: BLE001 - keep monitor alive
                transient_errors += 1
                if transient_errors >= 3 and not error_reported:
                    error_reported = True
                    saved = _save_failure_artifact(
                        capture.image if capture is not None else None,
                        state,
                        exc,
                        prefix="analysis-error",
                    )
                    detail = str(exc)
                    if saved is not None:
                        detail += f"；失败画面已保存到 {saved}"
                    self._status("error", "分析失败", "局面分析失败", detail)
            else:
                transient_errors = 0
                error_reported = False
                self.analysis_ready.emit(
                    Analysis(
                        state=state,
                        evaluation=evaluation,
                        captured_at=time.strftime("%H:%M:%S"),
                        mode="live",
                    )
                )
            self._stop.wait(0.15)


class ScreenshotThread(QThread):
    analysis_ready = Signal(object)
    status_changed = Signal(str, str, str, str)
    finished_work = Signal()

    def __init__(self, path: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.path = path

    def run(self) -> None:
        self.status_changed.emit("loading", "分析中", "正在分析截图…", str(self.path))
        image = None
        state = None
        try:
            image = np.asarray(Image.open(self.path).convert("RGB"), dtype=np.uint8)
            builder = SnapshotBuilder()
            state = builder.read(image)
            engine = MortalSnapshotEngine()
            evaluation = engine.evaluate(
                state.snapshot,
                allowed_semantics=reaction_allowed_semantics(
                    str(state.snapshot.get("phase", "")),
                    state.actions,
                ),
            )
        except Exception as exc:  # noqa: BLE001 - show all failures in the UI
            saved = _save_failure_artifact(
                image,
                state,
                exc,
                prefix="screenshot-error",
            )
            detail = str(exc)
            if saved is not None:
                detail += f"；失败画面已保存到 {saved}"
            self.status_changed.emit("error", "分析失败", "截图无法分析", detail)
        else:
            self.analysis_ready.emit(
                Analysis(
                    state=state,
                    evaluation=evaluation,
                    captured_at=time.strftime("%H:%M:%S"),
                    mode="screenshot",
                )
            )
        finally:
            self.finished_work.emit()


class MainWindow(QMainWindow):
    def __init__(self, screenshot: Path | None = None) -> None:
        super().__init__()
        self._screenshot = screenshot
        self._monitor: MonitorThread | None = None
        self._screenshot_thread: ScreenshotThread | None = None
        self._paused = False
        self._last_payload: Analysis | None = None
        self._settings = QSettings("MahjongSoulAssistantV2", "Majan")
        self._tiles: dict[str, QPixmap] = {}

        self.setWindowTitle(APP_TITLE)
        icon_path = ASSETS / "icon.svg"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.setMinimumWidth(540)
        self.setMaximumWidth(600)
        self.resize(560, 900)
        self._build_ui()
        self._restore_window()

        if screenshot is not None:
            self._start_screenshot(screenshot)
        else:
            self.start_monitor()

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("Root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(16, 14, 16, 10)
        outer.setSpacing(10)

        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title_box.setSpacing(0)
        title = QLabel(APP_TITLE)
        title.setObjectName("HeaderTitle")
        subtitle = QLabel("本地视觉 · 完整牌局 · Mortal 强 AI")
        subtitle.setObjectName("HeaderSubtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch(1)

        self.status_pill = QLabel("启动中")
        self.status_pill.setObjectName("StatusPill")
        self.status_pill.setProperty("state", "loading")
        self.status_pill.setAlignment(Qt.AlignCenter)
        header.addWidget(self.status_pill)
        outer.addLayout(header)

        controls = QHBoxLayout()
        controls.setSpacing(8)
        self.top_btn = QPushButton("置顶")
        self.top_btn.setCheckable(True)
        self.top_btn.setChecked(bool(self._settings.value("topmost", True, type=bool)))
        self.pause_btn = QPushButton("暂停监控")
        self.pause_btn.setObjectName("PrimaryButton")
        self.pause_btn.setToolTip("暂停或重新开始自动读取当前牌局")
        self.top_btn.setToolTip("保持窗口在其他窗口之上")
        self.opacity_slider = QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(55, 100)
        self.opacity_slider.setFixedWidth(84)
        self.opacity_slider.setToolTip("窗口透明度（可按住左右键微调）")
        self.opacity_label = QLabel("")
        self.opacity_label.setObjectName("Hint")
        opacity = int(self._settings.value("opacity", 100, type=int))
        opacity = max(55, min(100, opacity))
        self.opacity_slider.setValue(opacity)
        self._set_opacity(opacity)
        self.opacity_slider.valueChanged.connect(self._set_opacity)
        controls.addWidget(self.pause_btn)
        controls.addWidget(self.top_btn)
        controls.addWidget(QLabel("透明"))
        controls.addWidget(self.opacity_slider)
        controls.addWidget(self.opacity_label)
        controls.addStretch(1)
        self.clock_label = QLabel("")
        self.clock_label.setObjectName("Hint")
        controls.addWidget(self.clock_label)
        outer.addLayout(controls)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        body.setObjectName("ScrollBody")
        self.body_layout = QVBoxLayout(body)
        self.body_layout.setContentsMargins(0, 0, 6, 0)
        self.body_layout.setSpacing(10)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        self.empty_card = QFrame()
        self.empty_card.setObjectName("Card")
        empty_layout = QVBoxLayout(self.empty_card)
        empty_layout.setContentsMargins(22, 28, 22, 28)
        empty_layout.setSpacing(10)
        self.empty_title = QLabel("等待雀魂对局…")
        self.empty_title.setObjectName("EmptyTitle")
        self.empty_title.setAlignment(Qt.AlignCenter)
        self.empty_detail = QLabel("请打开雀魂并进入牌桌；识别到轮到自己或鸣牌机会时会自动更新。")
        self.empty_detail.setObjectName("EmptyDetail")
        self.empty_detail.setAlignment(Qt.AlignCenter)
        self.empty_detail.setWordWrap(True)
        empty_layout.addWidget(self.empty_title)
        empty_layout.addWidget(self.empty_detail)
        self.body_layout.addWidget(self.empty_card)

        self.content = QWidget()
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(10)
        self.body_layout.addWidget(self.content)
        self.body_layout.addStretch(1)

        self.hero_card = QFrame()
        self.hero_card.setObjectName("Card")
        hero_layout = QVBoxLayout(self.hero_card)
        hero_layout.setContentsMargins(16, 12, 16, 14)
        hero_layout.setSpacing(4)
        hero_head = QHBoxLayout()
        hero_title = QLabel("下一步建议")
        hero_title.setObjectName("SectionTitle")
        self.hero_phase = QLabel("")
        self.hero_phase.setObjectName("Muted")
        hero_head.addWidget(hero_title)
        hero_head.addStretch(1)
        hero_head.addWidget(self.hero_phase)
        hero_layout.addLayout(hero_head)
        self.hero_action = QLabel("—")
        self.hero_action.setObjectName("HeroAction")
        self.hero_action.setWordWrap(True)
        self.hero_detail = QLabel("")
        self.hero_detail.setObjectName("HeroDetail")
        self.hero_detail.setWordWrap(True)
        hero_layout.addWidget(self.hero_action)
        hero_layout.addWidget(self.hero_detail)
        self.content_layout.addWidget(self.hero_card)

        self.hud_card = QFrame()
        self.hud_card.setObjectName("Card")
        hud_layout = QVBoxLayout(self.hud_card)
        hud_layout.setContentsMargins(16, 12, 16, 14)
        hud_layout.setSpacing(8)
        hud_head = QHBoxLayout()
        section = QLabel("当前牌局")
        section.setObjectName("SectionTitle")
        self.read_time = QLabel("")
        self.read_time.setObjectName("Muted")
        hud_head.addWidget(section)
        hud_head.addStretch(1)
        hud_head.addWidget(self.read_time)
        hud_layout.addLayout(hud_head)
        self.hud_main = QLabel("")
        self.hud_main.setObjectName("HudMain")
        self.hud_sub = QLabel("")
        self.hud_sub.setObjectName("HudSub")
        self.hud_sub.setWordWrap(True)
        hud_layout.addWidget(self.hud_main)
        hud_layout.addWidget(self.hud_sub)
        scores_layout = QHBoxLayout()
        scores_layout.setSpacing(6)
        self.score_cards: list[tuple[QLabel, QLabel, QLabel]] = []
        for _ in range(4):
            card = QFrame()
            card.setObjectName("ScoreCard")
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(8, 6, 8, 6)
            card_layout.setSpacing(1)
            name = QLabel("")
            name.setObjectName("ScoreName")
            value = QLabel("")
            value.setObjectName("ScoreValue")
            dealer = QLabel("")
            dealer.setObjectName("ScoreDealer")
            card_layout.addWidget(name)
            card_layout.addWidget(value)
            card_layout.addWidget(dealer)
            scores_layout.addWidget(card, 1)
            self.score_cards.append((name, value, dealer))
        hud_layout.addLayout(scores_layout)
        dora_row = QHBoxLayout()
        dora_row.setSpacing(6)
        dora_label = QLabel("宝牌指示")
        dora_label.setObjectName("Muted")
        dora_row.addWidget(dora_label)
        self.dora_row = TileRow()
        dora_row.addWidget(self.dora_row, 1)
        hud_layout.addLayout(dora_row)
        self.content_layout.addWidget(self.hud_card)

        self.hand_card = QFrame()
        self.hand_card.setObjectName("Card")
        hand_layout = QVBoxLayout(self.hand_card)
        hand_layout.setContentsMargins(16, 12, 16, 14)
        hand_layout.setSpacing(8)
        hand_head = QHBoxLayout()
        hand_title = QLabel("手牌")
        hand_title.setObjectName("SectionTitle")
        self.hand_count = QLabel("")
        self.hand_count.setObjectName("Muted")
        hand_head.addWidget(hand_title)
        hand_head.addStretch(1)
        hand_head.addWidget(self.hand_count)
        hand_layout.addLayout(hand_head)
        self.hand_row = TileRow()
        hand_layout.addWidget(self.hand_row)
        self.meld_title = QLabel("副露")
        self.meld_title.setObjectName("SectionTitle")
        hand_layout.addWidget(self.meld_title)
        self.meld_rows = QVBoxLayout()
        self.meld_rows.setSpacing(4)
        hand_layout.addLayout(self.meld_rows)
        self.content_layout.addWidget(self.hand_card)

        self.board_card = QFrame()
        self.board_card.setObjectName("Card")
        board_layout = QVBoxLayout(self.board_card)
        board_layout.setContentsMargins(16, 12, 16, 14)
        board_layout.setSpacing(4)
        board_title = QLabel("牌河与场况")
        board_title.setObjectName("SectionTitle")
        board_layout.addWidget(board_title)
        self.board_lines: list[QLabel] = []
        for _ in range(4):
            line = QLabel("")
            line.setObjectName("BoardLine")
            line.setWordWrap(True)
            line.setTextInteractionFlags(Qt.TextSelectableByMouse)
            board_layout.addWidget(line)
            self.board_lines.append(line)
        self.content_layout.addWidget(self.board_card)

        self.candidate_card = QFrame()
        self.candidate_card.setObjectName("Card")
        candidate_layout = QVBoxLayout(self.candidate_card)
        candidate_layout.setContentsMargins(16, 12, 16, 14)
        candidate_layout.setSpacing(7)
        candidate_head = QHBoxLayout()
        candidate_title = QLabel("候选操作 · Top 5")
        candidate_title.setObjectName("SectionTitle")
        self.engine_label = QLabel("")
        self.engine_label.setObjectName("Muted")
        candidate_head.addWidget(candidate_title)
        candidate_head.addStretch(1)
        candidate_head.addWidget(self.engine_label)
        candidate_layout.addLayout(candidate_head)
        self.candidate_rows = QVBoxLayout()
        self.candidate_rows.setSpacing(6)
        candidate_layout.addLayout(self.candidate_rows)
        self.content_layout.addWidget(self.candidate_card)

        footer = QLabel("只给建议，不会自动点击出牌；识别有误时请以游戏画面为准。")
        footer.setObjectName("Hint")
        footer.setAlignment(Qt.AlignCenter)
        outer.addWidget(footer)

        self.pause_btn.clicked.connect(self._toggle_monitor)
        self.top_btn.toggled.connect(self._toggle_topmost)
        self._refresh_status_pill("loading", "启动中")
        self._set_content_visible(False)

    def _refresh_status_pill(self, kind: str, text: str) -> None:
        self.status_pill.setText(text)
        self.status_pill.setProperty("state", kind)
        style = self.status_pill.style()
        style.unpolish(self.status_pill)
        style.polish(self.status_pill)
        self.status_pill.update()

    def _set_content_visible(self, visible: bool) -> None:
        self.content.setVisible(visible)
        self.empty_card.setVisible(not visible)

    def _set_status(self, kind: str, pill: str, title: str, detail: str) -> None:
        if self._paused and kind in {"waiting", "loading", "error"}:
            return
        self._refresh_status_pill(kind, pill)
        self.empty_title.setText(title)
        self.empty_detail.setText(detail)
        self._set_content_visible(False)
        self.clock_label.setText("")

    def _on_analysis(self, payload: Analysis) -> None:
        if self._paused:
            return
        self._last_payload = payload
        self._refresh_status_pill("ok", "单帧分析" if payload.mode == "screenshot" else "监控中")
        self.clock_label.setText(f"更新 {payload.captured_at}")
        self._set_content_visible(True)
        self._update_hero(payload)
        self._update_hud(payload)
        self._update_hand(payload)
        self._update_board(payload)
        self._update_candidates(payload)

    def _update_hero(self, payload: Analysis) -> None:
        state = payload.state
        snapshot = state.snapshot
        best = payload.evaluation.best
        phase = str(snapshot.get("phase"))
        self.hero_action.setText(action_text(best.label))
        self.hero_phase.setText(
            {"draw": "摸牌决策", "reaction": "鸣牌响应", "call_discard": "鸣牌后出牌"}.get(phase, phase)
        )
        timer = state.hud.action_seconds
        if timer is not None:
            self.hero_phase.setText(f"{self.hero_phase.text()} · 剩余 {timer} 秒")
        target = snapshot.get("target")
        source = seat_text(target) if isinstance(target, int) else None
        if phase == "reaction":
            if best.semantic == "pass":
                detail = "不鸣牌，保持当前手牌"
            elif best.semantic in {"chi", "pon", "daiminkan"}:
                detail = f"来自{source}的鸣牌建议" if source else "鸣牌建议"
            elif best.semantic == "ron":
                detail = f"荣和机会 · 来自{source}" if source else "荣和机会"
            else:
                detail = "当前为鸣牌响应"
        elif phase == "call_discard":
            detail = "刚完成鸣牌，选择要打出的牌"
        elif best.semantic == "riichi" and best.follow_up is not None:
            detail = f"立直后推荐：{action_text(best.follow_up.label)}"
        else:
            detail = {
                "ankan": "轮到我方行动，可以暗杠",
                "kakan": "轮到我方行动，可以加杠",
                "tsumo": "轮到我方行动，可以自摸和牌",
            }.get(best.semantic, "轮到我方行动，选择要打出的牌")
        provider = payload.evaluation.provider.replace("ExecutionProvider", "")
        self.hero_detail.setText(f"{detail} · Mortal v3 · {provider}")

    def _update_hud(self, payload: Analysis) -> None:
        hud = payload.state.hud
        self.read_time.setText(f"已读取 {payload.captured_at}")
        self.hud_main.setText(
            f"{wind_text(hud.round_wind)} {hud.kyoku} 局   ·   余 {hud.remaining} 张"
        )
        self.hud_sub.setText(
            f"{match_text(hud.match_type)}   ·   本场 {hud.honba}   ·   供托 {hud.kyotaku}"
        )
        dealer = hud.dealer_offset
        for index, (name_label, value_label, dealer_label) in enumerate(self.score_cards):
            name_label.setText(seat_text(index))
            value = hud.scores[index] if index < len(hud.scores) else 0
            value_label.setText(f"{value:,}" if isinstance(value, int) else str(value))
            dealer_label.setText("庄家" if dealer == index else "")
        dora_codes = [tile.code for tile in payload.state.dora]
        from mahjong_v2.engine.mortal import mjai_tile

        self.dora_row.set_tiles([mjai_tile(code) for code in dora_codes])

    def _update_hand(self, payload: Analysis) -> None:
        snapshot = payload.state.snapshot
        hand = [str(code) for code in snapshot.get("hand", [])]
        draw = snapshot.get("draw")
        self.hand_count.setText(
            f"暗手 {len(hand)} 张" + (f" + 摸牌 {len([draw]) if draw else 0}" if draw else "")
        )
        self.hand_row.set_tiles(hand, draw=str(draw) if draw else None)

        _clear_layout(self.meld_rows)
        # state.melds preserves detected tile codes and grouping
        for group in payload.state.melds:
            codes = [tile.code for tile in group]
            from mahjong_v2.engine.mortal import mjai_tile

            row = TileRow()
            row.set_tiles([mjai_tile(code) for code in codes])
            self.meld_rows.addWidget(row)
        has_melds = bool(payload.state.melds)
        self.meld_title.setVisible(has_melds)
        for row_index in range(self.meld_rows.count()):
            widget = self.meld_rows.itemAt(row_index).widget()
            if widget is not None:
                widget.setVisible(has_melds)

    def _update_board(self, payload: Analysis) -> None:
        snapshot = payload.state.snapshot
        riichi = list(snapshot.get("riichi", [False, False, False, False]))
        melds = snapshot.get("melds", [[], [], [], []])
        rivers = snapshot.get("rivers", [[], [], [], []])
        for seat in range(4):
            river_codes = [str(item.get("tile", "")) for item in rivers[seat]]
            parts: list[str] = []
            if riichi[seat]:
                parts.append("立直")
            parts.extend(tile_text(code) for code in river_codes)
            river = " ".join(parts) if parts else "—"
            meld_parts = [meld_text(event) for event in melds[seat]]
            suffix = f"   副露：{' / '.join(meld_parts)}" if meld_parts else ""
            prefix = f"{seat_text(seat)}  "
            if snapshot.get("phase") == "reaction" and snapshot.get("target") == seat:
                prefix = f"{seat_text(seat)}（目标）  "
            self.board_lines[seat].setText(f"{prefix}{river}{suffix}")

    def _update_candidates(self, payload: Analysis) -> None:
        _clear_layout(self.candidate_rows)
        evaluation = payload.evaluation
        candidates = list(evaluation.candidates[:5])
        weights = relative_scores([candidate.q for candidate in evaluation.candidates])[: len(candidates)]
        provider = evaluation.provider.replace("ExecutionProvider", "")
        self.engine_label.setText(f"Mortal v3 · {provider} · 合法动作 {evaluation.legal_count}")
        for index, (candidate, weight) in enumerate(zip(candidates, weights)):
            row = QHBoxLayout()
            row.setSpacing(8)
            rank = QLabel(str(index + 1))
            rank.setObjectName("TileBadge")
            name = QLabel(action_text(candidate.label))
            name.setObjectName("CandidateTop" if index == 0 else "CandidateLabel")
            pct = QLabel(percent_text(weight))
            pct.setObjectName("CandidateLabel")
            pct.setFixedWidth(48)
            bar = QProgressBar()
            bar.setRange(0, 1000)
            bar.setValue(max(0, min(1000, int(weight * 1000))))
            bar.setFixedHeight(6)
            bar.setTextVisible(False)
            bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            row.addWidget(rank)
            row.addWidget(name)
            row.addWidget(bar, 1)
            row.addWidget(pct)
            container = QWidget()
            container.setLayout(row)
            self.candidate_rows.addWidget(container)

    def _restore_window(self) -> None:
        geometry = self._settings.value("geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)
        else:
            screen = QApplication.primaryScreen().availableGeometry()
            self.move(QPoint(screen.right() - self.width() - 24, screen.top() + 24))
        topmost = bool(self._settings.value("topmost", True, type=bool))
        self.top_btn.blockSignals(True)
        self.top_btn.setChecked(topmost)
        self.top_btn.blockSignals(False)
        if topmost:
            self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
            self.show()

    def _set_opacity(self, value: int) -> None:
        opacity = max(55, min(100, int(value)))
        self.setWindowOpacity(opacity / 100.0)
        self.opacity_label.setText(f"{opacity}%")
        self._settings.setValue("opacity", opacity)

    def _toggle_topmost(self, checked: bool) -> None:
        self._settings.setValue("topmost", checked)
        self.setWindowFlag(Qt.WindowStaysOnTopHint, checked)
        self.show()

    def start_monitor(self) -> None:
        if self._monitor is not None and self._monitor.isRunning():
            return
        self._paused = False
        self._monitor = MonitorThread(self)
        self._monitor.analysis_ready.connect(self._on_analysis)
        self._monitor.status_changed.connect(self._set_status)
        self._monitor.finished.connect(self._on_monitor_finished)
        self._monitor.start()
        self.pause_btn.setText("暂停监控")
        self.pause_btn.setEnabled(True)
        self._set_status("loading", "加载中", "正在加载本地模型…", "首次加载视觉模型和 Mortal 需要几秒。")

    def _start_screenshot(self, path: Path) -> None:
        self.pause_btn.setText("分析中…")
        self.pause_btn.setEnabled(False)
        self._screenshot_thread = ScreenshotThread(path, self)
        self._screenshot_thread.analysis_ready.connect(self._on_analysis)
        self._screenshot_thread.status_changed.connect(self._set_status)
        self._screenshot_thread.finished_work.connect(self._on_screenshot_finished)
        self._screenshot_thread.start()

    def _on_screenshot_finished(self) -> None:
        self.pause_btn.setEnabled(True)
        self.pause_btn.setText("开始监控")

    def _on_monitor_finished(self) -> None:
        if self._paused:
            self._monitor = None

    def _toggle_monitor(self) -> None:
        if self._monitor is not None and self._monitor.isRunning():
            self._paused = True
            self.pause_btn.setEnabled(False)
            self._monitor.stop()
            self._monitor.wait(4000)
            self._monitor = None
            self.pause_btn.setText("开始监控")
            self.pause_btn.setEnabled(True)
            self._refresh_status_pill("paused", "已暂停")
            self.empty_title.setText("监控已暂停")
            self.empty_detail.setText("点击“开始监控”继续自动读取牌局。")
            self._set_content_visible(False)
        else:
            self.start_monitor()

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt API name
        self._settings.setValue("geometry", self.saveGeometry())
        if self._screenshot_thread is not None and self._screenshot_thread.isRunning():
            self._screenshot_thread.wait(3000)
        if self._monitor is not None and self._monitor.isRunning():
            self._monitor.stop()
            self._monitor.wait(4000)
        super().closeEvent(event)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="mahjong-v2-ui")
    parser.add_argument("--screenshot", help="analyze a single screenshot instead of live capture")
    args = parser.parse_args(argv)
    app = QApplication(sys.argv[:1])
    app.setApplicationName("雀魂助手")
    app.setApplicationDisplayName("雀魂助手")
    app.setOrganizationName("MahjongSoulAssistantV2")
    app.setStyle("Fusion")
    app.setFont(QFont("Microsoft YaHei UI", 10))
    app.setStyleSheet(APP_QSS)
    window = MainWindow(Path(args.screenshot) if args.screenshot else None)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
