"""Capture the Mahjong Soul client window from the Windows desktop."""

from __future__ import annotations

import ctypes
import threading
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from PIL import Image

GAME_WINDOW_TITLES = ("雀魂麻將", "雀魂麻将", "Mahjong Soul")


class CaptureError(RuntimeError):
    """No usable game frame could be obtained."""


@dataclass(frozen=True, slots=True)
class Capture:
    image: np.ndarray
    hwnd: int
    title: str
    method: str


def find_game_window() -> tuple[int, str]:
    import win32gui

    for title in GAME_WINDOW_TITLES:
        hwnd = win32gui.FindWindow(None, title)
        if hwnd:
            return hwnd, title

    matches: list[tuple[int, str]] = []

    def callback(hwnd: int, _extra: object) -> bool:
        if not win32gui.IsWindowVisible(hwnd):
            return True
        title = win32gui.GetWindowText(hwnd)
        if not title or "DeepSeek" in title or "雀魂助手" in title:
            return True
        if any(token in title for token in ("雀魂", "Mahjong")):
            matches.append((hwnd, title))
        return True

    win32gui.EnumWindows(callback, None)
    if not matches:
        raise CaptureError("找不到雀魂游戏窗口；请先打开游戏并进入牌桌")
    return matches[0]


def _is_blank(rgb: np.ndarray) -> bool:
    if rgb.size == 0:
        return True
    return int(rgb.max()) - int(rgb.min()) < 10


def _crop_wgc_to_client(hwnd: int, image: Image.Image) -> Image.Image:
    import win32gui

    client_width, client_height = win32gui.GetClientRect(hwnd)[2:4]
    window_left, window_top, window_right, window_bottom = win32gui.GetWindowRect(hwnd)
    if client_width <= 0 or client_height <= 0:
        raise CaptureError("雀魂窗口尚未显示或已被最小化")

    frame_width, frame_height = image.size
    # A maximized window can arrive as a client-only frame: WGC has already
    # removed the non-client title bar, so the frame is exactly the client.
    if frame_width == client_width and frame_height == client_height:
        return image
    window_width = window_right - window_left
    # WGC keeps the title bar but omits the DWM resize borders on the sides.
    horizontal_frame_inset = max(0, (window_width - frame_width) // 2)
    client_origin = win32gui.ClientToScreen(hwnd, (0, 0))
    left = (client_origin[0] - window_left) - horizontal_frame_inset
    top = client_origin[1] - window_top
    right = left + client_width
    bottom = top + client_height
    if left < 0 or top < 0 or right > frame_width or bottom > frame_height:
        raise CaptureError(
            f"Graphics Capture 帧尺寸异常：frame={frame_width}x{frame_height}, "
            f"client={client_width}x{client_height}, crop=({left},{top},{right},{bottom})"
        )
    return image.crop((left, top, right, bottom))


def _capture_wgc(hwnd: int, timeout: float = 5.0) -> np.ndarray:
    try:
        from windows_capture import WindowsCapture
    except ImportError as exc:
        raise CaptureError("自动截图需要 windows-capture 包") from exc

    result: dict[str, Any] = {}
    done = threading.Event()
    capture = WindowsCapture(
        cursor_capture=False,
        draw_border=False,
        window_hwnd=hwnd,
    )

    @capture.event
    def on_frame_arrived(frame: object, control: object) -> None:
        if done.is_set():
            return
        try:
            bgr = frame.convert_to_bgr().frame_buffer
            result["rgb"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).copy()
        except Exception as exc:  # pragma: no cover - depends on WGC frame
            result["error"] = exc
        finally:
            done.set()
            control.stop()

    @capture.event
    def on_closed() -> None:
        if not done.is_set():
            result["closed"] = True
            done.set()

    try:
        control = capture.start_free_threaded()
    except Exception as exc:
        raise CaptureError(f"Windows Graphics Capture 启动失败：{exc}") from exc
    done.wait(timeout)
    if not done.is_set():
        try:
            control.stop()
        finally:
            pass
    try:
        control.wait()
    except Exception as exc:  # pragma: no cover - depends on WGC control
        raise CaptureError(f"Windows Graphics Capture 失败：{exc}") from exc
    if "error" in result:
        raise CaptureError(f"Windows Graphics Capture 失败：{result['error']}") from result["error"]
    raw = result.get("rgb")
    if raw is None:
        raise CaptureError("无法从雀魂窗口取得画面；请确认游戏未最小化")
    return np.asarray(_crop_wgc_to_client(hwnd, Image.fromarray(raw, "RGB")), dtype=np.uint8)


def _capture_printwindow(hwnd: int, flags: int) -> np.ndarray:
    import win32gui
    import win32ui

    window_left, window_top, window_right, window_bottom = win32gui.GetWindowRect(hwnd)
    window_width = window_right - window_left
    window_height = window_bottom - window_top
    client_width, client_height = win32gui.GetClientRect(hwnd)[2:4]
    if window_width <= 0 or window_height <= 0 or client_width <= 0 or client_height <= 0:
        raise CaptureError("雀魂窗口尚未显示或已被最小化")

    hwnd_dc = win32gui.GetWindowDC(hwnd)
    memory_dc = win32ui.CreateDCFromHandle(hwnd_dc)
    capture_dc = memory_dc.CreateCompatibleDC()
    bitmap = win32ui.CreateBitmap()
    try:
        bitmap.CreateCompatibleBitmap(memory_dc, window_width, window_height)
        capture_dc.SelectObject(bitmap)
        ok = ctypes.windll.user32.PrintWindow(hwnd, capture_dc.GetSafeHdc(), flags)
        if not ok:
            raise CaptureError("PrintWindow 无法读取雀魂窗口")
        bits = bitmap.GetBitmapBits(True)
        rgb = np.frombuffer(bits, dtype=np.uint8).reshape(window_height, window_width, 4)[:, :, :3]
        rgb = rgb[:, :, ::-1].copy()
    finally:
        try:
            win32gui.DeleteObject(bitmap.GetHandle())
        finally:
            capture_dc.DeleteDC()
            memory_dc.DeleteDC()
            win32gui.ReleaseDC(hwnd, hwnd_dc)

    client_origin = win32gui.ClientToScreen(hwnd, (0, 0))
    offset_x = client_origin[0] - window_left
    offset_y = client_origin[1] - window_top
    if flags == 3:
        return rgb[:client_height, :client_width].copy()
    return rgb[offset_y : offset_y + client_height, offset_x : offset_x + client_width].copy()


def capture_game_client() -> Capture:
    """Return a client-only RGB frame, preferring Windows Graphics Capture."""

    hwnd, title = find_game_window()
    errors: list[str] = []
    try:
        image = _capture_wgc(hwnd)
        if not _is_blank(image):
            return Capture(image=image, hwnd=hwnd, title=title, method="wgc")
        errors.append("Graphics Capture 返回空白画面")
    except CaptureError as exc:
        errors.append(str(exc))
    for flags in (3, 2):
        try:
            image = _capture_printwindow(hwnd, flags)
            if not _is_blank(image):
                return Capture(image=image, hwnd=hwnd, title=title, method=f"printwindow-{flags}")
        except CaptureError as exc:
            errors.append(str(exc))
    raise CaptureError("无法从雀魂窗口取得画面；请确认游戏未最小化。" + (" | ".join(errors)))
