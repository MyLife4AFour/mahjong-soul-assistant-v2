# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the standalone Mahjong Soul Assistant v2."""

from pathlib import Path

from PyInstaller.utils.hooks import collect_all


ROOT = Path(SPECPATH).resolve()
VENV = ROOT / ".venv"
SITE = VENV / "Lib" / "site-packages"

datas = [
    (str(ROOT / "third_party"), "third_party"),
    # onnxruntime-gpu does not bundle CUDA/cuDNN.  The nvidia-* wheels live in
    # the virtual environment; keep their directory layout because
    # mahjong_v2.runtime adds <nvidia>/<component>/bin to the DLL search path.
    (str(SITE / "nvidia"), "nvidia"),
]
binaries = []
hiddenimports = []

for package in (
    "onnxruntime",
    "rapidocr_onnxruntime",
    "windows_capture",
    "win32",
    "win32api",
    "win32con",
    "win32gui",
    "win32process",
    "win32ui",
):
    try:
        package_datas, package_binaries, package_hidden = collect_all(package)
    except Exception:
        # Some package names (especially win32*) are not importable packages.
        continue
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hidden


a = Analysis(
    [str(ROOT / "packaging_entry.py")],
    pathex=[str(ROOT / "src")],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebEngineQuick",
        "PySide6.QtWebChannel",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtQuick3D",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "PySide6.QtSpatialAudio",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "PySide6.Qt3DInput",
        "PySide6.Qt3DLogic",
        "PySide6.Qt3DExtras",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
        "PySide6.QtDesigner",
        "PySide6.QtHelp",
        "PySide6.QtTest",
        "PySide6.QtSql",
        "PySide6.QtOpenGL",
        "PySide6.QtOpenGLWidgets",
        "tkinter",
        "matplotlib",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="MahjongSoulAssistantV2",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="MahjongSoulAssistantV2",
)
