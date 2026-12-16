"""Runtime helpers shared by the local ONNX components."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_DLL_HANDLE_REFS: list[object] = []


def prepare_nvidia_dll_paths() -> list[Path]:
    """Expose pip-installed CUDA DLLs to ONNX Runtime on Windows.

    ``onnxruntime-gpu`` only sees CUDA when the NVIDIA runtime DLL
    directories are on the DLL search path. The pip ``nvidia-*`` wheels
    install those directories inside the active environment, so add them
    before creating the InferenceSession.
    """

    if os.name != "nt":
        return []
    nvidia_root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not nvidia_root.is_dir():
        return []
    bins = sorted(path for path in nvidia_root.glob("*/bin") if path.is_dir())
    if not bins:
        return []

    current = os.environ.get("PATH", "")
    current_parts = current.split(os.pathsep) if current else []
    missing = [str(path) for path in bins if str(path) not in current_parts]
    if missing:
        os.environ["PATH"] = os.pathsep.join(missing + ([current] if current else []))
    for path in bins:
        try:
            _DLL_HANDLE_REFS.append(os.add_dll_directory(str(path)))
        except (AttributeError, OSError):
            pass
    return bins
