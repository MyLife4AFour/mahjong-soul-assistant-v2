"""PyInstaller entry point for the standalone Mahjong Soul Assistant v2."""

from __future__ import annotations

from mahjong_v2.app import main


if __name__ == "__main__":
    raise SystemExit(main())
