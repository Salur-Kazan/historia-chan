"""Centralized read-only bundle paths and writable user-data paths.

When running from a source checkout (``python main.py``), both ``bundle_dir()``
and ``data_dir()`` resolve to the repository root so existing development
workflows keep working unchanged.

When running from a frozen standalone bundle (PyInstaller ``--onedir`` /
Linux AppImage / Windows installed ``.exe``), the bundle directory may be
read-only (e.g. a mounted AppImage or ``C:\\Program Files``). In that mode:

* ``bundle_dir()`` points to ``sys._MEIPASS`` (read-only bundled assets,
  ``avatar/``, ``ui/viewer.html``, etc.).
* ``data_dir()`` points to a standard per-user writable directory:
  - Linux: ``$XDG_DATA_HOME/Historia-chan`` (default ``~/.local/share/Historia-chan``)
  - Windows: ``%APPDATA%\\Historia-chan``
  - macOS: ``~/Library/Application Support/Historia-chan``

Set the ``HISTORIA_DATA_DIR`` environment variable to override ``data_dir()``
in either mode.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "Historia-chan"


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller standalone bundle."""
    return bool(getattr(sys, "frozen", False)) and hasattr(sys, "_MEIPASS")


def bundle_dir() -> Path:
    """Root directory containing read-only bundled application files."""
    if is_frozen():
        return Path(sys._MEIPASS).resolve()  # type: ignore[attr-defined]
    return Path(__file__).resolve().parent


def data_dir() -> Path:
    """Root directory for writable user configuration, memory, and state."""
    override = os.environ.get("HISTORIA_DATA_DIR", "").strip()
    if override:
        return Path(os.path.expandvars(os.path.expanduser(override))).resolve()

    if not is_frozen():
        return Path(__file__).resolve().parent

    if sys.platform == "win32":
        base = os.environ.get("APPDATA", "").strip()
        root = Path(base) if base else (Path.home() / "AppData" / "Roaming")
        return root / APP_NAME

    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME

    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    root = Path(xdg) if xdg else (Path.home() / ".local" / "share")
    return root / APP_NAME


def config_dir() -> Path:
    """Writable directory for ``system_options.json``, reminders, etc."""
    return data_dir() / "config"


def memory_dir() -> Path:
    """Writable directory for LanceDB memory databases."""
    return data_dir() / "memory"


def assets_dir() -> Path:
    """Read-only bundled ``assets/`` directory (VRM models, VRMA, icons)."""
    return bundle_dir() / "assets"


def avatar_dir() -> Path:
    """Read-only bundled ``avatar/`` directory (character prompts)."""
    return bundle_dir() / "avatar"
