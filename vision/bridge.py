"""
Qt bridge for the global input watcher.

``tools/input_read.py`` is plain Python (no Qt) so it can also run from
standalone scripts. This adapter wraps the watcher in a QObject whose
signals arrive on the GUI thread, so the UI can react to new screenshots
with a simple signal connection:

    bridge.image_ready.connect(self.handle_screenshot_ready)
"""

from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import QObject, Signal

from tools.input_read import (
    ScreenshotInputConfig,
    ScreenshotInputWatcher,
    read_clipboard_image,
)

logger = logging.getLogger(__name__)


class ScreenshotWatcherBridge(QObject):
    """Owns a :class:`ScreenshotInputWatcher` and re-emits its callbacks
    as Qt signals (thread-safe; callbacks fire on the watcher thread,
    signals are queued onto the GUI thread)."""

    # PIL image, source ("hotkey" | "clipboard" | "manual")
    image_ready = Signal(object, str)

    # Human-readable watcher error (e.g. pynput missing, bad hotkey).
    watcher_error = Signal(str)

    def __init__(
        self,
        enabled: bool = True,
        hotkey: str = "insert",
        enable_polling: bool = False,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._watcher: ScreenshotInputWatcher | None = None
        self._enabled = bool(enabled)
        self._hotkey = str(hotkey)
        self._polling = bool(enable_polling)

    # ========================================================
    # CONTROL
    # ========================================================

    def set_options(
        self,
        enabled: bool | None = None,
        hotkey: str | None = None,
        enable_polling: bool | None = None,
    ) -> None:
        """Update options and restart the watcher to apply them."""
        if enabled is not None:
            self._enabled = bool(enabled)
        if hotkey is not None:
            self._hotkey = str(hotkey)
        if enable_polling is not None:
            self._polling = bool(enable_polling)
        self._restart()

    def _restart(self) -> None:
        self.stop()
        if not self._enabled:
            return

        config = ScreenshotInputConfig(
            hotkey=self._hotkey,
            enable_hotkey=bool(self._hotkey),
            enable_polling=self._polling,
            on_new_image=self._on_new_image,
            on_error=self._on_error,
        )

        self._watcher = ScreenshotInputWatcher(config)
        self._watcher.start()
        logger.info(
            "Screenshot watcher started (hotkey=%r, polling=%s)",
            self._hotkey,
            self._polling,
        )

    def stop(self) -> None:
        """Stop the watcher (the app is closing or the feature is off)."""
        if self._watcher is not None:
            self._watcher.stop()
            self._watcher = None

    def read_now(self) -> Any:
        """Read the clipboard image right now (manual "Screenshot" button).

        Returns a PIL image or None.
        """
        if self._watcher is not None:
            return self._watcher.read_now()
        return read_clipboard_image()

    # ========================================================
    # WATCHER CALLBACKS (called from the watcher thread)
    # ========================================================

    def _on_new_image(self, image: Any, source: str) -> None:
        self.image_ready.emit(image, source)

    def _on_error(self, message: str) -> None:
        logger.error("Screenshot watcher: %s", message)
        self.watcher_error.emit(message)
