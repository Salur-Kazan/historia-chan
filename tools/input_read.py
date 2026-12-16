"""
Global input reading for Historia-chan.

This module reads input (currently: images) from the system even when the
Historia window is NOT focused or visible. That is the whole point:

    1. You press your screenshot hotkey (default: Insert) ANYWHERE on the
       desktop. Lightshot (or any other capture tool) starts.
    2. You select the area and confirm. Lightshot copies the capture to
       the clipboard.
    3. Historia, still running in the background, notices that a NEW
       image landed on the clipboard and hands it to the vision pipeline.

Two ways an image can be picked up:

    * hotkey mode  — the configured hotkey is pressed globally (pynput),
                     then the clipboard is watched until a NEW image
                     appears (the one the capture tool just copied).
    * polling mode — the clipboard is polled every second and any image
                     that is new compared to the last one delivered is
                     picked up immediately (works with any copy action,
                     not only Lightshot).

The module is plain Python (threads + callbacks, no Qt) so it can also be
used from standalone scripts. The Qt signal bridge lives in
``vision/bridge.py``.

Dependencies:
    Pillow  — clipboard image access (ImageGrab.grabclipboard)
    pynput  — global hotkey watching (optional; polling still works
              without it, a clear error is reported instead)
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

try:
    from PIL import Image, ImageGrab
    _PIL_AVAILABLE = True
except ImportError:  # pragma: no cover - environment dependent
    Image = None
    ImageGrab = None
    _PIL_AVAILABLE = False

try:
    from tools.pynput_loader import load_pynput_keyboard
except ImportError:  # pragma: no cover - standalone execution from tools/
    from pynput_loader import load_pynput_keyboard  # type: ignore[no-redef]

_pynput_keyboard, _PYNPUT_ERROR = load_pynput_keyboard()
_PYNPUT_AVAILABLE = _pynput_keyboard is not None

logger = logging.getLogger(__name__)


#: File extensions treated as images when the clipboard holds a file drop.
IMAGE_EXTENSIONS = (
    ".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp", ".tiff",
)


# ─────────────────────────────────────────────────────────
# CLIPBOARD ACCESS
# ─────────────────────────────────────────────────────────

def read_clipboard_image() -> Any:
    """Return the current clipboard image as a PIL image, or None.

    Works no matter which window is focused. On Windows this also handles
    the case where the clipboard contains a list of image files (file
    drop): the first readable image file is opened and returned.
    """
    if not _PIL_AVAILABLE:
        raise RuntimeError(
            "Pillow is not installed, so clipboard images cannot be "
            "read. Install it with: pip install Pillow"
        )

    try:
        data = ImageGrab.grabclipboard()
    except Exception:
        logger.debug("grabclipboard() failed", exc_info=True)
        return None

    if data is None:
        return None

    if isinstance(data, Image.Image):
        return data

    # A tuple/list means the clipboard holds file paths (file drop).
    if isinstance(data, (tuple, list)):
        for item in data:
            path = str(item)
            if path.lower().endswith(IMAGE_EXTENSIONS):
                try:
                    return Image.open(path)
                except OSError:
                    logger.debug("Could not open clipboard file: %s", path)
                    continue

    return None


def image_fingerprint(image: Any) -> str:
    """Stable hash of an image's pixel data, used for deduplication."""
    return hashlib.sha1(image.tobytes()).hexdigest()


def grab_full_screen() -> Any:
    """Capture the ENTIRE screen (all monitors) right now.

    Used by the automatic vision mode that feeds a fresh full-screen
    capture to the vision pipeline a couple of seconds after every
    reply. Returns a PIL image.
    """
    if not _PIL_AVAILABLE:
        raise RuntimeError(
            "Pillow is not installed, so the screen cannot be "
            "captured. Install it with: pip install Pillow"
        )

    try:
        return ImageGrab.grab(all_screens=True)
    except TypeError:
        # Very old Pillow without the all_screens parameter.
        return ImageGrab.grab()
    except Exception as exc:
        raise RuntimeError(f"Could not capture the screen: {exc}") from exc


# ─────────────────────────────────────────────────────────
# WATCHER CONFIG
# ─────────────────────────────────────────────────────────

@dataclass
class ScreenshotInputConfig:
    """Behaviour of :class:`ScreenshotInputWatcher`."""

    # pynput hotkey syntax:
    #   single keys : "insert", "a", "1"
    #   function    : "<f8>"
    #   combos      : "<ctrl>+<shift>+<s>"
    hotkey: str = "insert"

    # Watch the hotkey globally (Lightshot-style trigger).
    enable_hotkey: bool = True

    # Also poll the clipboard for any newly copied image.
    enable_polling: bool = False

    # Seconds between clipboard polls in polling mode.
    poll_interval: float = 1.0

    # After the hotkey is pressed, wait at most this long for the
    # capture to land on the clipboard (drawing the area can take a
    # while).
    hotkey_capture_wait: float = 60.0

    # Seconds between clipboard checks while waiting for a capture.
    clipboard_check_interval: float = 0.5

    # Called from the watcher thread with (PIL image, source) where
    # source is "hotkey", "clipboard" or "manual".
    on_new_image: Callable[[Any, str], None] | None = None

    # Called from the watcher thread with a human-readable error string.
    on_error: Callable[[str], None] | None = None


# ─────────────────────────────────────────────────────────
# WATCHER
# ─────────────────────────────────────────────────────────

class ScreenshotInputWatcher(threading.Thread):
    """Watches for screenshots without needing the app to be focused.

    Runs as a daemon thread. In hotkey mode a pynput global-hotkey
    listener is started (in its own thread, owned by pynput). The main
    loop waits for the hotkey event and, when it fires, watches the
    clipboard until the capture tool copies a NEW image (different from
    what was on the clipboard at the moment the hotkey was pressed).
    """

    def __init__(self, config: ScreenshotInputConfig) -> None:
        super().__init__(daemon=True, name="screenshot-input-watcher")
        self.config = config
        self._stop_event = threading.Event()
        self._hotkey_event = threading.Event()
        self._lock = threading.Lock()
        self._baseline_hash: str | None = None
        self._last_delivered_hash: str | None = None
        self._hotkey_listener: Any = None

    # ========================================================
    # CONTROL
    # ========================================================

    def read_now(self) -> Any:
        """Manually read the current clipboard image (no deduplication).

        Used by the manual "Screenshot" button. A successful read is
        recorded so polling mode does not re-deliver the same image.
        Returns the PIL image or None.
        """
        try:
            image = read_clipboard_image()
        except Exception as exc:
            self._report_error(str(exc))
            return None

        if image is None:
            return None

        with self._lock:
            self._last_delivered_hash = image_fingerprint(image)
        return image

    def stop(self) -> None:
        """Stop the watcher and its hotkey listener."""
        self._stop_event.set()
        if self._hotkey_listener is not None:
            try:
                self._hotkey_listener.stop()
            except Exception:
                logger.debug("Hotkey listener stop failed", exc_info=True)
        if self.is_alive():
            self.join(timeout=3)

    # ========================================================
    # MAIN LOOP
    # ========================================================

    def run(self) -> None:
        if self.config.enable_hotkey:
            self._start_hotkey_listener()

        loop_timeout = (
            self.config.poll_interval
            if self.config.enable_polling
            else 1.0
        )

        while not self._stop_event.is_set():
            hotkey_fired = self._hotkey_event.wait(timeout=loop_timeout)
            if self._stop_event.is_set():
                break

            if hotkey_fired:
                self._hotkey_event.clear()
                self._wait_for_captured_image("hotkey")
            elif self.config.enable_polling:
                self._check_clipboard("clipboard")

        if self._hotkey_listener is not None:
            try:
                self._hotkey_listener.stop()
            except Exception:
                logger.debug("Hotkey listener stop failed", exc_info=True)

    # ========================================================
    # HOTKEY
    # ========================================================

    def _start_hotkey_listener(self) -> None:
        if not _PYNPUT_AVAILABLE:
            self._report_error(
                _PYNPUT_ERROR
                or "pynput is not installed, so the screenshot hotkey "
                "cannot be watched. Install it with: pip install pynput"
            )
            return

        if not self.config.hotkey:
            return

        try:
            hotkey_to_use = self.config.hotkey
            try:
                self._hotkey_listener = _pynput_keyboard.GlobalHotKeys(
                    {hotkey_to_use: self._on_hotkey_pressed}
                )
            except Exception:
                if not (hotkey_to_use.startswith('<') and hotkey_to_use.endswith('>')):
                    hotkey_to_use = f"<{hotkey_to_use}>"
                    self._hotkey_listener = _pynput_keyboard.GlobalHotKeys(
                        {hotkey_to_use: self._on_hotkey_pressed}
                    )
                else:
                    raise

            self._hotkey_listener.start()
            logger.info(
                "Screenshot hotkey watcher started: %r",
                hotkey_to_use,
            )
        except Exception as exc:
            self._hotkey_listener = None
            self._report_error(
                f"Could not start the screenshot hotkey "
                f"'{self.config.hotkey}': {exc}"
            )

    def _on_hotkey_pressed(self) -> None:
        """Runs on pynput's listener thread.

        Snapshots what is on the clipboard RIGHT NOW, before the capture
        tool has copied anything. The captured image is "new" once the
        clipboard holds a different image than this baseline.
        """
        try:
            current = read_clipboard_image()
            self._baseline_hash = (
                image_fingerprint(current)
                if current is not None
                else None
            )
        except Exception:
            self._baseline_hash = None

        logger.info(
            "Screenshot hotkey pressed — waiting for the capture to "
            "land on the clipboard"
        )
        self._hotkey_event.set()

    def _wait_for_captured_image(self, source: str) -> None:
        deadline = time.monotonic() + self.config.hotkey_capture_wait
        baseline = self._baseline_hash

        while not self._stop_event.is_set():
            if time.monotonic() >= deadline:
                logger.info(
                    "No new screenshot on the clipboard within %.0f "
                    "seconds",
                    self.config.hotkey_capture_wait,
                )
                return

            try:
                image = read_clipboard_image()
            except Exception:
                image = None

            if image is not None:
                fingerprint = image_fingerprint(image)
                if fingerprint != baseline:
                    self._deliver(image, fingerprint, source)
                    return

            time.sleep(self.config.clipboard_check_interval)

    # ========================================================
    # POLLING
    # ========================================================

    def _check_clipboard(self, source: str) -> None:
        try:
            image = read_clipboard_image()
        except Exception:
            image = None

        if image is None:
            return

        fingerprint = image_fingerprint(image)
        with self._lock:
            already_delivered = (
                fingerprint == self._last_delivered_hash
            )
        if already_delivered:
            return

        self._deliver(image, fingerprint, source)

    # ========================================================
    # DELIVERY
    # ========================================================

    def _deliver(
        self,
        image: Any,
        fingerprint: str,
        source: str,
    ) -> None:
        with self._lock:
            self._last_delivered_hash = fingerprint

        logger.info("New image picked up (source=%s)", source)

        if self.config.on_new_image is not None:
            try:
                self.config.on_new_image(image, source)
            except Exception as exc:
                logger.exception("on_new_image callback failed")
                self._report_error(f"Screenshot handler failed: {exc}")

    def _report_error(self, message: str) -> None:
        logger.error("%s", message)
        if self.config.on_error is not None:
            try:
                self.config.on_error(message)
            except Exception:
                logger.exception("on_error callback failed")
