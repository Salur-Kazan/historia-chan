"""Cross-platform global hotkey bridges for Historia-chan.

Provides two Qt-friendly wrappers around ``pynput.keyboard``:

* :class:`GlobalHotkeyBridge` — fires a signal once whenever a configured
  global shortcut is pressed (used to toggle Mini Mode / Main Window).
* :class:`GlobalPushToTalkBridge` — tracks press and release of a single
  key (e.g. ``f9``, ``alt_r``) or combo (e.g. ``<ctrl>+<alt>+v``) while
  ignoring OS key auto-repeat, emitting ``ptt_pressed`` on hold and
  ``ptt_released`` on release.

On Windows and Linux/X11 these work system-wide even when Historia is hidden
in the tray. On Linux/Wayland, ``pynput`` may be blocked from receiving
system-wide input outside XWayland; failures are reported via ``error``
without crashing the app.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

from PySide6.QtCore import QObject, Signal

try:
    from pynput import keyboard as _pynput_keyboard

    _PYNPUT_AVAILABLE = True
except ImportError:  # pragma: no cover - environment dependent
    _pynput_keyboard = None
    _PYNPUT_AVAILABLE = False

logger = logging.getLogger(__name__)


# ============================================================
# HOTKEY NORMALIZATION HELPERS
# ============================================================

_GENERIC_MODIFIER_ALIASES: dict[str, str] = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "ctrl_l": "ctrl_l",
    "ctrl_r": "ctrl_r",
    "alt": "alt",
    "alt_l": "alt_l",
    "alt_r": "alt_r",
    "alt_gr": "alt_r",
    "shift": "shift",
    "shift_l": "shift_l",
    "shift_r": "shift_r",
    "cmd": "cmd",
    "super": "cmd",
    "meta": "cmd",
    "win": "cmd",
    "cmd_l": "cmd_l",
    "cmd_r": "cmd_r",
}

_SPECIFIC_TO_GENERIC_MODIFIER: dict[str, str] = {
    "ctrl_l": "ctrl",
    "ctrl_r": "ctrl",
    "alt_l": "alt",
    "alt_r": "alt",
    "alt_gr": "alt",
    "shift_l": "shift",
    "shift_r": "shift",
    "cmd_l": "cmd",
    "cmd_r": "cmd",
}


def normalize_pynput_combo(hotkey: str) -> str:
    """Normalize a user-entered hotkey into ``pynput.GlobalHotKeys`` syntax.

    Examples:
        "f9"                -> "<f9>"
        "ctrl+alt+h"        -> "<ctrl>+<alt>+h"
        "<ctrl>+<alt>+h"    -> "<ctrl>+<alt>+h"
    """
    raw = str(hotkey or "").strip().lower()
    if not raw:
        return ""

    parts = [part.strip() for part in raw.split("+") if part.strip()]
    normalized: list[str] = []
    for part in parts:
        clean = part.strip("<>").strip()
        if not clean:
            continue
        if len(clean) == 1:
            normalized.append(clean)
        else:
            normalized.append(f"<{clean}>")
    return "+".join(normalized)


def parse_hotkey_tokens(hotkey: str) -> frozenset[str]:
    """Parse a hotkey string into canonical token names for hold detection."""
    raw = str(hotkey or "").strip().lower()
    if not raw:
        return frozenset()

    tokens: set[str] = set()
    for part in raw.split("+"):
        clean = part.strip().strip("<>").strip()
        if not clean:
            continue
        tokens.add(_GENERIC_MODIFIER_ALIASES.get(clean, clean))
    return frozenset(tokens)


def _key_to_tokens(key: Any, canonical_key: Any = None) -> set[str]:
    """Convert a ``pynput`` key object into canonical token name(s).

    Side-specific modifiers (e.g. ``ctrl_l``) produce both their specific
    token (``ctrl_l``) and their generic modifier token (``ctrl``) so both
    ``ctrl+v`` and ``ctrl_r`` match reliably.
    """
    tokens: set[str] = set()

    for candidate in (key, canonical_key):
        if candidate is None:
            continue

        name = getattr(candidate, "name", None)
        if name:
            lowered = str(name).lower()
            mapped = _GENERIC_MODIFIER_ALIASES.get(lowered, lowered)
            tokens.add(mapped)
            generic = _SPECIFIC_TO_GENERIC_MODIFIER.get(lowered)
            if generic:
                tokens.add(generic)
            continue

        char = getattr(candidate, "char", None)
        if char and len(char) == 1:
            code = ord(char)
            if 1 <= code <= 26:
                # Ctrl+A..Ctrl+Z often arrives as control characters 0x01..0x1A
                tokens.add(chr(code + 96))
            elif char.isprintable():
                tokens.add(char.lower())

        vk = getattr(candidate, "vk", None)
        if isinstance(vk, int):
            if 65 <= vk <= 90:
                tokens.add(chr(vk).lower())
            elif 48 <= vk <= 57:
                tokens.add(chr(vk))
            elif 112 <= vk <= 135:
                # Windows VK_F1 (112) .. VK_F24 (135)
                tokens.add(f"f{vk - 111}")

    return tokens


# ============================================================
# GLOBAL SINGLE-TRIGGER HOTKEY BRIDGE
# ============================================================

class GlobalHotkeyBridge(QObject):
    """Watches one global hotkey via ``pynput.keyboard.GlobalHotKeys``."""

    triggered = Signal()
    error = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._listener: Any = None
        self._hotkey: str = ""
        self._enabled: bool = False
        self._lock = threading.Lock()

    def set_hotkey(self, hotkey: str, enabled: bool = True) -> None:
        self._hotkey = str(hotkey or "").strip()
        self._enabled = bool(enabled)
        self._restart()

    def stop(self) -> None:
        with self._lock:
            listener = self._listener
            self._listener = None
        if listener is not None:
            try:
                listener.stop()
            except Exception:
                logger.debug("GlobalHotkeyBridge stop failed", exc_info=True)

    def _restart(self) -> None:
        self.stop()
        if not self._enabled or not self._hotkey:
            return
        if not _PYNPUT_AVAILABLE:
            self.error.emit("pynput is not installed; global shortcut disabled.")
            return

        combo = normalize_pynput_combo(self._hotkey)
        if not combo:
            return

        try:
            listener = _pynput_keyboard.GlobalHotKeys(
                {combo: self._on_triggered}
            )
            listener.daemon = True
            listener.start()
            with self._lock:
                self._listener = listener
            logger.info("Global hotkey started: %r", combo)
        except Exception as exc:
            logger.warning("Failed to register global hotkey %r: %s", combo, exc)
            self.error.emit(f"Could not register global hotkey '{self._hotkey}': {exc}")

    def _on_triggered(self) -> None:
        self.triggered.emit()


# ============================================================
# GLOBAL PUSH-TO-TALK (HOLD / RELEASE) HOTKEY BRIDGE
# ============================================================

class GlobalPushToTalkBridge(QObject):
    """Watches press & release of a global Push-to-Talk key or combo."""

    ptt_pressed = Signal()
    ptt_released = Signal()
    error = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._listener: Any = None
        self._hotkey: str = ""
        self._enabled: bool = False
        self._target_tokens: frozenset[str] = frozenset()
        self._pressed_tokens: set[str] = set()
        self._is_active: bool = False
        self._lock = threading.Lock()

    def set_hotkey(self, hotkey: str, enabled: bool = True) -> None:
        self._hotkey = str(hotkey or "").strip()
        self._enabled = bool(enabled)
        self._target_tokens = parse_hotkey_tokens(self._hotkey)
        self._restart()

    def stop(self) -> None:
        was_active = False
        with self._lock:
            listener = self._listener
            self._listener = None
            self._pressed_tokens.clear()
            was_active = self._is_active
            self._is_active = False

        if listener is not None:
            try:
                listener.stop()
            except Exception:
                logger.debug("GlobalPushToTalkBridge stop failed", exc_info=True)

        if was_active:
            self.ptt_released.emit()

    def _restart(self) -> None:
        self.stop()
        if not self._enabled or not self._target_tokens:
            return
        if not _PYNPUT_AVAILABLE:
            self.error.emit("pynput is not installed; global Push-to-Talk disabled.")
            return

        try:
            listener = _pynput_keyboard.Listener(
                on_press=self._on_press,
                on_release=self._on_release,
            )
            listener.daemon = True
            listener.start()
            with self._lock:
                self._listener = listener
            logger.info(
                "Global Push-to-Talk listener started for tokens: %r",
                sorted(self._target_tokens),
            )
        except Exception as exc:
            logger.warning(
                "Failed to start global Push-to-Talk listener (%r): %s",
                self._hotkey,
                exc,
            )
            self.error.emit(
                f"Could not start Push-to-Talk hotkey '{self._hotkey}': {exc}"
            )

    def _canonical(self, key: Any) -> Any:
        listener = self._listener
        if listener is None:
            return None
        try:
            return listener.canonical(key)
        except Exception:
            return None

    def _on_press(self, key: Any) -> None:
        tokens = _key_to_tokens(key, self._canonical(key))
        if not tokens:
            return

        should_emit = False
        with self._lock:
            self._pressed_tokens.update(tokens)
            if (
                not self._is_active
                and self._target_tokens
                and self._target_tokens.issubset(self._pressed_tokens)
            ):
                self._is_active = True
                should_emit = True

        if should_emit:
            self.ptt_pressed.emit()

    def _on_release(self, key: Any) -> None:
        tokens = _key_to_tokens(key, self._canonical(key))
        if not tokens:
            return

        should_emit = False
        with self._lock:
            self._pressed_tokens.difference_update(tokens)
            if self._is_active and not self._target_tokens.issubset(
                self._pressed_tokens
            ):
                self._is_active = False
                should_emit = True

        if should_emit:
            self.ptt_released.emit()
