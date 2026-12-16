"""Resilient ``pynput.keyboard`` loader with Linux X11/XWayland recovery.

On Linux (especially KDE Plasma 6 / GNOME Wayland sessions, laptops with DHCP
hostname changes, IDE terminals, or ``tmux``), ``pynput`` can be installed in
the active environment yet fail to import with ``ImportError``:

* ``python-xlib`` (<= 0.33) does not implement ``FamilyWild`` (65535) in
  ``Xlib.xauth.Xauthority.get_best_auth()``, which modern Wayland compositors
  (KWin / Mutter) write into their XWayland auth files.
* When DHCP updates the transient hostname after login (e.g. ``fedora`` ->
  ``192.168.1.12``), ``socket.gethostname()`` no longer matches the
  ``FamilyLocal`` entry written at session start, so ``python-xlib`` sends no
  auth protocol and X11 rejects the connection with
  ``Authorization required, but no authorization protocol specified``.
* In some terminals/services, ``DISPLAY`` or ``XAUTHORITY`` is unset or stale.

This helper:
1. Patches ``Xlib.xauth.Xauthority.get_best_auth`` on Linux to support
   ``FamilyWild`` (65535), wildcard addresses, and local hostname drift while
   preserving standard exact matching first.
2. Imports ``pynput.keyboard`` normally when the environment already works.
3. On Linux ``ImportError`` (not a missing package), probes standard
   ``XAUTHORITY`` / ``DISPLAY`` locations and retries automatically.
4. Distinguishes a missing ``pynput`` package from a display/platform error so
   callers report the real reason instead of a misleading install prompt.
"""

from __future__ import annotations

import glob
import logging
import os
import sys
from typing import Any

logger = logging.getLogger(__name__)

_FAMILY_WILD = 65535  # X11 FamilyWild (0xFFFF), missing in python-xlib <= 0.33


def _patch_xlib_xauth() -> None:
    """Patch ``python-xlib`` to support ``FamilyWild`` and hostname-drift entries."""
    if not sys.platform.startswith("linux"):
        return

    try:
        from Xlib import error as xlib_error, xauth as xlib_xauth
    except ImportError:
        return

    xauth_cls = xlib_xauth.Xauthority
    if getattr(xauth_cls, "_historia_xauth_patched", False):
        return

    orig_get_best_auth = xauth_cls.get_best_auth

    def _patched_get_best_auth(
        self: Any,
        family: int,
        address: bytes,
        dispno: int | str,
        types: tuple[bytes, ...] = (b"MIT-MAGIC-COOKIE-1",),
    ) -> tuple[bytes, bytes]:
        try:
            return orig_get_best_auth(self, family, address, dispno, types)
        except xlib_error.XNoAuthError:
            pass

        num = str(dispno).encode()
        family_local = getattr(xlib_xauth, "FamilyLocal", 256)

        tiers = (
            # 1. Standard libXau wildcard family / wildcard address, exact display
            lambda efam, eaddr, enum: (
                (efam == _FAMILY_WILD or (efam == family and eaddr == b""))
                and enum == num
            ),
            # 2. Standard libXau wildcard family / wildcard address, any display
            lambda efam, eaddr, enum: (
                (efam == _FAMILY_WILD or (efam == family and eaddr == b""))
                and enum == b""
            ),
            # 3. Local Unix socket with DHCP/hostname drift, exact display
            lambda efam, eaddr, enum: (
                family == family_local and efam == family_local and enum == num
            ),
            # 4. Local Unix socket with DHCP/hostname drift, any display
            lambda efam, eaddr, enum: (
                family == family_local and efam == family_local and enum == b""
            ),
        )

        for matcher in tiers:
            matches: dict[bytes, bytes] = {}
            for efam, eaddr, enum, ename, edata in self.entries:
                if matcher(efam, eaddr, enum):
                    matches[ename] = edata
            for auth_type in types:
                if auth_type in matches:
                    return (auth_type, matches[auth_type])

        raise xlib_error.XNoAuthError((family, address, dispno))

    xauth_cls.get_best_auth = _patched_get_best_auth
    xauth_cls._historia_xauth_patched = True


def _clear_pynput_modules() -> None:
    """Remove partially imported ``pynput`` modules before a retry."""
    for name in [m for m in sys.modules if m == "pynput" or m.startswith("pynput.")]:
        del sys.modules[name]


def _format_import_error(exc: ImportError) -> str:
    """Return a concise single-line summary of a ``pynput`` ImportError."""
    lines = [line.strip() for line in str(exc).splitlines() if line.strip()]
    detail = lines[0] if lines else repr(exc)
    return f"pynput could not initialize keyboard listener: {detail}"


def _candidate_displays(orig_display: str | None) -> list[str]:
    """Return candidate X11 ``DISPLAY`` values to try on Linux."""
    if orig_display:
        return [orig_display]

    displays: list[str] = []
    for sock in sorted(glob.glob("/tmp/.X11-unix/X*")):
        suffix = os.path.basename(sock)[1:]
        if suffix.isdigit():
            displays.append(f":{suffix}")
    return displays or [":0"]


def _candidate_xauthorities(orig_xauth: str | None) -> list[str | None]:
    """Return candidate ``XAUTHORITY`` paths to try on Linux."""
    candidates: list[str | None] = []
    seen: set[str | None] = set()

    def _add(path: str | None) -> None:
        if path in seen:
            return
        if path is None or (os.path.isfile(path) and os.access(path, os.R_OK)):
            seen.add(path)
            candidates.append(path)

    if orig_xauth:
        _add(orig_xauth)

    runtime_dirs: list[str] = []
    xdg_runtime = os.environ.get("XDG_RUNTIME_DIR")
    if xdg_runtime:
        runtime_dirs.append(xdg_runtime)
    if hasattr(os, "getuid"):
        uid_dir = f"/run/user/{os.getuid()}"
        if uid_dir not in runtime_dirs:
            runtime_dirs.append(uid_dir)

    for rdir in runtime_dirs:
        if not os.path.isdir(rdir):
            continue
        auth_globs = (
            glob.glob(os.path.join(rdir, ".mutter-Xwaylandauth.*"))
            + glob.glob(os.path.join(rdir, "xauth_*"))
        )
        # Prefer the most recently modified auth file first.
        auth_globs.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        for path in auth_globs:
            _add(path)
        _add(os.path.join(rdir, "Xauthority"))
        _add(os.path.join(rdir, "gdm", "Xauthority"))

    tmp_auths = glob.glob("/tmp/xauth_*")
    tmp_auths.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    for path in tmp_auths:
        _add(path)

    _add(os.path.expanduser("~/.Xauthority"))

    if None not in seen:
        candidates.append(None)
    return candidates


def load_pynput_keyboard() -> tuple[Any, str | None]:
    """Import and return ``(pynput.keyboard, error_message)``.

    Returns ``(keyboard_module, None)`` on success, or ``(None, reason)`` when
    ``pynput`` is not installed or cannot connect to the display server.
    """
    _patch_xlib_xauth()

    try:
        from pynput import keyboard as _pynput_keyboard

        return _pynput_keyboard, None
    except ModuleNotFoundError as exc:
        if exc.name in ("pynput", "pynput.keyboard"):
            return (
                None,
                "pynput is not installed, so global hotkeys cannot be watched. "
                "Install it with: pip install pynput",
            )
        return None, _format_import_error(exc)
    except ImportError as first_exc:
        if not sys.platform.startswith("linux"):
            return None, _format_import_error(first_exc)

        orig_display = os.environ.get("DISPLAY")
        orig_xauth = os.environ.get("XAUTHORITY")
        last_exc: ImportError = first_exc

        for display in _candidate_displays(orig_display):
            for xauth in _candidate_xauthorities(orig_xauth):
                if display == orig_display and xauth == orig_xauth:
                    continue

                _clear_pynput_modules()
                os.environ["DISPLAY"] = display
                if xauth is not None:
                    os.environ["XAUTHORITY"] = xauth
                else:
                    os.environ.pop("XAUTHORITY", None)

                try:
                    from pynput import keyboard as _pynput_keyboard

                    logger.info(
                        "Recovered pynput keyboard backend using DISPLAY=%r XAUTHORITY=%r",
                        display,
                        xauth,
                    )
                    return _pynput_keyboard, None
                except ImportError as retry_exc:
                    last_exc = retry_exc

        # Restore original environment if all recovery attempts failed.
        if orig_display is not None:
            os.environ["DISPLAY"] = orig_display
        else:
            os.environ.pop("DISPLAY", None)
        if orig_xauth is not None:
            os.environ["XAUTHORITY"] = orig_xauth
        else:
            os.environ.pop("XAUTHORITY", None)

        logger.warning("pynput keyboard import failed: %s", last_exc)
        return None, _format_import_error(last_exc)
