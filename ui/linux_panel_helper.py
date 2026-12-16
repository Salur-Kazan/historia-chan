"""Linux (Wayland & X11) window management helpers for Historia-chan's Mini Panel.

On Windows, Qt's ``FramelessWindowHint | WindowStaysOnTopHint | Tool`` flags and
``QWidget.move()`` handle middle-right docking, always-on-top stacking, and
taskbar hiding natively.

On Linux, standard ``xdg-shell`` under Wayland deliberately ignores client-side
``QWidget.move()`` and ``Qt.WindowType.WindowStaysOnTopHint``, causing the edge
dock and floating bar to spawn in the middle of the screen and drop behind
other windows. On Linux X11/XWayland, ``Qt.WindowType.Tool`` sets
``_NET_WM_WINDOW_TYPE_UTILITY``, which compositors like KWin hide whenever
another application takes focus.

This module bridges those platform differences cleanly without affecting
Windows or macOS:

* **Window flags**: omits ``Qt.WindowType.Tool`` on Linux and uses explicit
  compositor/WM hints to hide from taskbar, pager, and Alt+Tab.
* **KDE Plasma / KWin Wayland**: installs a lightweight, PID-scoped KWin script
  over session D-Bus (``org.kde.KWin /Scripting``) that keeps the edge dock
  flush at the middle-right edge, places the floating bar beside it, enforces
  ``keepAbove`` / ``onAllDesktops`` / ``skipTaskbar`` / ``skipPager`` /
  ``skipSwitcher``, snaps vertical handle drags back to the right edge, and
  preserves the floating bar's bottom anchor when the 3D VRM or reply strip
  expands. Cleaned up automatically on shutdown.
* **Hyprland Wayland**: dispatches ``hyprctl`` float/pin/move rules when
  running under Hyprland.
* **X11 / XWayland (``xcb``)**: sets EWMH ``_NET_WM_STATE`` atoms
  (``ABOVE``, ``SKIP_TASKBAR``, ``SKIP_PAGER``, ``STICKY``) via ``libX11``.
"""

from __future__ import annotations

import atexit
import ctypes
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QPoint, Qt, Slot
from PySide6.QtGui import QGuiApplication

logger = logging.getLogger(__name__)

EDGE_DOCK_WINDOW_TITLE = "Historia-chan Edge Dock"
MINI_FLOATING_WINDOW_TITLE = "Historia-chan Mini Panel"
MAIN_WINDOW_TITLE = "Historia-chan"
_DBUS_GEOM_PATH = "/PanelGeom"
_DBUS_GEOM_IFACE = "org.historiachan.PanelGeom"


# ============================================================
# PLATFORM DETECTION & FLAGS
# ============================================================

def is_linux() -> bool:
    return sys.platform.startswith("linux")


def is_wayland_platform() -> bool:
    try:
        name = QGuiApplication.platformName() or ""
    except Exception:
        return False
    return name.lower().startswith("wayland")


def is_xcb_platform() -> bool:
    try:
        name = QGuiApplication.platformName() or ""
    except Exception:
        return False
    return name.lower() in ("xcb", "x11")


def panel_window_flags() -> Qt.WindowType:
    """Return top-level flags appropriate for the current OS.

    On Windows/macOS, ``Qt.WindowType.Tool`` hides the overlay from the
    taskbar and Alt+Tab. On Linux, ``Qt.WindowType.Tool`` maps to
    ``_NET_WM_WINDOW_TYPE_UTILITY`` (which KWin hides when unfocused), so we
    use ``Qt.WindowType.Window`` and apply taskbar/pager/always-on-top hints
    through the Linux compositor/WM helper instead.
    """
    if is_linux():
        return (
            Qt.WindowType.Window
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
    return (
        Qt.WindowType.FramelessWindowHint
        | Qt.WindowType.WindowStaysOnTopHint
        | Qt.WindowType.Tool
    )


# ============================================================
# X11 / XCB EWMH HELPER
# ============================================================

_XA_ATOM = 4
_PROP_MODE_REPLACE = 0
_NET_WM_STATE_ADD = 1
_CLIENT_MESSAGE = 33
_SUBSTRUCTURE_REDIRECT_MASK = 1 << 20
_SUBSTRUCTURE_NOTIFY_MASK = 1 << 19


class _XClientMessageData(ctypes.Union):
    _fields_ = [
        ("b", ctypes.c_char * 20),
        ("s", ctypes.c_short * 10),
        ("l", ctypes.c_long * 5),
    ]


class _XClientMessageEvent(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("serial", ctypes.c_ulong),
        ("send_event", ctypes.c_int),
        ("display", ctypes.c_void_p),
        ("window", ctypes.c_ulong),
        ("message_type", ctypes.c_ulong),
        ("format", ctypes.c_int),
        ("data", _XClientMessageData),
    ]


class _XEvent(ctypes.Union):
    _fields_ = [
        ("type", ctypes.c_int),
        ("xclient", _XClientMessageEvent),
        ("pad", ctypes.c_long * 24),
    ]


_LIBX11: Any = None
_LIBX11_TRIED = False


def _load_libx11() -> Any:
    global _LIBX11, _LIBX11_TRIED
    if _LIBX11_TRIED:
        return _LIBX11
    _LIBX11_TRIED = True
    try:
        lib = ctypes.CDLL("libX11.so.6")
        lib.XOpenDisplay.argtypes = [ctypes.c_char_p]
        lib.XOpenDisplay.restype = ctypes.c_void_p

        lib.XCloseDisplay.argtypes = [ctypes.c_void_p]
        lib.XCloseDisplay.restype = ctypes.c_int

        lib.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
        lib.XDefaultRootWindow.restype = ctypes.c_ulong

        lib.XInternAtom.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        lib.XInternAtom.restype = ctypes.c_ulong

        lib.XChangeProperty.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        lib.XChangeProperty.restype = ctypes.c_int

        lib.XSendEvent.argtypes = [
            ctypes.c_void_p,
            ctypes.c_ulong,
            ctypes.c_int,
            ctypes.c_long,
            ctypes.POINTER(_XEvent),
        ]
        lib.XSendEvent.restype = ctypes.c_int

        lib.XFlush.argtypes = [ctypes.c_void_p]
        lib.XFlush.restype = ctypes.c_int

        _LIBX11 = lib
    except Exception:
        logger.debug("libX11.so.6 unavailable; skipping X11 EWMH hints", exc_info=True)
        _LIBX11 = None
    return _LIBX11


def apply_x11_panel_hints(win_id: int) -> bool:
    """Apply EWMH always-on-top, skip-taskbar/pager, and sticky hints on X11/XCB."""
    if not is_linux() or not is_xcb_platform() or not win_id:
        return False

    lib = _load_libx11()
    if lib is None:
        return False

    display_name = os.environ.get("DISPLAY")
    display_arg = display_name.encode("utf-8") if display_name else None
    dpy = lib.XOpenDisplay(display_arg)
    if not dpy:
        return False

    try:
        root = lib.XDefaultRootWindow(dpy)
        net_wm_state = lib.XInternAtom(dpy, b"_NET_WM_STATE", 0)
        atom_names = (
            b"_NET_WM_STATE_ABOVE",
            b"_NET_WM_STATE_SKIP_TASKBAR",
            b"_NET_WM_STATE_SKIP_PAGER",
            b"_NET_WM_STATE_STICKY",
        )
        atoms = [lib.XInternAtom(dpy, name, 0) for name in atom_names]
        valid_atoms = [a for a in atoms if a]
        if not net_wm_state or not valid_atoms:
            return False

        # Set property directly (effective before/during map).
        arr = (ctypes.c_ulong * len(valid_atoms))(*valid_atoms)
        lib.XChangeProperty(
            dpy,
            ctypes.c_ulong(win_id),
            net_wm_state,
            _XA_ATOM,
            32,
            _PROP_MODE_REPLACE,
            ctypes.byref(arr),
            len(valid_atoms),
        )

        # Also send _NET_WM_STATE ClientMessages to root (effective after map).
        mask = _SUBSTRUCTURE_REDIRECT_MASK | _SUBSTRUCTURE_NOTIFY_MASK
        for idx in range(0, len(valid_atoms), 2):
            first = valid_atoms[idx]
            second = valid_atoms[idx + 1] if idx + 1 < len(valid_atoms) else 0
            ev = _XEvent()
            ev.xclient.type = _CLIENT_MESSAGE
            ev.xclient.display = dpy
            ev.xclient.window = ctypes.c_ulong(win_id)
            ev.xclient.message_type = net_wm_state
            ev.xclient.format = 32
            ev.xclient.data.l[0] = _NET_WM_STATE_ADD
            ev.xclient.data.l[1] = first
            ev.xclient.data.l[2] = second
            ev.xclient.data.l[3] = 1  # normal application source indication
            ev.xclient.data.l[4] = 0
            lib.XSendEvent(dpy, root, 0, mask, ctypes.byref(ev))

        lib.XFlush(dpy)
        return True
    except Exception:
        logger.debug("Failed to apply X11 EWMH hints", exc_info=True)
        return False
    finally:
        try:
            lib.XCloseDisplay(dpy)
        except Exception:
            pass


# ============================================================
# KWIN WAYLAND SCRIPT GENERATOR & D-BUS MANAGER
# ============================================================

def build_kwin_panel_script(
    *,
    pid: int,
    edge_title: str = EDGE_DOCK_WINDOW_TITLE,
    mini_title: str = MINI_FLOATING_WINDOW_TITLE,
    main_title: str = MAIN_WINDOW_TITLE,
    edge_handle_width: int = 34,
    dock_gap: int = 16,
    primary_screen_name: str = "",
    dbus_service: str = "",
) -> str:
    """Generate a PID-scoped KWin 6 (with KWin 5 fallback) JS script.

    Only touches windows whose ``pid`` matches this Historia-chan process and
    whose ``caption`` matches the edge dock, mini floating bar, or main window
    title. Also reports live window rectangles back over session D-Bus so
    Historia's desktop vision/OCR tools can exclude her own panels.
    """
    cfg = {
        "pid": int(pid),
        "edgeTitle": str(edge_title),
        "miniTitle": str(mini_title),
        "mainTitle": str(main_title),
        "edgeHandleWidth": int(edge_handle_width),
        "dockGap": int(dock_gap),
        "primaryScreenName": str(primary_screen_name or ""),
        "dbusService": str(dbus_service or ""),
        "dbusPath": _DBUS_GEOM_PATH,
        "dbusIface": _DBUS_GEOM_IFACE,
    }
    cfg_json = json.dumps(cfg)

    return f"""// Historia-chan Mini Panel KWin Wayland helper (auto-generated, PID-scoped)
(function () {{
    "use strict";
    const CFG = {cfg_json};

    let edgeCenterY = null;
    let edgeOutputName = CFG.primaryScreenName || "";
    let miniUserMoved = false;
    let miniOutputName = "";
    let miniSavedCenterX = null;
    let miniSavedBottomY = null;

    function reportRect(key, g) {{
        if (!CFG.dbusService || typeof callDBus !== "function") {{
            return;
        }}
        try {{
            if (g && g.width > 0 && g.height > 0) {{
                callDBus(
                    CFG.dbusService,
                    CFG.dbusPath,
                    CFG.dbusIface,
                    "reportRect",
                    String(key),
                    Math.round(g.x),
                    Math.round(g.y),
                    Math.round(g.width),
                    Math.round(g.height)
                );
            }} else {{
                callDBus(
                    CFG.dbusService,
                    CFG.dbusPath,
                    CFG.dbusIface,
                    "reportRect",
                    String(key),
                    0, 0, 0, 0
                );
            }}
        }} catch (e) {{}}
    }}

    function getWindows() {{
        try {{
            if (typeof workspace.windowList === "function") {{
                return workspace.windowList();
            }}
            if (typeof workspace.clientList === "function") {{
                return workspace.clientList();
            }}
        }} catch (e) {{}}
        return [];
    }}

    function getGeom(w) {{
        try {{
            if (w.frameGeometry !== undefined) {{
                return w.frameGeometry;
            }}
            if (w.geometry !== undefined) {{
                return w.geometry;
            }}
        }} catch (e) {{}}
        return null;
    }}

    function setGeom(w, rect) {{
        const target = {{
            x: Math.round(rect.x),
            y: Math.round(rect.y),
            width: Math.round(rect.width),
            height: Math.round(rect.height),
        }};
        try {{
            if (w.frameGeometry !== undefined) {{
                w.frameGeometry = target;
            }} else if (w.geometry !== undefined) {{
                w.geometry = target;
            }}
        }} catch (e) {{}}
    }}

    function findOutputByName(name) {{
        if (!name) {{
            return null;
        }}
        try {{
            const screens = workspace.screens;
            if (screens && screens.length) {{
                for (let i = 0; i < screens.length; i++) {{
                    const out = screens[i];
                    if (out && out.name === name) {{
                        return out;
                    }}
                }}
            }}
        }} catch (e) {{}}
        return null;
    }}

    function getScreenArea(w, preferredOutputName) {{
        const areaOpt = (typeof KWin !== "undefined" && KWin.MaximizeArea !== undefined)
            ? KWin.MaximizeArea
            : 2;
        try {{
            const out = findOutputByName(preferredOutputName);
            if (out) {{
                if (workspace.currentDesktop !== undefined) {{
                    return workspace.clientArea(areaOpt, out, workspace.currentDesktop);
                }}
                return workspace.clientArea(areaOpt, out, 0);
            }}
        }} catch (e) {{}}
        try {{
            return workspace.clientArea(areaOpt, w);
        }} catch (e) {{}}
        try {{
            return workspace.clientArea(areaOpt, workspace.activeScreen, workspace.currentDesktop);
        }} catch (e) {{}}
        return {{ x: 0, y: 0, width: 1280, height: 720 }};
    }}

    function applyOverlayFlags(w) {{
        if (!w || w.deleted) {{
            return;
        }}
        try {{ w.keepAbove = true; }} catch (e) {{}}
        try {{ w.skipTaskbar = true; }} catch (e) {{}}
        try {{ w.skipPager = true; }} catch (e) {{}}
        try {{ w.skipSwitcher = true; }} catch (e) {{}}
        try {{
            if ("onAllDesktops" in w) {{
                w.onAllDesktops = true;
            }} else if ("desktop" in w) {{
                w.desktop = -1;
            }}
        }} catch (e) {{}}
        try {{ w.noBorder = true; }} catch (e) {{}}
    }}

    function isOurProcess(w) {{
        if (!w || w.deleted) {{
            return false;
        }}
        try {{
            return w.pid === CFG.pid;
        }} catch (e) {{
            return false;
        }}
    }}

    function windowCaption(w) {{
        try {{
            return String(w.caption || "");
        }} catch (e) {{
            return "";
        }}
    }}

    function connectSignal(sig, fn) {{
        try {{
            if (sig && typeof sig.connect === "function") {{
                sig.connect(fn);
            }}
        }} catch (e) {{}}
    }}

    function attachEdgeDock(w) {{
        if (!w || w.deleted || w._historiaEdgeAttached) {{
            return;
        }}
        w._historiaEdgeAttached = true;

        let applying = false;
        let dragging = false;
        let snapAttempts = 0;
        let lastW = 0;
        let lastH = 0;

        function placeEdgeDock() {{
            if (applying || dragging || !w || w.deleted) {{
                return;
            }}
            const g = getGeom(w);
            if (!g || g.width <= 0 || g.height <= 0) {{
                return;
            }}

            if (Math.abs(g.width - lastW) > 1 || Math.abs(g.height - lastH) > 1) {{
                snapAttempts = 0;
                lastW = g.width;
                lastH = g.height;
            }}

            const area = getScreenArea(w, edgeOutputName);
            if (edgeCenterY === null) {{
                edgeCenterY = area.y + area.height / 2.0;
            }}

            let top = Math.round(edgeCenterY - g.height / 2.0);
            const minTop = area.y + 8;
            const maxTop = area.y + area.height - g.height - 8;
            if (maxTop >= minTop) {{
                top = Math.max(minTop, Math.min(top, maxTop));
            }}
            const left = Math.round(area.x + area.width - g.width);

            if (Math.abs(g.x - left) <= 2 && Math.abs(g.y - top) <= 2) {{
                reportRect("edge", g);
                return;
            }}
            if (snapAttempts >= 6) {{
                reportRect("edge", g);
                return;
            }}

            snapAttempts += 1;
            applying = true;
            try {{
                applyOverlayFlags(w);
                setGeom(w, {{ x: left, y: top, width: g.width, height: g.height }});
            }} finally {{
                applying = false;
            }}
            reportRect("edge", getGeom(w) || {{ x: left, y: top, width: g.width, height: g.height }});
        }}

        applyOverlayFlags(w);
        placeEdgeDock();

        connectSignal(w.closed, function () {{
            reportRect("edge", null);
        }});
        connectSignal(w.minimizedChanged, function () {{
            reportRect("edge", w.minimized ? null : getGeom(w));
        }});

        connectSignal(w.interactiveMoveResizeStarted || w.clientStartUserMovedResized, function () {{
            dragging = true;
        }});

        connectSignal(w.interactiveMoveResizeFinished || w.clientFinishUserMovedResized, function () {{
            dragging = false;
            snapAttempts = 0;
            try {{
                if (w.output && w.output.name) {{
                    edgeOutputName = w.output.name;
                }}
            }} catch (e) {{}}
            const g = getGeom(w);
            if (g && g.height > 0) {{
                edgeCenterY = g.y + g.height / 2.0;
            }}
            placeEdgeDock();
        }});

        connectSignal(w.frameGeometryChanged || w.geometryChanged, function () {{
            placeEdgeDock();
        }});

        connectSignal(w.outputChanged, function () {{
            if (!dragging) {{
                snapAttempts = 0;
                placeEdgeDock();
            }}
        }});

        connectSignal(w.keepAboveChanged, function () {{
            if (!w.deleted && !w.keepAbove) {{
                try {{ w.keepAbove = true; }} catch (e) {{}}
            }}
        }});
    }}

    function attachMiniPanel(w) {{
        if (!w || w.deleted || w._historiaMiniAttached) {{
            return;
        }}
        w._historiaMiniAttached = true;

        let applying = false;
        let dragging = false;
        let snapAttempts = 0;
        let lastW = 0;
        let lastH = 0;
        let placedThisWindow = false;

        function placeMiniPanel(isResize) {{
            if (applying || dragging || !w || w.deleted) {{
                return;
            }}
            const g = getGeom(w);
            if (!g || g.width <= 0 || g.height <= 0) {{
                return;
            }}

            const sizeChanged = (
                lastW > 0
                && (Math.abs(g.width - lastW) > 1 || Math.abs(g.height - lastH) > 1)
            );
            if (sizeChanged || !placedThisWindow) {{
                snapAttempts = 0;
            }}

            const area = getScreenArea(w, miniUserMoved ? miniOutputName : edgeOutputName);
            let targetX;
            let targetY;

            if (!miniUserMoved) {{
                const anchorLeftX = area.x + area.width - CFG.edgeHandleWidth - CFG.dockGap;
                const centerY = (edgeCenterY !== null)
                    ? edgeCenterY
                    : (area.y + area.height / 2.0);
                targetX = Math.round(anchorLeftX - g.width);
                if ((isResize || sizeChanged) && placedThisWindow && miniSavedBottomY !== null) {{
                    targetY = Math.round(miniSavedBottomY - g.height);
                }} else {{
                    targetY = Math.round(centerY - g.height / 2.0);
                }}
            }} else if (miniSavedCenterX !== null && miniSavedBottomY !== null) {{
                targetX = Math.round(miniSavedCenterX - g.width / 2.0);
                targetY = Math.round(miniSavedBottomY - g.height);
            }} else {{
                targetX = Math.round(g.x);
                targetY = Math.round(g.y);
            }}

            const minX = area.x + 4;
            const maxX = area.x + area.width - g.width - 4;
            if (maxX >= minX) {{
                targetX = Math.max(minX, Math.min(targetX, maxX));
            }}
            const minY = area.y + 4;
            const maxY = area.y + area.height - g.height - 4;
            if (maxY >= minY) {{
                targetY = Math.max(minY, Math.min(targetY, maxY));
            }}

            lastW = g.width;
            lastH = g.height;
            miniSavedCenterX = targetX + g.width / 2.0;
            miniSavedBottomY = targetY + g.height;
            placedThisWindow = true;

            if (Math.abs(g.x - targetX) <= 2 && Math.abs(g.y - targetY) <= 2) {{
                reportRect("mini", g);
                return;
            }}
            if (snapAttempts >= 6) {{
                reportRect("mini", g);
                return;
            }}

            snapAttempts += 1;
            applying = true;
            try {{
                applyOverlayFlags(w);
                setGeom(w, {{ x: targetX, y: targetY, width: g.width, height: g.height }});
            }} finally {{
                applying = false;
            }}
            reportRect("mini", getGeom(w) || {{ x: targetX, y: targetY, width: g.width, height: g.height }});
        }}

        applyOverlayFlags(w);
        placeMiniPanel(false);

        connectSignal(w.closed, function () {{
            reportRect("mini", null);
        }});
        connectSignal(w.minimizedChanged, function () {{
            reportRect("mini", w.minimized ? null : getGeom(w));
        }});

        connectSignal(w.interactiveMoveResizeStarted || w.clientStartUserMovedResized, function () {{
            dragging = true;
        }});

        connectSignal(w.interactiveMoveResizeFinished || w.clientFinishUserMovedResized, function () {{
            dragging = false;
            miniUserMoved = true;
            snapAttempts = 0;
            try {{
                if (w.output && w.output.name) {{
                    miniOutputName = w.output.name;
                }}
            }} catch (e) {{}}
            const g = getGeom(w);
            if (g && g.width > 0 && g.height > 0) {{
                lastW = g.width;
                lastH = g.height;
                miniSavedCenterX = g.x + g.width / 2.0;
                miniSavedBottomY = g.y + g.height;
                placedThisWindow = true;
                reportRect("mini", g);
            }}
        }});

        connectSignal(w.frameGeometryChanged || w.geometryChanged, function () {{
            const g = getGeom(w);
            const isResize = !!(
                g && lastW > 0
                && (Math.abs(g.width - lastW) > 1 || Math.abs(g.height - lastH) > 1)
            );
            placeMiniPanel(isResize);
        }});

        connectSignal(w.keepAboveChanged, function () {{
            if (!w.deleted && !w.keepAbove) {{
                try {{ w.keepAbove = true; }} catch (e) {{}}
            }}
        }});
    }}

    function attachMainWindow(w) {{
        if (!w || w.deleted || w._historiaMainAttached) {{
            return;
        }}
        w._historiaMainAttached = true;

        function syncMain() {{
            if (!w || w.deleted || w.minimized || !w.active) {{
                reportRect("main", null);
                return;
            }}
            reportRect("main", getGeom(w));
        }}

        syncMain();
        connectSignal(w.activeChanged, syncMain);
        connectSignal(w.minimizedChanged, syncMain);
        connectSignal(w.frameGeometryChanged || w.geometryChanged, syncMain);
        connectSignal(w.closed, function () {{
            reportRect("main", null);
        }});
    }}

    function inspectWindow(w) {{
        if (!isOurProcess(w)) {{
            return;
        }}
        const title = windowCaption(w);
        if (title === CFG.edgeTitle) {{
            attachEdgeDock(w);
        }} else if (title === CFG.miniTitle) {{
            attachMiniPanel(w);
        }} else if (title === CFG.mainTitle) {{
            attachMainWindow(w);
        }}
    }}

    function trackWindow(w) {{
        if (!isOurProcess(w)) {{
            return;
        }}
        inspectWindow(w);
        if (!w._historiaCaptionHooked) {{
            w._historiaCaptionHooked = true;
            connectSignal(w.captionChanged, function () {{
                inspectWindow(w);
            }});
        }}
    }}

    connectSignal(workspace.windowAdded || workspace.clientAdded, trackWindow);

    const existing = getWindows();
    for (let i = 0; i < existing.length; i++) {{
        trackWindow(existing[i]);
    }}
}})();
"""


class _KWinRectReceiver(QObject):
    """Receives live window rectangles from KWin over session D-Bus."""

    @Slot(str, int, int, int, int)
    def reportRect(self, key: str, x: int, y: int, width: int, height: int) -> None:
        try:
            from agent_tools import desktop

            rect = (x, y, x + width, y + height) if (width > 0 and height > 0) else None
            desktop.set_excluded_rect(f"kwin_{key}", rect)
        except Exception:
            logger.debug("Failed to record KWin panel rect for %r", key, exc_info=True)


class KWinWaylandPanelManager:
    """Manages the persistent PID-scoped KWin script over session D-Bus."""

    def __init__(
        self,
        *,
        edge_handle_width: int = 34,
        dock_gap: int = 16,
    ) -> None:
        self._pid = os.getpid()
        self._plugin_name = f"historia_mini_panel_{self._pid}"
        self._dbus_service = f"org.historiachan.PanelGeom{self._pid}"
        self._rect_receiver: _KWinRectReceiver | None = None
        self._edge_handle_width = edge_handle_width
        self._dock_gap = dock_gap
        self._script_path: Path | None = None
        self._active = False
        self._atexit_registered = False

    @property
    def is_active(self) -> bool:
        return self._active

    def start(self) -> bool:
        """Install and start the KWin script if running under KWin Wayland."""
        if self._active:
            return True
        if not is_linux() or not is_wayland_platform():
            return False

        try:
            from PySide6.QtDBus import QDBusConnection, QDBusInterface, QDBusMessage
        except Exception:
            logger.debug("PySide6.QtDBus unavailable; skipping KWin script", exc_info=True)
            return False

        bus = QDBusConnection.sessionBus()
        if not bus.isConnected():
            return False

        iface = bus.interface()
        if iface is None or not iface.isServiceRegistered("org.kde.KWin"):
            return False

        primary_name = ""
        try:
            screen = QGuiApplication.primaryScreen()
            if screen is not None:
                primary_name = screen.name() or ""
        except Exception:
            primary_name = ""

        dbus_service = ""
        try:
            if self._rect_receiver is None:
                self._rect_receiver = _KWinRectReceiver()
            if bus.registerService(self._dbus_service) and bus.registerObject(
                _DBUS_GEOM_PATH,
                _DBUS_GEOM_IFACE,
                self._rect_receiver,
                QDBusConnection.RegisterOption.ExportAllSlots,
            ):
                dbus_service = self._dbus_service
        except Exception:
            logger.debug("Could not register D-Bus panel rect receiver", exc_info=True)

        script_src = build_kwin_panel_script(
            pid=self._pid,
            edge_handle_width=self._edge_handle_width,
            dock_gap=self._dock_gap,
            primary_screen_name=primary_name,
            dbus_service=dbus_service,
        )

        script_path = Path(tempfile.gettempdir()) / f"{self._plugin_name}.js"
        try:
            script_path.write_text(script_src, encoding="utf-8")
            self._script_path = script_path
        except OSError:
            logger.warning("Failed to write KWin helper script to %s", script_path, exc_info=True)
            return False

        scripting = QDBusInterface(
            "org.kde.KWin",
            "/Scripting",
            "org.kde.kwin.Scripting",
            bus,
        )
        if not scripting.isValid():
            self._cleanup_file()
            return False

        # Clean up any leftover script with the same plugin name.
        try:
            scripting.call("unloadScript", self._plugin_name)
        except Exception:
            pass

        reply = scripting.call("loadScript", str(script_path), self._plugin_name)
        if reply.type() == QDBusMessage.MessageType.ErrorMessage:
            logger.warning(
                "KWin loadScript failed: %s", reply.errorMessage()
            )
            self._cleanup_file()
            return False

        args = reply.arguments()
        script_id = int(args[0]) if args and isinstance(args[0], int) else -1
        if script_id < 0:
            logger.warning("KWin loadScript returned invalid id: %r", args)
            self._cleanup_file()
            return False

        started = False
        # Plasma 6 uses /Scripting/Script<id>, Plasma 5 uses /<id>.
        for obj_path in (f"/Scripting/Script{script_id}", f"/{script_id}"):
            script_iface = QDBusInterface(
                "org.kde.KWin",
                obj_path,
                "org.kde.kwin.Script",
                bus,
            )
            if script_iface.isValid():
                run_reply = script_iface.call("run")
                if run_reply.type() != QDBusMessage.MessageType.ErrorMessage:
                    started = True
                    break

        if not started:
            start_reply = scripting.call("start")
            started = start_reply.type() != QDBusMessage.MessageType.ErrorMessage

        if not started:
            logger.warning("KWin script loaded (id=%d) but failed to start", script_id)
            try:
                scripting.call("unloadScript", self._plugin_name)
            except Exception:
                pass
            self._cleanup_file()
            return False

        self._active = True
        if not self._atexit_registered:
            atexit.register(self.shutdown)
            self._atexit_registered = True

        logger.info("KWin Wayland panel helper active (plugin=%s, id=%d)", self._plugin_name, script_id)
        return True

    def shutdown(self) -> None:
        was_active = self._active
        self._active = False

        if was_active:
            try:
                from PySide6.QtDBus import QDBusConnection, QDBusInterface

                bus = QDBusConnection.sessionBus()
                if bus.isConnected():
                    scripting = QDBusInterface(
                        "org.kde.KWin",
                        "/Scripting",
                        "org.kde.kwin.Scripting",
                        bus,
                    )
                    if scripting.isValid():
                        scripting.call("unloadScript", self._plugin_name)
            except Exception:
                logger.debug("KWin script unload failed during shutdown", exc_info=True)

        try:
            from PySide6.QtDBus import QDBusConnection

            bus = QDBusConnection.sessionBus()
            if bus.isConnected():
                bus.unregisterObject(_DBUS_GEOM_PATH)
                bus.unregisterService(self._dbus_service)
        except Exception:
            pass

        try:
            from agent_tools import desktop

            for key in ("kwin_edge", "kwin_mini", "kwin_main"):
                desktop.set_excluded_rect(key, None)
        except Exception:
            pass

        self._cleanup_file()

    def _cleanup_file(self) -> None:
        path = self._script_path
        self._script_path = None
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


# ============================================================
# HYPRLAND WAYLAND HELPER (OPTIONAL)
# ============================================================

def is_hyprland_wayland() -> bool:
    return (
        is_linux()
        and is_wayland_platform()
        and bool(os.environ.get("HYPRLAND_INSTANCE_SIGNATURE"))
        and shutil.which("hyprctl") is not None
    )


def apply_hyprland_panel_geometry(title: str, pos: QPoint, *, pin: bool = True) -> bool:
    """Float, pin (always-on-top + all workspaces), and move a window on Hyprland."""
    if not is_hyprland_wayland() or not title:
        return False

    selector = f"title:^{title}$"
    cmds = [
        f"dispatch setfloating {selector}",
        f"dispatch movewindowpixel exact {int(pos.x())} {int(pos.y())},{selector}",
    ]
    if pin:
        cmds.append(f"dispatch pin {selector}")

    try:
        subprocess.run(
            ["hyprctl", "--batch", " ; ".join(cmds)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=1.5,
            check=False,
        )
        return True
    except Exception:
        logger.debug("hyprctl positioning failed for %r", title, exc_info=True)
        return False


# ============================================================
# UNIFIED LINUX PANEL CONTROLLER
# ============================================================

class LinuxPanelHelper:
    """Coordinates Linux Wayland (KWin/Hyprland) and X11/XCB overlay helpers."""

    def __init__(self, *, edge_handle_width: int = 34, dock_gap: int = 16) -> None:
        self._kwin = KWinWaylandPanelManager(
            edge_handle_width=edge_handle_width,
            dock_gap=dock_gap,
        )
        self._started = False

    @property
    def kwin_active(self) -> bool:
        return self._kwin.is_active

    def start(self) -> None:
        if self._started or not is_linux():
            return
        self._started = True
        if is_wayland_platform():
            if not self._kwin.start() and not is_hyprland_wayland():
                logger.info(
                    "Running on Linux Wayland without KWin/Hyprland helper; "
                    "if panel placement or always-on-top is restricted by your "
                    "compositor, launch with QT_QPA_PLATFORM=xcb."
                )

    def on_panel_shown(self, widget, target_pos: QPoint | None = None) -> None:
        """Apply post-show Linux WM hints & positioning for a panel widget."""
        if not is_linux():
            return

        if is_xcb_platform():
            try:
                apply_x11_panel_hints(int(widget.winId()))
            except Exception:
                logger.debug("Failed to read winId for X11 hints", exc_info=True)
            if target_pos is not None:
                widget.move(target_pos)
        elif is_wayland_platform():
            if not self._kwin.is_active and not self._started:
                self.start()
            if not self._kwin.is_active and is_hyprland_wayland() and target_pos is not None:
                apply_hyprland_panel_geometry(widget.windowTitle(), target_pos, pin=True)

    def shutdown(self) -> None:
        self._kwin.shutdown()
