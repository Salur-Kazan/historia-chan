"""Desktop vision and mouse/keyboard control tools for Historia's agent loop.

Exposes two separately toggleable tools in the ``Agent Tools`` UI tab:

* ``desktop_view``  — Read-only screen capture (full desktop or zoomed region)
  with an optional subtle 0..1000 coordinate grid overlay so multimodal models
  (e.g. Gemma 4 with ``--mmproj``) can read UI elements and pinpoint click
  coordinates accurately.
* ``desktop_input`` — Mouse and keyboard automation (click, double-click,
  right-click, move, drag, scroll, type text, press keys/hotkeys, wait).

All coordinates use a resolution-independent ``0..1000`` normalized grid
(``(0, 0)`` = top-left of the screen, ``(1000, 1000)`` = bottom-right), which
stays consistent even when screenshots are resized before being sent to the
model or cropped to a zoomed region.

Platform support:
  * **Linux / Wayland (KDE Plasma, wlroots)**:
    - Screenshots via ``spectacle`` (KDE) or ``grim`` (wlroots), falling back
      to ``gnome-screenshot`` / ``PIL.ImageGrab``.
    - Mouse & keyboard via Linux ``/dev/uinput`` (``evdev.UInput``), which
      works across native Wayland and XWayland apps without permission popups.
    - Arbitrary UTF-8 / non-US keyboard layout text via ``wl-copy`` + ``Ctrl+V``
      so layouts such as Turkish Q type characters like ``i``/``ı``/``ş``
      accurately, falling back to keycode typing when ``wl-copy`` is absent.
  * **Windows / macOS / Linux X11**:
    - Screenshots via ``PIL.ImageGrab``.
    - Mouse & keyboard via ``pynput``.
"""

from __future__ import annotations

import atexit
import logging
import math
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# TOOL REGISTRATION METADATA
# ──────────────────────────────────────────────────────────────

TOOL_NAMES: frozenset[str] = frozenset({"desktop_view", "desktop_input"})

#: Both desktop tools are stateful: calling ``desktop_view()`` again after an
#: action (or pressing the same key/scrolling twice) is normal and expected.
STATEFUL_TOOL_NAMES: frozenset[str] = TOOL_NAMES

TOOL_INFO: tuple[dict, ...] = (
    {
        "name": "desktop_view",
        "label": "Screen Vision",
        "description": (
            "Take a screenshot of the screen or zoom into a specific area "
            "with a fine 0-1000 coordinate grid and exact OCR text coordinates "
            "so Historia can see windows, buttons, and text accurately."
        ),
        "default_enabled": True,
        "prompt_line": (
            "desktop_view(find_text, center, region, grid, wait_seconds)  "
            "capture the user's screen (with exact OCR coordinates of visible "
            "text), search for text on screen, or zoom into center=[x, y]"
        ),
        "usage_note": (
            "When she needs to look at what is on the user's screen, she calls "
            "desktop_view. Each screenshot also returns exact (x, y) centers "
            "for visible on-screen text (0,0 top-left to 1000,1000 bottom-right; "
            "smaller Y is UP/higher, larger Y is DOWN/lower). To locate a "
            "specific label or game quickly, she can pass find_text='...'. For "
            "small icon-only buttons with no text, she zooms in first with "
            "desktop_view(center=[x, y])."
        ),
    },
    {
        "name": "desktop_input",
        "label": "Desktop Control (Mouse & Keyboard)",
        "description": (
            "Click or type into UI elements by visible text label or 0-1000 "
            "coordinates, move/drag/scroll the mouse, press keys or hotkeys, "
            "and wait briefly between GUI steps."
        ),
        "default_enabled": True,
        "prompt_line": (
            "desktop_input(action, target_text, x, y, text, key, press_enter, ...)  "
            "control mouse and keyboard by visible text label or 0-1000 coords"
        ),
        "usage_note": (
            "Whenever a target has visible text (such as 'Search by name', "
            "'Total War: WARHAMMER III', 'Victoria 3', or 'PLAY'), she prefers "
            "passing target_text='...' to desktop_input (or using the exact "
            "(x, y) returned by desktop_view's OCR list) instead of guessing "
            "coordinates by eye. For example, desktop_input(action='type', "
            "target_text='Search by name', text='Total War', press_enter=true) "
            "clicks the search box precisely, types, and presses Enter in one "
            "call. For icon-only targets without text, she uses (x, y) coords "
            "(remembering smaller Y moves UP and larger Y moves DOWN) and "
            "checks the post-click close-up crosshair to verify or adjust."
        ),
    },
)

#: Screenshot encoding defaults for agent loop (sharp enough for UI text,
#: compact enough for fast multi-turn local vision inference).
SCREENSHOT_MAX_SIDE = 1440
SCREENSHOT_JPEG_QUALITY = 88

#: Default span (in 0..1000 units) for ``desktop_view(center=[x, y])`` and
#: post-click verification close-ups.
DEFAULT_ZOOM_SPAN = 240
POST_CLICK_PREVIEW_SPAN = 260
POST_CLICK_PREVIEW_MAX_SIDE = 900
#: Maximum allowed wait duration in a single tool call.
MAX_WAIT_SECONDS = 10.0

#: Remember the most recent pointer click so the next screenshot can show a
#: subtle crosshair marker if it happened recently.
_last_action_lock = threading.Lock()
_last_pointer_pos: tuple[int, int] | None = None
_last_pointer_time: float = 0.0
_LAST_MARKER_TTL_SECONDS = 25.0

#: Thread-safe registry of Historia's own on-screen UI rectangles
#: ``{key: (x1, y1, x2, y2)}`` in screen pixels, excluded from both OCR and
#: screenshots sent to the LLM so Historia never clicks her own Mini Panel,
#: Edge Dock, or foreground Chat Window.
_excluded_rects_lock = threading.Lock()
_excluded_rects: dict[str, tuple[int, int, int, int]] = {}
_EXCLUDED_RECT_PADDING_PX = 8


def set_excluded_rect(
    key: str,
    rect: tuple[int, int, int, int] | None,
) -> None:
    """Register or clear a screen-pixel rectangle ``(x1, y1, x2, y2)`` for one
    of Historia's own UI panels so it is masked out of screenshots and OCR."""
    k = str(key or "").strip()
    if not k:
        return
    with _excluded_rects_lock:
        if rect is None:
            _excluded_rects.pop(k, None)
            return
        x1, y1, x2, y2 = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
        if x2 <= x1 or y2 <= y1:
            _excluded_rects.pop(k, None)
            return
        _excluded_rects[k] = (x1, y1, x2, y2)


def get_excluded_rects() -> list[tuple[int, int, int, int]]:
    """Return active excluded panel rectangles in screen pixels.

    Authoritative compositor rects (``kwin_<panel>``) automatically supersede
    Qt fallback rects (``qt_<panel>``) for the same panel.
    """
    with _excluded_rects_lock:
        snapshot = dict(_excluded_rects)

    kwin_panels = {
        key[len("kwin_"):]
        for key in snapshot
        if key.startswith("kwin_")
    }
    rects: list[tuple[int, int, int, int]] = []
    for key, rect in snapshot.items():
        if key.startswith("qt_") and key[len("qt_"):] in kwin_panels:
            continue
        rects.append(rect)
    return rects


def _mask_excluded_regions(
    full_img: Image.Image,
    *,
    add_label: bool = False,
) -> Image.Image:
    """Mask Historia's own visible panels out of ``full_img``.

    * With ``add_label=False`` (used before OCR), masked areas are solid dark
      fill with zero text so RapidOCR cannot read status text like
      ``Clicking "Victoria 3"...`` from Historia's Mini Panel.
    * With ``add_label=True`` (used for screenshots shown to the LLM), draws a
      subtle border and small ``Historia UI (excluded)`` label so the model
      understands why that area is blanked out.
    """
    rects = get_excluded_rects()
    if not rects:
        return full_img

    w, h = full_img.size
    masked = full_img.copy()
    draw = ImageDraw.Draw(masked)
    pad = _EXCLUDED_RECT_PADDING_PX
    label_font = _load_overlay_font(12) if add_label else None

    for rx1, ry1, rx2, ry2 in rects:
        x1 = max(0, rx1 - pad)
        y1 = max(0, ry1 - pad)
        x2 = min(w - 1, rx2 + pad)
        y2 = min(h - 1, ry2 + pad)
        if x2 <= x1 + 4 or y2 <= y1 + 4:
            continue
        draw.rectangle([x1, y1, x2, y2], fill=(18, 20, 26))
        if add_label:
            draw.rectangle([x1, y1, x2, y2], outline=(62, 72, 88), width=2)
            if (x2 - x1) >= 130 and (y2 - y1) >= 28 and label_font is not None:
                draw.text(
                    (x1 + 8, y1 + 6),
                    "Historia UI (excluded)",
                    font=label_font,
                    fill=(120, 134, 152),
                )
    return masked


def _point_in_excluded_rect(
    nx: int,
    ny: int,
    screen_w: int,
    screen_h: int,
) -> bool:
    """Return True if normalized ``(nx, ny)`` lands inside an excluded panel."""
    rects = get_excluded_rects()
    if not rects or screen_w <= 0 or screen_h <= 0:
        return False
    px = (max(0, min(1000, nx)) / 1000.0) * screen_w
    py = (max(0, min(1000, ny)) / 1000.0) * screen_h
    for rx1, ry1, rx2, ry2 in rects:
        if rx1 <= px <= rx2 and ry1 <= py <= ry2:
            return True
    return False


def _record_pointer_pos(x: int, y: int) -> None:
    global _last_pointer_pos, _last_pointer_time
    with _last_action_lock:
        _last_pointer_pos = (int(x), int(y))
        _last_pointer_time = time.monotonic()


def _recent_pointer_pos() -> tuple[int, int] | None:
    with _last_action_lock:
        if _last_pointer_pos is None:
            return None
        if time.monotonic() - _last_pointer_time > _LAST_MARKER_TTL_SECONDS:
            return None
        return _last_pointer_pos


def _sleep_interruptible(
    seconds: float,
    abort_event: threading.Event | None = None,
) -> bool:
    """Sleep up to ``seconds``; return True if aborted early."""
    duration = max(0.0, float(seconds))
    if duration <= 0.0:
        return bool(abort_event is not None and abort_event.is_set())
    if abort_event is None:
        time.sleep(duration)
        return False
    return bool(abort_event.wait(timeout=duration))


def _clamp_coord(value: Any, name: str) -> int:
    try:
        num = int(round(float(value)))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid coordinate for {name}: {value!r}") from exc
    return max(0, min(1000, num))


# ──────────────────────────────────────────────────────────────
# OPENAI-STYLE TOOL SCHEMAS
# ──────────────────────────────────────────────────────────────

def get_tool_schemas() -> list[dict]:
    """OpenAI-style schemas for ``desktop_view`` and ``desktop_input``."""
    return [
        {
            "type": "function",
            "function": {
                "name": "desktop_view",
                "description": (
                    "Capture a screenshot of the user's screen (or a zoomed-in "
                    "region of it) so you can inspect the current desktop, "
                    "windows, buttons, and text. Returns the image with a "
                    "0-1000 coordinate grid (0,0 is top-left; 1000,1000 is "
                    "bottom-right) that matches desktop_input coordinates."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "find_text": {
                            "type": "string",
                            "description": (
                                "Optional text to search for on screen (e.g. "
                                "'Search by name', 'Warhammer', 'PLAY'). "
                                "Highlights every match in green and returns "
                                "exact 0-1000 (x, y) center coordinates."
                            ),
                        },
                        "center": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": (
                                "Quick zoom around a target point [x, y] in "
                                "0-1000 screen coordinates (e.g. [120, 160]). "
                                "Produces a ~4x magnified crop with a fine "
                                "20-unit global coordinate grid—use this "
                                "before clicking small buttons, search bars, "
                                "or list rows."
                            ),
                        },
                        "zoom_span": {
                            "type": "integer",
                            "description": (
                                "Optional width/height in 0-1000 units when "
                                "using center=[x, y] (default 240, range "
                                "100-500). Smaller values zoom in closer."
                            ),
                        },
                        "region": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": (
                                "Optional explicit crop/zoom box "
                                "[x1, y1, x2, y2] in 0-1000 normalized screen "
                                "coordinates. Omit both center and region to "
                                "capture the full screen."
                            ),
                        },
                        "grid": {
                            "type": "boolean",
                            "description": (
                                "Overlay a subtle 0-1000 coordinate grid on "
                                "the screenshot to help read exact click "
                                "coordinates (default true)."
                            ),
                        },
                        "wait_seconds": {
                            "type": "number",
                            "description": (
                                "Optional delay in seconds (0 to 10) before "
                                "taking the screenshot, useful right after "
                                "launching an app or clicking a button so "
                                "the UI has time to update."
                            ),
                        },
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "desktop_input",
                "description": (
                    "Control the mouse and keyboard on the user's computer. "
                    "All x/y coordinates use the 0-1000 normalized screen "
                    "grid shown by desktop_view (0,0 top-left; 1000,1000 "
                    "bottom-right)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": [
                                "click",
                                "double_click",
                                "right_click",
                                "middle_click",
                                "move",
                                "drag",
                                "scroll",
                                "type",
                                "press",
                                "wait",
                            ],
                            "description": (
                                "Action to perform: 'click', 'double_click', "
                                "'right_click', 'middle_click', 'move', "
                                "'drag', 'scroll', 'type', 'press', or 'wait'."
                            ),
                        },
                        "target_text": {
                            "type": "string",
                            "description": (
                                "PREFERRED for any button, search bar, menu, "
                                "or list item with visible text (e.g. "
                                "'Search by name', 'WARHAMMER III', 'PLAY'). "
                                "Uses live OCR to locate the exact text on "
                                "screen and click dead-center on it (no "
                                "coordinate guessing needed)."
                            ),
                        },
                        "offset_x": {
                            "type": "integer",
                            "description": (
                                "Optional horizontal offset in 0-1000 units "
                                "added to target_text's center (e.g. +40 to "
                                "click a text field to the right of a label)."
                            ),
                        },
                        "offset_y": {
                            "type": "integer",
                            "description": (
                                "Optional vertical offset in 0-1000 units "
                                "added to target_text's center (negative=UP, "
                                "positive=DOWN)."
                            ),
                        },
                        "x": {
                            "type": "integer",
                            "description": (
                                "Horizontal coordinate 0-1000 (0=left, "
                                "1000=right). Required for click/move/drag "
                                "when target_text is not given; optional "
                                "hint to disambiguate duplicate target_text."
                            ),
                        },
                        "y": {
                            "type": "integer",
                            "description": (
                                "Vertical coordinate 0-1000 (0=top, "
                                "1000=bottom; smaller Y is UP, larger Y is "
                                "DOWN). Required for click/move/drag when "
                                "target_text is not given."
                            ),
                        },
                        "end_x": {
                            "type": "integer",
                            "description": "Ending X coordinate (0-1000) for 'drag'.",
                        },
                        "end_y": {
                            "type": "integer",
                            "description": "Ending Y coordinate (0-1000) for 'drag'.",
                        },
                        "text": {
                            "type": "string",
                            "description": "Text to type for action='type'.",
                        },
                        "clear_first": {
                            "type": "boolean",
                            "description": (
                                "For action='type': select all (Ctrl+A) and "
                                "clear the field before typing (default false)."
                            ),
                        },
                        "press_enter": {
                            "type": "boolean",
                            "description": (
                                "For action='type': press Enter right after "
                                "typing the text (default false)."
                            ),
                        },
                        "key": {
                            "type": "string",
                            "description": (
                                "Key or hotkey combo for action='press', e.g. "
                                "'enter', 'escape', 'tab', 'backspace', "
                                "'up', 'down', 'ctrl+a', 'ctrl+l', 'alt+tab', "
                                "'super', 'f5'."
                            ),
                        },
                        "amount": {
                            "type": "integer",
                            "description": (
                                "Scroll notches for action='scroll'. Negative "
                                "scrolls down, positive scrolls up (default -3)."
                            ),
                        },
                        "seconds": {
                            "type": "number",
                            "description": (
                                "Duration in seconds for action='wait' "
                                "(default 1.0, max 10.0)."
                            ),
                        },
                    },
                    "required": ["action"],
                },
            },
        },
    ]


def handles(tool_name: str) -> bool:
    return tool_name in TOOL_NAMES


def format_status(tool_name: str, arguments: dict) -> str:
    """Short human-readable status line for the UI while a tool executes."""
    if tool_name == "desktop_view":
        wait_s = arguments.get("wait_seconds")
        region = arguments.get("region")
        center = arguments.get("center")
        find_text = str(arguments.get("find_text") or "").strip()
        if find_text:
            short = find_text if len(find_text) <= 28 else find_text[:25] + "..."
            return f'Finding "{short}" on screen...'
        if center:
            return f"Zooming in around {center}..."
        if region:
            return "Zooming into screen region..."
        if wait_s and float(wait_s) >= 0.5:
            return f"Waiting {float(wait_s):.1f}s & taking screenshot..."
        return "Taking screenshot..."

    if tool_name == "desktop_input":
        action = str(arguments.get("action") or "").strip().lower()
        target_text = str(arguments.get("target_text") or "").strip()
        x = arguments.get("x")
        y = arguments.get("y")
        if target_text:
            short_t = target_text if len(target_text) <= 26 else target_text[:23] + "..."
            coord = f' "{short_t}"'
        else:
            coord = f" ({x}, {y})" if x is not None and y is not None else ""
        if action == "click":
            return f"Clicking{coord}..."
        if action == "double_click":
            return f"Double-clicking{coord}..."
        if action == "right_click":
            return f"Right-clicking{coord}..."
        if action == "middle_click":
            return f"Middle-clicking{coord}..."
        if action == "move":
            return f"Moving mouse{coord}..."
        if action == "drag":
            return f"Dragging mouse{coord}..."
        if action == "scroll":
            amt = arguments.get("amount", -3)
            direction = "up" if (isinstance(amt, (int, float)) and amt > 0) else "down"
            return f"Scrolling {direction}..."
        if action == "type":
            txt = str(arguments.get("text") or "")
            short = txt if len(txt) <= 28 else txt[:25] + "..."
            return f'Typing "{short}"...'
        if action == "press":
            key = str(arguments.get("key") or "").strip()
            return f"Pressing {key or 'key'}..."
        if action == "wait":
            secs = arguments.get("seconds", 1.0)
            try:
                return f"Waiting {float(secs):.1f}s..."
            except (TypeError, ValueError):
                return "Waiting..."
        return "Controlling desktop..."

    return f"Running {tool_name}..."


# ──────────────────────────────────────────────────────────────
# SCREEN CAPTURE BACKENDS
# ──────────────────────────────────────────────────────────────

def _is_wayland_session() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    return bool(
        os.environ.get("WAYLAND_DISPLAY")
        or os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
    )


def _capture_with_cli(cmd: list[str], out_path: str, timeout: float = 12.0) -> Image.Image:
    completed = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if completed.returncode != 0 or not os.path.isfile(out_path):
        err = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"{cmd[0]} failed (rc={completed.returncode}): {err}")
    with Image.open(out_path) as im:
        return im.convert("RGB")


def capture_full_screen() -> Image.Image:
    """Capture the full desktop as an RGB PIL Image across Wayland/X11/Windows."""
    errors: list[str] = []

    if _is_wayland_session():
        fd, tmp_path = tempfile.mkstemp(prefix="historia_shot_", suffix=".png")
        os.close(fd)
        try:
            # 1. KDE Plasma native capture (non-interactive, includes pointer, no notification)
            if shutil.which("spectacle"):
                try:
                    return _capture_with_cli(
                        ["spectacle", "-b", "-n", "-f", "-p", "-o", tmp_path],
                        tmp_path,
                    )
                except Exception as exc:
                    errors.append(f"spectacle: {exc}")

            # 2. wlroots compositors (Sway, Hyprland, etc.)
            if shutil.which("grim"):
                try:
                    return _capture_with_cli(["grim", tmp_path], tmp_path)
                except Exception as exc:
                    errors.append(f"grim: {exc}")

            # 3. GNOME fallback
            if shutil.which("gnome-screenshot"):
                try:
                    return _capture_with_cli(
                        ["gnome-screenshot", "-f", tmp_path],
                        tmp_path,
                    )
                except Exception as exc:
                    errors.append(f"gnome-screenshot: {exc}")
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    # Fallback / primary for Windows, macOS, and Linux X11
    try:
        from PIL import ImageGrab

        try:
            im = ImageGrab.grab(all_screens=True)
        except TypeError:
            im = ImageGrab.grab()
        return im.convert("RGB")
    except Exception as exc:
        errors.append(f"ImageGrab: {exc}")

    detail = "; ".join(errors) if errors else "no capture backend available"
    raise RuntimeError(f"Could not capture the screen ({detail})")


# ──────────────────────────────────────────────────────────────
# COORDINATE GRID & MARKER OVERLAY (SENT ONLY TO THE MODEL)
# ──────────────────────────────────────────────────────────────

def _load_overlay_font(size: int) -> ImageFont.ImageFont:
    candidates = (
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf",
        "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
    )
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _choose_grid_steps(span: int) -> tuple[int, int]:
    """Return ``(major_step, minor_step)`` in 0..1000 units for ``span``."""
    if span <= 160:
        return (20, 10)
    if span <= 320:
        return (20, 10)
    if span <= 600:
        return (50, 25)
    return (100, 50)


def _draw_badge(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    font: ImageFont.ImageFont,
    bg: tuple[int, int, int, int],
    fg: tuple[int, int, int, int],
    w: int,
    h: int,
    pad_x: int = 2,
    pad_y: int = 1,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    bx = max(1, min(w - tw - pad_x * 2 - 2, x))
    by = max(1, min(h - th - pad_y * 2 - 2, y))
    draw.rectangle(
        [bx, by, bx + tw + pad_x * 2, by + th + pad_y * 2],
        fill=bg,
    )
    draw.text((bx + pad_x - bbox[0], by + pad_y - bbox[1]), text, font=font, fill=fg)


def _draw_coordinate_overlay(
    image: Image.Image,
    region_norm: tuple[int, int, int, int],
    show_grid: bool = True,
    last_pointer: tuple[int, int] | None = None,
    highlight_matches: list[dict] | None = None,
) -> Image.Image:
    """Draw a high-precision 0-1000 coordinate grid + optional click crosshair.

    * Labels always use GLOBAL 0..1000 coordinates even on zoomed crops, so
      the model can pass read coordinates straight to ``desktop_input``.
    * Major lines are labeled on ALL FOUR edges (top, bottom, left, right),
      with subtler minor lines halfway between them, plus faint ``x,y`` tags
      at sparse interior intersections so the model doesn't have to trace
      across the whole image.
    """
    x1_n, y1_n, x2_n, y2_n = region_norm
    span_x = max(1, x2_n - x1_n)
    span_y = max(1, y2_n - y1_n)

    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = base.size

    def _to_px(nx: float, ny: float) -> tuple[int, int]:
        px = int(round(((nx - x1_n) / span_x) * (w - 1)))
        py = int(round(((ny - y1_n) / span_y) * (h - 1)))
        return px, py

    if show_grid:
        major_x, minor_x = _choose_grid_steps(span_x)
        major_y, minor_y = _choose_grid_steps(span_y)

        font_size = max(11, min(15, int(min(w, h) / 58)))
        small_size = max(9, font_size - 2)
        font = _load_overlay_font(font_size)
        small_font = _load_overlay_font(small_size)

        major_dark = (0, 0, 0, 85)
        major_light = (0, 235, 220, 110)
        minor_light = (0, 220, 210, 48)
        badge_bg = (10, 14, 22, 195)
        badge_fg = (185, 255, 245, 245)
        minor_bg = (10, 14, 22, 135)
        minor_fg = (150, 220, 212, 200)
        inner_bg = (10, 14, 22, 125)
        inner_fg = (180, 255, 245, 175)

        # Minor vertical lines
        first_mx = int(math.ceil(x1_n / minor_x) * minor_x)
        for gx in range(first_mx, x2_n + 1, minor_x):
            if gx <= x1_n or gx >= x2_n or (gx % major_x == 0):
                continue
            px, _ = _to_px(gx, y1_n)
            draw.line([(px, 0), (px, h)], fill=minor_light, width=1)
            # Show minor tick numbers on full screen (50, 150, ...) for finer reading
            if span_x >= 600:
                label = str(gx)
                bbox = draw.textbbox((0, 0), label, font=small_font)
                tw = bbox[2] - bbox[0]
                _draw_badge(draw, px - tw // 2 - 2, 2, label, small_font, minor_bg, minor_fg, w, h, pad_x=1, pad_y=1)

        # Minor horizontal lines
        first_my = int(math.ceil(y1_n / minor_y) * minor_y)
        for gy in range(first_my, y2_n + 1, minor_y):
            if gy <= y1_n or gy >= y2_n or (gy % major_y == 0):
                continue
            _, py = _to_px(x1_n, gy)
            draw.line([(0, py), (w, py)], fill=minor_light, width=1)
            if span_y >= 600:
                label = str(gy)
                bbox = draw.textbbox((0, 0), label, font=small_font)
                th = bbox[3] - bbox[1]
                _draw_badge(draw, 2, py - th // 2 - 1, label, small_font, minor_bg, minor_fg, w, h, pad_x=1, pad_y=1)

        # Major vertical lines + top & bottom labels
        major_xs: list[int] = []
        first_x = int(math.ceil(x1_n / major_x) * major_x)
        for gx in range(first_x, x2_n + 1, major_x):
            if gx <= x1_n or gx >= x2_n:
                continue
            major_xs.append(gx)
            px, _ = _to_px(gx, y1_n)
            draw.line([(px + 1, 0), (px + 1, h)], fill=major_dark, width=1)
            draw.line([(px, 0), (px, h)], fill=major_light, width=1)

            label = str(gx)
            bbox = draw.textbbox((0, 0), label, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            _draw_badge(draw, px - tw // 2 - 2, 2, label, font, badge_bg, badge_fg, w, h)
            _draw_badge(draw, px - tw // 2 - 2, h - th - 6, label, font, badge_bg, badge_fg, w, h)

        # Major horizontal lines + left & right labels
        major_ys: list[int] = []
        first_y = int(math.ceil(y1_n / major_y) * major_y)
        for gy in range(first_y, y2_n + 1, major_y):
            if gy <= y1_n or gy >= y2_n:
                continue
            major_ys.append(gy)
            _, py = _to_px(x1_n, gy)
            draw.line([(0, py + 1), (w, py + 1)], fill=major_dark, width=1)
            draw.line([(0, py), (w, py)], fill=major_light, width=1)

            label = str(gy)
            bbox = draw.textbbox((0, 0), label, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            _draw_badge(draw, 2, py - th // 2 - 1, label, font, badge_bg, badge_fg, w, h)
            _draw_badge(draw, w - tw - 6, py - th // 2 - 1, label, font, badge_bg, badge_fg, w, h)

        # Sparse interior intersection labels ("x,y") so the model can read
        # coordinates right near the middle of the screen without tracing edges.
        stride_x = 3 if (span_x < 600 and len(major_xs) >= 6) else 2
        stride_y = 3 if (span_y < 600 and len(major_ys) >= 6) else 2
        for ix, gx in enumerate(major_xs):
            if ix % stride_x != 0:
                continue
            for iy, gy in enumerate(major_ys):
                if iy % stride_y != 0:
                    continue
                px, py = _to_px(gx, gy)
                if px < 45 or px > w - 65 or py < 28 or py > h - 28:
                    continue
                _draw_badge(
                    draw,
                    px + 3,
                    py + 2,
                    f"{gx},{gy}",
                    small_font,
                    inner_bg,
                    inner_fg,
                    w,
                    h,
                    pad_x=2,
                    pad_y=1,
                )

    # Draw bright green highlight boxes around OCR find_text matches
    if highlight_matches:
        hl_font = _load_overlay_font(max(11, min(14, int(min(w, h) / 55))))
        for item in highlight_matches[:10]:
            bx1, by1, bx2, by2 = item["box"]
            if bx2 < x1_n or bx1 > x2_n or by2 < y1_n or by1 > y2_n:
                continue
            p1x, p1y = _to_px(max(x1_n, bx1), max(y1_n, by1))
            p2x, p2y = _to_px(min(x2_n, bx2), min(y2_n, by2))
            draw.rectangle([p1x - 2, p1y - 2, p2x + 2, p2y + 2], outline=(0, 0, 0, 210), width=4)
            draw.rectangle([p1x - 1, p1y - 1, p2x + 1, p2y + 1], outline=(80, 255, 130, 245), width=2)
            _draw_badge(
                draw,
                p2x + 4,
                p1y - 2,
                f"({item['x']},{item['y']})",
                hl_font,
                (10, 32, 16, 220),
                (140, 255, 175, 250),
                w,
                h,
                pad_x=3,
                pad_y=1,
            )

    # Draw high-contrast target crosshair where the last pointer action landed
    if last_pointer is not None:
        lx_n, ly_n = last_pointer
        if x1_n <= lx_n <= x2_n and y1_n <= ly_n <= y2_n:
            cx, cy = _to_px(lx_n, ly_n)
            r = max(9, min(15, int(min(w, h) / 55)))
            draw.ellipse(
                [cx - r - 1, cy - r - 1, cx + r + 1, cy + r + 1],
                outline=(0, 0, 0, 220),
                width=3,
            )
            draw.ellipse(
                [cx - r, cy - r, cx + r, cy + r],
                outline=(255, 60, 140, 245),
                width=2,
            )
            draw.line([(cx - r - 6, cy), (cx + r + 6, cy)], fill=(255, 60, 140, 235), width=2)
            draw.line([(cx, cy - r - 6), (cx, cy + r + 6)], fill=(255, 60, 140, 235), width=2)
            tag_font = _load_overlay_font(max(11, min(14, int(min(w, h) / 55))))
            _draw_badge(
                draw,
                cx + r + 4,
                cy - r - 4,
                f"({lx_n},{ly_n})",
                tag_font,
                (35, 8, 22, 215),
                (255, 160, 200, 250),
                w,
                h,
                pad_x=3,
                pad_y=1,
            )

    return Image.alpha_composite(base, overlay).convert("RGB")


# ──────────────────────────────────────────────────────────────
# LOCAL CPU OCR ENGINE (EXACT PIXEL TEXT GROUNDING)
# ──────────────────────────────────────────────────────────────

_ocr_lock = threading.Lock()
_ocr_engine: Any = None
_ocr_init_failed = False


def _get_ocr_engine() -> Any:
    """Lazily initialize CPU-only RapidOCR (uses zero GPU VRAM)."""
    global _ocr_engine, _ocr_init_failed
    with _ocr_lock:
        if _ocr_engine is not None:
            return _ocr_engine
        if _ocr_init_failed:
            return None
        try:
            from rapidocr import RapidOCR

            # Desktop UI text is always horizontal; skip orientation cls for speed.
            _ocr_engine = RapidOCR(params={"Global.use_cls": False})
            logger.info("Initialized local CPU RapidOCR for desktop text grounding.")
            return _ocr_engine
        except Exception as exc:
            _ocr_init_failed = True
            logger.info("RapidOCR unavailable (%s); continuing with visual grid only.", exc)
            return None


def _ocr_image_to_norm(
    image: Image.Image,
    region_norm: tuple[int, int, int, int] = (0, 0, 1000, 1000),
) -> list[dict]:
    """Run local CPU OCR on ``image`` and map detected boxes to global 0..1000 coords."""
    engine = _get_ocr_engine()
    if engine is None:
        return []

    try:
        import numpy as np

        arr = np.array(image.convert("RGB"))
        result = engine(arr)
    except Exception as exc:
        logger.debug("RapidOCR inference failed: %s", exc)
        return []

    boxes = getattr(result, "boxes", None)
    txts = getattr(result, "txts", None)
    scores = getattr(result, "scores", None)
    if boxes is None or txts is None or len(txts) == 0:
        return []

    w, h = max(1, image.width), max(1, image.height)
    rx1, ry1, rx2, ry2 = region_norm
    span_x = max(1, rx2 - rx1)
    span_y = max(1, ry2 - ry1)

    items: list[dict] = []
    for idx, (box, txt) in enumerate(zip(boxes, txts)):
        clean = " ".join(str(txt or "").split()).strip()
        if not clean:
            continue
        score = float(scores[idx]) if scores is not None and idx < len(scores) else 1.0
        if score < 0.45:
            continue
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        bx1 = int(round(rx1 + (min(xs) / w) * span_x))
        by1 = int(round(ry1 + (min(ys) / h) * span_y))
        bx2 = int(round(rx1 + (max(xs) / w) * span_x))
        by2 = int(round(ry1 + (max(ys) / h) * span_y))
        cx = max(0, min(1000, int(round((bx1 + bx2) / 2.0))))
        cy = max(0, min(1000, int(round((by1 + by2) / 2.0))))
        items.append(
            {
                "text": clean,
                "x": cx,
                "y": cy,
                "box": (
                    max(0, min(1000, bx1)),
                    max(0, min(1000, by1)),
                    max(0, min(1000, bx2)),
                    max(0, min(1000, by2)),
                ),
                "score": score,
            }
        )

    # Sort roughly top-to-bottom (row-bucketed), then left-to-right
    items.sort(key=lambda it: (it["y"] // 15, it["x"]))
    return items


#: Live status prefixes emitted by Historia's own UI strip; skipped when
#: matching ``target_text`` as a belt-and-suspenders guard on compositors that
#: do not expose panel geometry.
_OWN_STATUS_PREFIXES: tuple[str, ...] = (
    "clicking ",
    "double-clicking ",
    "right-clicking ",
    "middle-clicking ",
    "typing ",
    "finding ",
    "zooming ",
    "moving mouse ",
    "scrolling ",
    "pressing ",
    "dragging mouse ",
    "historia ui",
)


def _find_text_matches(
    ocr_items: list[dict],
    query: str,
    near_xy: tuple[int, int] | None = None,
) -> list[dict]:
    """Rank OCR items matching ``query`` (exact > substring > all-tokens > partial)."""
    q = " ".join(str(query or "").lower().split()).strip()
    if not q or not ocr_items:
        return []
    q_tokens = [tok for tok in q.replace(":", " ").replace("-", " ").split() if tok]
    query_is_status = any(q.startswith(p) for p in _OWN_STATUS_PREFIXES)

    scored: list[tuple[tuple, dict]] = []
    for item in ocr_items:
        t = item["text"].lower()
        if not query_is_status and any(t.startswith(p) for p in _OWN_STATUS_PREFIXES):
            continue
        rank: int | None = None
        if t == q:
            rank = 0
        elif q in t:
            rank = 1
        elif q_tokens and all(tok in t for tok in q_tokens):
            rank = 2
        elif len(q_tokens) >= 2:
            hit_count = sum(1 for tok in q_tokens if tok in t)
            if hit_count >= max(2, math.ceil(len(q_tokens) * 0.65)):
                rank = 3
        if rank is None:
            continue

        dist = 0.0
        if near_xy is not None:
            dist = math.hypot(item["x"] - near_xy[0], item["y"] - near_xy[1])
        # Prefer tighter text match, then closer to hint (if given), then shorter label
        scored.append(((rank, round(dist / 25.0), len(t), -item["score"]), item))

    scored.sort(key=lambda pair: pair[0])
    return [item for _, item in scored]


def _format_ocr_summary(
    ocr_items: list[dict],
    max_items: int = 75,
    max_chars: int = 2400,
) -> str:
    """Format a compact list of on-screen text centers for the LLM."""
    if not ocr_items:
        return ""
    parts: list[str] = []
    total_len = 0
    for item in ocr_items:
        txt = item["text"]
        # Skip very long prose paragraphs on full-screen view so UI controls fit
        if len(txt) > 48:
            txt = txt[:45] + "..."
        entry = f'"{txt}"=({item["x"]},{item["y"]})'
        if parts and (len(parts) >= max_items or total_len + len(entry) + 3 > max_chars):
            break
        parts.append(entry)
        total_len += len(entry) + 3
    if not parts:
        return ""
    return "Detected on-screen text centers (x,y in 0-1000): " + " | ".join(parts)


# ──────────────────────────────────────────────────────────────
# LINUX UINPUT + WAYLAND INPUT BACKEND
# ──────────────────────────────────────────────────────────────

def _build_evdev_key_map() -> dict[str, int]:
    """Map canonical key names (lowercase) to Linux ``evdev.ecodes`` constants."""
    from evdev import ecodes as e

    mapping: dict[str, int] = {
        # Modifiers
        "ctrl": e.KEY_LEFTCTRL,
        "control": e.KEY_LEFTCTRL,
        "lctrl": e.KEY_LEFTCTRL,
        "rctrl": e.KEY_RIGHTCTRL,
        "shift": e.KEY_LEFTSHIFT,
        "lshift": e.KEY_LEFTSHIFT,
        "rshift": e.KEY_RIGHTSHIFT,
        "alt": e.KEY_LEFTALT,
        "lalt": e.KEY_LEFTALT,
        "ralt": e.KEY_RIGHTALT,
        "altgr": e.KEY_RIGHTALT,
        "super": e.KEY_LEFTMETA,
        "meta": e.KEY_LEFTMETA,
        "win": e.KEY_LEFTMETA,
        "cmd": e.KEY_LEFTMETA,
        # Control / navigation keys
        "enter": e.KEY_ENTER,
        "return": e.KEY_ENTER,
        "ret": e.KEY_ENTER,
        "esc": e.KEY_ESC,
        "escape": e.KEY_ESC,
        "tab": e.KEY_TAB,
        "space": e.KEY_SPACE,
        "spacebar": e.KEY_SPACE,
        "backspace": e.KEY_BACKSPACE,
        "bs": e.KEY_BACKSPACE,
        "delete": e.KEY_DELETE,
        "del": e.KEY_DELETE,
        "insert": e.KEY_INSERT,
        "ins": e.KEY_INSERT,
        "home": e.KEY_HOME,
        "end": e.KEY_END,
        "pageup": e.KEY_PAGEUP,
        "page_up": e.KEY_PAGEUP,
        "pgup": e.KEY_PAGEUP,
        "pagedown": e.KEY_PAGEDOWN,
        "page_down": e.KEY_PAGEDOWN,
        "pgdn": e.KEY_PAGEDOWN,
        "up": e.KEY_UP,
        "down": e.KEY_DOWN,
        "left": e.KEY_LEFT,
        "right": e.KEY_RIGHT,
        "capslock": e.KEY_CAPSLOCK,
        "caps_lock": e.KEY_CAPSLOCK,
        "printscreen": e.KEY_SYSRQ,
        "print": e.KEY_SYSRQ,
        "pause": e.KEY_PAUSE,
        "menu": e.KEY_COMPOSE,
        # Punctuation
        "-": e.KEY_MINUS,
        "minus": e.KEY_MINUS,
        "=": e.KEY_EQUAL,
        "equal": e.KEY_EQUAL,
        "plus": e.KEY_EQUAL,
        "[": e.KEY_LEFTBRACE,
        "]": e.KEY_RIGHTBRACE,
        ";": e.KEY_SEMICOLON,
        "'": e.KEY_APOSTROPHE,
        "`": e.KEY_GRAVE,
        "\\": e.KEY_BACKSLASH,
        ",": e.KEY_COMMA,
        ".": e.KEY_DOT,
        "/": e.KEY_SLASH,
    }

    for ch in "abcdefghijklmnopqrstuvwxyz":
        mapping[ch] = getattr(e, f"KEY_{ch.upper()}")
    for d in "0123456789":
        mapping[d] = getattr(e, f"KEY_{d}")
    for n in range(1, 13):
        mapping[f"f{n}"] = getattr(e, f"KEY_F{n}")

    return mapping


#: Basic US-layout ASCII fallback when ``wl-copy`` is unavailable.
_SHIFTED_US_CHARS: dict[str, str] = {
    "!": "1", "@": "2", "#": "3", "$": "4", "%": "5",
    "^": "6", "&": "7", "*": "8", "(": "9", ")": "0",
    "_": "-", "+": "=", "{": "[", "}": "]", "|": "\\",
    ":": ";", '"': "'", "<": ",", ">": ".", "?": "/", "~": "`",
}


class _UInputBackend:
    """Lazy persistent Linux ``/dev/uinput`` virtual mouse + keyboard controller."""

    ABS_MAX = 65535

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pointer: Any = None
        self._keyboard: Any = None
        self._key_map: dict[str, int] | None = None
        self._last_ax: int | None = None
        self._last_ay: int | None = None
        self._closed = False
        atexit.register(self.close)

    def _ensure_ready(self) -> None:
        if self._pointer is not None and self._keyboard is not None:
            return

        if not os.access("/dev/uinput", os.R_OK | os.W_OK):
            raise RuntimeError(
                "No read/write permission on /dev/uinput. Add your user to "
                "the uinput ACL/group to enable Wayland desktop control."
            )

        from evdev import AbsInfo, UInput, ecodes as e

        pointer_caps = {
            e.EV_KEY: [e.BTN_LEFT, e.BTN_RIGHT, e.BTN_MIDDLE],
            e.EV_ABS: [
                (e.ABS_X, AbsInfo(value=0, min=0, max=self.ABS_MAX, fuzz=0, flat=0, resolution=0)),
                (e.ABS_Y, AbsInfo(value=0, min=0, max=self.ABS_MAX, fuzz=0, flat=0, resolution=0)),
            ],
            e.EV_REL: [e.REL_WHEEL, e.REL_HWHEEL],
        }
        keyboard_caps = {
            e.EV_KEY: list(range(1, 248)),
        }

        self._pointer = UInput(
            pointer_caps,
            name="Historia Virtual Pointer",
            input_props=[e.INPUT_PROP_DIRECT],
        )
        self._keyboard = UInput(
            keyboard_caps,
            name="Historia Virtual Keyboard",
        )
        self._key_map = _build_evdev_key_map()

        # Give udev + KWin/libinput a brief moment to attach the new devices
        # on initial creation so the very first click/key is never dropped.
        time.sleep(0.35)
        logger.info("Initialized Linux UInput virtual pointer and keyboard.")

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for dev in (self._pointer, self._keyboard):
                if dev is not None:
                    try:
                        dev.close()
                    except Exception:
                        pass
            self._pointer = None
            self._keyboard = None

    def _norm_to_abs(self, x: int, y: int) -> tuple[int, int]:
        ax = int(round((max(0, min(1000, x)) / 1000.0) * self.ABS_MAX))
        ay = int(round((max(0, min(1000, y)) / 1000.0) * self.ABS_MAX))
        return ax, ay

    def _move_abs_locked(self, ax: int, ay: int) -> None:
        """Emit EV_ABS X/Y, nudging by 1 if unchanged so evdev never drops it."""
        from evdev import ecodes as e

        if ax == self._last_ax or ay == self._last_ay:
            nudge_x = ax ^ 1 if ax == self._last_ax else ax
            nudge_y = ay ^ 1 if ay == self._last_ay else ay
            self._pointer.write(e.EV_ABS, e.ABS_X, nudge_x)
            self._pointer.write(e.EV_ABS, e.ABS_Y, nudge_y)
            self._pointer.syn()
        self._pointer.write(e.EV_ABS, e.ABS_X, ax)
        self._pointer.write(e.EV_ABS, e.ABS_Y, ay)
        self._pointer.syn()
        self._last_ax = ax
        self._last_ay = ay

    def move(self, x: int, y: int) -> None:
        with self._lock:
            self._ensure_ready()
            ax, ay = self._norm_to_abs(x, y)
            self._move_abs_locked(ax, ay)
        _record_pointer_pos(x, y)

    def click(
        self,
        x: int,
        y: int,
        button: str = "left",
        clicks: int = 1,
        abort_event: threading.Event | None = None,
    ) -> None:
        from evdev import ecodes as e

        btn_code = {
            "left": e.BTN_LEFT,
            "right": e.BTN_RIGHT,
            "middle": e.BTN_MIDDLE,
        }.get(button, e.BTN_LEFT)

        with self._lock:
            self._ensure_ready()
            ax, ay = self._norm_to_abs(x, y)
            self._move_abs_locked(ax, ay)
            if _sleep_interruptible(0.05, abort_event):
                return

            for idx in range(max(1, clicks)):
                if abort_event is not None and abort_event.is_set():
                    return
                self._pointer.write(e.EV_KEY, btn_code, 1)
                self._pointer.syn()
                time.sleep(0.035)
                self._pointer.write(e.EV_KEY, btn_code, 0)
                self._pointer.syn()
                if idx + 1 < clicks:
                    if _sleep_interruptible(0.065, abort_event):
                        return
        _record_pointer_pos(x, y)

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        abort_event: threading.Event | None = None,
    ) -> None:
        from evdev import ecodes as e

        with self._lock:
            self._ensure_ready()
            ax1, ay1 = self._norm_to_abs(x1, y1)
            ax2, ay2 = self._norm_to_abs(x2, y2)

            self._pointer.write(e.EV_ABS, e.ABS_X, ax1)
            self._pointer.write(e.EV_ABS, e.ABS_Y, ay1)
            self._pointer.syn()
            if _sleep_interruptible(0.05, abort_event):
                return

            self._pointer.write(e.EV_KEY, e.BTN_LEFT, 1)
            self._pointer.syn()
            try:
                time.sleep(0.04)
                steps = 16
                for step in range(1, steps + 1):
                    if abort_event is not None and abort_event.is_set():
                        break
                    t = step / steps
                    cur_x = int(round(ax1 + (ax2 - ax1) * t))
                    cur_y = int(round(ay1 + (ay2 - ay1) * t))
                    self._pointer.write(e.EV_ABS, e.ABS_X, cur_x)
                    self._pointer.write(e.EV_ABS, e.ABS_Y, cur_y)
                    self._pointer.syn()
                    time.sleep(0.015)
                time.sleep(0.04)
            finally:
                # Always release the mouse button even if aborted mid-drag
                self._pointer.write(e.EV_KEY, e.BTN_LEFT, 0)
                self._pointer.syn()
        _record_pointer_pos(x2, y2)

    def scroll(
        self,
        amount: int,
        x: int | None = None,
        y: int | None = None,
        abort_event: threading.Event | None = None,
    ) -> None:
        from evdev import ecodes as e

        with self._lock:
            self._ensure_ready()
            if x is not None and y is not None:
                ax, ay = self._norm_to_abs(x, y)
                self._pointer.write(e.EV_ABS, e.ABS_X, ax)
                self._pointer.write(e.EV_ABS, e.ABS_Y, ay)
                self._pointer.syn()
                if _sleep_interruptible(0.04, abort_event):
                    return
                _record_pointer_pos(x, y)

            steps = abs(int(amount))
            direction = 1 if amount > 0 else -1
            for _ in range(max(1, min(steps, 30))):
                if abort_event is not None and abort_event.is_set():
                    break
                self._pointer.write(e.EV_REL, e.REL_WHEEL, direction)
                self._pointer.syn()
                time.sleep(0.025)

    def press_combo(self, key_spec: str) -> None:
        from evdev import ecodes as e

        raw = str(key_spec or "").strip()
        if not raw:
            raise ValueError("No key was provided.")

        # Support "+", e.g. "ctrl+shift+t", while allowing literal "+"
        if raw == "+":
            parts = ["plus"]
        else:
            parts = [p.strip().lower() for p in raw.split("+") if p.strip()]

        with self._lock:
            self._ensure_ready()
            assert self._key_map is not None
            codes: list[int] = []
            for part in parts:
                code = self._key_map.get(part)
                if code is None:
                    raise ValueError(f"Unknown key name: {part!r}")
                codes.append(code)

            try:
                for code in codes:
                    self._keyboard.write(e.EV_KEY, code, 1)
                    self._keyboard.syn()
                    time.sleep(0.015)
                time.sleep(0.03)
            finally:
                for code in reversed(codes):
                    self._keyboard.write(e.EV_KEY, code, 0)
                    self._keyboard.syn()
                    time.sleep(0.01)

    def type_text(
        self,
        text: str,
        abort_event: threading.Event | None = None,
    ) -> str:
        """Type arbitrary UTF-8 text accurately regardless of keyboard layout.

        On Wayland with ``wl-copy`` installed, pastes via clipboard + ``Ctrl+V``
        (preserving plain-text clipboard contents afterwards) so non-US layouts
        such as Turkish Q never scramble ``i``/``ı`` or punctuation.
        """
        if not text:
            return "nothing to type"

        if shutil.which("wl-copy"):
            return self._type_via_wayland_clipboard(text, abort_event)

        return self._type_via_evdev_keys(text, abort_event)

    def _type_via_wayland_clipboard(
        self,
        text: str,
        abort_event: threading.Event | None = None,
    ) -> str:
        saved_clip: bytes | None = None
        if shutil.which("wl-paste"):
            try:
                prev = subprocess.run(
                    ["wl-paste", "--no-newline", "--type", "text/plain;charset=utf-8"],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=0.5,
                )
                if prev.returncode == 0 and prev.stdout:
                    saved_clip = prev.stdout
            except Exception:
                saved_clip = None

        # IMPORTANT: stdout/stderr MUST be DEVNULL because wl-copy forks a
        # background selection server; capture_output=True would hang waiting
        # for the background child to close its pipes.
        proc = subprocess.run(
            ["wl-copy", "--type", "text/plain;charset=utf-8"],
            input=text.encode("utf-8"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"wl-copy failed with exit code {proc.returncode}")

        if _sleep_interruptible(0.07, abort_event):
            return "aborted"

        self.press_combo("ctrl+v")

        if _sleep_interruptible(0.14, abort_event):
            return "aborted"

        if saved_clip is not None:
            try:
                subprocess.run(
                    ["wl-copy", "--type", "text/plain;charset=utf-8"],
                    input=saved_clip,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=1.0,
                )
            except Exception:
                pass

        return "clipboard paste"

    def _type_via_evdev_keys(
        self,
        text: str,
        abort_event: threading.Event | None = None,
    ) -> str:
        from evdev import ecodes as e

        with self._lock:
            self._ensure_ready()
            assert self._key_map is not None
            for ch in text:
                if abort_event is not None and abort_event.is_set():
                    return "aborted"
                if ch == "\n":
                    code, need_shift = e.KEY_ENTER, False
                elif ch == "\t":
                    code, need_shift = e.KEY_TAB, False
                elif ch == " ":
                    code, need_shift = e.KEY_SPACE, False
                elif ch in _SHIFTED_US_CHARS:
                    code = self._key_map[_SHIFTED_US_CHARS[ch]]
                    need_shift = True
                elif ch.isupper() and ch.lower() in self._key_map:
                    code = self._key_map[ch.lower()]
                    need_shift = True
                elif ch in self._key_map:
                    code = self._key_map[ch]
                    need_shift = False
                else:
                    continue

                if need_shift:
                    self._keyboard.write(e.EV_KEY, e.KEY_LEFTSHIFT, 1)
                    self._keyboard.syn()
                self._keyboard.write(e.EV_KEY, code, 1)
                self._keyboard.syn()
                time.sleep(0.012)
                self._keyboard.write(e.EV_KEY, code, 0)
                self._keyboard.syn()
                if need_shift:
                    self._keyboard.write(e.EV_KEY, e.KEY_LEFTSHIFT, 0)
                    self._keyboard.syn()
                time.sleep(0.015)

        return "uinput keystrokes"


# ──────────────────────────────────────────────────────────────
# CROSS-PLATFORM PYNPUT FALLBACK (WINDOWS / MACOS / X11)
# ──────────────────────────────────────────────────────────────

class _PynputBackend:
    """Fallback mouse/keyboard backend for Windows, macOS, and Linux X11."""

    def __init__(self) -> None:
        from pynput import keyboard as pynput_kbd, mouse as pynput_mouse

        self._mouse_mod = pynput_mouse
        self._kbd_mod = pynput_kbd
        self._mouse = pynput_mouse.Controller()
        self._kbd = pynput_kbd.Controller()

    def _screen_size(self) -> tuple[int, int]:
        im = capture_full_screen()
        return im.size

    def _norm_to_px(self, x: int, y: int) -> tuple[int, int]:
        w, h = self._screen_size()
        px = int(round((max(0, min(1000, x)) / 1000.0) * max(1, w - 1)))
        py = int(round((max(0, min(1000, y)) / 1000.0) * max(1, h - 1)))
        return px, py

    def move(self, x: int, y: int) -> None:
        px, py = self._norm_to_px(x, y)
        self._mouse.position = (px, py)
        _record_pointer_pos(x, y)

    def click(
        self,
        x: int,
        y: int,
        button: str = "left",
        clicks: int = 1,
        abort_event: threading.Event | None = None,
    ) -> None:
        btn = getattr(self._mouse_mod.Button, button, self._mouse_mod.Button.left)
        px, py = self._norm_to_px(x, y)
        self._mouse.position = (px, py)
        if _sleep_interruptible(0.04, abort_event):
            return
        self._mouse.click(btn, max(1, clicks))
        _record_pointer_pos(x, y)

    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        abort_event: threading.Event | None = None,
    ) -> None:
        px1, py1 = self._norm_to_px(x1, y1)
        px2, py2 = self._norm_to_px(x2, y2)
        self._mouse.position = (px1, py1)
        if _sleep_interruptible(0.04, abort_event):
            return
        self._mouse.press(self._mouse_mod.Button.left)
        try:
            for step in range(1, 13):
                if abort_event is not None and abort_event.is_set():
                    break
                t = step / 12.0
                self._mouse.position = (
                    int(round(px1 + (px2 - px1) * t)),
                    int(round(py1 + (py2 - py1) * t)),
                )
                time.sleep(0.015)
        finally:
            self._mouse.release(self._mouse_mod.Button.left)
        _record_pointer_pos(x2, y2)

    def scroll(
        self,
        amount: int,
        x: int | None = None,
        y: int | None = None,
        abort_event: threading.Event | None = None,
    ) -> None:
        if x is not None and y is not None:
            px, py = self._norm_to_px(x, y)
            self._mouse.position = (px, py)
            if _sleep_interruptible(0.04, abort_event):
                return
            _record_pointer_pos(x, y)
        self._mouse.scroll(0, int(amount))

    def _resolve_pynput_key(self, name: str):
        key_cls = self._kbd_mod.Key
        aliases = {
            "ctrl": key_cls.ctrl,
            "control": key_cls.ctrl,
            "shift": key_cls.shift,
            "alt": key_cls.alt,
            "super": key_cls.cmd,
            "meta": key_cls.cmd,
            "win": key_cls.cmd,
            "cmd": key_cls.cmd,
            "enter": key_cls.enter,
            "return": key_cls.enter,
            "esc": key_cls.esc,
            "escape": key_cls.esc,
            "tab": key_cls.tab,
            "space": key_cls.space,
            "backspace": key_cls.backspace,
            "delete": key_cls.delete,
            "del": key_cls.delete,
            "home": key_cls.home,
            "end": key_cls.end,
            "pageup": key_cls.page_up,
            "pagedown": key_cls.page_down,
            "up": key_cls.up,
            "down": key_cls.down,
            "left": key_cls.left,
            "right": key_cls.right,
        }
        lowered = name.lower()
        if lowered in aliases:
            return aliases[lowered]
        if hasattr(key_cls, lowered):
            return getattr(key_cls, lowered)
        if len(name) == 1:
            return name
        raise ValueError(f"Unknown key name: {name!r}")

    def press_combo(self, key_spec: str) -> None:
        parts = [p.strip() for p in str(key_spec).split("+") if p.strip()]
        keys = [self._resolve_pynput_key(p) for p in parts]
        try:
            for k in keys:
                self._kbd.press(k)
            time.sleep(0.03)
        finally:
            for k in reversed(keys):
                self._kbd.release(k)

    def type_text(
        self,
        text: str,
        abort_event: threading.Event | None = None,
    ) -> str:
        self._kbd.type(text)
        return "pynput"


_backend_lock = threading.Lock()
_input_backend: _UInputBackend | _PynputBackend | None = None


def _get_input_backend() -> _UInputBackend | _PynputBackend:
    global _input_backend
    with _backend_lock:
        if _input_backend is not None:
            return _input_backend

        if sys.platform.startswith("linux") and (
            _is_wayland_session() or os.access("/dev/uinput", os.R_OK | os.W_OK)
        ):
            try:
                import evdev  # noqa: F401

                _input_backend = _UInputBackend()
                return _input_backend
            except ImportError:
                logger.warning("evdev is not installed; falling back to pynput.")

        _input_backend = _PynputBackend()
        return _input_backend


# ──────────────────────────────────────────────────────────────
# TOOL IMPLEMENTATIONS
# ──────────────────────────────────────────────────────────────

def _make_centered_region(cx: int, cy: int, span: int) -> tuple[int, int, int, int]:
    """Return a clamped ``(x1, y1, x2, y2)`` 0..1000 box centered near ``(cx, cy)``."""
    s = max(100, min(500, int(span)))
    half = s // 2
    x1 = max(0, min(1000 - s, cx - half))
    y1 = max(0, min(1000 - s, cy - half))
    return (x1, y1, x1 + s, y1 + s)


def _crop_region(
    full_img: Image.Image,
    region_norm: tuple[int, int, int, int],
) -> Image.Image:
    """Return the clean cropped PIL image for ``region_norm`` (no overlay)."""
    if region_norm == (0, 0, 1000, 1000):
        return full_img
    orig_w, orig_h = full_img.size
    x1, y1, x2, y2 = region_norm
    px1 = int(round((x1 / 1000.0) * orig_w))
    py1 = int(round((y1 / 1000.0) * orig_h))
    px2 = max(px1 + 2, int(round((x2 / 1000.0) * orig_w)))
    py2 = max(py1 + 2, int(round((y2 / 1000.0) * orig_h)))
    return full_img.crop((px1, py1, min(orig_w, px2), min(orig_h, py2)))


def _render_region_image(
    full_img: Image.Image,
    region_norm: tuple[int, int, int, int],
    *,
    show_grid: bool = True,
    last_pointer: tuple[int, int] | None = None,
    highlight_matches: list[dict] | None = None,
    max_side: int = SCREENSHOT_MAX_SIDE,
    min_upscale_long_side: int = 900,
) -> tuple[Any, tuple[int, int], Image.Image]:
    """Crop ``full_img`` to ``region_norm``, overlay grid/crosshair, and encode.

    Returns ``(ImagePayload, (orig_w, orig_h), clean_cropped_img)``.
    """
    orig_w, orig_h = full_img.size
    clean_crop = _crop_region(full_img, region_norm)
    view_img = clean_crop

    if region_norm != (0, 0, 1000, 1000):
        # Upscale small crops so fine UI text and 20-unit grid labels are razor-sharp
        long_side = max(view_img.size)
        if 0 < long_side < min_upscale_long_side:
            scale = min(2.5, float(min_upscale_long_side) / long_side)
            view_img = view_img.resize(
                (
                    max(1, int(round(view_img.width * scale))),
                    max(1, int(round(view_img.height * scale))),
                ),
                Image.LANCZOS,
            )

    annotated = _draw_coordinate_overlay(
        view_img,
        region_norm=region_norm,
        show_grid=show_grid,
        last_pointer=last_pointer,
        highlight_matches=highlight_matches,
    )

    from vision.vision import prepare_image

    payload = prepare_image(
        annotated,
        max_side=max_side,
        jpeg_quality=SCREENSHOT_JPEG_QUALITY,
    )
    return payload, (orig_w, orig_h), clean_crop


def _resolve_target_text_coords(
    target_text: str,
    hint_x: int | None = None,
    hint_y: int | None = None,
    offset_x: int | None = None,
    offset_y: int | None = None,
) -> tuple[tuple[int, int, str] | None, str | None]:
    """Locate ``target_text`` on the live screen via CPU OCR.

    Returns ``((x, y, matched_label), None)`` on success, or ``(None, error_msg)``.
    """
    engine = _get_ocr_engine()
    if engine is None:
        return None, (
            "Error: local OCR (rapidocr) is not available, so target_text "
            "cannot be resolved; pass explicit x and y coordinates instead."
        )

    full_img = _mask_excluded_regions(capture_full_screen(), add_label=False)
    ocr_items = _ocr_image_to_norm(full_img, (0, 0, 1000, 1000))
    near_xy: tuple[int, int] | None = None
    if hint_x is not None and hint_y is not None:
        near_xy = (_clamp_coord(hint_x, "x"), _clamp_coord(hint_y, "y"))

    matches = _find_text_matches(ocr_items, target_text, near_xy=near_xy)
    if not matches:
        sample = _format_ocr_summary(ocr_items, max_items=35, max_chars=1100)
        msg = f"Could not find on-screen text matching {target_text!r}."
        if sample:
            msg += f" {sample}"
        return None, msg

    best = matches[0]
    ox = int(round(float(offset_x))) if offset_x is not None else 0
    oy = int(round(float(offset_y))) if offset_y is not None else 0
    cx = max(0, min(1000, best["x"] + ox))
    cy = max(0, min(1000, best["y"] + oy))
    return (cx, cy, best["text"]), None


def _build_post_action_preview(
    cx: int,
    cy: int,
    summary_text: str,
    abort_event: threading.Event | None = None,
) -> str | list[dict]:
    """Capture a magnified close-up around ``(cx, cy)`` right after a click/type."""
    if _sleep_interruptible(0.25, abort_event):
        return summary_text
    if abort_event is not None and abort_event.is_set():
        return summary_text

    try:
        raw_full = capture_full_screen()
        ocr_full = _mask_excluded_regions(raw_full, add_label=False)
        vis_full = _mask_excluded_regions(raw_full, add_label=True)
        region_norm = _make_centered_region(cx, cy, POST_CLICK_PREVIEW_SPAN)
        payload, _, _ = _render_region_image(
            vis_full,
            region_norm=region_norm,
            show_grid=True,
            last_pointer=(cx, cy),
            max_side=POST_CLICK_PREVIEW_MAX_SIDE,
            min_upscale_long_side=820,
        )
        clean_ocr_crop = _crop_region(ocr_full, region_norm)
        nearby_ocr = _ocr_image_to_norm(clean_ocr_crop, region_norm)
        nearby_summary = _format_ocr_summary(nearby_ocr, max_items=25, max_chars=900)
    except Exception as exc:
        logger.debug("Post-action verification preview skipped: %s", exc)
        return summary_text

    parts = [
        summary_text,
        (
            f"Close-up {list(region_norm)} around ({cx}, {cy}) on a fine "
            "20-unit global 0-1000 grid (pink crosshair marks the exact spot "
            "clicked; smaller Y = UP/higher, larger Y = DOWN/lower, "
            "smaller X = LEFT, larger X = RIGHT)."
        ),
    ]
    if nearby_summary:
        parts.append(nearby_summary)

    return [
        {"type": "text", "text": " ".join(parts)},
        {"type": "image_url", "image_url": {"url": payload.data_url}},
    ]


def desktop_view(
    region: list[int] | tuple[int, int, int, int] | None = None,
    center: list[int] | tuple[int, int] | None = None,
    zoom_span: int | None = None,
    find_text: str | None = None,
    grid: bool = True,
    wait_seconds: float | None = None,
    abort_event: threading.Event | None = None,
) -> str | list[dict]:
    """Capture the full screen or a zoomed normalized 0..1000 area with OCR coords."""
    if wait_seconds is not None:
        try:
            delay = max(0.0, min(float(wait_seconds), MAX_WAIT_SECONDS))
        except (TypeError, ValueError):
            delay = 0.0
        if delay > 0.0 and _sleep_interruptible(delay, abort_event):
            return "Cancelled before capturing screenshot."

    if abort_event is not None and abort_event.is_set():
        return "Cancelled before capturing screenshot."

    region_norm = (0, 0, 1000, 1000)

    if center is not None:
        if not isinstance(center, (list, tuple)) or len(center) != 2:
            return "Error: center must be an array of 2 integers [x, y] in 0..1000."
        try:
            cx = _clamp_coord(center[0], "center[0]")
            cy = _clamp_coord(center[1], "center[1]")
        except ValueError as exc:
            return f"Error: {exc}"
        try:
            span = DEFAULT_ZOOM_SPAN if zoom_span is None else int(zoom_span)
        except (TypeError, ValueError):
            span = DEFAULT_ZOOM_SPAN
        region_norm = _make_centered_region(cx, cy, span)
    elif region is not None:
        if not isinstance(region, (list, tuple)) or len(region) != 4:
            return "Error: region must be an array of 4 integers [x1, y1, x2, y2] in 0..1000."
        try:
            x1 = _clamp_coord(region[0], "region[0]")
            y1 = _clamp_coord(region[1], "region[1]")
            x2 = _clamp_coord(region[2], "region[2]")
            y2 = _clamp_coord(region[3], "region[3]")
        except ValueError as exc:
            return f"Error: {exc}"

        if x2 <= x1 + 10 or y2 <= y1 + 10:
            return "Error: region is too small; require x2 > x1 + 10 and y2 > y1 + 10."
        region_norm = (x1, y1, x2, y2)

    try:
        raw_full = capture_full_screen()
    except Exception as exc:
        logger.warning("[desktop_view] capture failed: %s", exc)
        return f"Error: failed to capture screenshot: {exc}"

    # Mask Historia's own UI panels (Mini Panel, Edge Dock, foreground Chat)
    # BEFORE running OCR and rendering so her status text / chat never confuses her.
    ocr_full = _mask_excluded_regions(raw_full, add_label=False)
    vis_full = _mask_excluded_regions(raw_full, add_label=True)

    # Run fast CPU OCR on the clean masked crop BEFORE drawing grid lines
    clean_crop = _crop_region(ocr_full, region_norm)
    ocr_items = _ocr_image_to_norm(clean_crop, region_norm)

    query = str(find_text or "").strip()
    matches = _find_text_matches(ocr_items, query) if query else []

    last_pos = _recent_pointer_pos()
    payload, (orig_w, orig_h), _ = _render_region_image(
        vis_full,
        region_norm=region_norm,
        show_grid=bool(grid),
        last_pointer=last_pos,
        highlight_matches=matches if query else None,
    )

    if region_norm == (0, 0, 1000, 1000):
        scope_desc = f"Full screen ({orig_w}x{orig_h})."
    else:
        scope_desc = (
            f"Zoomed region {list(region_norm)} of {orig_w}x{orig_h} screen "
            "(grid numbers are global 0-1000 screen coordinates)."
        )

    extra_notes = [
        scope_desc,
        "Coordinates are normalized 0-1000 (0,0 top-left; 1000,1000 bottom-right; smaller Y = UP, larger Y = DOWN).",
    ]
    if last_pos is not None:
        extra_notes.append(f"Pink crosshair marks last pointer position at {list(last_pos)}.")

    if query:
        if matches:
            match_str = " | ".join(
                f'"{m["text"]}"=({m["x"]},{m["y"]})' for m in matches[:10]
            )
            extra_notes.append(f"Matches for {query!r} (highlighted green): {match_str}.")
        else:
            extra_notes.append(f"No on-screen text matched {query!r}.")

    ocr_summary = _format_ocr_summary(ocr_items)
    if ocr_summary:
        extra_notes.append(ocr_summary)

    return [
        {"type": "text", "text": " ".join(extra_notes)},
        {"type": "image_url", "image_url": {"url": payload.data_url}},
    ]


def desktop_input(
    action: str,
    target_text: str | None = None,
    offset_x: int | None = None,
    offset_y: int | None = None,
    x: int | None = None,
    y: int | None = None,
    end_x: int | None = None,
    end_y: int | None = None,
    text: str | None = None,
    clear_first: bool = False,
    press_enter: bool = False,
    key: str | None = None,
    amount: int | None = None,
    seconds: float | None = None,
    abort_event: threading.Event | None = None,
    allow_preview: bool = True,
) -> str | list[dict]:
    """Execute one desktop mouse/keyboard/wait action safely."""
    if abort_event is not None and abort_event.is_set():
        return "Cancelled by user."

    act = str(action or "").strip().lower()
    if not act:
        return "Error: no desktop action was provided."

    if act == "wait":
        try:
            dur = 1.0 if seconds is None else max(0.1, min(float(seconds), MAX_WAIT_SECONDS))
        except (TypeError, ValueError):
            dur = 1.0
        if _sleep_interruptible(dur, abort_event):
            return "Cancelled while waiting."
        return f"Waited {dur:.1f}s."

    try:
        backend = _get_input_backend()
    except Exception as exc:
        return f"Error: desktop input backend unavailable: {exc}"

    target_query = str(target_text or "").strip()

    try:
        if act in ("click", "double_click", "right_click", "middle_click"):
            matched_desc = ""
            if target_query:
                resolved, err = _resolve_target_text_coords(
                    target_query, hint_x=x, hint_y=y, offset_x=offset_x, offset_y=offset_y
                )
                if err or resolved is None:
                    return err or f"Could not find {target_query!r} on screen."
                cx, cy, matched_label = resolved
                matched_desc = f' on "{matched_label}"'
            else:
                if x is None or y is None:
                    return f"Error: action '{act}' requires target_text or both x and y (0-1000)."
                cx, cy = _clamp_coord(x, "x"), _clamp_coord(y, "y")
                if get_excluded_rects():
                    try:
                        sw, sh = capture_full_screen().size
                        if _point_in_excluded_rect(cx, cy, sw, sh):
                            return (
                                f"Skipped {act}: ({cx}, {cy}) is inside Historia's own "
                                "UI panel (excluded). Target the application outside "
                                "the excluded panel area, or use target_text."
                            )
                    except Exception:
                        pass

            button = "left"
            clicks = 1
            if act == "double_click":
                clicks = 2
            elif act == "right_click":
                button = "right"
            elif act == "middle_click":
                button = "middle"
            backend.click(cx, cy, button=button, clicks=clicks, abort_event=abort_event)
            summary = f"Performed {act}{matched_desc} at ({cx}, {cy})."
            if allow_preview:
                return _build_post_action_preview(cx, cy, summary, abort_event)
            return summary

        if act == "move":
            if target_query:
                resolved, err = _resolve_target_text_coords(
                    target_query, hint_x=x, hint_y=y, offset_x=offset_x, offset_y=offset_y
                )
                if err or resolved is None:
                    return err or f"Could not find {target_query!r} on screen."
                cx, cy, matched_label = resolved
                backend.move(cx, cy)
                return f'Moved mouse to "{matched_label}" at ({cx}, {cy}).'
            if x is None or y is None:
                return "Error: action 'move' requires target_text or both x and y (0-1000)."
            cx, cy = _clamp_coord(x, "x"), _clamp_coord(y, "y")
            backend.move(cx, cy)
            return f"Moved mouse to ({cx}, {cy})."

        if act == "drag":
            if None in (x, y, end_x, end_y):
                return "Error: action 'drag' requires x, y, end_x, and end_y (0-1000)."
            cx1, cy1 = _clamp_coord(x, "x"), _clamp_coord(y, "y")
            cx2, cy2 = _clamp_coord(end_x, "end_x"), _clamp_coord(end_y, "end_y")
            backend.drag(cx1, cy1, cx2, cy2, abort_event=abort_event)
            return f"Dragged mouse from ({cx1}, {cy1}) to ({cx2}, {cy2})."

        if act == "scroll":
            amt = -3 if amount is None else max(-30, min(30, int(amount)))
            cx = _clamp_coord(x, "x") if x is not None else None
            cy = _clamp_coord(y, "y") if y is not None else None
            backend.scroll(amt, x=cx, y=cy, abort_event=abort_event)
            direction = "up" if amt > 0 else "down"
            loc = f" at ({cx}, {cy})" if cx is not None and cy is not None else ""
            return f"Scrolled {direction} ({abs(amt)} steps){loc}."

        if act == "type":
            txt = "" if text is None else str(text)
            if not txt:
                return "Error: action 'type' requires non-empty text."
            steps_done: list[str] = []
            clicked_pos: tuple[int, int] | None = None
            if target_query:
                resolved, err = _resolve_target_text_coords(
                    target_query, hint_x=x, hint_y=y, offset_x=offset_x, offset_y=offset_y
                )
                if err or resolved is None:
                    return err or f"Could not find {target_query!r} on screen."
                cx, cy, matched_label = resolved
                backend.click(cx, cy, button="left", clicks=1, abort_event=abort_event)
                if _sleep_interruptible(0.15, abort_event):
                    return "Cancelled during type."
                clicked_pos = (cx, cy)
                steps_done.append(f'clicked "{matched_label}" at ({cx}, {cy})')
            elif x is not None and y is not None:
                cx, cy = _clamp_coord(x, "x"), _clamp_coord(y, "y")
                backend.click(cx, cy, button="left", clicks=1, abort_event=abort_event)
                if _sleep_interruptible(0.15, abort_event):
                    return "Cancelled during type."
                clicked_pos = (cx, cy)
                steps_done.append(f"clicked ({cx}, {cy})")

            if clear_first:
                backend.press_combo("ctrl+a")
                if _sleep_interruptible(0.04, abort_event):
                    return "Cancelled during type."
                backend.press_combo("backspace")
                if _sleep_interruptible(0.04, abort_event):
                    return "Cancelled during type."
                steps_done.append("cleared field")

            backend.type_text(txt, abort_event=abort_event)
            if abort_event is not None and abort_event.is_set():
                return "Cancelled during type."
            steps_done.append(f"typed {txt!r}")

            if press_enter:
                if _sleep_interruptible(0.05, abort_event):
                    return "Cancelled during type."
                backend.press_combo("enter")
                steps_done.append("pressed Enter")

            summary = "Done: " + ", ".join(steps_done) + "."
            if allow_preview and clicked_pos is not None:
                return _build_post_action_preview(
                    clicked_pos[0], clicked_pos[1], summary, abort_event
                )
            return summary

        if act == "press":
            k = str(key or "").strip()
            if not k:
                return "Error: action 'press' requires key (e.g. 'enter', 'ctrl+l')."
            backend.press_combo(k)
            return f"Pressed {k}."

        return f"Error: unsupported desktop_input action: {act!r}"
    except Exception as exc:
        logger.warning("[desktop_input] %s failed: %s", act, exc)
        return f"Error: desktop_input({act}) failed: {exc}"


def dispatch(
    tool_name: str,
    arguments: dict,
    abort_event: threading.Event | None = None,
    enabled_tools: set[str] | frozenset[str] | None = None,
) -> str | list[dict]:
    """Dispatch a desktop tool call from ``WebAgent``."""
    if tool_name == "desktop_view":
        return desktop_view(
            region=arguments.get("region"),
            center=arguments.get("center"),
            zoom_span=arguments.get("zoom_span"),
            find_text=arguments.get("find_text"),
            grid=bool(arguments.get("grid", True)),
            wait_seconds=arguments.get("wait_seconds"),
            abort_event=abort_event,
        )

    if tool_name == "desktop_input":
        allow_preview = (
            True if enabled_tools is None else ("desktop_view" in enabled_tools)
        )
        return desktop_input(
            action=arguments.get("action", ""),
            target_text=arguments.get("target_text"),
            offset_x=arguments.get("offset_x"),
            offset_y=arguments.get("offset_y"),
            x=arguments.get("x"),
            y=arguments.get("y"),
            end_x=arguments.get("end_x"),
            end_y=arguments.get("end_y"),
            text=arguments.get("text"),
            clear_first=bool(arguments.get("clear_first", False)),
            press_enter=bool(arguments.get("press_enter", False)),
            key=arguments.get("key"),
            amount=arguments.get("amount"),
            seconds=arguments.get("seconds"),
            abort_event=abort_event,
            allow_preview=allow_preview,
        )

    return f"Unknown desktop tool: {tool_name}"
