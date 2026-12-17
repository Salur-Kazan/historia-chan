"""Mini panel, right-edge sliding dock, system tray, and transparent 3D overlay.

Designed to work across Windows and Linux (X11 & Wayland):

* :class:`EdgeDockWidget` — slim rounded tab anchored to the middle-right
  screen edge with a chevron arrow. Clicking (and optionally hovering) slides
  out a compact 4-button drawer: Open, Write, Speak, and Close Historia.
* :class:`MiniFloatingWidget` — frameless, translucent, always-on-top movable
  floating bar supporting two modes:
    - ``"write"``: compact text input (``Ctrl+V`` image paste + optional
      clipboard-attach button) + transparent 3D model toggle.
    - ``"speak"``: Push-to-Talk hold button + transparent 3D model toggle.
  When the 3D model toggle is enabled, Historia's VRM renders directly above
  the bar with full per-pixel alpha transparency (no room background).
* :class:`MiniPanelController` — owns the ``QSystemTrayIcon``, edge dock,
  floating widget, and global hotkey bridges, connecting them cleanly to
  :class:`ui.chat_window.ChatWindow`.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QObject,
    QPoint,
    QPropertyAnimation,
    QRect,
    Qt,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QFont,
    QGuiApplication,
    QIcon,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRegion,
    QShortcut,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QSystemTrayIcon,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtWebEngineWidgets import QWebEngineView

from llm.server_manager import (
    LlamaServerStatus,
    POLICY_ALWAYS_OPEN,
    POLICY_IDLE,
    STATE_ERROR,
    STATE_RUNNING,
    STATE_STARTING,
    STATE_STOPPED,
    STATE_STOPPING,
)
from tools.global_hotkey import GlobalHotkeyBridge, GlobalPushToTalkBridge
from ui.linux_panel_helper import (
    EDGE_DOCK_WINDOW_TITLE,
    MINI_FLOATING_WINDOW_TITLE,
    LinuxPanelHelper,
    is_wayland_platform as _is_wayland_platform,
    panel_window_flags,
)

logger = logging.getLogger(__name__)


# ============================================================
# PLATFORM HELPERS
# ============================================================


def _primary_available_geometry() -> QRect:
    screen = QGuiApplication.primaryScreen()
    if screen is not None:
        return screen.availableGeometry()
    return QRect(0, 0, 1280, 720)


def _clamp_point_to_virtual_desktop(point: QPoint, width: int, height: int) -> QPoint:
    """Keep a moved floating widget reachable inside the visible screens."""
    screens = QGuiApplication.screens()
    if not screens:
        return point

    union = QRect()
    for screen in screens:
        union = union.united(screen.availableGeometry())

    min_x = union.left() - max(0, width - 64)
    max_x = union.right() - 64
    min_y = union.top()
    max_y = union.bottom() - 40

    x = max(min_x, min(point.x(), max_x))
    y = max(min_y, min(point.y(), max_y))
    return QPoint(x, y)


# ============================================================
# TRAY / APP ICON GENERATOR
# ============================================================

def create_historia_tray_icon(project_root: Path | None = None) -> QIcon:
    """Load an icon from assets/ if present, otherwise paint a crisp H badge."""
    if project_root is not None:
        for candidate in (
            project_root / "assets" / "icon.png",
            project_root / "assets" / "icon.ico",
            project_root / "assets" / "historia_icon.png",
        ):
            if candidate.is_file():
                icon = QIcon(str(candidate))
                if not icon.isNull():
                    return icon

    icon = QIcon()
    for size in (32, 64):
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        margin = max(2, size // 12)
        rect = QRect(margin, margin, size - margin * 2, size - margin * 2)

        painter.setBrush(QColor("#141822"))
        pen = QPen(QColor("#7ce6d7"))
        pen.setWidthF(max(1.8, size / 18.0))
        painter.setPen(pen)
        painter.drawEllipse(rect)

        font = QFont()
        font.setBold(True)
        font.setPixelSize(int(size * 0.52))
        painter.setFont(font)
        painter.setPen(QColor("#eafffc"))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "H")
        painter.end()

        icon.addPixmap(pixmap)

    return icon


# ============================================================
# MIDDLE-RIGHT EDGE SLIDING DOCK
# ============================================================

class _EdgeHandleWidget(QWidget):
    """Smooth left-rounded pill handle with circular hover target around ‹/›."""

    clicked = Signal()
    drag_moved = Signal(int)  # global Y
    system_drag_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("edgeDockHandle")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)

        self._expanded = False
        self._hovered = False
        self._press_global_y: int | None = None
        self._press_local_y: int | None = None
        self._dragging = False

    def set_expanded(self, expanded: bool) -> None:
        if self._expanded != expanded:
            self._expanded = expanded
            self.update()

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = self.width()
        h = self.height()
        radius = min(14.0, w / 2.0)

        # Smooth left-rounded pill flush to the right side so the entire
        # 34x64 area is opaque enough for effortless clicking and hovering.
        path = QPainterPath()
        path.moveTo(w, 0.5)
        path.lineTo(radius, 0.5)
        path.quadTo(0.5, 0.5, 0.5, radius)
        path.lineTo(0.5, h - radius)
        path.quadTo(0.5, h - 0.5, radius, h - 0.5)
        path.lineTo(w, h - 0.5)
        path.closeSubpath()

        bg_color = (
            QColor(28, 34, 46, 244)
            if self._hovered
            else QColor(18, 22, 30, 228)
        )
        border_color = (
            QColor(184, 255, 245, 200)
            if self._hovered
            else QColor(184, 255, 245, 115)
        )
        painter.fillPath(path, bg_color)
        pen = QPen(border_color)
        pen.setWidthF(1.2)
        painter.setPen(pen)
        painter.drawPath(path)

        # Subtle circular hit-target ring around the sleek chevron glyph.
        circle_d = min(w - 8, 24)
        cx = (w - circle_d) / 2.0 + 1.0
        cy = (h - circle_d) / 2.0
        circle_bg = (
            QColor(184, 255, 245, 42)
            if self._hovered
            else QColor(184, 255, 245, 20)
        )
        circle_border = (
            QColor(184, 255, 245, 165)
            if self._hovered
            else QColor(184, 255, 245, 75)
        )
        painter.setBrush(circle_bg)
        circle_pen = QPen(circle_border)
        circle_pen.setWidthF(1.0)
        painter.setPen(circle_pen)
        painter.drawEllipse(int(cx), int(cy), int(circle_d), int(circle_d))

        # Keep the chevron crisp and compact inside the circular target.
        font = QFont()
        font.setBold(True)
        font.setPixelSize(16)
        painter.setFont(font)
        painter.setPen(QColor("#eafffc") if self._hovered else QColor("#b8fff5"))
        glyph = "\u203a" if self._expanded else "\u2039"  # › / ‹
        painter.drawText(
            QRect(int(cx), int(cy) - 1, int(circle_d), int(circle_d)),
            Qt.AlignmentFlag.AlignCenter,
            glyph,
        )
        painter.end()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_global_y = int(event.globalPosition().y())
            self._press_local_y = int(event.position().y())
            self._dragging = False
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._press_global_y is not None:
            if _is_wayland_platform():
                local_y = int(event.position().y())
                if (
                    self._press_local_y is not None
                    and abs(local_y - self._press_local_y) > 6
                ):
                    # Compositor grabs the pointer during startSystemMove() and
                    # may not deliver mouseReleaseEvent back to Qt.
                    self._press_global_y = None
                    self._press_local_y = None
                    self._dragging = False
                    self.system_drag_requested.emit()
                    event.accept()
                    return
            else:
                current_y = int(event.globalPosition().y())
                if abs(current_y - self._press_global_y) > 6:
                    self._dragging = True
                if self._dragging:
                    self.drag_moved.emit(current_y)
                    event.accept()
                    return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            was_dragging = self._dragging
            self._press_global_y = None
            self._press_local_y = None
            self._dragging = False
            if not was_dragging:
                self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class EdgeDockWidget(QWidget):
    """Always-on-top middle-right sliding edge tab with 4 quick actions.

    Uses a fixed-height top-level window and animates an inner slide container
    strictly along the X-axis (zero vertical movement) while updating a
    rectangular window mask so empty space around the handle stays click-through.
    """

    open_main_requested = Signal()
    write_requested = Signal()
    speak_requested = Signal()
    unload_llm_requested = Signal()
    quit_requested = Signal()

    HANDLE_WIDTH = 34
    HANDLE_HEIGHT = 64
    DRAWER_WIDTH = 152
    DOCK_HEIGHT = 186
    DOCK_HEIGHT_WITH_UNLOAD = 224
    TOTAL_WIDTH = HANDLE_WIDTH + DRAWER_WIDTH

    # Compatibility aliases for geometry checks/tests.
    COLLAPSED_WIDTH = HANDLE_WIDTH
    COLLAPSED_HEIGHT = HANDLE_HEIGHT
    EXPANDED_WIDTH = TOTAL_WIDTH
    EXPANDED_HEIGHT = DOCK_HEIGHT

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        linux_helper: LinuxPanelHelper | None = None,
    ) -> None:
        super().__init__(parent)
        self._linux_helper = linux_helper

        self.setWindowTitle(EDGE_DOCK_WINDOW_TITLE)
        self.setWindowFlags(panel_window_flags())
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self._dock_height = self.DOCK_HEIGHT
        self.setFixedSize(self.TOTAL_WIDTH, self._dock_height)

        self._expanded = False
        self._pinned_open = False
        self._hover_expand_enabled = True
        self._anchor_center_y: int | None = None
        self._handle_top = (self._dock_height - self.HANDLE_HEIGHT) // 2

        # Inner container that slides purely left <-> right inside this window.
        self.slide_container = QWidget(self)
        self.slide_container.setObjectName("edgeSlideContainer")
        self.slide_container.setAttribute(
            Qt.WidgetAttribute.WA_TranslucentBackground, True
        )
        self.slide_container.setFixedSize(self.TOTAL_WIDTH, self._dock_height)

        self.handle = _EdgeHandleWidget(self.slide_container)
        self.handle.setGeometry(
            0, self._handle_top, self.HANDLE_WIDTH, self.HANDLE_HEIGHT
        )
        self.handle.clicked.connect(self._on_handle_clicked)
        self.handle.drag_moved.connect(self._on_handle_dragged)
        self.handle.system_drag_requested.connect(self._on_handle_system_drag)
        self.handle.setToolTip(
            "Historia Mini Panel (click to toggle, drag up/down to move)"
        )

        self.drawer = QWidget(self.slide_container)
        self.drawer.setObjectName("edgeDockDrawer")
        self.drawer.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.drawer.setGeometry(
            self.HANDLE_WIDTH, 0, self.DRAWER_WIDTH, self._dock_height
        )

        drawer_layout = QVBoxLayout(self.drawer)
        drawer_layout.setContentsMargins(10, 10, 10, 10)
        drawer_layout.setSpacing(6)

        self.open_btn = QPushButton("Open Main")
        self.open_btn.setObjectName("edgeActionBtn")
        self.open_btn.clicked.connect(self._emit_open_main)

        self.write_btn = QPushButton("Write")
        self.write_btn.setObjectName("edgeActionBtn")
        self.write_btn.clicked.connect(self._emit_write)

        self.speak_btn = QPushButton("Speak")
        self.speak_btn.setObjectName("edgeActionBtn")
        self.speak_btn.clicked.connect(self._emit_speak)

        self.unload_btn = QPushButton("Unload LLM")
        self.unload_btn.setObjectName("edgeUnloadBtn")
        self.unload_btn.clicked.connect(self._emit_unload_llm)
        self.unload_btn.hide()

        self.quit_btn = QPushButton("Close Historia")
        self.quit_btn.setObjectName("edgeQuitBtn")
        self.quit_btn.clicked.connect(self._emit_quit)

        for btn in (
            self.open_btn,
            self.write_btn,
            self.speak_btn,
            self.unload_btn,
            self.quit_btn,
        ):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            drawer_layout.addWidget(btn)

        # Pure horizontal X animation on slide_container.pos (Y stays 0 always).
        self._anim = QPropertyAnimation(self.slide_container, b"pos", self)
        self._anim.setDuration(190)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim_value_changed)
        self._anim.finished.connect(self._on_anim_finished)

        self._hover_open_timer = QTimer(self)
        self._hover_open_timer.setSingleShot(True)
        self._hover_open_timer.setInterval(240)
        self._hover_open_timer.timeout.connect(self._on_hover_open_timeout)

        self._hover_close_timer = QTimer(self)
        self._hover_close_timer.setSingleShot(True)
        self._hover_close_timer.setInterval(380)
        self._hover_close_timer.timeout.connect(self._on_hover_close_timeout)

        self.setStyleSheet(
            """
            QWidget#edgeSlideContainer {
                background: transparent;
            }
            QWidget#edgeDockDrawer {
                background: rgba(16, 18, 24, 240);
                border: 1px solid rgba(184, 255, 245, 95);
                border-right: none;
                border-top-left-radius: 12px;
                border-bottom-left-radius: 12px;
            }
            QPushButton#edgeActionBtn {
                background: rgba(30, 34, 44, 240);
                color: #eeeeee;
                border: 1px solid rgba(255, 255, 255, 42);
                border-radius: 8px;
                padding: 7px 10px;
                font-size: 12px;
                font-weight: 600;
                text-align: left;
            }
            QPushButton#edgeActionBtn:hover {
                background: rgba(44, 52, 66, 250);
                border-color: #b8fff5;
                color: #eafffc;
            }
            QPushButton#edgeActionBtn:pressed {
                background: rgba(58, 66, 82, 255);
            }
            QPushButton#edgeUnloadBtn {
                background: rgba(44, 29, 36, 238);
                color: #ffd6dc;
                border: 1px solid rgba(255, 145, 165, 85);
                border-radius: 8px;
                padding: 7px 10px;
                font-size: 12px;
                font-weight: 600;
                text-align: left;
            }
            QPushButton#edgeUnloadBtn:hover:enabled {
                background: rgba(74, 38, 48, 248);
                border-color: #ff9eb0;
                color: #ffffff;
            }
            QPushButton#edgeUnloadBtn:disabled {
                background: rgba(24, 27, 34, 225);
                color: #777f8d;
                border-color: rgba(255, 255, 255, 24);
            }
            QPushButton#edgeQuitBtn {
                background: rgba(48, 24, 28, 238);
                color: #ffcccc;
                border: 1px solid rgba(255, 120, 120, 85);
                border-radius: 8px;
                padding: 7px 10px;
                font-size: 12px;
                font-weight: 600;
                text-align: left;
            }
            QPushButton#edgeQuitBtn:hover {
                background: rgba(82, 32, 38, 248);
                border-color: #ff8d8d;
                color: #ffffff;
            }
            """
        )

        self._dock_immediately(expanded=False)

    # --- configuration --------------------------------------

    def set_hover_expand_enabled(self, enabled: bool) -> None:
        self._hover_expand_enabled = bool(enabled)
        if not self._hover_expand_enabled:
            self._hover_open_timer.stop()

    # --- geometry & masking helpers -------------------------

    def _screen_rect(self) -> QRect:
        return _primary_available_geometry()

    def _sync_dock_height(self, with_unload: bool) -> None:
        target = (
            self.DOCK_HEIGHT_WITH_UNLOAD if with_unload else self.DOCK_HEIGHT
        )
        if target == self._dock_height:
            return
        self._dock_height = target
        self._handle_top = (self._dock_height - self.HANDLE_HEIGHT) // 2
        self.setFixedSize(self.TOTAL_WIDTH, self._dock_height)
        self.slide_container.setFixedSize(self.TOTAL_WIDTH, self._dock_height)
        self.handle.setGeometry(
            0, self._handle_top, self.HANDLE_WIDTH, self.HANDLE_HEIGHT
        )
        self.drawer.setGeometry(
            self.HANDLE_WIDTH, 0, self.DRAWER_WIDTH, self._dock_height
        )
        self._dock_immediately(self._expanded)

    def sync_llm_status(self, status: LlamaServerStatus) -> None:
        self.unload_btn.setVisible(status.is_managed)
        self._sync_dock_height(status.is_managed)
        if not status.is_managed:
            return

        if status.state == STATE_RUNNING:
            self.unload_btn.setText("Unload LLM")
            self.unload_btn.setEnabled(True)
            self.unload_btn.setToolTip("Stop local llama-server to free VRAM now.")
        elif status.state == STATE_STARTING:
            self.unload_btn.setText("Loading LLM...")
            self.unload_btn.setEnabled(True)
            self.unload_btn.setToolTip("Model is loading into VRAM. Click to cancel.")
        elif status.state == STATE_STOPPING:
            self.unload_btn.setText("Unloading...")
            self.unload_btn.setEnabled(False)
        else:
            self.unload_btn.setText("LLM Sleeping")
            self.unload_btn.setEnabled(False)
            self.unload_btn.setToolTip("LLM is unloaded (VRAM free).")

    def _window_pos(self) -> QPoint:
        screen = self._screen_rect()
        if self._anchor_center_y is None:
            self._anchor_center_y = screen.center().y()

        top = self._anchor_center_y - self._dock_height // 2
        top = max(
            screen.top() + 8,
            min(top, screen.bottom() - self._dock_height - 8),
        )
        left = screen.right() - self.TOTAL_WIDTH + 1
        return QPoint(left, top)

    def _update_mask(self) -> None:
        """Restrict hit-testing (and non-Wayland paint) strictly to visible handle + drawer."""
        sx = self.slide_container.x()
        handle_rect = QRect(
            sx, self._handle_top, self.HANDLE_WIDTH, self.HANDLE_HEIGHT
        )
        region = QRegion(handle_rect)

        if self.drawer.isVisible():
            drawer_rect = QRect(
                sx + self.HANDLE_WIDTH, 0, self.DRAWER_WIDTH, self._dock_height
            )
            visible_drawer = drawer_rect.intersected(self.rect())
            if not visible_drawer.isEmpty():
                region = region.united(QRegion(visible_drawer))

        if _is_wayland_platform():
            # On Wayland, QWidget.setMask() clips QBackingStore painting so old
            # pixels outside the shrunk mask are never cleared, while the
            # compositor still composites the full surface buffer (leaving an
            # unclickable "ghost" drawer). Setting the mask on QWindow instead
            # updates wl_surface.set_input_region for click-through without
            # clipping transparent buffer clearing.
            win = self.windowHandle()
            if win is not None:
                win.setMask(region)
            self.update()
        else:
            self.setMask(region)

    def paintEvent(self, event) -> None:
        if _is_wayland_platform():
            painter = QPainter(self)
            painter.setCompositionMode(
                QPainter.CompositionMode.CompositionMode_Source
            )
            painter.fillRect(self.rect(), Qt.GlobalColor.transparent)
            painter.end()
            return
        super().paintEvent(event)

    def _dock_immediately(self, expanded: bool) -> None:
        self._anim.stop()
        self._hover_open_timer.stop()
        self._hover_close_timer.stop()
        self._expanded = expanded
        if not expanded:
            self._pinned_open = False
            self.handle._hovered = False
        self.handle.set_expanded(expanded)
        self.drawer.setVisible(expanded)
        slide_x = 0 if expanded else self.DRAWER_WIDTH
        self.slide_container.move(slide_x, 0)
        if not _is_wayland_platform():
            self.move(self._window_pos())
        self._update_mask()
        self.update()

    def snap_to_edge(self) -> None:
        """Re-align to the right edge (e.g. after monitor/resolution change)."""
        self._dock_immediately(self._expanded)

    def anchor_left_point(self) -> QPoint:
        """Reference point just to the left of the handle for initial popup placement."""
        pos = self._window_pos()
        handle_left_x = pos.x() + self.DRAWER_WIDTH
        center_y = pos.y() + self._dock_height // 2
        return QPoint(handle_left_x - 16, center_y)

    # --- expand / collapse (pure X slide) -------------------

    def expand(self, pinned: bool = False) -> None:
        self._hover_open_timer.stop()
        self._hover_close_timer.stop()
        if pinned:
            self._pinned_open = True
        if self._expanded:
            return

        self._expanded = True
        self.handle.set_expanded(True)
        self.drawer.setVisible(True)

        self._anim.stop()
        self._anim.setStartValue(self.slide_container.pos())
        self._anim.setEndValue(QPoint(0, 0))
        self._anim.start()
        self._update_mask()

    def collapse(self, immediate: bool = False) -> None:
        self._hover_open_timer.stop()
        self._hover_close_timer.stop()
        self._pinned_open = False

        if immediate:
            self._dock_immediately(expanded=False)
            return

        if not self._expanded:
            return

        self._expanded = False
        self.handle.set_expanded(False)

        self._anim.stop()
        self._anim.setStartValue(self.slide_container.pos())
        self._anim.setEndValue(QPoint(self.DRAWER_WIDTH, 0))
        self._anim.start()
        self._update_mask()

    def _on_anim_value_changed(self, _value) -> None:
        self._update_mask()

    def _on_anim_finished(self) -> None:
        if not self._expanded:
            self.drawer.setVisible(False)
            self.slide_container.move(self.DRAWER_WIDTH, 0)
        else:
            self.slide_container.move(0, 0)
        self._update_mask()

    # --- interaction events ---------------------------------

    def _on_handle_clicked(self) -> None:
        if self._expanded:
            self.collapse()
        else:
            self.expand(pinned=True)

    def _on_handle_dragged(self, global_y: int) -> None:
        screen = self._screen_rect()
        self._anchor_center_y = max(
            screen.top() + self._dock_height // 2 + 8,
            min(global_y, screen.bottom() - self._dock_height // 2 - 8),
        )
        if not _is_wayland_platform():
            self.move(self._window_pos())

    def _on_handle_system_drag(self) -> None:
        handle = self.windowHandle()
        if handle is not None:
            handle.startSystemMove()

    def enterEvent(self, event) -> None:
        self._hover_close_timer.stop()
        if self._hover_expand_enabled and not self._expanded:
            self._hover_open_timer.start()
        super().enterEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._update_mask()
        self.handle.update()
        self.update()
        QTimer.singleShot(0, self._on_post_show)

    def _sync_excluded_rect(self) -> None:
        try:
            from agent_tools import desktop

            if not self.isVisible():
                desktop.set_excluded_rect("qt_edge", None)
                desktop.set_excluded_rect("kwin_edge", None)
                return
            if not _is_wayland_platform():
                g = self.frameGeometry()
                desktop.set_excluded_rect("qt_edge", (g.left(), g.top(), g.right() + 1, g.bottom() + 1))
        except Exception:
            pass

    def moveEvent(self, event) -> None:
        super().moveEvent(event)
        self._sync_excluded_rect()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._sync_excluded_rect()

    def hideEvent(self, event) -> None:
        self._hover_open_timer.stop()
        self._hover_close_timer.stop()
        self.handle._hovered = False
        super().hideEvent(event)
        try:
            from agent_tools import desktop

            desktop.set_excluded_rect("qt_edge", None)
            desktop.set_excluded_rect("kwin_edge", None)
        except Exception:
            pass

    def _on_post_show(self) -> None:
        if not self.isVisible():
            return
        self._update_mask()
        if self._linux_helper is not None:
            self._linux_helper.on_panel_shown(self, self._window_pos())
        self._sync_excluded_rect()

    def leaveEvent(self, event) -> None:
        self._hover_open_timer.stop()
        if self._expanded and not self._pinned_open:
            self._hover_close_timer.start()
        super().leaveEvent(event)

    def _on_hover_open_timeout(self) -> None:
        if self.underMouse() and not self._expanded:
            self.expand(pinned=False)

    def _on_hover_close_timeout(self) -> None:
        if self._expanded and not self._pinned_open and not self.underMouse():
            self.collapse()

    # --- action dispatch ------------------------------------

    def _emit_open_main(self) -> None:
        self.collapse(immediate=True)
        self.open_main_requested.emit()

    def _emit_write(self) -> None:
        self.collapse(immediate=True)
        self.write_requested.emit()

    def _emit_speak(self) -> None:
        self.collapse(immediate=True)
        self.speak_requested.emit()

    def _emit_unload_llm(self) -> None:
        self.collapse(immediate=True)
        self.unload_llm_requested.emit()

    def _emit_quit(self) -> None:
        self.collapse(immediate=True)
        self.quit_requested.emit()


# ============================================================
# MOVABLE MINI FLOATING WINDOW (WRITE / SPEAK + TRANSPARENT 3D)
# ============================================================

class MiniFloatingWidget(QWidget):
    """Movable frameless translucent bar for Write/Speak + optional 3D VRM."""

    send_text_requested = Signal(str)
    stop_requested = Signal()
    paste_image_requested = Signal()
    attach_clipboard_requested = Signal()
    clear_staged_image_requested = Signal()
    ptt_pressed = Signal()
    ptt_released = Signal()
    model_toggled = Signal(bool)
    unload_llm_requested = Signal()
    typing_started = Signal()
    closed_to_dock = Signal()

    WRITE_BAR_WIDTH = 472
    SPEAK_BAR_WIDTH = 392
    MODEL_WIDTH = 300
    MODEL_HEIGHT = 330

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        linux_helper: LinuxPanelHelper | None = None,
    ) -> None:
        super().__init__(parent)
        self._linux_helper = linux_helper
        self._last_target_pos: QPoint | None = None

        self.setWindowTitle(MINI_FLOATING_WINDOW_TITLE)
        self.setWindowFlags(panel_window_flags())
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self._mode: str = "write"
        self._user_moved: bool = False
        self._drag_offset: QPoint | None = None
        self._show_reply_strip: bool = True
        self._show_clipboard_button: bool = False
        self._model_visible: bool = False
        self._model_loaded_url: str = ""
        self._busy: bool = False
        self._ptt_state: str = "idle"
        self._model_webview: QWebEngineView | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # ----------------------------------------------------
        # 1. Transparent 3D VRM Container (top, toggled ON/OFF)
        # ----------------------------------------------------
        self.model_container = QWidget(self)
        self.model_container.setObjectName("miniModelContainer")
        self.model_container.setAttribute(
            Qt.WidgetAttribute.WA_TranslucentBackground, True
        )
        self.model_container.setFixedSize(self.MODEL_WIDTH, self.MODEL_HEIGHT)
        self.model_container.hide()

        self.model_layout = QVBoxLayout(self.model_container)
        self.model_layout.setContentsMargins(0, 0, 0, 0)
        self.model_layout.setSpacing(0)

        root.addWidget(
            self.model_container,
            0,
            Qt.AlignmentFlag.AlignHCenter,
        )

        # ----------------------------------------------------
        # 2. Collapsible Compact Reply Strip
        # ----------------------------------------------------
        self.reply_frame = QWidget(self)
        self.reply_frame.setObjectName("miniReplyFrame")
        self.reply_frame.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.reply_frame.hide()

        reply_layout = QVBoxLayout(self.reply_frame)
        reply_layout.setContentsMargins(10, 6, 8, 8)
        reply_layout.setSpacing(4)

        reply_header = QHBoxLayout()
        reply_header.setContentsMargins(0, 0, 0, 0)
        reply_header.setSpacing(6)

        self.reply_title = QLabel("Historia")
        self.reply_title.setObjectName("miniReplyTitle")

        self.reply_status = QLabel("")
        self.reply_status.setObjectName("miniReplyStatus")

        self.reply_dismiss_btn = QPushButton("\u00d7")
        self.reply_dismiss_btn.setObjectName("miniTinyCloseBtn")
        self.reply_dismiss_btn.setFixedSize(20, 20)
        self.reply_dismiss_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reply_dismiss_btn.setToolTip("Hide reply")
        self.reply_dismiss_btn.clicked.connect(self.hide_reply_strip)

        reply_header.addWidget(self.reply_title)
        reply_header.addWidget(self.reply_status, 1)
        reply_header.addWidget(self.reply_dismiss_btn)

        self.reply_view = QTextEdit()
        self.reply_view.setObjectName("miniReplyView")
        self.reply_view.setReadOnly(True)
        self.reply_view.setMinimumHeight(46)
        self.reply_view.setMaximumHeight(130)

        reply_layout.addLayout(reply_header)
        reply_layout.addWidget(self.reply_view)

        root.addWidget(self.reply_frame)

        # ----------------------------------------------------
        # 3. Staged Screenshot Preview Chip
        # ----------------------------------------------------
        self.image_chip = QWidget(self)
        self.image_chip.setObjectName("miniImageChip")
        self.image_chip.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.image_chip.hide()

        chip_layout = QHBoxLayout(self.image_chip)
        chip_layout.setContentsMargins(8, 5, 8, 5)
        chip_layout.setSpacing(8)

        self.image_thumb = QLabel()
        self.image_thumb.setObjectName("miniImageThumb")
        self.image_thumb.setFixedSize(44, 34)
        self.image_thumb.setScaledContents(True)

        self.image_label = QLabel("Screenshot attached")
        self.image_label.setObjectName("miniImageLabel")

        self.image_remove_btn = QPushButton("\u00d7")
        self.image_remove_btn.setObjectName("miniTinyCloseBtn")
        self.image_remove_btn.setFixedSize(20, 20)
        self.image_remove_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.image_remove_btn.setToolTip("Remove attached image")
        self.image_remove_btn.clicked.connect(
            self.clear_staged_image_requested.emit
        )

        chip_layout.addWidget(self.image_thumb)
        chip_layout.addWidget(self.image_label, 1)
        chip_layout.addWidget(self.image_remove_btn)

        root.addWidget(self.image_chip)

        # ----------------------------------------------------
        # 4. Compact Bottom Bar (Write Mode / Speak Mode)
        # ----------------------------------------------------
        self.bar_frame = QWidget(self)
        self.bar_frame.setObjectName("miniBarFrame")
        self.bar_frame.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        bar_layout = QHBoxLayout(self.bar_frame)
        bar_layout.setContentsMargins(8, 7, 8, 7)
        bar_layout.setSpacing(6)

        self.drag_grip = QLabel("\u22ee\u22ee")
        self.drag_grip.setObjectName("miniDragGrip")
        self.drag_grip.setToolTip("Drag to move")
        self.drag_grip.setCursor(Qt.CursorShape.OpenHandCursor)
        self.drag_grip.setFixedWidth(16)
        self.drag_grip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bar_layout.addWidget(self.drag_grip)

        self.mode_stack = QStackedWidget(self.bar_frame)
        self.mode_stack.setObjectName("miniModeStack")

        # --- Write mode page (index 0) ---
        write_page = QWidget()
        write_page.setObjectName("miniModePage")
        write_layout = QHBoxLayout(write_page)
        write_layout.setContentsMargins(0, 0, 0, 0)
        write_layout.setSpacing(6)

        self.text_input = QPlainTextEdit()
        self.text_input.setObjectName("miniTextInput")
        self.text_input.setPlaceholderText("Write to Historia... (Ctrl+V for image)")
        self.text_input.document().setDocumentMargin(2)
        self.text_input.setFixedHeight(38)
        self.text_input.installEventFilter(self)
        self.text_input.textChanged.connect(self._on_text_input_changed)

        self.send_btn = QPushButton("Send")
        self.send_btn.setObjectName("miniPrimaryBtn")
        self.send_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_btn.clicked.connect(self._on_send_clicked)

        write_layout.addWidget(self.text_input, 1)
        write_layout.addWidget(self.send_btn)
        self.mode_stack.addWidget(write_page)

        # --- Speak mode page (index 1) ---
        speak_page = QWidget()
        speak_page.setObjectName("miniModePage")
        speak_layout = QHBoxLayout(speak_page)
        speak_layout.setContentsMargins(0, 0, 0, 0)
        speak_layout.setSpacing(6)

        self.ptt_btn = QPushButton("Hold to Speak")
        self.ptt_btn.setObjectName("miniPttBtn")
        self.ptt_btn.setMinimumHeight(38)
        self.ptt_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.ptt_btn.pressed.connect(self.ptt_pressed.emit)
        self.ptt_btn.released.connect(self.ptt_released.emit)

        speak_layout.addWidget(self.ptt_btn, 1)
        self.mode_stack.addWidget(speak_page)

        bar_layout.addWidget(self.mode_stack, 1)

        # --- Optional Clipboard Attach button (controlled by Mini Panel Options) ---
        self.shot_btn = QPushButton("Clip")
        self.shot_btn.setObjectName("miniToolBtn")
        self.shot_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.shot_btn.setToolTip("Attach image currently on clipboard")
        self.shot_btn.clicked.connect(self.attach_clipboard_requested.emit)
        self.shot_btn.hide()
        bar_layout.addWidget(self.shot_btn)

        # --- Transparent 3D Model toggle ---
        self.model_btn = QPushButton("3D")
        self.model_btn.setObjectName("miniToolBtn")
        self.model_btn.setCheckable(True)
        self.model_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.model_btn.setToolTip("Show/hide transparent 3D Historia model")
        self.model_btn.toggled.connect(self._on_model_button_toggled)
        bar_layout.addWidget(self.model_btn)

        # --- Managed LLM quick-unload button (hidden in external mode) ---
        self.unload_btn = QPushButton("Unload")
        self.unload_btn.setObjectName("miniUnloadBtn")
        self.unload_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.unload_btn.setToolTip("Unload local llama-server from VRAM now")
        self.unload_btn.clicked.connect(self.unload_llm_requested.emit)
        self.unload_btn.hide()
        bar_layout.addWidget(self.unload_btn)

        # --- Close back to edge dock ---
        self.close_btn = QPushButton("\u00d7")
        self.close_btn.setObjectName("miniCloseBtn")
        self.close_btn.setFixedSize(30, 34)
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.setToolTip("Close back to edge panel")
        self.close_btn.clicked.connect(self.close_to_dock)
        bar_layout.addWidget(self.close_btn)

        root.addWidget(self.bar_frame)

        # Ctrl+V shortcut so pasting a screenshot works even in Speak mode.
        self._paste_shortcut = QShortcut(QKeySequence.StandardKey.Paste, self)
        self._paste_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self._paste_shortcut.activated.connect(self._on_window_paste_shortcut)

        # Esc closes the floating bar back to the edge dock.
        self._esc_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._esc_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self._esc_shortcut.activated.connect(self.close_to_dock)

        self.setStyleSheet(
            """
            QWidget#miniModelContainer,
            QWidget#miniModeStack,
            QWidget#miniModePage {
                background: transparent;
            }
            QWidget#miniBarFrame {
                background: rgba(16, 18, 24, 238);
                border: 1px solid rgba(184, 255, 245, 75);
                border-radius: 15px;
            }
            QLabel#miniDragGrip {
                background: transparent;
                color: #7c8494;
                font-size: 13px;
                font-weight: 700;
            }
            QLabel#miniDragGrip:hover {
                color: #b8fff5;
            }
            QPlainTextEdit#miniTextInput {
                background: rgba(25, 29, 38, 240);
                color: #ffffff;
                border: 1px solid rgba(255, 255, 255, 35);
                border-radius: 10px;
                padding: 4px 8px;
                font-size: 13px;
                selection-background-color: rgba(184, 255, 245, 80);
            }
            QPlainTextEdit#miniTextInput:focus {
                border-color: #b8fff5;
            }
            QPushButton#miniPrimaryBtn {
                background: #23303a;
                color: #eafffc;
                border: 1px solid rgba(184, 255, 245, 130);
                border-radius: 9px;
                padding: 7px 12px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton#miniPrimaryBtn:hover {
                background: #2d424e;
                border-color: #b8fff5;
            }
            QPushButton#miniPrimaryBtn:disabled {
                background: #171a21;
                color: #6f7682;
                border-color: rgba(255, 255, 255, 24);
            }
            QPushButton#miniPttBtn {
                background: rgba(30, 36, 48, 245);
                color: #eafffc;
                border: 1px solid rgba(184, 255, 245, 110);
                border-radius: 10px;
                padding: 7px 14px;
                font-size: 13px;
                font-weight: 600;
            }
            QPushButton#miniPttBtn:hover {
                background: rgba(42, 52, 66, 250);
                border-color: #b8fff5;
            }
            QPushButton#miniPttBtn[pttState="recording"] {
                background: rgba(110, 30, 42, 245);
                color: #ffffff;
                border: 2px solid #ff7b8a;
            }
            QPushButton#miniPttBtn[pttState="transcribing"] {
                background: rgba(38, 48, 66, 245);
                color: #b8fff5;
                border: 1px solid #b8fff5;
            }
            QPushButton#miniPttBtn:disabled {
                background: #171a21;
                color: #6f7682;
                border-color: rgba(255, 255, 255, 24);
            }
            QPushButton#miniToolBtn {
                background: rgba(27, 30, 38, 235);
                color: #d6dbe6;
                border: 1px solid rgba(255, 255, 255, 38);
                border-radius: 9px;
                padding: 7px 9px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton#miniToolBtn:hover {
                background: rgba(42, 47, 58, 245);
                border-color: rgba(184, 255, 245, 140);
                color: #ffffff;
            }
            QPushButton#miniToolBtn:checked {
                background: rgba(34, 62, 66, 245);
                border-color: #b8fff5;
                color: #eafffc;
            }
            QPushButton#miniUnloadBtn {
                background: rgba(27, 30, 38, 235);
                color: #cfd5e0;
                border: 1px solid rgba(255, 255, 255, 38);
                border-radius: 9px;
                padding: 7px 9px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton#miniUnloadBtn[llmState="running"] {
                background: rgba(54, 29, 36, 242);
                color: #ffd6dc;
                border-color: rgba(255, 145, 165, 110);
            }
            QPushButton#miniUnloadBtn[llmState="running"]:hover {
                background: rgba(84, 38, 48, 250);
                border-color: #ff9eb0;
                color: #ffffff;
            }
            QPushButton#miniUnloadBtn[llmState="starting"] {
                background: rgba(54, 46, 26, 242);
                color: #ffd580;
                border-color: rgba(255, 213, 128, 120);
            }
            QPushButton#miniUnloadBtn[llmState="error"] {
                background: rgba(62, 24, 30, 242);
                color: #ff9a9a;
                border-color: rgba(255, 120, 120, 120);
            }
            QPushButton#miniUnloadBtn:disabled {
                background: rgba(22, 24, 30, 220);
                color: #6f7682;
                border-color: rgba(255, 255, 255, 22);
            }
            QPushButton#miniCloseBtn {
                background: rgba(27, 30, 38, 235);
                color: #cfd5e0;
                border: 1px solid rgba(255, 255, 255, 35);
                border-radius: 9px;
                font-size: 15px;
                font-weight: 700;
                padding: 0px;
            }
            QPushButton#miniCloseBtn:hover {
                background: rgba(82, 32, 38, 245);
                border-color: #ff8d8d;
                color: #ffffff;
            }
            QWidget#miniReplyFrame {
                background: rgba(14, 17, 23, 228);
                border: 1px solid rgba(184, 255, 245, 65);
                border-radius: 13px;
            }
            QLabel#miniReplyTitle {
                background: transparent;
                color: #b8fff5;
                font-size: 11px;
                font-weight: 700;
            }
            QLabel#miniReplyStatus {
                background: transparent;
                color: #8f98a8;
                font-size: 11px;
            }
            QTextEdit#miniReplyView {
                background: transparent;
                color: #f0f4f8;
                border: none;
                font-size: 12px;
                padding: 0px;
                selection-background-color: rgba(184, 255, 245, 80);
            }
            QWidget#miniImageChip {
                background: rgba(22, 26, 35, 235);
                border: 1px solid rgba(184, 255, 245, 70);
                border-radius: 10px;
            }
            QLabel#miniImageThumb {
                background: #101218;
                border: 1px solid rgba(255, 255, 255, 35);
                border-radius: 4px;
            }
            QLabel#miniImageLabel {
                background: transparent;
                color: #d8e2ee;
                font-size: 11px;
            }
            QPushButton#miniTinyCloseBtn {
                background: transparent;
                color: #9aa2b1;
                border: none;
                border-radius: 10px;
                font-size: 13px;
                font-weight: 700;
                padding: 0px;
            }
            QPushButton#miniTinyCloseBtn:hover {
                background: rgba(255, 255, 255, 22);
                color: #ffffff;
            }
            QScrollBar:vertical { background: transparent; width: 6px; margin: 2px; }
            QScrollBar::handle:vertical { background: rgba(184, 255, 245, 95); border-radius: 3px; min-height: 20px; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
            """
        )

        self._sync_text_input_height()
        self._apply_compact_size(preserve_bottom=False)

    def _sync_text_input_height(self) -> None:
        """Ensure the input viewport fits at least one full line.

        QPlainTextEdit computes its vertical scroll pageStep in lines; if the
        viewport is shorter than one line plus document margins, pageStep drops
        to 0 and deleting wrapped text leaves the scrollbar past the last block
        (firstVisibleBlock becomes invalid, hiding all text).
        """
        self.text_input.ensurePolished()
        fm = self.text_input.fontMetrics()
        line_height = max(fm.height(), fm.lineSpacing())
        doc_margin = int(round(self.text_input.document().documentMargin()))
        # Border (2px) + vertical padding (8px) + document margins + 6px buffer.
        min_height = max(38, line_height + doc_margin * 2 + 16)
        self.text_input.setFixedHeight(min_height)

    # --- transparent webview management ---------------------

    def _ensure_model_webview(self) -> QWebEngineView:
        if self._model_webview is None:
            view = QWebEngineView(self.model_container)
            view.setObjectName("miniModelWebView")
            view.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
            view.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
            view.setStyleSheet("background: transparent; border: none;")
            view.page().setBackgroundColor(Qt.GlobalColor.transparent)
            self.model_layout.addWidget(view)
            self._model_webview = view
        return self._model_webview

    def active_model_webview(self) -> QWebEngineView | None:
        if (
            self.isVisible()
            and self._model_visible
            and self._model_webview is not None
        ):
            return self._model_webview
        return None

    def show_transparent_model(self, url: str) -> None:
        view = self._ensure_model_webview()
        self._model_visible = True
        if not self.model_btn.isChecked():
            was = self.model_btn.blockSignals(True)
            self.model_btn.setChecked(True)
            self.model_btn.blockSignals(was)

        if self._model_loaded_url != url:
            self._model_loaded_url = url
            view.setUrl(QUrl(url))

        self.model_container.show()
        self._apply_compact_size(preserve_bottom=True)

    def hide_transparent_model(self, unload: bool = False) -> None:
        self._model_visible = False
        if self.model_btn.isChecked():
            was = self.model_btn.blockSignals(True)
            self.model_btn.setChecked(False)
            self.model_btn.blockSignals(was)

        self.model_container.hide()
        if unload and self._model_webview is not None:
            self._model_loaded_url = ""
            self._model_webview.setUrl(QUrl("about:blank"))
        self._apply_compact_size(preserve_bottom=True)

    def reload_model_url(self, url: str) -> None:
        if self._model_webview is not None and self._model_visible:
            self._model_loaded_url = url
            self._model_webview.setUrl(QUrl(url))
        else:
            self._model_loaded_url = ""

    def _on_model_button_toggled(self, checked: bool) -> None:
        self.model_toggled.emit(bool(checked))

    # --- mode & options -------------------------------------

    def set_mode(self, mode: str) -> None:
        normalized = "speak" if mode == "speak" else "write"
        self._mode = normalized
        self.mode_stack.setCurrentIndex(1 if normalized == "speak" else 0)
        self._apply_compact_size(preserve_bottom=self.isVisible())
        if normalized == "write":
            self.text_input.setFocus()

    @property
    def mode(self) -> str:
        return self._mode

    def set_show_reply_strip(self, enabled: bool) -> None:
        self._show_reply_strip = bool(enabled)
        if not self._show_reply_strip:
            self.hide_reply_strip()

    def set_show_clipboard_button(self, enabled: bool) -> None:
        self._show_clipboard_button = bool(enabled)
        self.shot_btn.setVisible(self._show_clipboard_button)
        self._apply_compact_size(preserve_bottom=self.isVisible())

    # --- sizing & placement ---------------------------------

    def _target_width(self) -> int:
        base = (
            self.SPEAK_BAR_WIDTH
            if self._mode == "speak"
            else self.WRITE_BAR_WIDTH
        )
        if self._show_clipboard_button:
            base += 46
        return max(base, self.MODEL_WIDTH + 16)

    def _apply_compact_size(self, preserve_bottom: bool = True) -> None:
        old_bottom = self.y() + self.height()
        old_center_x = self.x() + self.width() // 2

        width = self._target_width()
        self.setFixedWidth(width)
        self.layout().activate()
        hint_height = max(56, self.sizeHint().height())
        self.setFixedHeight(hint_height)

        if preserve_bottom and self.isVisible():
            new_x = old_center_x - width // 2
            new_y = old_bottom - hint_height
            clamped = _clamp_point_to_virtual_desktop(
                QPoint(new_x, new_y), width, hint_height
            )
            self._last_target_pos = clamped
            if not _is_wayland_platform():
                self.move(clamped)

    def position_near_dock(self, anchor_left_point: QPoint) -> None:
        """Place next to the middle-right edge dock unless user moved it."""
        if self._user_moved:
            return
        self._apply_compact_size(preserve_bottom=False)
        x = anchor_left_point.x() - self.width()
        y = anchor_left_point.y() - self.height() // 2
        clamped = _clamp_point_to_virtual_desktop(
            QPoint(x, y), self.width(), self.height()
        )
        self._last_target_pos = clamped
        if not _is_wayland_platform():
            self.move(clamped)

    # --- reply strip & staged image -------------------------

    def start_reply_stream(self, status: str = "Thinking...") -> None:
        if not self._show_reply_strip:
            return
        self.reply_status.setText(status)
        self.reply_view.clear()
        if self.reply_frame.isHidden():
            self.reply_frame.show()
            self._apply_compact_size(preserve_bottom=True)

    def update_reply_status(self, status: str) -> None:
        if not self._show_reply_strip:
            return
        self.reply_status.setText(status)
        if self.reply_frame.isHidden():
            self.reply_frame.show()
            self._apply_compact_size(preserve_bottom=True)

    def append_reply_token(self, token: str) -> None:
        if not self._show_reply_strip:
            return
        if self.reply_frame.isHidden():
            self.reply_frame.show()
            self._apply_compact_size(preserve_bottom=True)
        self.reply_status.setText("Replying...")
        self.reply_view.insertPlainText(token)
        cursor = self.reply_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.reply_view.setTextCursor(cursor)

    def finish_reply_stream(self) -> None:
        if not self.reply_frame.isHidden():
            self.reply_status.setText("")

    def show_notice(self, text: str) -> None:
        if not text:
            return
        self.reply_status.setText("Notice")
        self.reply_view.setPlainText(text)
        if self.reply_frame.isHidden():
            self.reply_frame.show()
            self._apply_compact_size(preserve_bottom=True)

    def hide_reply_strip(self) -> None:
        if not self.reply_frame.isHidden():
            self.reply_frame.hide()
            self._apply_compact_size(preserve_bottom=True)

    def set_staged_image(self, pixmap: QPixmap | None) -> None:
        if pixmap is None or pixmap.isNull():
            if not self.image_chip.isHidden():
                self.image_chip.hide()
                self._apply_compact_size(preserve_bottom=True)
            return

        self.image_thumb.setPixmap(pixmap)
        if self.image_chip.isHidden():
            self.image_chip.show()
            self._apply_compact_size(preserve_bottom=True)

    # --- busy & PTT visual states ---------------------------

    def set_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        if self._busy:
            self.send_btn.setText("Stop")
            self.send_btn.setToolTip("Stop current task (Ctrl+Alt+Esc)")
            self.send_btn.setEnabled(True)
        else:
            self.send_btn.setText("Send")
            self.send_btn.setToolTip("")
            self.send_btn.setEnabled(True)
        self.shot_btn.setEnabled(not self._busy)
        if self._ptt_state == "idle":
            self.ptt_btn.setEnabled(not self._busy)

    def _on_text_input_changed(self) -> None:
        if not self.text_input.firstVisibleBlock().isValid():
            self.text_input.verticalScrollBar().setValue(0)
            self.text_input.ensureCursorVisible()
        if self._busy:
            return
        if self.text_input.toPlainText().strip():
            self.typing_started.emit()

    def sync_llm_status(self, status: LlamaServerStatus) -> None:
        was_visible = not self.unload_btn.isHidden()
        self.unload_btn.setVisible(status.is_managed)
        if status.is_managed:
            if status.state == STATE_RUNNING:
                self.unload_btn.setText("Unload")
                self.unload_btn.setEnabled(True)
                if (
                    status.policy == POLICY_IDLE
                    and status.idle_remaining_seconds is not None
                ):
                    total = max(0, int(round(status.idle_remaining_seconds)))
                    mins, secs = divmod(total, 60)
                    countdown = f"{mins}m {secs:02d}s" if mins else f"{secs}s"
                    self.unload_btn.setToolTip(
                        f"LLM loaded (auto-unload in {countdown}). Click to unload now."
                    )
                elif status.policy == POLICY_ALWAYS_OPEN:
                    self.unload_btn.setToolTip(
                        "LLM loaded (Always Open). Click to unload from VRAM now."
                    )
                else:
                    self.unload_btn.setToolTip("LLM loaded. Click to unload now.")
            elif status.state == STATE_STARTING:
                self.unload_btn.setText("Load...")
                self.unload_btn.setEnabled(True)
                self.unload_btn.setToolTip("Loading LLM into VRAM... Click to cancel.")
            elif status.state == STATE_STOPPING:
                self.unload_btn.setText("...")
                self.unload_btn.setEnabled(False)
                self.unload_btn.setToolTip("Unloading LLM...")
            elif status.state == STATE_ERROR:
                self.unload_btn.setText("Err")
                self.unload_btn.setEnabled(False)
                self.unload_btn.setToolTip(status.detail)
            else:
                self.unload_btn.setText("Sleep")
                self.unload_btn.setEnabled(False)
                self.unload_btn.setToolTip("LLM is sleeping (VRAM free).")

            self.unload_btn.setProperty("llmState", status.state)
            self.unload_btn.style().unpolish(self.unload_btn)
            self.unload_btn.style().polish(self.unload_btn)

        if was_visible != status.is_managed and self.isVisible():
            self._apply_compact_size(preserve_bottom=True)
            self.ptt_btn.setText("Thinking..." if self._busy else "Hold to Speak")

    def set_ptt_state(self, state: str, level: float = 0.0) -> None:
        self._ptt_state = state
        self.ptt_btn.setProperty("pttState", state)
        if state == "recording":
            bars = int(min(5, max(0, round(level * 5))))
            meter = (" " + "\u2584" * bars) if bars else ""
            self.ptt_btn.setText(f"Recording... release to send{meter}")
            self.ptt_btn.setEnabled(True)
        elif state == "transcribing":
            self.ptt_btn.setText("Transcribing...")
            self.ptt_btn.setEnabled(False)
        elif state == "busy":
            self.ptt_btn.setText("Thinking...")
            self.ptt_btn.setEnabled(False)
        else:
            self.ptt_btn.setText("Thinking..." if self._busy else "Hold to Speak")
            self.ptt_btn.setEnabled(not self._busy)

        self.ptt_btn.style().unpolish(self.ptt_btn)
        self.ptt_btn.style().polish(self.ptt_btn)
        self.ptt_btn.update()

    # --- input handling -------------------------------------

    def _on_send_clicked(self) -> None:
        if self._busy:
            self.stop_requested.emit()
            return
        text = self.text_input.toPlainText().strip()
        self.text_input.clear()
        self.send_text_requested.emit(text)

    def _on_window_paste_shortcut(self) -> None:
        # In Write mode, the text_input eventFilter handles Ctrl+V so normal
        # text pasting still works when the clipboard holds text.
        if self._mode == "write" and self.text_input.hasFocus():
            return
        self.paste_image_requested.emit()

    def eventFilter(self, obj, event) -> bool:
        if obj is self.text_input and event.type() == QEvent.Type.KeyPress:
            if (
                event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                and not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            ):
                self._on_send_clicked()
                return True

            if (
                event.key() == Qt.Key.Key_V
                and event.modifiers() == Qt.KeyboardModifier.ControlModifier
            ):
                # Ask controller to check if clipboard has an image; if so,
                # intercept paste, otherwise let QPlainTextEdit paste text.
                if self._try_paste_image_cb is not None and self._try_paste_image_cb():
                    return True

        return super().eventFilter(obj, event)

    _try_paste_image_cb: Callable[[], bool] | None = None

    def set_try_paste_image_callback(self, callback: Callable[[], bool]) -> None:
        self._try_paste_image_cb = callback

    # --- dragging & closing ---------------------------------

    def _is_draggable_target(self, pos: QPoint) -> bool:
        child = self.childAt(pos)
        if child is None:
            return True
        if isinstance(child, (QPushButton, QPlainTextEdit, QTextEdit)):
            return False
        if self._model_webview is not None and (
            child is self._model_webview
            or self._model_webview.isAncestorOf(child)
        ):
            return False
        return True

    def mousePressEvent(self, event) -> None:
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self._is_draggable_target(event.position().toPoint())
        ):
            if _is_wayland_platform() and self.windowHandle() is not None:
                self._user_moved = True
                self.windowHandle().startSystemMove()
                event.accept()
                return

            self._drag_offset = (
                event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            )
            self.drag_grip.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_offset is not None:
            target = event.globalPosition().toPoint() - self._drag_offset
            clamped = _clamp_point_to_virtual_desktop(
                target, self.width(), self.height()
            )
            self._last_target_pos = clamped
            self.move(clamped)
            self._user_moved = True
            event.accept()
            return
        super().mouseMoveEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self._on_post_show)

    def _sync_excluded_rect(self) -> None:
        try:
            from agent_tools import desktop

            if not self.isVisible():
                desktop.set_excluded_rect("qt_mini", None)
                desktop.set_excluded_rect("kwin_mini", None)
                return
            if not _is_wayland_platform():
                g = self.frameGeometry()
                desktop.set_excluded_rect("qt_mini", (g.left(), g.top(), g.right() + 1, g.bottom() + 1))
            elif self._last_target_pos is not None:
                # Fallback rect on Wayland until KWin reports exact live geometry
                p = self._last_target_pos
                desktop.set_excluded_rect(
                    "qt_mini",
                    (p.x(), p.y(), p.x() + self.width(), p.y() + self.height()),
                )
        except Exception:
            pass

    def moveEvent(self, event) -> None:
        super().moveEvent(event)
        self._sync_excluded_rect()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._sync_excluded_rect()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        try:
            from agent_tools import desktop

            desktop.set_excluded_rect("qt_mini", None)
            desktop.set_excluded_rect("kwin_mini", None)
        except Exception:
            pass

    def _on_post_show(self) -> None:
        if not self.isVisible():
            return
        if self._linux_helper is not None:
            self._linux_helper.on_panel_shown(self, self._last_target_pos)
        self._sync_excluded_rect()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag_offset is not None:
            self._drag_offset = None
            self.drag_grip.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def close_to_dock(self) -> None:
        self.hide_transparent_model(unload=True)
        self.hide()
        self.closed_to_dock.emit()

    def closeEvent(self, event) -> None:
        event.ignore()
        self.close_to_dock()


# ============================================================
# CONTROLLER (TRAY + EDGE DOCK + FLOATING BAR + HOTKEYS)
# ============================================================

class MiniPanelController(QObject):
    """Coordinates background tray mode, edge dock, mini bar, and hotkeys."""

    def __init__(self, main_window) -> None:
        super().__init__(main_window)
        self.main_window = main_window
        self._in_mini_mode = False
        self._edge_hidden_by_user = False

        self.tray_icon = QSystemTrayIcon(
            create_historia_tray_icon(main_window.project_root),
            self,
        )
        self.tray_icon.setToolTip("Historia-chan")
        self.tray_icon.activated.connect(self._on_tray_activated)

        self._tray_menu = QMenu()
        self.action_open = QAction("Open Historia", self._tray_menu)
        self.action_write = QAction("Write to Historia", self._tray_menu)
        self.action_speak = QAction("Speak to Historia", self._tray_menu)
        self.action_toggle_edge = QAction("Show / Hide Edge Panel", self._tray_menu)
        self.action_unload_llm = QAction("Unload LLM Now", self._tray_menu)
        self.action_unload_llm.setVisible(False)
        self.action_quit = QAction("Quit Historia", self._tray_menu)

        self.action_open.triggered.connect(self.exit_mini_mode)
        self.action_write.triggered.connect(self.open_write_bar)
        self.action_speak.triggered.connect(self.open_speak_bar)
        self.action_toggle_edge.triggered.connect(self.toggle_edge_dock_visibility)
        self.action_unload_llm.triggered.connect(self.main_window.unload_llm_now)
        self.action_quit.triggered.connect(self.main_window.quit_application)

        self._tray_menu.addAction(self.action_open)
        self._tray_menu.addSeparator()
        self._tray_menu.addAction(self.action_write)
        self._tray_menu.addAction(self.action_speak)
        self._tray_menu.addAction(self.action_toggle_edge)
        self._tray_menu.addAction(self.action_unload_llm)
        self._tray_menu.addSeparator()
        self._tray_menu.addAction(self.action_quit)
        self.tray_icon.setContextMenu(self._tray_menu)

        self._linux_helper = LinuxPanelHelper(
            edge_handle_width=EdgeDockWidget.HANDLE_WIDTH,
            dock_gap=16,
        )
        self._linux_helper.start()

        self.edge_dock = EdgeDockWidget(linux_helper=self._linux_helper)
        self.edge_dock.open_main_requested.connect(self.exit_mini_mode)
        self.edge_dock.write_requested.connect(self.open_write_bar)
        self.edge_dock.speak_requested.connect(self.open_speak_bar)
        self.edge_dock.unload_llm_requested.connect(self.main_window.unload_llm_now)
        self.edge_dock.quit_requested.connect(self.main_window.quit_application)

        self.floating = MiniFloatingWidget(linux_helper=self._linux_helper)
        self.floating.send_text_requested.connect(self._on_mini_send_text)
        self.floating.stop_requested.connect(self.main_window.abort_current_turn)
        self.floating.paste_image_requested.connect(self._on_mini_paste_image)
        self.floating.attach_clipboard_requested.connect(
            self._on_mini_attach_clipboard
        )
        self.floating.clear_staged_image_requested.connect(
            self.main_window.clear_staged_image
        )
        self.floating.ptt_pressed.connect(self._on_mini_ptt_pressed)
        self.floating.ptt_released.connect(self._on_mini_ptt_released)
        self.floating.model_toggled.connect(self._on_mini_model_toggled)
        self.floating.unload_llm_requested.connect(self.main_window.unload_llm_now)
        self.floating.typing_started.connect(self._on_mini_typing_started)
        self.floating.closed_to_dock.connect(self._on_floating_closed)
        self.floating.set_try_paste_image_callback(self._try_stage_clipboard_image)

        self.toggle_hotkey_bridge = GlobalHotkeyBridge(self)
        self.toggle_hotkey_bridge.triggered.connect(self.toggle_mini_mode)
        self.toggle_hotkey_bridge.error.connect(self._on_hotkey_error)

        self.ptt_hotkey_bridge = GlobalPushToTalkBridge(self)
        self.ptt_hotkey_bridge.ptt_pressed.connect(self._on_global_ptt_pressed)
        self.ptt_hotkey_bridge.ptt_released.connect(self._on_global_ptt_released)
        self.ptt_hotkey_bridge.error.connect(self._on_hotkey_error)

        # Keep edge dock snapped when display geometry changes.
        primary = QGuiApplication.primaryScreen()
        if primary is not None:
            primary.availableGeometryChanged.connect(
                lambda _rect: self.edge_dock.snap_to_edge()
            )

        if QSystemTrayIcon.isSystemTrayAvailable():
            self.tray_icon.show()

    # --- state & options ------------------------------------

    @property
    def is_in_mini_mode(self) -> bool:
        return self._in_mini_mode

    def apply_options(self, options: dict) -> None:
        self.edge_dock.set_hover_expand_enabled(
            bool(options.get("edge_dock_hover_expand", True))
        )
        self.floating.set_show_reply_strip(
            bool(options.get("mini_show_reply_strip", True))
        )
        self.floating.set_show_clipboard_button(
            bool(options.get("mini_show_clipboard_shot_button", False))
        )

        toggle_key = str(options.get("mini_panel_hotkey", "<ctrl>+<alt>+h")).strip()
        self.toggle_hotkey_bridge.set_hotkey(toggle_key, enabled=bool(toggle_key))

        ptt_enabled = bool(options.get("mini_ptt_hotkey_enabled", True))
        ptt_key = str(options.get("mini_ptt_hotkey", "f9")).strip()
        self.ptt_hotkey_bridge.set_hotkey(
            ptt_key,
            enabled=ptt_enabled and bool(ptt_key),
        )

    # --- mode transitions -----------------------------------

    def toggle_mini_mode(self) -> None:
        if self._in_mini_mode or not self.main_window.isVisible():
            self.exit_mini_mode()
        else:
            self.enter_mini_mode()

    def enter_mini_mode(self) -> None:
        self._in_mini_mode = True

        # Unload main window's WebGL viewer while hidden so only one VRM
        # instance is ever resident in GPU memory.
        self.main_window.suspend_main_model_viewer()
        self.main_window.hide()

        if QSystemTrayIcon.isSystemTrayAvailable() and not self.tray_icon.isVisible():
            self.tray_icon.show()

        if not self._edge_hidden_by_user:
            self.edge_dock.collapse(immediate=True)
            self.edge_dock.snap_to_edge()
            self.edge_dock.show()
            self.edge_dock.raise_()

    def exit_mini_mode(self) -> None:
        self._in_mini_mode = False

        if self.floating.isVisible():
            self.floating.hide_transparent_model(unload=True)
            self.floating.hide()
        self.main_window.release_viewer_server("mini")

        self.edge_dock.collapse(immediate=True)
        self.edge_dock.hide()

        self.main_window.show()
        self.main_window.setWindowState(
            self.main_window.windowState() & ~Qt.WindowState.WindowMinimized
        )
        self.main_window.raise_()
        self.main_window.activateWindow()
        self.main_window.resume_main_model_viewer_if_needed()

    def toggle_edge_dock_visibility(self) -> None:
        if self.edge_dock.isVisible():
            self._edge_hidden_by_user = True
            self.edge_dock.collapse()
            self.edge_dock.hide()
        else:
            self._edge_hidden_by_user = False
            self.edge_dock.snap_to_edge()
            self.edge_dock.show()
            self.edge_dock.raise_()

    def open_write_bar(self) -> None:
        if not self._in_mini_mode and self.main_window.isVisible():
            self.enter_mini_mode()
        self.floating.setAttribute(
            Qt.WidgetAttribute.WA_ShowWithoutActivating, False
        )
        self.floating.set_mode("write")
        self.floating.position_near_dock(self.edge_dock.anchor_left_point())
        self.floating.show()
        self.floating.raise_()
        self.floating.activateWindow()
        self.floating.text_input.setFocus()

    def open_speak_bar(self, activate: bool = True) -> None:
        if not self._in_mini_mode and self.main_window.isVisible():
            self.enter_mini_mode()
        self.floating.setAttribute(
            Qt.WidgetAttribute.WA_ShowWithoutActivating, not activate
        )
        self.floating.set_mode("speak")
        self.floating.position_near_dock(self.edge_dock.anchor_left_point())
        self.floating.show()
        self.floating.raise_()
        if activate:
            self.floating.activateWindow()

    # --- tray & floating callbacks --------------------------

    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.exit_mini_mode()

    def _on_mini_send_text(self, text: str) -> None:
        self.main_window.send_from_mini(text)

    def _try_stage_clipboard_image(self) -> bool:
        return self.main_window.try_stage_clipboard_image_from_mini()

    def _on_mini_paste_image(self) -> None:
        if not self.main_window.try_stage_clipboard_image_from_mini():
            self.floating.show_notice("No image found on the clipboard.")

    def _on_mini_attach_clipboard(self) -> None:
        if not self.main_window.try_stage_clipboard_image_from_mini():
            self.floating.show_notice("No image found on the clipboard.")

    def _on_mini_ptt_pressed(self) -> None:
        self.main_window.start_ptt_capture(source="mini")

    def _on_mini_ptt_released(self) -> None:
        self.main_window.finish_ptt_capture()

    def _on_global_ptt_pressed(self) -> None:
        # If in mini mode (or main window is hidden) and Speak bar isn't open
        # yet, automatically open the mini Speak bar as requested!
        if self._in_mini_mode or not self.main_window.isVisible():
            if not self.floating.isVisible() or self.floating.mode != "speak":
                self.open_speak_bar(activate=False)
            self.main_window.start_ptt_capture(source="mini")
        else:
            # Main window is visible; if mini Speak bar isn't open yet and the
            # global PTT hotkey is used, open mini Speak bar if preferred or
            # record directly in main window. Opening Speak bar when main
            # window is NOT active gives instant visual feedback over games/apps.
            if not self.main_window.isActiveWindow():
                if not self.floating.isVisible() or self.floating.mode != "speak":
                    self.floating.setAttribute(
                        Qt.WidgetAttribute.WA_ShowWithoutActivating, True
                    )
                    self.floating.set_mode("speak")
                    self.floating.position_near_dock(
                        self.edge_dock.anchor_left_point()
                    )
                    self.floating.show()
                    self.floating.raise_()
                self.main_window.start_ptt_capture(source="mini")
            else:
                self.main_window.start_ptt_capture(source="main")

    def _on_global_ptt_released(self) -> None:
        self.main_window.finish_ptt_capture()

    def _on_mini_model_toggled(self, enabled: bool) -> None:
        if enabled:
            try:
                self.main_window.acquire_viewer_server("mini")
            except RuntimeError as exc:
                self.floating.hide_transparent_model(unload=False)
                self.floating.show_notice(str(exc))
                return
            url = self.main_window.viewer_url(transparent=True)
            self.floating.show_transparent_model(url)
        else:
            self.floating.hide_transparent_model(unload=True)
            self.main_window.release_viewer_server("mini")

    def _on_floating_closed(self) -> None:
        self.main_window.cancel_ptt_if_recording()
        self.main_window.release_viewer_server("mini")
        if self._in_mini_mode and not self._edge_hidden_by_user:
            self.edge_dock.snap_to_edge()
            self.edge_dock.show()
            self.edge_dock.raise_()

    def _on_hotkey_error(self, message: str) -> None:
        logger.warning("Global hotkey notice: %s", message)

    # --- synchronization from ChatWindow --------------------

    def active_model_webview(self) -> QWebEngineView | None:
        return self.floating.active_model_webview()

    def reload_model_if_active(self) -> None:
        if self.floating.active_model_webview() is not None:
            self.floating.reload_model_url(
                self.main_window.viewer_url(transparent=True)
            )

    def _on_mini_typing_started(self) -> None:
        self.main_window.prewarm_llm("mini typing")

    def sync_llm_status(self, status: LlamaServerStatus) -> None:
        self.edge_dock.sync_llm_status(status)
        self.floating.sync_llm_status(status)
        self.action_unload_llm.setVisible(status.is_managed)
        if status.is_managed:
            can_unload = status.state in (STATE_RUNNING, STATE_STARTING)
            self.action_unload_llm.setEnabled(can_unload)
            self.action_unload_llm.setText(
                "Unload LLM Now" if can_unload else "LLM Sleeping (VRAM free)"
            )

    def sync_busy_state(self, busy: bool) -> None:
        self.floating.set_busy(busy)

    def sync_staged_image(self, pixmap: QPixmap | None) -> None:
        self.floating.set_staged_image(pixmap)

    def on_reply_started(self, status: str = "Thinking...") -> None:
        if self.floating.isVisible():
            self.floating.start_reply_stream(status=status)

    def on_status_update(self, status: str) -> None:
        if self.floating.isVisible():
            self.floating.update_reply_status(status)

    def on_reply_token(self, token: str) -> None:
        if self.floating.isVisible():
            self.floating.append_reply_token(token)

    def on_reply_finished(self) -> None:
        if self.floating.isVisible():
            self.floating.finish_reply_stream()

    def on_system_notice(self, text: str) -> None:
        if self.floating.isVisible():
            self.floating.show_notice(text)

    def set_ptt_state(self, state: str, level: float = 0.0) -> None:
        self.floating.set_ptt_state(state, level)

    # --- clean shutdown -------------------------------------

    def shutdown(self) -> None:
        self.toggle_hotkey_bridge.stop()
        self.ptt_hotkey_bridge.stop()
        self.floating.hide_transparent_model(unload=True)
        self.floating.hide()
        self.edge_dock.hide()
        self.tray_icon.hide()
        self._linux_helper.shutdown()
