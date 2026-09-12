from __future__ import annotations

import base64
import functools
import http.server
import json
import socketserver
import threading

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import (
    QEvent,
    QPoint,
    QPropertyAnimation,
    QEasingCurve,
    Qt,
    QThread,
    Signal,
    QUrl,
)

from PySide6.QtGui import QTextCursor

from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QStackedLayout,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from PySide6.QtWebEngineWidgets import QWebEngineView

from llm.client import LlamaCppClient
from llm.agent import WebAgent
from speech.stt import SpeechRecognitionWorker
from speech.tts import KokoroTTS


# ============================================================
# CHAT MESSAGE
# ============================================================

@dataclass(slots=True)
class ChatMessage:
    role: str
    content: str


# ============================================================
# CHAT WORKER
# ============================================================

class ChatWorker(QThread):

    token_received = Signal(str)
    finished_with_reply = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        agent: WebAgent,
        history: list[dict[str, str]], 
    ) -> None:

        super().__init__()

        self.agent = agent
        self.history = history 

    def run(self) -> None:

        reply = ""

        try:
            for token in self.agent.ask_stream(self.history):
                reply += token
                self.token_received.emit(token)

            self.finished_with_reply.emit(reply.strip())

        except Exception as exc:
            self.failed.emit(str(exc))


# ============================================================
# LOCAL WEB SERVER
# ============================================================

class LocalWebServer:

    def __init__(
        self,
        directory: str,
        host: str = "127.0.0.1",
        port: int = 8000,
    ) -> None:

        self.directory = directory
        self.host = host
        self.port = port

        self.httpd = None
        self.thread = None

    def start(self) -> None:

        if self.httpd is not None:
            return

        handler = functools.partial(
            http.server.SimpleHTTPRequestHandler,
            directory=self.directory,
        )

        class ReusableTCPServer(
            socketserver.TCPServer
        ):
            allow_reuse_address = True

        try:

            self.httpd = ReusableTCPServer(
                (
                    self.host,
                    self.port,
                ),
                handler,
            )

        except OSError as exc:

            self.httpd = None

            raise RuntimeError(
                f"Could not start local web server "
                f"on port {self.port}: {exc}"
            )

        self.thread = threading.Thread(
            target=self.httpd.serve_forever,
            daemon=True,
        )

        self.thread.start()

    def stop(self) -> None:

        if self.httpd is None:
            return

        self.httpd.shutdown()
        self.httpd.server_close()

        if self.thread is not None:
            self.thread.join(
                timeout=2
            )

        self.httpd = None
        self.thread = None


# ============================================================
# MAIN WINDOW
# ============================================================

class ChatWindow(QMainWindow):

    def __init__(self) -> None:

        super().__init__()

        self.setWindowTitle("Historia-chan")
        self.resize(920, 680)

        self._pcm_chunks: list[bytes] = []
        self._audio_sent_to_browser: bool = False
        self._tts_sample_rate: int = 24000

        self.viewer_directory = Path(__file__).resolve().parent.parent

        self.viewer_server = LocalWebServer(
            directory=str(self.viewer_directory),
            host="127.0.0.1",
            port=8000,
        )

        self.agent = WebAgent()  
        self.client = self.agent.client  

        self.tts = KokoroTTS()

        self.tts.failed.connect(self.handle_tts_error)

        if hasattr(self.tts, "audio_data_ready"):
            self.tts.audio_data_ready.connect(self.handle_tts_audio_chunk)
            self._tts_has_audio_signal = True
        else:
            self._tts_has_audio_signal = False

        self.tts.speech_started.connect(self.start_viewer_speech)
        self.tts.speech_finished.connect(self.stop_viewer_speech)

        self.messages: list[ChatMessage] = [
            ChatMessage("system", "You are a helpful local assistant."),
        ]

        self.worker: ChatWorker | None = None

        self.voice_worker = None

        self.voice_input_backup = ""

        self.voice_placeholder_backup = (
            "Write a message..."
        )

        self.chat_view = QTextEdit()

        self.chat_view.setReadOnly(
            True
        )

        self.chat_view.setObjectName(
            "chatView"
        )

        self.input_box = QPlainTextEdit()

        self.input_box.setPlaceholderText(
            "Write a message..."
        )

        self.input_box.setFixedHeight(
            110
        )

        self.input_box.installEventFilter(
            self
        )

        self.send_button = QPushButton(
            "Send"
        )

        self.send_button.clicked.connect(
            self.send_message
        )

        self.voice_button = QPushButton(
            "Voice"
        )

        self.voice_button.clicked.connect(
            self.toggle_voice_capture
        )

        self.reset_button = QPushButton(
            "Reset Chat"
        )

        self.reset_button.clicked.connect(
            self.reset_chat
        )

        # ============================
        # CHAT INSTRUCTIONS BUTTON + PANEL
        # ============================

        self.instructions_button = QPushButton(
            "Chat Instructions"
        )

        self.instructions_button.setObjectName(
            "instructionsButton"
        )

        self.instructions_button.setCheckable(
            True
        )

        self.instructions_button.toggled.connect(
            self.toggle_chat_instructions
        )

        self._instructions_open = False

        self.instructions_panel = QWidget()

        self.instructions_panel.setObjectName(
            "instructionsPanel"
        )

        self.instructions_panel.setFixedSize(
            300,
            250,
        )

        panel_layout = QVBoxLayout(
            self.instructions_panel
        )

        panel_layout.setContentsMargins(
            12,
            12,
            12,
            12,
        )

        panel_layout.setSpacing(
            6
        )

        instructions_title = QLabel(
            "Chat Instructions"
        )

        instructions_title.setObjectName(
            "instructionsTitle"
        )

        panel_layout.addWidget(
            instructions_title
        )

        instructions_hint = QLabel(
            "Read before every message you send. Leave empty to ignore."
        )

        instructions_hint.setObjectName(
            "instructionsHint"
        )

        instructions_hint.setWordWrap(
            True
        )

        panel_layout.addWidget(
            instructions_hint
        )

        self.instructions_edit = QPlainTextEdit()

        self.instructions_edit.setObjectName(
            "instructionsEdit"
        )

        self.instructions_edit.setPlaceholderText(
            "Write session instructions here..."
        )

        panel_layout.addWidget(
            self.instructions_edit,
            1,
        )

        panel_button_row = QHBoxLayout()

        panel_button_row.setSpacing(
            6
        )

        self.instructions_clear_button = QPushButton(
            "Clear"
        )

        self.instructions_clear_button.clicked.connect(
            self.clear_chat_instructions
        )

        self.instructions_close_button = QPushButton(
            "Close"
        )

        self.instructions_close_button.clicked.connect(
            lambda: self.instructions_button.toggle()
        )

        panel_button_row.addStretch(
            1
        )

        panel_button_row.addWidget(
            self.instructions_clear_button
        )

        panel_button_row.addWidget(
            self.instructions_close_button
        )

        panel_layout.addLayout(
            panel_button_row
        )

        # ============================
        # END CHAT INSTRUCTIONS SETUP
        # ============================

        self.chat_tab_button = QPushButton(
            "Chat"
        )

        self.model_tab_button = QPushButton(
            "Model"
        )

        self.chat_tab_button.setObjectName(
            "tabButton"
        )

        self.model_tab_button.setObjectName(
            "tabButton"
        )

        self.chat_tab_button.clicked.connect(
            lambda: self.switch_page(0)
        )

        self.model_tab_button.clicked.connect(
            lambda: self.switch_page(1)
        )

        self.pages = QStackedWidget()

        self.chat_page = QWidget()

        chat_layout = QVBoxLayout(
            self.chat_page
        )

        chat_layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        chat_layout.setSpacing(
            10
        )

        chat_layout.addWidget(
            self.chat_view,
            1,
        )

        input_row = QHBoxLayout()

        input_row.setSpacing(
            8
        )

        input_row.addWidget(
            self.input_box,
            1,
        )

        button_column = QVBoxLayout()

        button_column.setSpacing(
            6
        )

        button_column.addWidget(
            self.voice_button
        )

        button_column.addWidget(
            self.send_button
        )

        input_row.addLayout(
            button_column
        )

        chat_layout.addLayout(
            input_row
        )

        self.model_page = QWidget()

        self.model_stack = QStackedLayout(
            self.model_page
        )

        self.model_stack.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        self.model_stack.setStackingMode(
            QStackedLayout.StackingMode.StackAll
        )

        self.model_webview = QWebEngineView()

        self.model_webview.setObjectName(
            "modelWebView"
        )

        self.model_webview.setContextMenuPolicy(
            Qt.ContextMenuPolicy.NoContextMenu
        )

        self.model_webview.setUrl(
            QUrl(
                "http://127.0.0.1:8000/ui/viewer.html"
            )
        )

        self.model_overlay = QWidget()

        self.model_overlay.setObjectName(
            "modelOverlay"
        )

        self.model_overlay.setAttribute(
            Qt.WidgetAttribute.WA_TranslucentBackground,
            True,
        )

        overlay_layout = QVBoxLayout(
            self.model_overlay
        )

        overlay_layout.setContentsMargins(
            28,
            28,
            28,
            12,
        )

        overlay_layout.addStretch(
            1
        )

        self.hud_panel = QWidget()

        self.hud_panel.setObjectName(
            "hudPanel"
        )

        # --- REFINED HEIGHTS FOR COMPACTNESS ---
        self.hud_panel.setMaximumHeight(
            350
        )

        self.hud_panel.setMinimumHeight(
            220
        )

        hud_layout = QVBoxLayout(
            self.hud_panel
        )

        hud_layout.setContentsMargins(
            12,
            10,
            12,
            10,
        )

        hud_layout.setSpacing(
            7
        )

        self.hud_log = QTextEdit()

        self.hud_log.setReadOnly(
            True
        )

        self.hud_log.setObjectName(
            "hudLog"
        )

        # --- REFINED LOG HEIGHT ---
        self.hud_log.setMinimumHeight(
            120
        )

        self.hud_log.setMaximumHeight(
            250
        )

        hud_layout.addWidget(
            self.hud_log,
            1,
        )

        self.hud_input_frame = QWidget()

        self.hud_input_frame.setObjectName(
            "hudInputFrame"
        )

        hud_input_row = QHBoxLayout(
            self.hud_input_frame
        )

        hud_input_row.setContentsMargins(
            8,
            5,
            8,
            5,
        )

        hud_input_row.setSpacing(
            7
        )

        self.hud_input = QPlainTextEdit()

        self.hud_input.setPlaceholderText(
            "Write a message..."
        )

        # --- REFINED INPUT HEIGHT (Approx 3 lines) ---
        self.hud_input.setFixedHeight(
            63
        )

        self.hud_input.setObjectName(
            "hudInput"
        )

        self.hud_input.installEventFilter(
            self
        )

        hud_input_row.addWidget(
            self.hud_input,
            1,
        )

        hud_button_column = QVBoxLayout()

        hud_button_column.setSpacing(
            4
        )

        self.hud_voice_button = QPushButton(
            "Voice"
        )

        self.hud_voice_button.setObjectName(
            "hudVoiceButton"
        )

        self.hud_voice_button.clicked.connect(
            self.toggle_voice_capture
        )

        self.hud_send_button = QPushButton(
            "Send"
        )

        self.hud_send_button.setObjectName(
            "hudSendButton"
        )

        self.hud_send_button.clicked.connect(
            self.send_hud_message
        )

        hud_button_column.addWidget(
            self.hud_voice_button
        )

        hud_button_column.addWidget(
            self.hud_send_button
        )

        hud_input_row.addLayout(
            hud_button_column
        )

        hud_layout.addWidget(
            self.hud_input_frame,
            0,
        )

        overlay_layout.addWidget(
            self.hud_panel,
            0,
        )

        self.model_stack.addWidget(
            self.model_webview
        )

        self.model_stack.addWidget(
            self.model_overlay
        )

        self.model_overlay.raise_()

        self.pages.addWidget(
            self.chat_page
        )

        self.pages.addWidget(
            self.model_page
        )

        top_bar = QHBoxLayout()

        top_bar.setSpacing(
            4
        )

        top_bar.addWidget(
            self.chat_tab_button
        )

        top_bar.addWidget(
            self.model_tab_button
        )

        top_bar.addStretch(
            1
        )

        top_bar.addWidget(
            self.instructions_button
        )

        top_bar.addWidget(
            self.reset_button
        )

        layout = QVBoxLayout()

        layout.setContentsMargins(
            10,
            10,
            10,
            10,
        )

        layout.setSpacing(
            8
        )

        layout.addLayout(
            top_bar
        )

        layout.addWidget(
            self.pages,
            1,
        )

        container = QWidget()

        self.central_container = container

        container.setLayout(
            layout
        )

        self.setCentralWidget(
            container
        )

        self.setStyleSheet(
            """
            /* GENERAL */
            QMainWindow, QWidget { background: #101218; color: #ffffff; }

            /* TOP TABS */
            QPushButton#tabButton {
                background: transparent;
                color: #858b99;
                border: none;
                border-bottom: 2px solid transparent;
                padding: 8px 20px;
                font-size: 14px;
                font-weight: 600;
            }
            QPushButton#tabButton:hover { color: #ffffff; background: rgba(255, 255, 255, 12); }
            QPushButton#tabButton[active="true"] { color: #ffffff; border-bottom: 2px solid #ffffff; }

            /* NORMAL BUTTONS */
            QPushButton {
                background: #1b1e26;
                color: #eeeeee;
                border: 1px solid #383d49;
                border-radius: 9px;
                padding: 8px 14px;
                font-size: 13px;
            }
            QPushButton:hover { background: #282c36; }
            QPushButton:pressed { background: #343945; }
            QPushButton:disabled { color: #777d88; background: #17191e; }

            /* NORMAL CHAT */
            QTextEdit#chatView, QPlainTextEdit {
                background: #17191f;
                color: #eeeeee;
                border: 1px solid #30343d;
                border-radius: 10px;
                padding: 10px;
                font-size: 14px;
            }

            /* 3D VIEW */
            QWebEngineView#modelWebView { border: none; background: transparent; }
            QWidget#modelOverlay { background: transparent; }

            /* GLASSMORPHISM HUD PANEL - DARKER TONE FOR READABILITY */
            QWidget#hudPanel {
                background: rgba(10, 12, 18, 190);
                border: 1px solid rgba(255, 255, 255, 35);
                border-radius: 20px;
            }

            /* DIALOGUE LOG */
            QTextEdit#hudLog {
                background: transparent;
                color: #ffffff;
                border: none;
                padding: 9px;
                font-size: 14px;
                selection-background-color: rgba(184, 255, 245, 80);
            }

            /* INPUT FRAME */
            QWidget#hudInputFrame {
                background: rgba(25, 30, 40, 240);
                border: 1px solid rgba(255, 255, 255, 40);
                border-radius: 12px;
            }

            /* SMALL INPUT */
            QPlainTextEdit#hudInput {
                background: transparent;
                color: #ffffff;
                border: none;
                padding: 4px;
                font-size: 13px;
                selection-background-color: rgba(184, 255, 245, 80);
            }
            QPlainTextEdit#hudInput:focus { background: transparent; border: none; }

            /* HUD BUTTONS */
            QPushButton#hudVoiceButton, QPushButton#hudSendButton {
                background: rgba(45, 50, 60, 255);
                color: #ffffff;
                border: 1px solid rgba(255, 255, 255, 80);
                border-radius: 7px;
                padding: 5px 11px;
                min-width: 52px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton#hudVoiceButton:hover, QPushButton#hudSendButton:hover {
                background: rgba(60, 65, 75, 255);
                border: 1px solid rgba(184, 255, 245, 150);
                color: #eafffc;
            }
            QPushButton#hudVoiceButton:pressed, QPushButton#hudSendButton:pressed {
                background: rgba(65, 69, 82, 255);
                border: 1px solid #b8fff5;
            }
            QPushButton#hudVoiceButton:disabled, QPushButton#hudSendButton:disabled {
                color: rgba(255, 255, 255, 90);
                background: rgba(20, 22, 28, 230);
                border: 1px solid rgba(255, 255, 255, 30);
            }

            /* SCROLLBAR */
            QScrollBar:vertical { background: transparent; width: 7px; margin: 4px; }
            QScrollBar::handle:vertical { background: rgba(184, 255, 245, 100); border-radius: 3px; min-height: 25px; }
            QScrollBar::handle:vertical:hover { background: rgba(184, 255, 245, 160); }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }

            /* CHAT INSTRUCTIONS BUTTON */
            QPushButton#instructionsButton:checked {
                background: #282c36;
                border: 1px solid #b8fff5;
                color: #eafffc;
            }

            /* CHAT INSTRUCTIONS PANEL */
            QWidget#instructionsPanel {
                background: #1b1e26;
                border: 1px solid #383d49;
                border-radius: 12px;
            }
            QLabel#instructionsTitle {
                background: transparent;
                font-size: 14px;
                font-weight: 700;
                color: #ffffff;
            }
            QLabel#instructionsHint {
                background: transparent;
                font-size: 11px;
                color: #858b99;
            }
            QPlainTextEdit#instructionsEdit {
                background: #17191f;
                color: #eeeeee;
                border: 1px solid #30343d;
                border-radius: 8px;
                padding: 8px;
                font-size: 12px;
            }
            """
        )

        self.instructions_panel.setParent(
            container
        )

        self._instructions_anim = QPropertyAnimation(
            self.instructions_panel,
            b"pos",
            self,
        )

        self._instructions_anim.setDuration(
            220
        )

        self._instructions_anim.setEasingCurve(
            QEasingCurve.Type.OutCubic
        )

        self._instructions_anim.finished.connect(
            self._on_instructions_slide_finished
        )

        self._place_instructions_panel(
            closed=True
        )

        self.switch_page(0)

    # ========================================================
    # PAGE SWITCH
    # ========================================================

    def switch_page(
        self,
        page: int,
    ) -> None:

        if page == 1:

            try:

                self.viewer_server.start()

            except RuntimeError as exc:

                QMessageBox.warning(
                    self,
                    "VRM Viewer Server",
                    str(exc),
                )

                return

            self.model_webview.setUrl(
                QUrl(
                    "http://127.0.0.1:8000/ui/viewer.html"
                )
            )

            self.model_overlay.raise_()

        else:

            self.stop_viewer_speech()
            self.viewer_server.stop()

            self.model_webview.setUrl(
                QUrl(
                    "about:blank"
                )
            )

        self.pages.setCurrentIndex(
            page
        )

        if page == 0:

            self.chat_tab_button.setProperty(
                "active",
                True,
            )

            self.model_tab_button.setProperty(
                "active",
                False,
            )

        else:

            self.chat_tab_button.setProperty(
                "active",
                False,
            )

            self.model_tab_button.setProperty(
                "active",
                True,
            )

        for button in (
            self.chat_tab_button,
            self.model_tab_button,
        ):

            button.style().unpolish(
                button
            )

            button.style().polish(
                button
            )

            button.update()

    # ========================================================
    # EVENT FILTER
    # ========================================================

    def eventFilter(
        self,
        obj,
        event,
        ) -> bool:

        if (
            obj is self.input_box
            or obj is self.hud_input
        ):

            if (
                event.type()
                == QEvent.Type.KeyPress
            ):

                if (
                    event.key()
                    in (
                        Qt.Key_Return,
                        Qt.Key_Enter,
                    )
                    and not event.modifiers()
                ):

                    if obj is self.hud_input:

                        text = (
                            self.hud_input
                            .toPlainText()
                            .strip()
                        )

                        if text:

                            self.hud_input.clear()

                            self.input_box.setPlainText(
                                text
                            )

                            self.send_message()

                    else:

                        self.send_message()

                    return True

        return super().eventFilter(
            obj,
            event,
        )

    # ========================================================
    # HUD SEND
    # ========================================================

    def send_hud_message(
        self,
    ) -> None:

        text = (
            self.hud_input
            .toPlainText()
            .strip()
        )

        if not text:
            return

        self.hud_input.clear()

        self.input_box.setPlainText(
            text
        )

        self.send_message()

    # ========================================================
    # CHAT DISPLAY
    # ========================================================

    def append_system_message(
        self,
        text: str,
    ) -> None:

        self.chat_view.append(
            f"<b>System:</b> {text}"
        )

        self.hud_log.append(
            f"<b>System:</b> {text}"
        )

        self.scroll_chat_to_bottom()

    def append_user_message(
        self,
        text: str,
    ) -> None:

        self.chat_view.append(
            f"<b>You:</b> {text}"
        )

        self.hud_log.append(
            f"<b>You:</b> {text}"
        )

        self.scroll_chat_to_bottom()

    def scroll_chat_to_bottom(
        self,
    ) -> None:

        cursor = (
            self.chat_view.textCursor()
        )

        cursor.movePosition(
            QTextCursor.MoveOperation.End
        )

        self.chat_view.setTextCursor(
            cursor
        )

        hud_cursor = (
            self.hud_log.textCursor()
        )

        hud_cursor.movePosition(
            QTextCursor.MoveOperation.End
        )

        self.hud_log.setTextCursor(
            hud_cursor
        )

    # ========================================================
    # RESET CHAT
    # ========================================================

    def reset_chat(
        self,
    ) -> None:

        self.tts.stop()
        self.stop_viewer_speech()
        self._pcm_chunks.clear()
        self._audio_sent_to_browser = False

        self.messages = [
            ChatMessage(
                "system",
                "You are a helpful local assistant.",
            )
        ]

        self.chat_view.clear()

        self.hud_log.clear()

    # ========================================================
    # CHAT INSTRUCTIONS
    # ========================================================

    def toggle_chat_instructions(
        self,
    ) -> None:

        self._instructions_open = (
            self.instructions_button.isChecked()
        )

        if self._instructions_open:

            if not self.instructions_panel.isVisible():

                self._place_instructions_panel(
                    closed=True
                )

                self.instructions_panel.show()

            self.instructions_panel.raise_()

            self._slide_instructions_panel(
                to_closed=False
            )

        else:

            self._slide_instructions_panel(
                to_closed=True
            )

    def _place_instructions_panel(
        self,
        closed: bool = False,
    ) -> None:

        open_x = (
            self.reset_button.x()
            - self.instructions_panel.width()
            + self.reset_button.width()
        )

        open_y = (
            self.reset_button.y()
            + self.reset_button.height()
            + 8
        )

        if closed:

            self.instructions_panel.move(
                self.central_container.width() + 20,
                open_y,
            )

        else:

            self.instructions_panel.move(
                open_x,
                open_y,
            )

    def _slide_instructions_panel(
        self,
        to_closed: bool,
    ) -> None:

        if to_closed:
            target_x = self.central_container.width() + 20
        else:
            target_x = (
                self.reset_button.x()
                - self.instructions_panel.width()
                + self.reset_button.width()
            )

        target_y = (
            self.reset_button.y()
            + self.reset_button.height()
            + 8
        )

        self._instructions_anim.stop()

        self._instructions_anim.setStartValue(
            self.instructions_panel.pos()
        )

        self._instructions_anim.setEndValue(
            QPoint(target_x, target_y)
        )

        self._instructions_anim.start()

    def _on_instructions_slide_finished(
        self,
    ) -> None:

        if not self._instructions_open:
            self.instructions_panel.hide()

    def clear_chat_instructions(
        self,
    ) -> None:

        self.instructions_edit.clear()

    # ========================================================
    # VOICE
    # ========================================================

    def toggle_voice_capture(
        self,
    ) -> None:

        if (
            self.voice_worker is not None
            and self.voice_worker.isRunning()
        ):

            self.stop_voice_capture()

            return

        if (
            self.worker is not None
            and self.worker.isRunning()
        ):

            QMessageBox.information(
                self,
                "Busy",
                "Wait for the current reply before starting voice capture.",
            )

            return

        self.voice_input_backup = (
            self.input_box.toPlainText()
        )

        self.voice_placeholder_backup = (
            self.input_box.placeholderText()
        )

        self.input_box.clear()

        self.hud_input.clear()

        self.input_box.setPlaceholderText(
            "Listening... speak now."
        )

        self.voice_button.setText(
            "Stop Voice"
        )

        self.hud_voice_button.setText(
            "Stop Voice"
        )

        self.send_button.setEnabled(
            False
        )

        self.hud_send_button.setEnabled(
            False
        )

        self.reset_button.setEnabled(
            False
        )

        self.voice_worker = (
            SpeechRecognitionWorker()
        )

        self.voice_worker.partial_text.connect(
            self.handle_voice_partial
        )

        self.voice_worker.final_text.connect(
            self.handle_voice_final
        )

        self.voice_worker.failed.connect(
            self.handle_voice_error
        )

        self.voice_worker.finished.connect(
            self.handle_voice_finished
        )

        self.voice_worker.start()

    def stop_voice_capture(
        self,
    ) -> None:

        if self.voice_worker is None:
            return

        self.voice_button.setEnabled(
            False
        )

        self.hud_voice_button.setEnabled(
            False
        )

        self.voice_worker.stop()

    def handle_voice_partial(
        self,
        text: str,
    ) -> None:

        self.input_box.setPlainText(
            text
        )

        self.hud_input.setPlainText(
            text
        )

    def handle_voice_final(
        self,
        text: str,
    ) -> None:

        transcript = text.strip()

        self.input_box.setPlaceholderText(
            self.voice_placeholder_backup
        )

        if not transcript:

            self.input_box.setPlainText(
                self.voice_input_backup
            )

            self.hud_input.clear()

            self.append_system_message(
                "No speech detected."
            )

            self.restore_buttons()

            return

        self.input_box.setPlainText(
            transcript
        )

        self.hud_input.setPlainText(
            transcript
        )

        self.send_message()

    def handle_voice_error(
        self,
        message: str,
    ) -> None:

        self.input_box.setPlaceholderText(
            self.voice_placeholder_backup
        )

        self.input_box.setPlainText(
            self.voice_input_backup
        )

        self.hud_input.clear()

        self.append_system_message(
            f"Speech recognition failed: {message}"
        )

        QMessageBox.warning(
            self,
            "Speech recognition error",
            message,
        )

        self.restore_buttons()

    def handle_voice_finished(
        self,
    ) -> None:

        self.voice_worker = None

        self.voice_button.setText(
            "Voice"
        )

        self.hud_voice_button.setText(
            "Voice"
        )

        if (
            self.worker is None
            or not self.worker.isRunning()
        ):

            self.restore_buttons()

    def restore_buttons(
        self,
    ) -> None:

        self.voice_button.setEnabled(
            True
        )

        self.hud_voice_button.setEnabled(
            True
        )

        self.send_button.setEnabled(
            True
        )

        self.hud_send_button.setEnabled(
            True
        )

        self.reset_button.setEnabled(
            True
        )

        self.voice_button.setText(
            "Voice"
        )

        self.hud_voice_button.setText(
            "Voice"
        )

    # ========================================================
    # VRM SPEECH / LIP SYNC
    # ========================================================

    def _run_viewer_javascript(
        self,
        javascript: str,
    ) -> None:

        try:

            self.model_webview.page().runJavaScript(
                javascript
            )
        except Exception:
            pass

    def start_viewer_speech(
        self,
        text: str,
    ) -> None:

        encoded_text = json.dumps(
            text,
            ensure_ascii=False,
        )

        self._run_viewer_javascript(
            f"window.HistoriaVRM?.startSpeech({encoded_text});"
        )

    def stop_viewer_speech(
        self,
    ) -> None:

        self._pcm_chunks.clear()
        self._audio_sent_to_browser = False

        self._run_viewer_javascript(
            "window.HistoriaVRM?.stopSpeech();"
        )

    def handle_tts_audio_chunk(
        self,
        pcm_bytes: bytes,
        sample_rate: int,
    ) -> None:

        self._pcm_chunks.append(pcm_bytes)
        self._tts_sample_rate = sample_rate

        if not self._audio_sent_to_browser:
            self.send_audio_to_browser()

    def send_audio_to_browser(
        self,
    ) -> None:

        if not self._pcm_chunks:
            return

        full_pcm = b"".join(self._pcm_chunks)

        b64 = base64.b64encode(full_pcm).decode("ascii")
        data_uri = (
            f"data:audio/pcm;base64,{b64}"
        )

        encoded_uri = json.dumps(
            data_uri,
            ensure_ascii=False,
        )
        encoded_rate = self._tts_sample_rate

        self._run_viewer_javascript(
            f"window.HistoriaVRM?.playAudioData("
            f"{encoded_uri}, {encoded_rate});"
        )

        self._audio_sent_to_browser = True

    # ========================================================
    # TTS ERROR
    # ========================================================

    def handle_tts_error(
        self,
        message: str,
    ) -> None:

        self.append_system_message(
            f"Text-to-speech failed: {message}"
        )

    # ============================================================================
    # SEND MESSAGE
    # ============================================================================

    def send_message(self) -> None:

        text = self.input_box.toPlainText().strip()

        if not text:
            return

        self.tts.stop()
        self.stop_viewer_speech()
        self._pcm_chunks.clear()
        self._audio_sent_to_browser = False

        self.input_box.clear()
        self.hud_input.clear()

        self.append_user_message(text)

        self.messages.append(ChatMessage("user", text))

        self.chat_view.append("<b>Historia:</b> ")
        self.hud_log.append(
            '<span style="color:#B8FFF5; font-weight:600;">'
            "Historia:"
            "</span> "
        )

        self.send_button.setEnabled(False)
        self.hud_send_button.setEnabled(False)
        self.voice_button.setEnabled(False)
        self.hud_voice_button.setEnabled(False)
        self.reset_button.setEnabled(False)

        history_dicts = [
            {"role": m.role, "content": m.content} 
            for m in self.messages
        ]

        instruction = (
            self.instructions_edit
            .toPlainText()
            .strip()
        )

        if instruction:
            history_dicts.insert(
                1,
                {
                    "role": "system",
                    "content": instruction,
                },
            )

        self.worker = ChatWorker(
            self.agent,
            history_dicts,
        )

        self.worker.token_received.connect(self.handle_token)
        self.worker.finished_with_reply.connect(self.handle_reply)
        self.worker.failed.connect(self.handle_error)
        self.worker.finished.connect(self.worker.deleteLater)

        self.worker.start()

    # ========================================================
    # TOKEN
    # ========================================================

    def handle_token(
        self,
        token: str,
    ) -> None:

        self.chat_view.insertPlainText(
            token
        )

        self.hud_log.insertPlainText(
            token
        )

        self.scroll_chat_to_bottom()

        self.tts.feed_text(
            token
        )

    # ========================================================
    # REPLY
    # ========================================================

    def handle_reply(
        self,
        reply: str,
    ) -> None:

        self.messages.append(
            ChatMessage(
                "assistant",
                reply,
            )
        )

        self.tts.finish_response()

        self.restore_buttons()

        self.worker = None

    # ========================================================
    # ERROR
    # ========================================================

    def handle_error(
        self,
        message: str,
    ) -> None:

        self.tts.stop()
        self.stop_viewer_speech()

        self.append_system_message(
            f"llama.cpp request failed: {message}"
        )

        QMessageBox.warning(
            self,
            "Connection error",
            message,
        )

        self.restore_buttons()

        self.worker = None

    # ========================================================
    # RESIZE
    # ========================================================

    def resizeEvent(
        self,
        event,
    ) -> None:

        super().resizeEvent(
            event
        )

        if (
            self._instructions_anim.state()
            == QPropertyAnimation.State.Stopped
        ):

            self._place_instructions_panel(
                closed=not self._instructions_open
            )

    # ========================================================
    # CLOSE
    # ========================================================

    def closeEvent(
        self,
        event,
    ) -> None:

        self.viewer_server.stop()

        self.tts.stop()
        self.stop_viewer_speech()

        if (
            self.voice_worker is not None
            and self.voice_worker.isRunning()
        ):

            self.voice_worker.stop()

            self.voice_worker.wait(
                2000
            )

        if (
            self.worker is not None
            and self.worker.isRunning()
        ):

            self.worker.requestInterruption()

            self.worker.wait(
                2000
            )

        event.accept()


# ============================================================
# RUN
# ============================================================

def run_app() -> None:

    app = QApplication([])

    window = ChatWindow()

    window.show()

    app.exec()


if __name__ == "__main__":
    run_app()