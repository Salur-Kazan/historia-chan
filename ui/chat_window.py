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
    Qt,
    QThread,
    Signal,
    QUrl,
)

from PySide6.QtGui import QTextCursor

from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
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
        user_message: str,
    ) -> None:

        super().__init__()

        self.agent = agent
        self.user_message = user_message

    def run(self) -> None:

        reply = ""

        try:
            # ask_stream handles all tool-call rounds internally.
            # It only yields tokens for the FINAL answer, so the
            # user never sees raw <function=...> markup.
            for token in self.agent.ask_stream(self.user_message):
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

        # ... existing audio state init ...

        self._pcm_chunks: list[bytes] = []
        self._audio_sent_to_browser: bool = False
        self._tts_sample_rate: int = 24000

        # ====================================================
        # WEB SERVER (unchanged)
        # ====================================================

        self.viewer_directory = Path(__file__).resolve().parent.parent

        self.viewer_server = LocalWebServer(
            directory=str(self.viewer_directory),
            host="127.0.0.1",
            port=8000,
        )

        # ====================================================
        # CLIENTS — now we create a WebAgent (which wraps the client)
        # ====================================================

        self.agent = WebAgent()  # ← THIS is the key change
        self.client = self.agent.client  # keep reference if needed elsewhere

        self.tts = KokoroTTS()

        self.tts.failed.connect(self.handle_tts_error)

        if hasattr(self.tts, "audio_data_ready"):
            self.tts.audio_data_ready.connect(self.handle_tts_audio_chunk)
            self._tts_has_audio_signal = True
        else:
            self._tts_has_audio_signal = False

        self.tts.speech_started.connect(self.start_viewer_speech)
        self.tts.speech_finished.connect(self.stop_viewer_speech)

        # ====================================================
        # CHAT HISTORY (kept for display, but WebAgent manages
        # its own internal history per ask_stream call)
        # ====================================================

        self.messages: list[ChatMessage] = [
            ChatMessage("system", "You are a helpful local assistant."),
        ]

        # ====================================================
        # WORKERS
        # ====================================================

        self.worker: ChatWorker | None = None

        self.voice_worker = None

        self.voice_input_backup = ""

        self.voice_placeholder_backup = (
            "Write a message..."
        )

        # ====================================================
        # NORMAL CHAT VIEW
        # ====================================================

        self.chat_view = QTextEdit()

        self.chat_view.setReadOnly(
            True
        )

        self.chat_view.setObjectName(
            "chatView"
        )

        # ====================================================
        # NORMAL CHAT INPUT
        # ====================================================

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

        # ====================================================
        # CHAT SEND BUTTON
        # ====================================================

        self.send_button = QPushButton(
            "Send"
        )

        self.send_button.clicked.connect(
            self.send_message
        )

        # ====================================================
        # CHAT VOICE BUTTON
        # ====================================================

        self.voice_button = QPushButton(
            "Voice"
        )

        self.voice_button.clicked.connect(
            self.toggle_voice_capture
        )

        # ====================================================
        # RESET BUTTON
        # ====================================================

        self.reset_button = QPushButton(
            "Reset Chat"
        )

        self.reset_button.clicked.connect(
            self.reset_chat
        )

        # ====================================================
        # TABS
        # ====================================================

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

        # ====================================================
        # MAIN PAGE STACK
        # ====================================================

        self.pages = QStackedWidget()

        # ====================================================
        # CHAT PAGE
        # ====================================================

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

        # ====================================================
        # CHAT INPUT ROW
        # ====================================================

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

        # ====================================================
        # MODEL PAGE
        # ====================================================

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

        # ====================================================
        # 3D WEB VIEW
        # ====================================================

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

        # ====================================================
        # TRANSPARENT OVERLAY
        # ====================================================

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

        # ====================================================
        # SMALLER GAME HUD
        # ====================================================

        self.hud_panel = QWidget()

        self.hud_panel.setObjectName(
            "hudPanel"
        )

        self.hud_panel.setMaximumHeight(
            190
        )

        self.hud_panel.setMinimumHeight(
            150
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

        # ====================================================
        # DIALOGUE LOG
        # ====================================================

        self.hud_log = QTextEdit()

        self.hud_log.setReadOnly(
            True
        )

        self.hud_log.setObjectName(
            "hudLog"
        )

        self.hud_log.setMinimumHeight(
            65
        )

        self.hud_log.setMaximumHeight(
            95
        )

        hud_layout.addWidget(
            self.hud_log,
            1,
        )

        # ====================================================
        # INPUT FRAME
        # ====================================================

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

        # ====================================================
        # SMALL INPUT
        # ====================================================

        self.hud_input = QPlainTextEdit()

        self.hud_input.setPlaceholderText(
            "Write a message..."
        )

        self.hud_input.setFixedHeight(
            42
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

        # ====================================================
        # HUD BUTTONS
        # ====================================================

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

        # ====================================================
        # ADD HUD
        # ====================================================

        overlay_layout.addWidget(
            self.hud_panel,
            0,
        )

        # ====================================================
        # WEB VIEW + OVERLAY
        # ====================================================

        self.model_stack.addWidget(
            self.model_webview
        )

        self.model_stack.addWidget(
            self.model_overlay
        )

        self.model_overlay.raise_()

        # ====================================================
        # ADD PAGES
        # ====================================================

        self.pages.addWidget(
            self.chat_page
        )

        self.pages.addWidget(
            self.model_page
        )

        # ====================================================
        # TOP BAR
        # ====================================================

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
            self.reset_button
        )

        # ====================================================
        # MAIN LAYOUT
        # ====================================================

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

        container.setLayout(
            layout
        )

        self.setCentralWidget(
            container
        )

        # ====================================================
        # STYLE
        # ====================================================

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

            /* SMALLER GAME HUD */
            QWidget#hudPanel {
                background: rgba(7, 9, 14, 242);
                border: 1px solid rgba(255, 255, 255, 65);
                border-radius: 14px;
            }

            /* DIALOGUE LOG */
            QTextEdit#hudLog {
                background: rgba(5, 7, 11, 238);
                color: #ffffff;
                border: 1px solid rgba(255, 255, 255, 35);
                border-radius: 9px;
                padding: 9px;
                font-size: 14px;
                selection-background-color: rgba(184, 255, 245, 80);
            }

            /* INPUT FRAME */
            QWidget#hudInputFrame {
                background: rgba(4, 6, 10, 245);
                border: 1px solid rgba(255, 255, 255, 50);
                border-radius: 9px;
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
                background: rgba(25, 28, 37, 250);
                color: #ffffff;
                border: 1px solid rgba(255, 255, 255, 80);
                border-radius: 7px;
                padding: 5px 11px;
                min-width: 52px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton#hudVoiceButton:hover, QPushButton#hudSendButton:hover {
                background: rgba(48, 52, 64, 255);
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
            """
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

    # ========================================================
    # SEND MESSAGE
    # ========================================================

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

        # ← KEY CHANGE: pass the agent and just the user's message
        self.worker = ChatWorker(
            self.agent,
            text,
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