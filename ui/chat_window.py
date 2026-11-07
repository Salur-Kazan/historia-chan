from __future__ import annotations

import base64
import functools
import http.server
import json
import shutil
import socketserver
import threading
import urllib.parse
import uuid

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import (
    QEvent,
    QPoint,
    QPropertyAnimation,
    QEasingCurve,
    Qt,
    QThread,
    QTimer,
    Signal,
    QUrl,
)

from PySide6.QtGui import (
    QImage,
    QPixmap,
    QTextCursor,
    QTextDocument,
)

from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QFileDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QStackedLayout,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
    QCheckBox,
    QTabWidget,
)

from PySide6.QtWebEngineWidgets import QWebEngineView

from llm.client import LlamaCppClient
from llm.agent import WebAgent
from llm.safe_web_tool import SEARCH_PROVIDERS, get_available_search_providers
from memory.store import MemoryStore
from memory.extractor import MemoryExtractor
from memory.worker import MemoryWorker
from speech.stt import SpeechRecognitionWorker
from speech.tts import KokoroTTS
from vision.vision import (
    AUTO_SCREENSHOT_PROMPT,
    DIRECT_SCREENSHOT_PROMPT,
    PASTED_IMAGE_FALLBACK_PROMPT,
    VisionService,
    prepare_image,
)
from vision.bridge import ScreenshotWatcherBridge
from tools.input_read import grab_full_screen, read_clipboard_image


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

        self.config_dir = Path(__file__).resolve().parent.parent / "config"
        self.config_dir.mkdir(exist_ok=True)

        self.system_options_file = self.config_dir / "system_options.json"
        self.character_customization_file = self.config_dir / "character_customization.json"

        # Default settings
        self.system_options = {
            "tts_enabled": True,
            "web_search_api_enabled": False,
            "web_search_provider": "tavily",
            "web_search_api_key": "",
            "vision_enabled": True,
            "vision_hotkey": "insert",
            "vision_clipboard_polling": False,
            # Vision Options tab (see the tab itself for the meaning of
            # each option). Defaults keep the old behaviour: hotkey
            # captures are sent straight to the model.
            "vision_direct_on_hotkey": True,
            "vision_paste_in_chat": True,
            "vision_auto_after_generation": False,
            "vision_auto_delay_seconds": 2,
            # Long-term memory (see the memory/ package). Ticked = new
            # memories are stored after every completed turn. Reading
            # the already-stored memories happens regardless.
            "memory_enabled": True,
        }
        self.character_customization = {}

        # Load existing system options
        if self.system_options_file.exists():
            try:
                with open(self.system_options_file, 'r') as f:
                    self.system_options.update(json.load(f))
            except Exception as e:
                print(f"Error loading system options: {e}")

        # Migrate legacy Google-search options (removed when the search
        # backend moved to pluggable providers, e.g. Tavily).  The old
        # API key / CX are discarded (they belong to a different service);
        # the "enabled" flag is carried over so the checkbox keeps its
        # previous state and the user only has to paste a new key.
        legacy_enabled = self.system_options.pop("google_api_enabled", None)
        self.system_options.pop("google_api_key", None)
        self.system_options.pop("google_cx", None)
        if (
            "web_search_api_enabled" not in self.system_options
            and legacy_enabled is not None
        ):
            self.system_options["web_search_api_enabled"] = bool(legacy_enabled)

        # Load existing character customization
        if self.character_customization_file.exists():
            try:
                with open(self.character_customization_file, 'r') as f:
                    self.character_customization.update(json.load(f))
            except Exception as e:
                print(f"Error loading character customization: {e}")

        # --- Character / VRM model customization paths ---
        self.project_root = self.viewer_directory
        self.avatar_root = self.project_root / "avatar"
        self.vrm_directory = self.project_root / "assets" / "vrm"
        self.default_vrm_model = "assets/vrm/Historia.vrm"

        # Resolve the saved selections (default: historia folder and
        # assets/vrm/Historia.vrm when nothing is saved).
        self._vrm_default_fallback = False
        self.selected_character_dir = self._load_selected_character_dir()
        self.selected_vrm_model = self._load_selected_vrm_model()

        self.client = self.agent.client

        # Push the selected character folder into the LLM client.
        # None keeps the client default (avatar/historia).
        self.client.character_dir = self.selected_character_dir

        self.apply_web_search_options()

        # --- Screenshot vision (reads captured images even when this
        # window is not focused; see tools/input_read.py) ---
        self.vision_service = VisionService(self.agent)
        self.screenshot_bridge = ScreenshotWatcherBridge()
        self.screenshot_bridge.image_ready.connect(
            self.handle_screenshot_ready
        )
        self.screenshot_bridge.watcher_error.connect(
            self.handle_screenshot_error
        )
        self._pending_screenshot = None

        # Image staged above the chat input by a Ctrl + V paste
        # (option 2): the user can send it as-is or with a message.
        self._staged_image = None
        self._staged_source = ""

        # One-shot timer for the automatic full-screen screenshot that
        # fires a couple of seconds after every reply (option 3).
        self._auto_vision_timer = QTimer(self)
        self._auto_vision_timer.setSingleShot(True)
        self._auto_vision_timer.timeout.connect(self._fire_auto_screenshot)

        self.apply_vision_options()

        self.tts = KokoroTTS()

        self.tts.failed.connect(self.handle_tts_error)

        if hasattr(self.tts, "audio_data_ready"):
            self.tts.audio_data_ready.connect(self.handle_tts_audio_chunk)
            self._tts_has_audio_signal = True
        else:
            self._tts_has_audio_signal = False

        self.tts.speech_started.connect(self.start_viewer_speech)
        self.tts.speech_finished.connect(self.stop_viewer_speech)

        # --- Long-term memory (LanceDB, one database per category
        # inside memory/memory_databases/) ---
        self.memory_store = MemoryStore()
        self.memory_extractor = MemoryExtractor(self.memory_store)
        self._memory_worker: MemoryWorker | None = None
        self._memory_pending_turn: tuple[str, str] | None = None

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

        self.screenshot_button = QPushButton(
            "Screenshot"
        )

        self.screenshot_button.setToolTip(
            "Send the image currently on the clipboard (e.g. a "
            "Lightshot capture) to Historia."
        )

        self.screenshot_button.clicked.connect(
            self.manual_screenshot_send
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

        # Long-term memory toggle (next to Reset Chat). Ticked =
        # Historia stores new memories after every completed turn;
        # unticked = she keeps reading the memories stored before,
        # but stores nothing new.
        self.memory_toggle = QCheckBox(
            "Memory"
        )

        self.memory_toggle.setObjectName(
            "memoryToggle"
        )

        self.memory_toggle.setToolTip(
            "Long-term memory. Ticked: new memories are saved "
            "automatically after every turn. Unticked: Historia "
            "still reads the memories saved before, but does not "
            "store anything new."
        )

        self.memory_toggle.setChecked(
            bool(
                self.system_options.get(
                    "memory_enabled",
                    True,
                )
            )
        )

        # stateChanged (not toggled): the handlers in this file compare
        # the argument against Qt.CheckState.Checked.value (an int), and
        # stateChanged passes that int, while toggled passes a bool.
        self.memory_toggle.stateChanged.connect(
            self.on_memory_toggled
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

        self.chat_tab_button = QPushButton("Chat")
        self.model_tab_button = QPushButton("Model")
        self.options_tab_button = QPushButton("Options")

        self.chat_tab_button.setObjectName("tabButton")
        self.model_tab_button.setObjectName("tabButton")
        self.options_tab_button.setObjectName("tabButton")

        self.chat_tab_button.clicked.connect(lambda: self.switch_page(0))
        self.model_tab_button.clicked.connect(lambda: self.switch_page(1))
        self.options_tab_button.clicked.connect(lambda: self.switch_page(2))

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

        # --- Staged image preview (Ctrl + V paste, option 2) ---
        # Shown when an image is waiting above the input; the user can
        # send it as-is or write a message and send both together.
        self.image_preview_frame = QWidget()
        self.image_preview_frame.setObjectName("imagePreviewFrame")
        self.image_preview_frame.hide()

        preview_layout = QHBoxLayout(self.image_preview_frame)
        preview_layout.setContentsMargins(8, 6, 8, 6)
        preview_layout.setSpacing(8)

        self.image_preview_label = QLabel()
        self.image_preview_label.setObjectName("imagePreviewLabel")
        self.image_preview_label.setFixedHeight(84)
        self.image_preview_label.setMinimumWidth(120)
        self.image_preview_label.setScaledContents(True)

        self.image_preview_hint = QLabel(
            "Image ready \u2014 send it as-is or write a message with it first."
        )
        self.image_preview_hint.setObjectName("imagePreviewHint")
        self.image_preview_hint.setWordWrap(True)

        self.image_preview_remove_button = QPushButton("Remove")
        self.image_preview_remove_button.clicked.connect(
            self.clear_staged_image
        )

        preview_layout.addWidget(self.image_preview_label)
        preview_layout.addWidget(self.image_preview_hint, 1)
        preview_layout.addWidget(self.image_preview_remove_button)

        chat_layout.addWidget(self.image_preview_frame)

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

        button_column.addWidget(
            self.screenshot_button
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
                self.viewer_url()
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

        self.hud_screenshot_button = QPushButton(
            "Shot"
        )

        self.hud_screenshot_button.setObjectName(
            "hudSendButton"
        )

        self.hud_screenshot_button.setToolTip(
            "Send the image currently on the clipboard to Historia."
        )

        self.hud_screenshot_button.clicked.connect(
            self.manual_screenshot_send
        )

        hud_button_column.addWidget(
            self.hud_voice_button
        )

        hud_button_column.addWidget(
            self.hud_send_button
        )

        hud_button_column.addWidget(
            self.hud_screenshot_button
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

        self.pages.addWidget(self.chat_page)
        self.pages.addWidget(self.model_page)

        # --- Options Page Setup ---
        self.options_page = QWidget()
        options_layout = QVBoxLayout(self.options_page)
        
        self.options_tabs = QTabWidget()
        
        # Sub-tab 1: System Options
        self.system_options_tab = QWidget()
        system_options_layout = QVBoxLayout(self.system_options_tab)
        
        self.tts_checkbox = QCheckBox("Enable TTS")
        self.tts_checkbox.setChecked(self.system_options.get("tts_enabled", True))
        self.tts_checkbox.stateChanged.connect(self.on_tts_toggled)
        
        system_options_layout.addWidget(self.tts_checkbox)

        # --- Web Search API (provider-based, Bing fallback) ---
        self.web_search_api_checkbox = QCheckBox("Enable Web Search API")
        self.web_search_api_checkbox.setChecked(
            self.system_options.get("web_search_api_enabled", False)
        )

        web_search_provider_label = QLabel("Search Provider")
        self.web_search_provider_combo = QComboBox()
        for provider_key in get_available_search_providers():
            provider_cls = SEARCH_PROVIDERS[provider_key]
            self.web_search_provider_combo.addItem(
                provider_cls.display_name,
                provider_key,
            )

        # Select the saved provider; fall back to the first entry when
        # the saved value is unknown (e.g. an old/new config).
        saved_provider = str(
            self.system_options.get("web_search_provider", "")
        )
        provider_index = self.web_search_provider_combo.findData(
            saved_provider
        )
        if provider_index < 0:
            provider_index = 0
        self.web_search_provider_combo.setCurrentIndex(provider_index)

        # Normalise the saved value so an unknown provider can never
        # leak into the agent.
        self.system_options["web_search_provider"] = (
            self.web_search_provider_combo.itemData(
                self.web_search_provider_combo.currentIndex()
            )
        )

        self.web_search_key_label = QLabel("")
        self.web_search_api_key_edit = QLineEdit()
        self.web_search_api_key_edit.setText(
            self.system_options.get("web_search_api_key", "")
        )

        # Label/placeholder follow the selected provider (e.g. "Tavily
        # API Key").  Connects below; safe to call now.
        self._sync_web_search_widgets()

        # Connect AFTER the initial setChecked()/setCurrentIndex()/
        # setText() so loading the saved values does not re-trigger the
        # handlers at startup.
        self.web_search_api_checkbox.stateChanged.connect(
            self.on_web_search_api_toggled
        )
        self.web_search_provider_combo.currentIndexChanged.connect(
            self.on_web_search_provider_changed
        )
        self.web_search_api_key_edit.textChanged.connect(
            self.on_web_search_api_key_changed
        )

        system_options_layout.addWidget(self.web_search_api_checkbox)
        system_options_layout.addWidget(web_search_provider_label)
        system_options_layout.addWidget(self.web_search_provider_combo)
        system_options_layout.addWidget(self.web_search_key_label)
        system_options_layout.addWidget(self.web_search_api_key_edit)

        # Push the normalised provider value into the agent (the earlier
        # apply_web_search_options() call in __init__ ran before these
        # widgets existed).
        self.apply_web_search_options()

        system_options_layout.addStretch()

        # ============================
        # SUB-TAB: VISION OPTIONS
        # All screenshot-vision settings live here (moved out of the
        # System Options tab), including the three delivery options:
        #   1. direct send on hotkey capture
        #   2. paste into the chat with Ctrl + V
        #   3. automatic full-screen capture after every reply
        # ============================
        self.vision_options_tab = QWidget()
        vision_options_layout = QVBoxLayout(self.vision_options_tab)
        vision_options_layout.setContentsMargins(12, 12, 12, 12)
        vision_options_layout.setSpacing(8)

        self.vision_checkbox = QCheckBox(
            "Enable screenshot vision (read captured images automatically)"
        )
        self.vision_checkbox.setChecked(
            self.system_options.get("vision_enabled", True)
        )

        vision_hotkey_label = QLabel(
            "Screenshot hotkey (pynput syntax: insert, a, <f8>, "
            "<ctrl>+<shift>+<s>)"
        )

        self.vision_hotkey_edit = QLineEdit()
        self.vision_hotkey_edit.setPlaceholderText("insert")
        self.vision_hotkey_edit.setText(
            str(self.system_options.get("vision_hotkey", "insert"))
        )

        self.vision_poll_checkbox = QCheckBox(
            "Also poll the clipboard for newly copied images"
        )
        self.vision_poll_checkbox.setChecked(
            self.system_options.get("vision_clipboard_polling", False)
        )

        # --- Option 1: direct send on hotkey capture ---
        self.vision_direct_checkbox = QCheckBox(
            "Send directly when a screenshot is taken with the hotkey"
        )
        self.vision_direct_checkbox.setChecked(
            bool(self.system_options.get("vision_direct_on_hotkey", True))
        )
        vision_direct_hint = QLabel(
            "When on, a hotkey capture is sent to Historia right away. "
            "When off, the capture is staged above the chat so you can "
            "add a message first (needs the Ctrl + V option below)."
        )
        vision_direct_hint.setObjectName("visionOptionHint")
        vision_direct_hint.setWordWrap(True)

        # --- Option 2: paste a screenshot into the chat (Ctrl + V) ---
        self.vision_paste_checkbox = QCheckBox(
            "Let me paste a screenshot into the chat (Ctrl + V)"
        )
        self.vision_paste_checkbox.setChecked(
            bool(self.system_options.get("vision_paste_in_chat", True))
        )
        vision_paste_hint = QLabel(
            "When on, Ctrl + V with an image on the clipboard shows the "
            "image above the chat. Send it as-is, or write a message "
            "with it before sending."
        )
        vision_paste_hint.setObjectName("visionOptionHint")
        vision_paste_hint.setWordWrap(True)

        # --- Option 3: automatic capture after every reply ---
        self.vision_auto_checkbox = QCheckBox(
            "Automatically send a full-screen screenshot after each reply"
        )
        self.vision_auto_checkbox.setChecked(
            bool(
                self.system_options.get(
                    "vision_auto_after_generation",
                    False,
                )
            )
        )
        vision_auto_hint = QLabel(
            "When on, a few seconds after every reply Historia captures "
            "the full screen, answers it, and repeats until you turn "
            "this off or reset the chat."
        )
        vision_auto_hint.setObjectName("visionOptionHint")
        vision_auto_hint.setWordWrap(True)

        vision_delay_label = QLabel(
            "Delay before the automatic screenshot (seconds)"
        )
        self.vision_auto_delay_spin = QSpinBox()
        self.vision_auto_delay_spin.setRange(1, 300)
        self.vision_auto_delay_spin.setValue(
            int(self.system_options.get("vision_auto_delay_seconds", 2))
        )

        # Connect AFTER the initial setChecked()/setText()/setValue() so
        # loading the saved values does not re-trigger the handlers at
        # startup.
        self.vision_checkbox.stateChanged.connect(
            self.on_vision_toggled
        )
        self.vision_hotkey_edit.editingFinished.connect(
            self.on_vision_hotkey_changed
        )
        self.vision_poll_checkbox.stateChanged.connect(
            self.on_vision_poll_toggled
        )
        self.vision_direct_checkbox.stateChanged.connect(
            self.on_vision_direct_toggled
        )
        self.vision_paste_checkbox.stateChanged.connect(
            self.on_vision_paste_toggled
        )
        self.vision_auto_checkbox.stateChanged.connect(
            self.on_vision_auto_toggled
        )
        self.vision_auto_delay_spin.valueChanged.connect(
            self.on_vision_auto_delay_changed
        )

        vision_options_layout.addWidget(self.vision_checkbox)
        vision_options_layout.addWidget(vision_hotkey_label)
        vision_options_layout.addWidget(self.vision_hotkey_edit)
        vision_options_layout.addWidget(self.vision_poll_checkbox)
        vision_options_layout.addWidget(self.vision_direct_checkbox)
        vision_options_layout.addWidget(vision_direct_hint)
        vision_options_layout.addWidget(self.vision_paste_checkbox)
        vision_options_layout.addWidget(vision_paste_hint)
        vision_options_layout.addWidget(self.vision_auto_checkbox)
        vision_options_layout.addWidget(vision_auto_hint)
        vision_options_layout.addWidget(vision_delay_label)
        vision_options_layout.addWidget(self.vision_auto_delay_spin)

        vision_options_layout.addStretch()
        
        # Sub-tab 2: Character Customization
        self.character_customization_tab = QWidget()
        char_custom_layout = QVBoxLayout(self.character_customization_tab)
        char_custom_layout.setContentsMargins(12, 12, 12, 12)
        char_custom_layout.setSpacing(8)

        # --- Character prompt folder ---
        character_label = QLabel("Character")
        character_label.setObjectName("characterLabel")
        char_custom_layout.addWidget(character_label)

        self.character_folder_combo = QComboBox()
        self.character_folder_combo.setObjectName("characterFolderCombo")
        char_custom_layout.addWidget(self.character_folder_combo)

        self.character_browse_button = QPushButton("Browse...")
        self.character_browse_button.clicked.connect(
            self.browse_character_folder
        )
        char_custom_layout.addWidget(
            self.character_browse_button,
            0,
            Qt.AlignmentFlag.AlignLeft,
        )

        # --- VRM model ---
        vrm_model_label = QLabel("VRM Model")
        vrm_model_label.setObjectName("vrmModelLabel")
        char_custom_layout.addWidget(vrm_model_label)

        self.vrm_model_combo = QComboBox()
        self.vrm_model_combo.setObjectName("vrmModelCombo")
        char_custom_layout.addWidget(self.vrm_model_combo)

        self.vrm_model_browse_button = QPushButton("Browse...")
        self.vrm_model_browse_button.clicked.connect(
            self.browse_vrm_model
        )
        char_custom_layout.addWidget(
            self.vrm_model_browse_button,
            0,
            Qt.AlignmentFlag.AlignLeft,
        )

        # --- Active selection status ---
        self.character_status_label = QLabel("")
        self.character_status_label.setObjectName("characterStatusLabel")
        self.character_status_label.setWordWrap(True)
        char_custom_layout.addWidget(self.character_status_label)

        char_custom_layout.addStretch()

        # Fill the combos and restore the saved selections BEFORE
        # connecting the handlers so startup does not re-trigger them.
        self.populate_character_folder_combo()
        self.populate_vrm_model_combo()

        if self.selected_character_dir is not None:
            self._select_combo_by_data(
                self.character_folder_combo,
                str(self.selected_character_dir),
            )
        elif (self.avatar_root / "historia").is_dir():
            self._select_combo_by_data(
                self.character_folder_combo,
                str(self.avatar_root / "historia"),
            )

        if self.selected_vrm_model:
            self._select_combo_by_data(
                self.vrm_model_combo,
                self.selected_vrm_model,
            )

        if self._vrm_default_fallback:
            self.append_system_message(
                "The saved VRM model could not be found on disk, "
                "so the default Historia.vrm is used instead."
            )

        self._sync_character_status()

        self.character_folder_combo.currentIndexChanged.connect(
            self.on_character_folder_changed
        )
        self.vrm_model_combo.currentIndexChanged.connect(
            self.on_vrm_model_changed
        )
        
        self.options_tabs.addTab(self.system_options_tab, "System Options")
        self.options_tabs.addTab(self.vision_options_tab, "Vision Options")
        self.options_tabs.addTab(self.character_customization_tab, "Character Customization")
        
        options_layout.addWidget(self.options_tabs)
        self.pages.addWidget(self.options_page)

        top_bar = QHBoxLayout()

        top_bar.setSpacing(
            4
        )

        top_bar.addWidget(self.chat_tab_button)
        top_bar.addWidget(self.model_tab_button)
        top_bar.addWidget(self.options_tab_button)
        top_bar.addStretch(1)

        top_bar.addWidget(
            self.instructions_button
        )

        top_bar.addWidget(
            self.memory_toggle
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

            /* OPTIONS PAGE COMBO BOX */
            QComboBox {
                background: #17191f;
                color: #eeeeee;
                border: 1px solid #30343d;
                border-radius: 9px;
                padding: 8px 12px;
                font-size: 13px;
            }
            QComboBox:hover { background: #1d2027; }
            QComboBox:disabled { color: #777d88; background: #17191e; }
            QComboBox::drop-down { border: none; width: 20px; }
            QComboBox QAbstractItemView {
                background: #1b1e26;
                color: #eeeeee;
                border: 1px solid #383d49;
                selection-background-color: #282c36;
                outline: none;
            }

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

            /* MEMORY TOGGLE (top bar, next to Reset Chat) */
            QCheckBox#memoryToggle {
                background: #1b1e26;
                color: #eeeeee;
                border: 1px solid #383d49;
                border-radius: 9px;
                padding: 8px 14px;
                font-size: 13px;
            }
            QCheckBox#memoryToggle:hover { background: #282c36; }
            QCheckBox#memoryToggle:checked {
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

            /* STAGED IMAGE PREVIEW (Ctrl + V paste) */
            QWidget#imagePreviewFrame {
                background: #1b1e26;
                border: 1px solid #383d49;
                border-radius: 10px;
            }
            QLabel#imagePreviewLabel {
                background: #101218;
                border: 1px solid #30343d;
                border-radius: 6px;
            }
            QLabel#imagePreviewHint {
                background: transparent;
                color: #858b99;
                font-size: 11px;
            }

            /* VISION OPTIONS TAB HINTS */
            QLabel#visionOptionHint {
                background: transparent;
                color: #858b99;
                font-size: 11px;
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
                    self.viewer_url()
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

        self.pages.setCurrentIndex(page)

        self.chat_tab_button.setProperty("active", page == 0)
        self.model_tab_button.setProperty("active", page == 1)
        self.options_tab_button.setProperty("active", page == 2)

        for button in (
            self.chat_tab_button,
            self.model_tab_button,
            self.options_tab_button,
        ):
            button.style().unpolish(button)
            button.style().polish(button)
            button.update()

    # ========================================================
    # EVENT FILTER
    # ========================================================

    def eventFilter(
        self,
        obj,
        event,
        ) -> bool:

        # The filter is installed on input_box before every attribute
        # of the window exists, and Qt can deliver layout events to
        # input_box synchronously while __init__ is still running.
        # Bail out until the object is fully built so a partially
        # constructed window never raises AttributeError here.
        if (
            not hasattr(
                self,
                "input_box",
            )
            or not hasattr(
                self,
                "hud_input",
            )
        ):

            return super().eventFilter(
                obj,
                event,
            )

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

            # --- Option 2: paste an image into the chat (Ctrl + V) ---
            # When the clipboard holds an image, stage it above the
            # input (ChatGPT-style) instead of pasting text; the user
            # can then send it as-is or with a written message.
            # NOTE: Qt has no Paste event type; a paste reaches the
            # widget as a Ctrl + V KeyPress, so match that combination
            # here. When the clipboard holds no image we fall through
            # and the widget pastes its text as usual.
            if (
                obj is self.input_box
                and event.type()
                == QEvent.Type.KeyPress
                and event.key()
                == Qt.Key_V
                and event.modifiers()
                == Qt.ControlModifier
                and bool(
                    self.system_options.get(
                        "vision_paste_in_chat",
                        True,
                    )
                )
            ):

                try:
                    image = read_clipboard_image()
                except Exception:
                    image = None

                if image is not None:

                    self.stage_image(image, "paste")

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

        # Reset is the explicit end of the automatic screenshot loop
        # (option 3): stop the pending capture and the armed timer,
        # and drop any staged image.
        if getattr(self, "_auto_vision_timer", None) is not None:
            self._auto_vision_timer.stop()
        self._pending_screenshot = None
        self.clear_staged_image()

    # ========================================================
    # LONG-TERM MEMORY
    # ========================================================

    def on_memory_toggled(
        self,
        state: int,
    ) -> None:
        """The Memory toggle next to Reset Chat: ticked = store new
        memories after every turn; unticked = read-only mode."""
        self.system_options["memory_enabled"] = (
            state == Qt.CheckState.Checked.value
        )
        self.save_system_options()

    @staticmethod
    def _message_text(
        message: ChatMessage,
    ) -> str:
        """Plain text of a message (multimodal lists reduced to their
        text parts)."""
        content = message.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict)
                and part.get("type") == "text"
            ]
            return " ".join(parts)
        return str(content or "")

    def _latest_user_text(
        self,
    ) -> str:
        """The text of the most recent user message, or ''."""
        for message in reversed(self.messages):
            if message.role == "user":
                return self._message_text(message)
        return ""

    def _retrieve_memories(
        self,
        query: str,
    ) -> str:
        """Long-term memories relevant to ``query``, formatted as a
        system-instruction block ('' when there is nothing to offer).

        Reading the memories does NOT depend on the Memory toggle -
        only storing new ones does.
        """
        if not query or not query.strip():
            return ""
        try:
            memories = self.memory_store.search_all(
                query,
                k=3,
                total=8,
            )
        except Exception as exc:
            print(f"Memory search failed: {exc}")
            return ""
        if not memories:
            return ""

        lines = [
            "Relevant long-term memories from earlier "
            "conversations. Use them naturally when they fit; "
            "do not announce them unless asked:"
        ]
        for memory in memories:
            lines.append(
                f"- [{memory.category}] {memory.content}"
            )
        return "\n".join(lines)

    def _start_memory_check(
        self,
        user_text: str,
        reply_text: str,
    ) -> None:
        """Queue one completed turn (user message + Historia reply)
        for the background memory check."""
        if not self.system_options.get("memory_enabled", True):
            return
        if not user_text.strip() and not reply_text.strip():
            return

        if (
            self._memory_worker is not None
            and self._memory_worker.isRunning()
        ):
            # One check at a time; keep only the newest turn.
            self._memory_pending_turn = (
                user_text,
                reply_text,
            )
            return

        self._run_memory_check(user_text, reply_text)

    def _run_memory_check(
        self,
        user_text: str,
        reply_text: str,
    ) -> None:
        worker = MemoryWorker(
            self.memory_extractor,
            user_text,
            reply_text,
        )
        worker.check_done.connect(
            self._on_memory_check_done
        )
        worker.failed.connect(
            self._on_memory_check_failed
        )
        worker.finished.connect(
            worker.deleteLater
        )
        self._memory_worker = worker
        worker.start()

    def _on_memory_check_done(
        self,
        summary: dict,
    ) -> None:
        self._memory_worker = None
        pending = self._memory_pending_turn
        self._memory_pending_turn = None
        if pending is not None:
            self._run_memory_check(*pending)

    def _on_memory_check_failed(
        self,
        message: str,
    ) -> None:
        print(f"Memory check failed: {message}")
        self._memory_worker = None
        self._memory_pending_turn = None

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

        self.screenshot_button.setEnabled(
            False
        )

        self.hud_screenshot_button.setEnabled(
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

        self.screenshot_button.setEnabled(
            True
        )

        self.hud_screenshot_button.setEnabled(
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
        staged_image = self._staged_image

        if not text and staged_image is None:
            return

        self.tts.stop()
        self.stop_viewer_speech()
        self._pcm_chunks.clear()
        self._audio_sent_to_browser = False

        self.input_box.clear()
        self.hud_input.clear()

        if staged_image is not None:
            # Option 2: an image was staged above the input (Ctrl + V
            # paste). Send it together with the message the user wrote,
            # or on its own with a short fallback instruction.
            self._staged_image = None
            self._staged_source = ""
            self.image_preview_frame.hide()

            self._send_screenshot_now(
                staged_image,
                "paste",
                api_text=(
                    text
                    if text
                    else PASTED_IMAGE_FALLBACK_PROMPT
                ),
                display_text=text or None,
            )

            return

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
        self.screenshot_button.setEnabled(False)
        self.hud_screenshot_button.setEnabled(False)
        self.reset_button.setEnabled(False)

        self._start_chat_worker(
            self._build_request_history()
        )

    # ========================================================
    # REQUEST HISTORY (shared by text + screenshot messages)
    # ========================================================

    def _build_request_history(
        self,
    ) -> list[dict]:

        """Build the message list for the next request.

        The session instructions from the Chat Instructions panel are
        read fresh on every message and added as an extra system
        message; the client merges all system messages into one
        combined system prompt, so the instructions are seen on
        every turn, not just the first one.
        """

        history_dicts = [
            {"role": m.role, "content": m.content}
            for m in self.messages
        ]

        # Long-term memory: the relevant stored memories are added as
        # a system block so Historia can use them. This happens even
        # when the Memory toggle is off (reading is always on; only
        # storing depends on the toggle).
        extra_system: list[dict] = []

        memory_block = self._retrieve_memories(
            self._latest_user_text()
        )

        if memory_block:
            extra_system.append(
                {
                    "role": "system",
                    "content": memory_block,
                }
            )

        instruction = (
            self.instructions_edit
            .toPlainText()
            .strip()
        )

        if instruction:
            extra_system.append(
                {
                    "role": "system",
                    "content": instruction,
                }
            )

        for offset, block in enumerate(extra_system):
            history_dicts.insert(1 + offset, block)

        return history_dicts

    # ========================================================
    # CHAT WORKER (shared by text + screenshot messages)
    # ========================================================

    def _start_chat_worker(
        self,
        history_dicts: list[dict],
    ) -> None:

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
    # SCREENSHOT VISION
    # ========================================================

    def apply_vision_options(self) -> None:
        """Push the screenshot-vision options into the watcher bridge."""
        if getattr(self, "screenshot_bridge", None) is None:
            return

        self.screenshot_bridge.set_options(
            enabled=bool(
                self.system_options.get("vision_enabled", True)
            ),
            hotkey=str(
                self.system_options.get("vision_hotkey", "insert")
            ).strip(),
            enable_polling=bool(
                self.system_options.get("vision_clipboard_polling", False)
            ),
        )

        self.save_system_options()

    def on_vision_toggled(self, state: int) -> None:
        self.system_options["vision_enabled"] = (
            state == Qt.CheckState.Checked.value
        )
        self.apply_vision_options()

    def on_vision_hotkey_changed(self) -> None:
        self.system_options["vision_hotkey"] = (
            self.vision_hotkey_edit.text().strip()
        )
        self.apply_vision_options()

    def on_vision_poll_toggled(self, state: int) -> None:
        self.system_options["vision_clipboard_polling"] = (
            state == Qt.CheckState.Checked.value
        )
        self.apply_vision_options()

    def on_vision_direct_toggled(self, state: int) -> None:
        # Option 1: hotkey captures are sent straight to the model.
        self.system_options["vision_direct_on_hotkey"] = (
            state == Qt.CheckState.Checked.value
        )
        self.save_system_options()

    def on_vision_paste_toggled(self, state: int) -> None:
        # Option 2: Ctrl + V stages the clipboard image above the chat.
        self.system_options["vision_paste_in_chat"] = (
            state == Qt.CheckState.Checked.value
        )
        if not self.system_options["vision_paste_in_chat"]:
            self.clear_staged_image()
        self.save_system_options()

    def on_vision_auto_toggled(self, state: int) -> None:
        # Option 3: automatic full-screen capture after every reply.
        enabled = (state == Qt.CheckState.Checked.value)
        self.system_options["vision_auto_after_generation"] = enabled
        if not enabled:
            self._auto_vision_timer.stop()
        self.save_system_options()

    def on_vision_auto_delay_changed(self, value: int) -> None:
        self.system_options["vision_auto_delay_seconds"] = int(value)
        self.save_system_options()

    # --- Incoming screenshots (from the global watcher) ---

    def handle_screenshot_ready(self, image, source: str) -> None:
        """A new screenshot landed on the clipboard (any focus).

        Option 1 decides what happens to captures made with the hotkey
        (or picked up by clipboard polling):

        * ON  (default, old behaviour) — send straight to the model.
        * OFF — stage the image above the chat input so the user can
                add a message first (needs option 2), or drop it with
                a note when option 2 is off as well.
        """
        if source in ("hotkey", "clipboard"):

            if bool(
                self.system_options.get("vision_direct_on_hotkey", True)
            ):
                self.send_screenshot_message(image, source)
                return

            if bool(
                self.system_options.get("vision_paste_in_chat", True)
            ):
                self.stage_image(image, source)
                self.append_system_message(
                    "Screenshot staged above the chat \u2014 send it "
                    "as-is or write a message with it first."
                )
                return

            self.append_system_message(
                "Screenshot received, but direct sending and chat "
                "pasting are both disabled."
            )
            return

        self.send_screenshot_message(image, source)

    def handle_screenshot_error(self, message: str) -> None:
        self.append_system_message(
            f"Screenshot reading: {message}"
        )

    def manual_screenshot_send(self) -> None:
        """The "Screenshot" button: send whatever is on the clipboard."""
        if (
            self.worker is not None
            and self.worker.isRunning()
        ):
            return

        image = self.screenshot_bridge.read_now()

        if image is None:
            self.append_system_message(
                "There is no image on the clipboard. Take a screenshot "
                "first (e.g. Lightshot) or copy an image, then try "
                "again."
            )
            return

        self.send_screenshot_message(image, "manual")

    def send_screenshot_message(self, image, source: str) -> None:
        """Queue or send a captured image to the model."""
        if (
            self.worker is not None
            and self.worker.isRunning()
        ):
            # Only the newest screenshot is kept; the model answers
            # the previous conversation first.
            self._pending_screenshot = (image, source)
            self.append_system_message(
                "I'm busy — I will look at the screenshot as soon as "
                "I finish the current reply."
            )
            return

        self._send_screenshot_now(image, source)

    def _send_screenshot_now(
        self,
        image,
        source: str,
        api_text: str | None = None,
        display_text: str | None = None,
    ) -> None:
        try:
            payload = prepare_image(image)
        except Exception as exc:
            self.append_system_message(
                f"Could not read the screenshot: {exc}"
            )
            return

        source_labels = {
            "hotkey": "screenshot (hotkey)",
            "clipboard": "clipboard image",
            "manual": "screenshot (clipboard)",
            "auto": "auto screenshot",
            "paste": "pasted image",
        }

        # The instruction the MODEL sees depends on the delivery mode:
        # direct captures use the guarded "only if genuinely blurry"
        # prompt, automatic captures use their own instruction, and a
        # pasted image either carries the user's own message or the
        # short fallback. The blur clause only exists in the direct
        # prompt, so the other modes can never answer "it is not
        # blurry".
        if api_text is None:
            api_text = (
                AUTO_SCREENSHOT_PROMPT
                if source == "auto"
                else DIRECT_SCREENSHOT_PROMPT
            )

        if display_text is None:
            display_text = (
                f"[{source_labels.get(source, source)}] "
                "Please look at this image and help me."
            )

        self.tts.stop()
        self.stop_viewer_speech()
        self._pcm_chunks.clear()
        self._audio_sent_to_browser = False

        self.append_user_message(display_text)
        self._append_screenshot_image(image)

        self.messages.append(
            ChatMessage("user", display_text)
        )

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
        self.screenshot_button.setEnabled(False)
        self.hud_screenshot_button.setEnabled(False)
        self.reset_button.setEnabled(False)

        history_dicts = self._build_request_history()

        # Attach the image to the last user message for this request
        # only; the in-memory history stays text-based. The system
        # instructions survive this: attach_image only replaces the
        # last USER message.
        api_history = self.vision_service.attach_image(
            history_dicts,
            payload,
            text=api_text,
        )

        self._start_chat_worker(api_history)

    def _flush_pending_screenshot(self) -> None:
        pending = self._pending_screenshot
        if pending is None:
            return

        self._pending_screenshot = None
        image, source = pending
        self._send_screenshot_now(image, source)

    def _pil_to_scaled_pixmap(
        self,
        image,
        max_width: int,
    ) -> QPixmap:
        """Convert a PIL image to a smoothly scaled QPixmap."""
        rgb = image.convert("RGB")
        width, height = rgb.size

        qimage = QImage(
            rgb.tobytes("raw", "RGB"),
            width,
            height,
            width * 3,
            QImage.Format.Format_RGB888,
        )

        pixmap = QPixmap.fromImage(qimage)

        if pixmap.width() > max_width:
            pixmap = pixmap.scaledToWidth(
                max_width,
                Qt.TransformationMode.SmoothTransformation,
            )

        return pixmap

    def _append_screenshot_image(self, image) -> None:
        """Show the captured image (scaled) in the chat log."""
        pixmap = self._pil_to_scaled_pixmap(image, max_width=320)

        name = f"screenshot_{uuid.uuid4().hex}"
        self.chat_view.document().addResource(
            QTextDocument.ResourceType.ImageResource,
            QUrl(name),
            pixmap,
        )
        self.chat_view.append(f'<img src="{name}">')

    # ========================================================
    # STAGED IMAGE (Ctrl + V paste into the chat, option 2)
    # ========================================================

    def stage_image(self, image, source: str) -> None:
        """Stage an image above the chat input (ChatGPT-style).

        The user can then either send it as-is or write a message and
        send the image together with the text. A new paste replaces
        the previously staged image.
        """
        self._staged_image = image
        self._staged_source = str(source)
        self._update_image_preview()

    def clear_staged_image(self) -> None:
        """Remove the staged image (Remove button / reset / send)."""
        self._staged_image = None
        self._staged_source = ""
        self.image_preview_frame.hide()

    def _update_image_preview(self) -> None:
        """Refresh the preview frame for the currently staged image."""
        if self._staged_image is None:
            self.image_preview_frame.hide()
            return

        self.image_preview_label.setPixmap(
            self._pil_to_scaled_pixmap(
                self._staged_image,
                max_width=220,
            )
        )
        self.image_preview_frame.show()

    # ========================================================
    # AUTO SCREENSHOT (after every reply, option 3)
    # ========================================================

    def _schedule_auto_screenshot(self) -> None:
        """Arm the one-shot timer that captures the full screen a
        couple of seconds after a reply finished (option 3).

        Called after every successful reply; while the option is on
        this is what makes the capture \u2192 answer \u2192 capture loop
        repeat.
        """
        if not bool(
            self.system_options.get("vision_auto_after_generation", False)
        ):
            return

        try:
            delay_seconds = int(
                self.system_options.get("vision_auto_delay_seconds", 2)
            )
        except (TypeError, ValueError):
            delay_seconds = 2
        delay_seconds = max(1, min(300, delay_seconds))

        self._auto_vision_timer.start(delay_seconds * 1000)

    def _fire_auto_screenshot(self) -> None:
        """Timer callback: grab the full screen and send it to the model."""
        if not bool(
            self.system_options.get("vision_auto_after_generation", False)
        ):
            return

        try:
            image = grab_full_screen()
        except Exception as exc:
            self.append_system_message(
                f"Auto screenshot failed: {exc}"
            )
            return

        if self.worker is not None and self.worker.isRunning():
            # Busy (e.g. the reply that armed the timer is still
            # streaming) — queue the capture; it is sent as soon as
            # the current reply finishes and the loop continues from
            # there.
            self._pending_screenshot = (image, "auto")
            return

        self._send_screenshot_now(image, "auto")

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

        if self.system_options.get("tts_enabled", True):
            self.tts.feed_text(token)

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

        self._flush_pending_screenshot()

        # Option 3: a successful reply keeps the automatic
        # screenshot \u2192 answer loop going (until disabled or the
        # chat is reset).
        self._schedule_auto_screenshot()

        # Long-term memory: the completed turn (the last user message
        # plus this reply) goes to the background memory check. It
        # runs only while the Memory toggle is ticked.
        user_message = next(
            (
                m
                for m in reversed(self.messages)
                if m.role == "user"
            ),
            None,
        )
        if user_message is not None:
            self._start_memory_check(
                self._message_text(user_message),
                reply,
            )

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
            f"Request failed: {message}"
        )

        QMessageBox.warning(
            self,
            "Request failed",
            message,
        )

        self.restore_buttons()

        self.worker = None

        self._flush_pending_screenshot()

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

        if (
            getattr(self, "screenshot_bridge", None)
            is not None
        ):

            self.screenshot_bridge.stop()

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

        if (
            self._memory_worker is not None
            and self._memory_worker.isRunning()
        ):

            self._memory_worker.requestInterruption()

            self._memory_worker.wait(
                2000
            )

        event.accept()

    # ========================================================
    # OPTIONS & CONFIGURATION
    # ========================================================

    def on_tts_toggled(self, state: int) -> None:
        enabled = (state == Qt.CheckState.Checked.value)
        self.system_options["tts_enabled"] = enabled
        self.save_system_options()

    # --- Web Search API options ---
    def on_web_search_api_toggled(self, state: int) -> None:
        enabled = (state == Qt.CheckState.Checked.value)
        self.system_options["web_search_api_enabled"] = enabled
        self._sync_web_search_widgets()
        self.apply_web_search_options()
        self.save_system_options()

    def on_web_search_provider_changed(self, index: int) -> None:
        provider_key = self.web_search_provider_combo.itemData(index)
        if provider_key is None:
            return
        self.system_options["web_search_provider"] = provider_key
        self._sync_web_search_widgets()
        self.apply_web_search_options()
        self.save_system_options()

    def on_web_search_api_key_changed(self, text: str) -> None:
        self.system_options["web_search_api_key"] = text
        self.apply_web_search_options()
        self.save_system_options()

    def _sync_web_search_widgets(self) -> None:
        """Enable/disable the provider widgets with the checkbox and
        show the API-key label/placeholder of the selected provider
        (so new providers like Brave need no UI code changes)."""
        enabled = self.web_search_api_checkbox.isChecked()
        self.web_search_provider_combo.setEnabled(enabled)
        self.web_search_api_key_edit.setEnabled(enabled)

        provider_key = self.web_search_provider_combo.currentData()
        provider_cls = SEARCH_PROVIDERS.get(provider_key or "")
        if provider_cls is not None:
            self.web_search_key_label.setText(provider_cls.api_key_label)
            self.web_search_api_key_edit.setPlaceholderText(
                provider_cls.api_key_placeholder
            )

    def apply_web_search_options(self) -> None:
        """Push the current web-search options into the agent's
        SafeWebTool instance so the next search immediately uses
        the selected provider API (Bing scraping fallback)."""
        if getattr(self, "agent", None) is None:
            return

        self.agent.web.use_search_api = bool(
            self.system_options.get("web_search_api_enabled", False)
        )

        # The combo box is the runtime source of truth for the provider.
        if getattr(self, "web_search_provider_combo", None) is not None:
            provider = self.web_search_provider_combo.currentData()
            if provider:
                self.system_options["web_search_provider"] = provider
        self.agent.web.search_provider = str(
            self.system_options.get("web_search_provider", "tavily")
        )
        self.agent.web.search_api_key = str(
            self.system_options.get("web_search_api_key", "")
        )

    # ========================================================
    # CHARACTER CUSTOMIZATION (folder + VRM model)
    # ========================================================

    # --- Load / persist the saved selections ---

    def _load_selected_character_dir(self) -> Path | None:
        """Read the saved character folder.

        Returns None when no folder was ever selected (the client then
        falls back to avatar/historia). A saved path that no longer
        exists is returned as-is so the user gets an explanatory error
        the next time a message is sent.
        """
        value = self.character_customization.get("character_folder")
        if not value:
            return None

        path = Path(str(value))
        if not path.is_absolute():
            path = self.project_root / path

        return path

    def _load_selected_vrm_model(self) -> str:
        """Read the saved VRM model (project-relative path).

        Falls back to the default Historia.vrm when nothing is saved or
        the saved file cannot be found on disk.
        """
        value = self.character_customization.get("vrm_model")
        if not value:
            return self.default_vrm_model

        path = Path(str(value))

        if path.is_absolute():
            # The viewer server can only serve files inside the
            # project, so keep absolute values only when they are
            # inside it.
            try:
                path = path.resolve().relative_to(self.project_root)
            except (OSError, ValueError):
                self._vrm_default_fallback = True
                return self.default_vrm_model
            return path.as_posix()

        if (self.project_root / path).is_file():
            return path.as_posix()

        self._vrm_default_fallback = True
        return self.default_vrm_model

    def _save_selected_character_folder(self) -> None:
        """Persist the selected character folder (project-relative when
        possible so the config stays portable)."""
        if self.selected_character_dir is None:
            self.character_customization.pop("character_folder", None)
        else:
            folder = Path(self.selected_character_dir)
            try:
                self.character_customization["character_folder"] = (
                    folder.relative_to(self.project_root).as_posix()
                )
            except ValueError:
                self.character_customization["character_folder"] = str(folder)

        self.save_character_customization()

    # --- Combo helpers ---

    @staticmethod
    def _combo_find_or_add(
        combo: QComboBox,
        text: str,
        data: str,
    ) -> int:
        index = combo.findData(data)
        if index < 0:
            combo.addItem(text, data)
            index = combo.count() - 1
        return index

    @staticmethod
    def _select_combo_by_data(
        combo: QComboBox,
        data: str,
    ) -> None:
        index = combo.findData(data)
        if index >= 0:
            combo.setCurrentIndex(index)

    # --- Populate ---

    def populate_character_folder_combo(self) -> None:
        """List every character folder found in avatar/, plus the saved
        folder when it points somewhere else."""
        self.character_folder_combo.clear()

        if self.avatar_root.is_dir():
            for folder in sorted(
                self.avatar_root.iterdir(),
                key=lambda p: p.name.lower(),
            ):
                if folder.is_dir():
                    self.character_folder_combo.addItem(
                        folder.name,
                        str(folder),
                    )

        if self.selected_character_dir is not None:
            saved = Path(self.selected_character_dir)
            self._combo_find_or_add(
                self.character_folder_combo,
                saved.name,
                str(saved),
            )

    def populate_vrm_model_combo(self) -> None:
        """List every .vrm model in assets/vrm/, plus the saved model
        when it points somewhere else."""
        self.vrm_model_combo.clear()

        if self.vrm_directory.is_dir():
            for file in sorted(
                self.vrm_directory.iterdir(),
                key=lambda p: p.name.lower(),
            ):
                if file.is_file() and file.suffix.lower() == ".vrm":
                    self.vrm_model_combo.addItem(
                        file.name,
                        file.relative_to(self.project_root).as_posix(),
                    )

        if self.selected_vrm_model:
            self._combo_find_or_add(
                self.vrm_model_combo,
                Path(self.selected_vrm_model).name,
                self.selected_vrm_model,
            )

    # --- Viewer URL ---

    def viewer_url(self) -> str:
        """Build the viewer page URL with the selected VRM model."""
        model = self.selected_vrm_model or self.default_vrm_model
        return (
            "http://127.0.0.1:8000/ui/viewer.html?model="
            f"{urllib.parse.quote(model, safe='')}"
        )

    def _reload_model_viewer_if_active(self) -> None:
        """Reload the model page (with the new model) when it is the
        page the user is currently looking at."""
        if getattr(self, "pages", None) is None:
            return
        if self.pages.currentIndex() == 1:
            self.model_webview.setUrl(QUrl(self.viewer_url()))

    # --- Status ---

    def _sync_character_status(self) -> None:
        if self.selected_character_dir is not None:
            character_text = str(self.selected_character_dir)
        else:
            character_text = str(self.client.active_character_dir)

        model_path_str = self.selected_vrm_model or self.default_vrm_model
        model_path = Path(model_path_str)
        if not model_path.is_absolute():
            model_path = self.project_root / model_path
        model_text = str(model_path)

        self.character_status_label.setText(
            f"Active character folder:\n{character_text}\n\n"
            f"Active VRM model:\n{model_text}"
        )

    # --- Character folder handlers ---

    def on_character_folder_changed(self, index: int) -> None:
        if index < 0:
            return

        data = self.character_folder_combo.itemData(index)
        if not data:
            return

        folder = Path(str(data))
        self.selected_character_dir = folder

        # Push the new folder into the LLM client.
        self.client.character_dir = folder

        self._save_selected_character_folder()
        self._sync_character_status()

        if not folder.is_dir():
            QMessageBox.warning(
                self,
                "Character folder",
                f"Character folder not found:\n{folder}\n\n"
                "Messages will fail until the folder is available "
                "again or another character is selected.",
            )

    def browse_character_folder(self) -> None:
        start_dir = (
            str(self.avatar_root)
            if self.avatar_root.is_dir()
            else str(self.project_root)
        )

        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Character Folder",
            start_dir,
        )

        if not folder:
            return

        folder_path = Path(folder)
        index = self._combo_find_or_add(
            self.character_folder_combo,
            folder_path.name,
            str(folder_path),
        )
        self.character_folder_combo.setCurrentIndex(index)

    # --- VRM model handlers ---

    def on_vrm_model_changed(self, index: int) -> None:
        if index < 0:
            return

        data = self.vrm_model_combo.itemData(index)
        if not data:
            return

        self.selected_vrm_model = str(data)
        self.character_customization["vrm_model"] = self.selected_vrm_model
        self.save_character_customization()
        self._sync_character_status()
        self._reload_model_viewer_if_active()

    def browse_vrm_model(self) -> None:
        start_dir = (
            str(self.vrm_directory)
            if self.vrm_directory.is_dir()
            else str(self.project_root)
        )

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select VRM Model",
            start_dir,
            "VRM Model (*.vrm)",
        )

        if not file_path:
            return

        path = Path(file_path)

        if path.is_relative_to(self.project_root):
            # Already inside the project, the local viewer server can
            # serve it directly.
            model_rel = path.relative_to(self.project_root).as_posix()
        else:
            # The viewer server can only serve files inside the
            # project, so import the picked file into assets/vrm/.
            self.vrm_directory.mkdir(parents=True, exist_ok=True)
            target = self.vrm_directory / path.name

            if target.exists():
                QMessageBox.warning(
                    self,
                    "VRM Model",
                    f"assets/vrm already contains a different file "
                    f"named '{path.name}'. Rename the file and try "
                    "again.",
                )
                return

            try:
                shutil.copy2(path, target)
            except OSError as exc:
                QMessageBox.warning(
                    self,
                    "VRM Model",
                    f"Could not copy '{path.name}' into "
                    f"assets/vrm: {exc}",
                )
                return

            model_rel = f"assets/vrm/{path.name}"

            self.append_system_message(
                f"Imported '{path.name}' into assets/vrm/ for the "
                "model viewer."
            )

        index = self._combo_find_or_add(
            self.vrm_model_combo,
            path.name,
            model_rel,
        )
        self.vrm_model_combo.setCurrentIndex(index)

    #Save System
    def save_system_options(self) -> None:
        try:
            with open(self.system_options_file, 'w') as f:
                json.dump(self.system_options, f)
        except Exception as e:
            print(f"Error saving system options: {e}")

    def save_character_customization(self) -> None:
        try:
            with open(self.character_customization_file, 'w') as f:
                json.dump(self.character_customization, f)
        except Exception as e:
            print(f"Error saving character customization: {e}")

    def load_character_customization(self) -> None:
        if self.character_customization_file.exists():
            try:
                with open(self.character_customization_file, 'r') as f:
                    self.character_customization = json.load(f)
            except Exception as e:
                print(f"Error loading character customization: {e}")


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