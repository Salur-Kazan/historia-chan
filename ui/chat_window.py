from __future__ import annotations

import base64
import functools
import http.server
import json
import random
import time
import shutil
import socketserver
import threading
import urllib.parse
import uuid

from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import (
    QEvent,
    QObject,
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
    QKeySequence,
    QPixmap,
    QShortcut,
    QTextCursor,
    QTextDocument,
)

from PySide6.QtWidgets import (
    QApplication,
    QGridLayout,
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
    QSystemTrayIcon,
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
from llm.server_manager import (
    DEFAULT_CTX_SIZE,
    DEFAULT_EXTERNAL_BASE_URL,
    DEFAULT_HOST,
    DEFAULT_IDLE_TIMEOUT_MINUTES,
    DEFAULT_MODEL_NAME,
    DEFAULT_PORT,
    DEFAULT_VRAM_RESERVE_MB,
    LlamaServerManager,
    LlamaServerSettings,
    LlamaServerStatus,
    MODE_EXTERNAL,
    POLICY_ALWAYS_OPEN,
    POLICY_IDLE,
    STATE_ERROR,
    STATE_RUNNING,
    STATE_STARTING,
    STATE_STOPPED,
    STATE_STOPPING,
)
from memory.store import MemoryStore
from memory.extractor import MemoryExtractor
from memory.worker import MemoryWorker
from app_paths import bundle_dir, config_dir as app_config_dir
import agent_tools
from agent_tools import scheduler as reminder_scheduler
from ui.agent_tools_tab import AgentToolsTab
from ui.llama_options_tab import LlamaOptionsTab
from ui.memory_workbench import MemoryWorkbenchWidget
from ui.vrm_director import (
    StreamingTagFilter,
    THINKING_ANIMATION,
    VrmAnimationConfig,
    VrmDevPanel,
    VrmReaction,
    build_vrm_prompt_instruction,
    get_animation_expression,
    infer_fallback_reaction,
    parse_reply_directive,
)
from ui.mini_panel import MiniPanelController, create_historia_tray_icon
from speech.stt import PushToTalkWorker, SpeechRecognitionWorker
from speech.tts import KokoroTTS
from vision.vision import (
    AUTO_SCREENSHOT_PROMPT,
    DIRECT_SCREENSHOT_PROMPT,
    PASTED_IMAGE_FALLBACK_PROMPT,
    VisionService,
    prepare_image,
)
from vision.bridge import ScreenshotWatcherBridge
from tools.global_hotkey import GlobalHotkeyBridge
from tools.input_read import grab_full_screen, read_clipboard_image

from gaming.minecraft import prompt as minecraft_prompt
from gaming.minecraft import tools as minecraft_tools
from gaming.minecraft.options import (
    load_minecraft_options,
    save_minecraft_options,
)
from gaming.minecraft.skin import SKIN_MODELS, normalize_model
from gaming.minecraft.qt_bridge import MinecraftSession


# ============================================================
# CHAT MESSAGE
# ============================================================

@dataclass(slots=True)
class ChatMessage:
    role: str
    content: str


# ============================================================
# LLAMA SERVER QT BRIDGE
# ============================================================

class _LlamaServerQtBridge(QObject):
    """Marshals background LlamaServerManager callbacks onto Qt's GUI thread."""

    status_changed = Signal(object)
    log_line = Signal(str)


class _ReminderQtBridge(QObject):
    """Marshals background reminder-fired callbacks onto Qt's GUI thread."""

    reminder_fired = Signal(dict, bool)


# ============================================================
# CHAT WORKER
# ============================================================

class ChatWorker(QThread):

    token_received = Signal(str)
    status_changed = Signal(str)
    finished_with_reply = Signal(str)
    cancelled = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        agent: WebAgent,
        history: list[dict[str, str]], 
    ) -> None:

        super().__init__()

        self.agent = agent
        self.history = history
        self._abort_event = threading.Event()

    def abort(self) -> None:
        self._abort_event.set()
        if hasattr(self.agent, "request_abort"):
            self.agent.request_abort()

    def run(self) -> None:

        reply = ""

        try:
            for token in self.agent.ask_stream(
                self.history,
                abort_event=self._abort_event,
                on_status=self.status_changed.emit,
            ):
                if self._abort_event.is_set():
                    break
                reply += token
                self.token_received.emit(token)

            if self._abort_event.is_set():
                self.cancelled.emit(reply.strip())
            else:
                self.finished_with_reply.emit(reply.strip())

        except Exception as exc:
            if self._abort_event.is_set():
                self.cancelled.emit(reply.strip())
            else:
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
        self._force_quit: bool = False
        self._viewer_server_owners: set[str] = set()
        self._main_viewer_suspended: bool = False

        self.viewer_directory = bundle_dir()
        self.config_dir = app_config_dir()
        self.config_dir.mkdir(parents=True, exist_ok=True)

        self.vrm_anim_config = VrmAnimationConfig(
            self.viewer_directory,
            config_dir=self.config_dir,
        )
        self._turn_tag_filter: StreamingTagFilter | None = None
        self._turn_reaction_applied: bool = False
        self._vrm_thinking_active: bool = False
        self._vrm_last_activity: float = time.monotonic()
        self._vrm_last_idle_anim: str | None = None

        # Periodic check for >1 minute idle animations (random chance every 15s)
        self._vrm_idle_timer = QTimer(self)
        self._vrm_idle_timer.setInterval(15000)
        self._vrm_idle_timer.timeout.connect(self._on_vrm_idle_tick)
        self._vrm_idle_timer.start()

        # Animated "Thinking..." placeholder in input boxes while waiting for tokens
        self._thinking_dots = 0
        self._thinking_ui_timer = QTimer(self)
        self._thinking_ui_timer.setInterval(450)
        self._thinking_ui_timer.timeout.connect(self._tick_thinking_indicator)

        self.viewer_server = LocalWebServer(
            directory=str(self.viewer_directory),
            host="127.0.0.1",
            port=8000,
        )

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
            # Mini Panel & Push-to-Talk options (Mini Panel Options sub-tab)
            "minimize_to_tray_on_close": True,
            "mini_panel_hotkey": "<ctrl>+<alt>+h",
            "edge_dock_hover_expand": True,
            "mini_show_clipboard_shot_button": False,
            "mini_show_reply_strip": True,
            "voice_input_mode": "ptt",
            "mini_ptt_hotkey_enabled": True,
            "mini_ptt_hotkey": "f9",
            # llama.cpp local server / connection options (llama.cpp sub-tab)
            "llm_mode": MODE_EXTERNAL,
            "llm_base_url": DEFAULT_EXTERNAL_BASE_URL,
            "llm_model": DEFAULT_MODEL_NAME,
            "llm_server_path": "",
            "llm_model_path": "",
            "llm_mmproj_path": "",
            "llm_mtp_path": "",
            "llm_server_host": DEFAULT_HOST,
            "llm_server_port": DEFAULT_PORT,
            "llm_ctx_size": DEFAULT_CTX_SIZE,
            "llm_gpu_layers": -1,
            "llm_vram_reserve_mb": DEFAULT_VRAM_RESERVE_MB,
            "llm_extra_args": "",
            "llm_unload_policy": POLICY_IDLE,
            "llm_idle_timeout_minutes": DEFAULT_IDLE_TIMEOUT_MINUTES,
            "llm_prewarm_enabled": True,
            # Per-tool toggles for agent_tools/ (Agent Tools sub-tab)
            "agent_tools_enabled": agent_tools.default_enabled_map(),
        }
        self.character_customization = {}

        # Load existing system options
        if self.system_options_file.exists():
            try:
                with open(self.system_options_file, 'r') as f:
                    self.system_options.update(json.load(f))
            except Exception as e:
                print(f"Error loading system options: {e}")

        # Managed local llama.cpp lifecycle controller (shared by chat,
        # vision, web agent, and long-term memory extractor).
        self.llama_server = LlamaServerManager(
            LlamaServerSettings.from_options(self.system_options)
        )
        self._llama_bridge = _LlamaServerQtBridge(self)
        self._llama_bridge.status_changed.connect(self._on_llama_status_changed)
        self._llama_bridge.log_line.connect(self._on_llama_log_line)
        self.llama_server.add_state_listener(self._llama_bridge.status_changed.emit)
        self.llama_server.add_log_listener(self._llama_bridge.log_line.emit)

        self._llama_status_timer = QTimer(self)
        self._llama_status_timer.setInterval(1000)
        self._llama_status_timer.timeout.connect(self._on_llama_countdown_tick)

        self.agent = WebAgent(server_manager=self.llama_server)
        self.system_options["agent_tools_enabled"] = (
            agent_tools.resolve_enabled_map(
                self.system_options.get("agent_tools_enabled")
            )
        )
        self.agent.set_enabled_agent_tools(
            self.system_options["agent_tools_enabled"]
        )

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

        # A line typed inside Minecraft still needs a reply; it is queued
        # here while Historia is busy (see _queue_game_turn).
        self._pending_game_turn = False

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
        self.memory_extractor = MemoryExtractor(
            self.memory_store,
            server_manager=self.llama_server,
        )
        self._memory_worker: MemoryWorker | None = None
        self._memory_pending_turn: tuple[str, str] | None = None

        # No seeded system message: the character definition already says
        # who she is, and "you are a helpful local assistant" sits right
        # next to her own "do not behave like a generic assistant" rule,
        # giving the model a plain-assistant identity to fall back on.
        self.messages: list[ChatMessage] = []

        self.worker: ChatWorker | None = None

        # Global emergency kill-switch to abort desktop automation / agent turns
        # even when another application (e.g. Steam or a browser) has focus.
        self._abort_hotkey_bridge = GlobalHotkeyBridge(self)
        self._abort_hotkey_bridge.triggered.connect(self.abort_current_turn)
        self._abort_hotkey_bridge.set_hotkey("<ctrl>+<alt>+<esc>", enabled=True)

        # --- Minecraft (mindcraft-ce bridge) -------------------------
        # Desktop only: the Android UI never imports gaming/, and nothing
        # is spawned until the Gaming tab asks for it. See
        # gaming/minecraft/ for how the body is driven.
        self.minecraft_options_file = self.config_dir / "minecraft_options.json"
        self.minecraft_options = load_minecraft_options(self.minecraft_options_file)
        self.minecraft = MinecraftSession(self.minecraft_options)

        # Lines the user typed here, so the same line arriving from inside
        # the game is not displayed twice (both inputs are accepted).
        self._minecraft_local_said: list[tuple[str, float]] = []

        # Sentences already put into the game chat, so a reply that reaches
        # the mirror twice (a flushed game turn, for example) is not said
        # a second time.
        self._minecraft_game_said: list[tuple[str, float]] = []
        self._game_said_this_turn = False

        self.minecraft.player_said.connect(self.handle_player_game_message)
        self.minecraft.game_message.connect(self.handle_game_message)
        self.minecraft.game_result.connect(self.handle_game_result)
        self.minecraft.bothered.connect(self.handle_game_problem)
        self.minecraft.noticed.connect(self.handle_game_notice)
        self.minecraft.status_changed.connect(self.handle_game_status)
        self.minecraft.state_changed.connect(self.handle_game_state)
        self.minecraft.console_line.connect(self.handle_game_console)
        self.minecraft.launch_report.connect(self.handle_launch_report)
        self.minecraft.closed.connect(self.handle_game_closed)

        self.voice_worker = None
        self.ptt_worker: PushToTalkWorker | None = None
        self._ptt_source: str = "main"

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
        self.input_box.textChanged.connect(
            self._on_main_input_text_changed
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

        self.voice_button.pressed.connect(
            self._on_voice_button_pressed
        )
        self.voice_button.released.connect(
            self._on_voice_button_released
        )
        self.voice_button.clicked.connect(
            self._on_voice_button_clicked
        )

        self.reset_button = QPushButton(
            "Reset Chat"
        )

        self.reset_button.clicked.connect(
            self.reset_chat
        )

        # Managed local llama.cpp quick-unload button in the top bar
        # (hidden while running in External server mode).
        self.unload_llm_button = QPushButton(
            "Unload LLM"
        )
        self.unload_llm_button.setObjectName(
            "unloadLlmButton"
        )
        self.unload_llm_button.setCursor(
            Qt.CursorShape.PointingHandCursor
        )
        self.unload_llm_button.setToolTip(
            "Stop the managed local llama-server immediately to free VRAM/RAM."
        )
        self.unload_llm_button.clicked.connect(
            self.unload_llm_now
        )
        self.unload_llm_button.hide()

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
        self.gaming_tab_button = QPushButton("Gaming")

        self.chat_tab_button.setObjectName("tabButton")
        self.model_tab_button.setObjectName("tabButton")
        self.options_tab_button.setObjectName("tabButton")
        self.gaming_tab_button.setObjectName("tabButton")

        self.chat_tab_button.clicked.connect(lambda: self.switch_page(0))
        self.model_tab_button.clicked.connect(lambda: self.switch_page(1))
        self.options_tab_button.clicked.connect(lambda: self.switch_page(2))
        self.gaming_tab_button.clicked.connect(lambda: self.switch_page(3))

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

        # Nothing about Minecraft is shown here: the body's state belongs to
        # the Gaming tab, and the chat page stays the same whether or not a
        # world is open.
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

        # --- Compact live agent status strip (shown only while a turn runs) ---
        self.agent_status_bar = QWidget()
        self.agent_status_bar.setObjectName("agentStatusBar")
        self.agent_status_bar.hide()

        status_bar_layout = QHBoxLayout(self.agent_status_bar)
        status_bar_layout.setContentsMargins(10, 5, 8, 5)
        status_bar_layout.setSpacing(8)

        self.agent_status_dot = QLabel("\u25cf")
        self.agent_status_dot.setObjectName("agentStatusDot")

        self.agent_status_label = QLabel("Thinking...")
        self.agent_status_label.setObjectName("agentStatusLabel")

        self.agent_stop_button = QPushButton("Stop (Ctrl+Alt+Esc)")
        self.agent_stop_button.setObjectName("agentStopButton")
        self.agent_stop_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.agent_stop_button.clicked.connect(self.abort_current_turn)

        status_bar_layout.addWidget(self.agent_status_dot)
        status_bar_layout.addWidget(self.agent_status_label, 1)
        status_bar_layout.addWidget(self.agent_stop_button)

        chat_layout.addWidget(self.agent_status_bar)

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
            16,
            28,
            12,
        )

        # ---- Top bar on Model page: VRM Dev Tools toggle ----
        model_top_bar = QHBoxLayout()
        model_top_bar.setContentsMargins(0, 0, 0, 0)
        model_top_bar.setSpacing(6)
        model_top_bar.addStretch(1)

        self.vrm_dev_toggle_button = QPushButton("Dev Tools")
        self.vrm_dev_toggle_button.setObjectName("vrmDevToggleButton")
        self.vrm_dev_toggle_button.setCheckable(True)
        self.vrm_dev_toggle_button.setToolTip(
            "Open the VRM Animation & Expression Developer Tool."
        )
        self.vrm_dev_toggle_button.toggled.connect(self.toggle_vrm_dev_panel)
        model_top_bar.addWidget(self.vrm_dev_toggle_button)
        overlay_layout.addLayout(model_top_bar)

        # ---- Middle area: transparent spacer on left, Dev Panel on right ----
        model_mid_row = QHBoxLayout()
        model_mid_row.setContentsMargins(0, 0, 0, 0)
        model_mid_row.addStretch(1)

        self.vrm_dev_panel = VrmDevPanel(
            self.vrm_anim_config,
            on_play_animation=lambda fn, loop: self.play_viewer_animation(
                fn,
                loop=loop,
                return_to_idle=not loop,
                clear_emotion_on_idle=not loop,
                with_expression=True,
            ),
            on_return_to_idle=self.return_viewer_to_idle,
            on_pause_animation=self.pause_viewer_animation,
            on_resume_animation=self.resume_viewer_animation,
            on_stop_animation=self.stop_viewer_animation,
            on_set_emotion=lambda em, w: self.set_viewer_emotion(
                em, w, hold_ms=0
            ),
            on_set_expression=self.set_viewer_expression,
            on_reset_expressions=self.reset_viewer_expressions,
            on_request_expressions=self.query_viewer_expressions,
            on_close=lambda: self.vrm_dev_toggle_button.setChecked(False),
        )
        self.vrm_dev_panel.hide()
        model_mid_row.addWidget(self.vrm_dev_panel)

        overlay_layout.addLayout(
            model_mid_row,
            1,
        )

        self.model_webview.loadFinished.connect(
            self._on_model_webview_load_finished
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
        self.hud_input.textChanged.connect(
            self._on_hud_input_text_changed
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

        self.hud_voice_button.pressed.connect(
            self._on_voice_button_pressed
        )
        self.hud_voice_button.released.connect(
            self._on_voice_button_released
        )
        self.hud_voice_button.clicked.connect(
            self._on_voice_button_clicked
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
        
        self.memory_options_tab = MemoryWorkbenchWidget(
            store=self.memory_store,
            standalone=False,
            memory_enabled=bool(
                self.system_options.get("memory_enabled", True)
            ),
            system_options_path=self.system_options_file,
            on_memory_enabled_changed=self._on_memory_options_enabled_changed,
        )

        # ============================
        # SUB-TAB: MINI PANEL OPTIONS
        # Background tray mode, middle-right edge dock, mini bar
        # screenshot attachment, and Push-to-Talk configuration.
        # ============================
        self.mini_panel_options_tab = QWidget()
        mini_opts_layout = QVBoxLayout(self.mini_panel_options_tab)
        mini_opts_layout.setContentsMargins(12, 12, 12, 12)
        mini_opts_layout.setSpacing(8)

        self.minimize_to_tray_checkbox = QCheckBox(
            "Minimize to system tray and right-edge panel when closing window"
        )
        self.minimize_to_tray_checkbox.setChecked(
            bool(self.system_options.get("minimize_to_tray_on_close", True))
        )

        self.edge_hover_checkbox = QCheckBox(
            "Expand right-edge mini panel on mouse hover (click always toggles)"
        )
        self.edge_hover_checkbox.setChecked(
            bool(self.system_options.get("edge_dock_hover_expand", True))
        )

        self.mini_reply_strip_checkbox = QCheckBox(
            "Show compact reply bubble attached to the mini bar"
        )
        self.mini_reply_strip_checkbox.setChecked(
            bool(self.system_options.get("mini_show_reply_strip", True))
        )

        self.mini_clipboard_btn_checkbox = QCheckBox(
            "Show \"Attach Clipboard\" screenshot button on the mini bar"
        )
        self.mini_clipboard_btn_checkbox.setChecked(
            bool(
                self.system_options.get(
                    "mini_show_clipboard_shot_button",
                    False,
                )
            )
        )
        mini_clipboard_hint = QLabel(
            "Ctrl + V always pastes clipboard images in the mini bar. "
            "Ticking this adds a dedicated button to attach the current "
            "clipboard image."
        )
        mini_clipboard_hint.setObjectName("visionOptionHint")
        mini_clipboard_hint.setWordWrap(True)

        mini_hotkey_label = QLabel(
            "Mini mode global hotkey (pynput syntax, e.g. <ctrl>+<alt>+h; "
            "in-app shortcut: Ctrl+Shift+H)"
        )
        self.mini_hotkey_edit = QLineEdit()
        self.mini_hotkey_edit.setPlaceholderText("<ctrl>+<alt>+h")
        self.mini_hotkey_edit.setText(
            str(self.system_options.get("mini_panel_hotkey", "<ctrl>+<alt>+h"))
        )

        voice_mode_label = QLabel("Voice input mode (Main Window & Options)")
        self.voice_mode_combo = QComboBox()
        self.voice_mode_combo.addItem("Push-to-Talk (Hold)", "ptt")
        self.voice_mode_combo.addItem("Auto Voice Detection (VAD)", "vad")
        saved_voice_mode = str(
            self.system_options.get("voice_input_mode", "ptt")
        ).strip().lower()
        voice_mode_idx = self.voice_mode_combo.findData(saved_voice_mode)
        if voice_mode_idx < 0:
            voice_mode_idx = 0
        self.voice_mode_combo.setCurrentIndex(voice_mode_idx)
        self.system_options["voice_input_mode"] = (
            self.voice_mode_combo.currentData()
        )

        self.mini_ptt_hotkey_checkbox = QCheckBox(
            "Enable global Push-to-Talk hotkey (auto-opens mini Speak bar)"
        )
        self.mini_ptt_hotkey_checkbox.setChecked(
            bool(self.system_options.get("mini_ptt_hotkey_enabled", True))
        )

        mini_ptt_hotkey_label = QLabel(
            "Global Push-to-Talk hotkey (hold to record, release to send — "
            "e.g. f9, alt_r, <ctrl>+<alt>+v)"
        )
        self.mini_ptt_hotkey_edit = QLineEdit()
        self.mini_ptt_hotkey_edit.setPlaceholderText("f9")
        self.mini_ptt_hotkey_edit.setText(
            str(self.system_options.get("mini_ptt_hotkey", "f9"))
        )
        self.mini_ptt_hotkey_edit.setEnabled(
            self.mini_ptt_hotkey_checkbox.isChecked()
        )

        self.minimize_to_tray_checkbox.stateChanged.connect(
            self.on_mini_panel_option_changed
        )
        self.edge_hover_checkbox.stateChanged.connect(
            self.on_mini_panel_option_changed
        )
        self.mini_reply_strip_checkbox.stateChanged.connect(
            self.on_mini_panel_option_changed
        )
        self.mini_clipboard_btn_checkbox.stateChanged.connect(
            self.on_mini_panel_option_changed
        )
        self.mini_hotkey_edit.editingFinished.connect(
            self.on_mini_panel_option_changed
        )
        self.voice_mode_combo.currentIndexChanged.connect(
            self.on_voice_mode_changed
        )
        self.mini_ptt_hotkey_checkbox.stateChanged.connect(
            self.on_mini_panel_option_changed
        )
        self.mini_ptt_hotkey_edit.editingFinished.connect(
            self.on_mini_panel_option_changed
        )

        mini_opts_layout.addWidget(self.minimize_to_tray_checkbox)
        mini_opts_layout.addWidget(self.edge_hover_checkbox)
        mini_opts_layout.addWidget(self.mini_reply_strip_checkbox)
        mini_opts_layout.addWidget(self.mini_clipboard_btn_checkbox)
        mini_opts_layout.addWidget(mini_clipboard_hint)
        mini_opts_layout.addWidget(mini_hotkey_label)
        mini_opts_layout.addWidget(self.mini_hotkey_edit)
        mini_opts_layout.addWidget(voice_mode_label)
        mini_opts_layout.addWidget(self.voice_mode_combo)
        mini_opts_layout.addWidget(self.mini_ptt_hotkey_checkbox)
        mini_opts_layout.addWidget(mini_ptt_hotkey_label)
        mini_opts_layout.addWidget(self.mini_ptt_hotkey_edit)
        mini_opts_layout.addStretch()

        # ============================
        # SUB-TAB: LLAMA.CPP
        # Local managed llama-server launcher, model/--mmproj paths,
        # idle-unload / always-open policy, pre-warming, and live logs.
        # ============================
        self.llama_options_tab = LlamaOptionsTab(self.system_options)
        self.llama_options_tab.options_changed.connect(
            self.on_llama_options_changed
        )
        self.llama_options_tab.start_requested.connect(self.start_llm_now)
        self.llama_options_tab.unload_requested.connect(self.unload_llm_now)
        self.llama_options_tab.restart_requested.connect(self.restart_llm_now)

        # ============================
        # SUB-TAB: AGENT TOOLS
        # Per-tool session toggles for every tool in agent_tools/.
        # ============================
        self.agent_tools_tab = AgentToolsTab(
            self.system_options.get("agent_tools_enabled")
        )
        self.agent_tools_tab.tools_changed.connect(
            self.on_agent_tools_changed
        )

        self.options_tabs.addTab(self.system_options_tab, "System Options")
        self.options_tabs.addTab(self.agent_tools_tab, "Agent Tools")
        self.options_tabs.addTab(self.llama_options_tab, "llama.cpp")
        self.options_tabs.addTab(self.vision_options_tab, "Vision Options")
        self.options_tabs.addTab(self.mini_panel_options_tab, "Mini Panel Options")
        self.options_tabs.addTab(self.character_customization_tab, "Character Customization")
        self.options_tabs.addTab(self.memory_options_tab, "Memory Options")
        self.options_tabs.currentChanged.connect(self._on_options_tab_changed)
        
        options_layout.addWidget(self.options_tabs)
        self.pages.addWidget(self.options_page)

        # ====================================================
        # GAMING PAGE (page 3)
        # A game becomes a sub-tab here, so the Gaming tab can
        # hold more than Minecraft later without new top-level
        # buttons.
        # ====================================================
        self.gaming_page = QWidget()
        gaming_layout = QVBoxLayout(self.gaming_page)
        gaming_layout.setContentsMargins(10, 10, 10, 10)
        gaming_layout.setSpacing(8)

        self.gaming_tabs = QTabWidget()

        # --- Sub-panel: Minecraft ---
        self.minecraft_panel = QWidget()
        mc_layout = QVBoxLayout(self.minecraft_panel)
        mc_layout.setSpacing(8)

        self.minecraft_status_label = QLabel("Minecraft: off")
        self.minecraft_status_label.setObjectName("gamingStatus")
        self.minecraft_status_label.setWordWrap(True)
        mc_layout.addWidget(self.minecraft_status_label)

        self.minecraft_hud_label = QLabel("")
        self.minecraft_hud_label.setObjectName("gamingHud")
        self.minecraft_hud_label.setWordWrap(True)
        mc_layout.addWidget(self.minecraft_hud_label)

        launch_row = QHBoxLayout()
        launch_row.setSpacing(8)

        self.minecraft_launch_button = QPushButton("Launch Minecraft")
        self.minecraft_launch_button.clicked.connect(self.launch_minecraft)

        self.minecraft_close_button = QPushButton("Close Minecraft")
        self.minecraft_close_button.clicked.connect(self.close_minecraft)
        self.minecraft_close_button.setEnabled(False)

        launch_row.addWidget(self.minecraft_launch_button)
        launch_row.addWidget(self.minecraft_close_button)
        launch_row.addStretch(1)
        mc_layout.addLayout(launch_row)

        self.minecraft_enable_checkbox = QCheckBox("Enable the Minecraft bridge")
        self.minecraft_enable_checkbox.setChecked(
            bool(self.minecraft_options.get("minecraft_enabled", False))
        )
        self.minecraft_enable_checkbox.stateChanged.connect(self.on_minecraft_enabled_toggled)
        mc_layout.addWidget(self.minecraft_enable_checkbox)

        mc_fields = QGridLayout()
        mc_fields.setHorizontalSpacing(8)
        mc_fields.setVerticalSpacing(4)

        mc_fields.addWidget(QLabel("mindcraft folder"), 0, 0)
        self.mindcraft_dir_edit = QLineEdit(str(self.minecraft_options.get("mindcraft_dir", "")))
        self.mindcraft_dir_edit.setPlaceholderText("/path/to/mindcraft")
        mc_fields.addWidget(self.mindcraft_dir_edit, 0, 1)
        self.mindcraft_dir_browse_button = QPushButton("Browse...")
        self.mindcraft_dir_browse_button.clicked.connect(self.browse_mindcraft_dir)
        mc_fields.addWidget(self.mindcraft_dir_browse_button, 0, 2)

        mc_fields.addWidget(QLabel("Minecraft server"), 1, 0)
        self.minecraft_host_edit = QLineEdit(str(self.minecraft_options.get("minecraft_host", "127.0.0.1")))
        mc_fields.addWidget(self.minecraft_host_edit, 1, 1)
        self.minecraft_port_spin = QSpinBox()
        self.minecraft_port_spin.setMinimum(1)
        self.minecraft_port_spin.setMaximum(65535)
        self.minecraft_port_spin.setValue(int(self.minecraft_options.get("minecraft_port", 55916)))
        self.minecraft_port_spin.setToolTip("the port your world is open to LAN on")
        mc_fields.addWidget(self.minecraft_port_spin, 1, 2)

        mc_fields.addWidget(QLabel("mindserver port"), 2, 0)
        self.mindserver_port_spin = QSpinBox()
        self.mindserver_port_spin.setMinimum(1)
        self.mindserver_port_spin.setMaximum(65535)
        self.mindserver_port_spin.setValue(int(self.minecraft_options.get("mindserver_port", 8081)))
        mc_fields.addWidget(self.mindserver_port_spin, 2, 1)

        mc_fields.addWidget(QLabel("bot name / your in-game name"), 3, 0)
        self.bot_name_edit = QLineEdit(str(self.minecraft_options.get("bot_name", "Historia")))
        self.bot_name_edit.setPlaceholderText("Historia")
        mc_fields.addWidget(self.bot_name_edit, 3, 1)
        self.player_name_edit = QLineEdit(str(self.minecraft_options.get("player_name", "")))
        self.player_name_edit.setPlaceholderText("learned from the game if empty")
        mc_fields.addWidget(self.player_name_edit, 3, 2)

        mc_fields.addWidget(QLabel("result wait"), 4, 0)
        self.result_timeout_spin = QSpinBox()
        self.result_timeout_spin.setMinimum(2)
        self.result_timeout_spin.setMaximum(600)
        self.result_timeout_spin.setValue(int(self.minecraft_options.get("result_timeout_seconds", 25)))
        self.result_timeout_spin.setSuffix(" s")
        mc_fields.addWidget(self.result_timeout_spin, 4, 1)

        mc_fields.addWidget(QLabel("skin file"), 5, 0)
        self.minecraft_skin_edit = QLineEdit(
            str(self.minecraft_options.get("minecraft_skin_file", ""))
        )
        self.minecraft_skin_edit.setPlaceholderText("gaming/minecraft/Historiaskin.png")
        self.minecraft_skin_edit.setToolTip(
            "The PNG the body asks the game to wear (64x64 or 64x32). The mod opens\n"
            "this path on the machine that hosts the world: no link, no hosting."
        )
        mc_fields.addWidget(self.minecraft_skin_edit, 5, 1)
        self.minecraft_skin_browse_button = QPushButton("Skin file...")
        self.minecraft_skin_browse_button.clicked.connect(self.browse_minecraft_skin_file)
        mc_fields.addWidget(self.minecraft_skin_browse_button, 5, 2)

        mc_fields.addWidget(QLabel("skin link instead of a file"), 6, 0)
        self.minecraft_skin_url_edit = QLineEdit(
            str(self.minecraft_options.get("minecraft_skin_url", ""))
        )
        self.minecraft_skin_url_edit.setPlaceholderText("https://…/Historiaskin.png")
        self.minecraft_skin_url_edit.setToolTip(
            "Wins over the local file, but the link is opened by api.mineskin.org,\n"
            "not by Minecraft — a localhost or LAN address can never work."
        )
        mc_fields.addWidget(self.minecraft_skin_url_edit, 6, 1)

        mc_fields.addWidget(QLabel("skin model"), 7, 0)
        self.minecraft_skin_model_combo = QComboBox()
        self.minecraft_skin_model_combo.addItems(list(SKIN_MODELS))
        self.minecraft_skin_model_combo.setCurrentIndex(
            list(SKIN_MODELS).index(
                normalize_model(self.minecraft_options.get("minecraft_skin_model"))
            )
        )
        self.minecraft_skin_model_combo.setToolTip(
            "Fabric Tailor's body model: classic or slim.\n"
            "Anything else makes the /skin command fail to parse."
        )
        self.minecraft_skin_model_combo.currentTextChanged.connect(self.on_minecraft_option_toggled)
        mc_fields.addWidget(self.minecraft_skin_model_combo, 7, 1)

        mc_layout.addLayout(mc_fields)

        self.minecraft_status_label.setText(self.minecraft.summary())
        self.minecraft_hud_label.setText("\n".join(self.minecraft.hud_lines()))

        # What the body looks like in the world: the file Historia is publishing
        # and the link the game was told to download it from. Kept out of the
        # chat page on purpose, same as the rest of the Gaming panel.
        skin_row = QHBoxLayout()
        skin_row.setSpacing(8)

        self.minecraft_skin_preview = QLabel("")
        self.minecraft_skin_preview.setObjectName("skinPreview")
        self.minecraft_skin_preview.setFixedSize(72, 72)
        self.minecraft_skin_preview.setAlignment(Qt.AlignCenter)

        self.minecraft_skin_label = QLabel("")
        self.minecraft_skin_label.setObjectName("gamingHud")
        self.minecraft_skin_label.setWordWrap(True)

        skin_row.addWidget(self.minecraft_skin_preview)
        skin_row.addWidget(self.minecraft_skin_label, 1)
        mc_layout.addLayout(skin_row)

        self._update_skin_widgets()

        self.skin_stage_checkbox = QCheckBox("Copy it where the game can read it")
        self.skin_stage_checkbox.setChecked(
            bool(self.minecraft_options.get("minecraft_skin_stage_file", True))
        )
        self.skin_stage_checkbox.setToolTip(
            "A launcher installed as a sandbox (PrismLauncher from Flathub)\n"
            "cannot see most of your home folder: the game reads a path\n"
            "there as *no file at all*, which is exactly what\n"
            "    [FabricTailor] An error occurred: <path>\n"
            "    (No such file or directory)\n"
            "means. On, a copy of the skin is placed in that launcher's own\n"
            "data folder, which both sides read under the same path. Off, the\n"
            "path goes to the game exactly as typed - right when the file already\n"
            "sits where the game can read it, or on an unsandboxed launcher."
        )
        self.skin_stage_checkbox.stateChanged.connect(self.on_minecraft_option_toggled)
        mc_layout.addWidget(self.skin_stage_checkbox)

        self.speak_events_checkbox = QCheckBox("Speak what happens in the game")
        self.speak_events_checkbox.setChecked(
            bool(self.minecraft_options.get("speak_events", True))
        )
        self.speak_events_checkbox.stateChanged.connect(self.on_minecraft_option_toggled)
        mc_layout.addWidget(self.speak_events_checkbox)

        self.echo_results_checkbox = QCheckBox("Show command results in the chat")
        self.echo_results_checkbox.setToolTip(
            "Inventory dumps, NEARBY_BLOCKS lists and \"Action output: ...\" lines\n"
            "belong to the Gaming tab log, not to the conversation. Ticked, they\n"
            "are also displayed in the chat panel; either way they are never\n"
            "added to the history the model reads, because it already receives\n"
            "each result as the tool's own answer."
        )
        self.echo_results_checkbox.setChecked(
            bool(self.minecraft_options.get("echo_results_in_chat", False))
        )
        self.echo_results_checkbox.stateChanged.connect(self.on_minecraft_option_toggled)
        mc_layout.addWidget(self.echo_results_checkbox)

        self.quiet_game_chat_checkbox = QCheckBox(
            "Keep result noise out of the game chat"
        )
        self.quiet_game_chat_checkbox.setToolTip(
            "On (default): the HistoriaCraft plugin keeps mindcraft's own\n"
            "command results out of Minecraft's chat and hands them to Historia\n"
            "as events, so other players on that server do not see her inventory\n"
            "dumps and the world stays readable.\n"
            "Off: the results are printed in the game the way mindcraft does it\n"
            "by itself. Needs a relaunch to take effect."
        )
        self.quiet_game_chat_checkbox.setChecked(
            bool(self.minecraft_options.get("quiet_game_chat", True))
        )
        self.quiet_game_chat_checkbox.stateChanged.connect(self.on_minecraft_option_toggled)
        mc_layout.addWidget(self.quiet_game_chat_checkbox)

        self.raw_output_checkbox = QCheckBox("Show mindcraft console output")
        self.raw_output_checkbox.setChecked(
            bool(self.minecraft_options.get("show_raw_output", False))
        )
        self.raw_output_checkbox.stateChanged.connect(self.on_minecraft_option_toggled)
        mc_layout.addWidget(self.raw_output_checkbox)

        self.persona_notice_checkbox = QCheckBox("Tell Historia she is playing Minecraft")
        self.persona_notice_checkbox.setChecked(
            bool(self.minecraft_options.get("persona_notice", False))
        )
        self.persona_notice_checkbox.setToolTip(
            "Adds the 'you are embodied right now' block to the prompt. Off until\n"
            "the Minecraft behaviour work is done."
        )
        self.persona_notice_checkbox.stateChanged.connect(self.on_minecraft_option_toggled)
        mc_layout.addWidget(self.persona_notice_checkbox)

        self.minecraft_skin_checkbox = QCheckBox("Wear Historia's skin in the game")
        self.minecraft_skin_checkbox.setChecked(
            bool(self.minecraft_options.get("minecraft_skin_enabled", True))
        )
        self.minecraft_skin_checkbox.setToolTip(
            "The body only asks the game to change its appearance: it says a Fabric\n"
            "Tailor sentence, and the picture shows up on a client that runs that\n"
            "mod plus Fabric API in the instance that hosts the world\n"
            "(modrinth.com/mod/fabrictailor). Changing the skin needs a relaunch."
        )
        self.minecraft_skin_checkbox.stateChanged.connect(self.on_minecraft_option_toggled)
        mc_layout.addWidget(self.minecraft_skin_checkbox)

        self.minecraft_log_view = QTextEdit()
        self.minecraft_log_view.setReadOnly(True)
        self.minecraft_log_view.setObjectName("minecraftLog")
        mc_layout.addWidget(self.minecraft_log_view, 1)

        self.gaming_tabs.addTab(self.minecraft_panel, "Minecraft")
        gaming_layout.addWidget(self.gaming_tabs)

        self.pages.addWidget(self.gaming_page)

        top_bar = QHBoxLayout()

        top_bar.setSpacing(
            4
        )

        top_bar.addWidget(self.chat_tab_button)
        top_bar.addWidget(self.model_tab_button)
        top_bar.addWidget(self.options_tab_button)
        top_bar.addWidget(self.gaming_tab_button)
        top_bar.addStretch(1)

        top_bar.addWidget(
            self.instructions_button
        )

        top_bar.addWidget(
            self.memory_toggle
        )

        top_bar.addWidget(
            self.unload_llm_button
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

            /* GAMING PAGE */
            QLabel#gamingStatus {
                color: #B8FFF5;
                font-size: 15px;
                font-weight: 600;
            }
            QLabel#gamingHud {
                color: #9aa2b1;
                font-size: 12px;
            }
            QLabel#skinPreview {
                background: #0d0f14;
                border: 1px solid #2a2f3a;
                border-radius: 6px;
            }
            QTextEdit#minecraftLog {
                background: #0d0f14;
                border: 1px solid #2a2f3a;
                border-radius: 10px;
                padding: 8px;
            }

            /* OPTIONS & GAMING SUB-TABS (explicitly styled so Windows
               windowsvista does not paint white tab bars/borders) */
            QTabWidget::pane {
                background: #12141b;
                border: 1px solid #2b303b;
                border-radius: 10px;
                top: -1px;
            }
            QTabBar::tab {
                background: #17191f;
                color: #858b99;
                border: 1px solid #2b303b;
                border-bottom: none;
                border-top-left-radius: 8px;
                border-top-right-radius: 8px;
                padding: 8px 16px;
                margin-right: 4px;
                font-size: 13px;
                font-weight: 600;
            }
            QTabBar::tab:selected {
                background: #1f232d;
                color: #b8fff5;
                border-color: #3e4554;
            }
            QTabBar::tab:hover:!selected {
                color: #ffffff;
                background: #1c1f28;
            }

            /* OPTIONS INPUTS & CHECKBOXES */
            QLineEdit, QSpinBox {
                background: #17191f;
                color: #eeeeee;
                border: 1px solid #30343d;
                border-radius: 8px;
                padding: 6px 10px;
                font-size: 13px;
            }
            QLineEdit:focus, QSpinBox:focus {
                border: 1px solid #b8fff5;
            }
            QLineEdit:disabled, QSpinBox:disabled {
                color: #777d88;
                background: #15171c;
            }
            QCheckBox {
                background: transparent;
                color: #eeeeee;
                spacing: 8px;
            }
            QCheckBox::indicator {
                width: 16px;
                height: 16px;
                border-radius: 4px;
                border: 1px solid #3e4554;
                background: #17191f;
            }
            QCheckBox::indicator:hover {
                border-color: #b8fff5;
            }
            QCheckBox::indicator:checked {
                background: #7ce6d7;
                border: 1px solid #b8fff5;
            }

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

            /* VRM DEVELOPER TOOL PANEL */
            QPushButton#vrmDevToggleButton {
                background: rgba(24, 27, 35, 210);
                color: #cfd5e0;
                border: 1px solid #383d49;
                border-radius: 8px;
                padding: 5px 12px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton#vrmDevToggleButton:hover {
                background: rgba(38, 43, 56, 230);
                border-color: #6b7285;
            }
            QPushButton#vrmDevToggleButton:checked {
                background: rgba(36, 48, 56, 235);
                border: 1px solid #b8fff5;
                color: #eafffc;
            }
            QFrame#vrmDevPanel {
                background: rgba(22, 24, 31, 228);
                border: 1px solid #383d49;
                border-radius: 12px;
            }
            QLabel#vrmDevTitle {
                background: transparent;
                font-size: 14px;
                font-weight: 700;
                color: #ffffff;
            }
            QLabel#vrmDevSection {
                background: transparent;
                font-size: 12px;
                font-weight: 700;
                color: #b8fff5;
                padding-top: 2px;
            }
            QLabel#vrmDevStatus {
                background: rgba(15, 17, 22, 180);
                border: 1px solid #2b303c;
                border-radius: 6px;
                padding: 5px 8px;
                font-size: 11px;
                color: #cfd5e0;
            }
            QLabel#vrmDevHint {
                background: transparent;
                font-size: 11px;
                color: #9ba3b4;
            }
            QScrollArea#vrmDevScroll, QWidget#vrmDevBody {
                background: transparent;
            }
            QCheckBox#vrmDevCheckbox {
                background: transparent;
                color: #e2e6ef;
                font-size: 12px;
                spacing: 6px;
            }
            QPushButton#vrmDevSmallBtn {
                background: #232733;
                color: #dce1ec;
                border: 1px solid #383d49;
                border-radius: 6px;
                padding: 4px 8px;
                font-size: 11px;
            }
            QPushButton#vrmDevSmallBtn:hover {
                background: #2f3545;
                border-color: #5b6478;
            }
            QPushButton#vrmDevPlayBtn {
                background: #253340;
                color: #d8f8ff;
                border: 1px solid #3c5d72;
                border-radius: 6px;
                padding: 3px 8px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton#vrmDevPlayBtn:hover {
                background: #2e4354;
                border-color: #7ccce4;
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

            /* LIVE AGENT TOOL STATUS BAR */
            QWidget#agentStatusBar {
                background: #171c24;
                border: 1px solid #2c434a;
                border-radius: 8px;
            }
            QLabel#agentStatusDot {
                background: transparent;
                color: #7df5e6;
                font-size: 11px;
            }
            QLabel#agentStatusLabel {
                background: transparent;
                color: #cfe9e6;
                font-size: 12px;
            }
            QPushButton#agentStopButton {
                background: #3a1f26;
                color: #ffd6dc;
                border: 1px solid #7c3b48;
                border-radius: 6px;
                padding: 3px 10px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton#agentStopButton:hover {
                background: #522631;
                border-color: #ff8d9e;
                color: #ffffff;
            }

            /* VISION OPTIONS TAB HINTS */
            QLabel#visionOptionHint {
                background: transparent;
                color: #858b99;
                font-size: 11px;
            }

            /* TOP-BAR UNLOAD LLM BUTTON */
            QPushButton#unloadLlmButton {
                background: #1b1e26;
                color: #cfd5e0;
                border: 1px solid #383d49;
                border-radius: 9px;
                padding: 7px 12px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton#unloadLlmButton[llmState="running"] {
                background: #2c1f25;
                color: #ffd6dc;
                border: 1px solid #6b3b44;
            }
            QPushButton#unloadLlmButton[llmState="running"]:hover {
                background: #46262f;
                border-color: #ff8d9e;
                color: #ffffff;
            }
            QPushButton#unloadLlmButton[llmState="starting"] {
                background: #2f2a1c;
                color: #ffd580;
                border: 1px solid #756235;
            }
            QPushButton#unloadLlmButton[llmState="error"] {
                background: #331c20;
                color: #ff9a9a;
                border: 1px solid #8a3c48;
            }
            QPushButton#unloadLlmButton:disabled {
                color: #777d88;
                background: #17191e;
                border-color: #2b303a;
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

        # Reflects the real state before the first paint: the Launch button
        # is only available while the bridge is enabled in the options.
        self._sync_minecraft_widgets()

        self.setWindowIcon(create_historia_tray_icon(self.project_root))

        # Mini panel, right-edge sliding dock, system tray, and global hotkeys.
        self.mini_panel = MiniPanelController(self)
        self.mini_panel.apply_options(self.system_options)

        # Resume persisted reminders and route tray-icon fallback notifications.
        self._reminder_bridge = _ReminderQtBridge(self)
        self._reminder_bridge.reminder_fired.connect(self._on_reminder_fired)
        reminder_scheduler.add_listener(self._reminder_bridge.reminder_fired.emit)
        reminder_scheduler.start()

        # Sync client/memory URLs, top-bar/mini-panel Unload buttons, and
        # optionally auto-start managed llama-server if policy is Always Open.
        self.apply_llama_server_options(initial=True)

        # In-app shortcut to hide into tray / Mini Mode.
        self._mini_mode_shortcut = QShortcut(
            QKeySequence("Ctrl+Shift+H"),
            self,
        )
        self._mini_mode_shortcut.activated.connect(self.enter_mini_mode)

        self._sync_voice_button_labels()
        self.switch_page(0)

    # ========================================================
    # MINECRAFT (mindcraft-ce bridge)
    # ========================================================

    # --- options -------------------------------------------------

    def _update_minecraft_options_from_widgets(self) -> None:
        self.minecraft_options["mindcraft_dir"] = self.mindcraft_dir_edit.text().strip()
        self.minecraft_options["minecraft_host"] = (
            self.minecraft_host_edit.text().strip() or "127.0.0.1"
        )
        self.minecraft_options["minecraft_port"] = self.minecraft_port_spin.value()
        self.minecraft_options["mindserver_port"] = self.mindserver_port_spin.value()
        self.minecraft_options["bot_name"] = (
            self.bot_name_edit.text().strip().replace(" ", "") or "Historia"
        )
        self.minecraft_options["player_name"] = self.player_name_edit.text().strip()
        self.minecraft_options["result_timeout_seconds"] = self.result_timeout_spin.value()
        self.minecraft_options["minecraft_enabled"] = (
            self.minecraft_enable_checkbox.isChecked()
        )
        self.minecraft_options["speak_events"] = (
            self.speak_events_checkbox.isChecked()
        )
        self.minecraft_options["echo_results_in_chat"] = (
            self.echo_results_checkbox.isChecked()
        )
        self.minecraft_options["quiet_game_chat"] = (
            self.quiet_game_chat_checkbox.isChecked()
        )
        self.minecraft_options["show_raw_output"] = (
            self.raw_output_checkbox.isChecked()
        )
        self.minecraft_options["persona_notice"] = (
            self.persona_notice_checkbox.isChecked()
        )

        # The skin settings are read again at the next launch: the game only
        # downloads the picture while the body joins, so a new skin needs a
        # relaunch rather than a restart of nothing.
        self.minecraft_options["minecraft_skin_enabled"] = (
            self.minecraft_skin_checkbox.isChecked()
        )
        self.minecraft_options["minecraft_skin_file"] = (
            self.minecraft_skin_edit.text().strip()
        )
        self.minecraft_options["minecraft_skin_url"] = (
            self.minecraft_skin_url_edit.text().strip()
        )
        self.minecraft_options["minecraft_skin_stage_file"] = (
            self.skin_stage_checkbox.isChecked()
        )
        self.minecraft_options["minecraft_skin_model"] = normalize_model(
            self.minecraft_skin_model_combo.currentText()
        )

        self.save_minecraft_options_to_file()
        self.minecraft.set_options(self.minecraft_options)

    def save_minecraft_options_to_file(self) -> None:
        save_minecraft_options(
            self.minecraft_options,
            self.minecraft_options_file,
        )

    def on_minecraft_enabled_toggled(self, state: int) -> None:
        self._update_minecraft_options_from_widgets()
        self._apply_minecraft_tools()
        self._sync_minecraft_widgets()

    def on_minecraft_option_toggled(self, state: int) -> None:
        self._update_minecraft_options_from_widgets()
        self._apply_minecraft_tools()
        self._sync_minecraft_widgets()

    def browse_minecraft_skin_file(self) -> None:
        start = (
            str(self.minecraft_options.get("minecraft_skin_file", ""))
            or str(Path.home())
        )

        path, _filter = QFileDialog.getOpenFileName(
            self,
            "Historia's Minecraft skin",
            start,
            "Minecraft skin (*.png);;All files (*)",
        )
        if not path:
            return

        self.minecraft_skin_edit.setText(path)
        self._update_minecraft_options_from_widgets()
        self._sync_minecraft_widgets()
        self._append_minecraft_log(
            "Skin will be re-published on the next Launch.", "#858b99"
        )

    def browse_mindcraft_dir(self) -> None:
        start = str(self.minecraft_options.get("mindcraft_dir", "")) or str(Path.home())

        folder = QFileDialog.getExistingDirectory(
            self,
            "mindcraft folder",
            start,
        )
        if not folder:
            return

        self.mindcraft_dir_edit.setText(folder)
        self._update_minecraft_options_from_widgets()
        self._sync_minecraft_widgets()

    # --- what the model is allowed to do -------------------

    def _apply_minecraft_tools(self) -> None:
        """Advertise the Minecraft tools only while the body is in the world.

        ``is_in_world`` (state ONLINE) rather than ``is_active``: while
        mindcraft is still LAUNCHING there is no body yet, and telling her
        there is one makes her first command fail, which is a loop starter.
        The command reference is read from mindcraft's own command definitions,
        so the model is never shown a command the game would reject.
        """
        if not self.minecraft.is_in_world():
            self.agent.set_extra_tools(None, None, "")
            return

        catalog = self.minecraft.bridge.catalog
        if not catalog.specs:
            catalog.load_from_mindcraft(
                Path(str(self.minecraft_options.get("mindcraft_dir", "")))
            )

        guideline = minecraft_prompt.command_rules(
            catalog,
            str(self.minecraft_options.get("bot_name", "Historia")),
            str(self.minecraft_options.get("player_name", "")),
        )

        self.agent.set_extra_tools(
            minecraft_tools.get_tool_schemas(),
            lambda name, args: self._dispatch_minecraft_tool(name, args),
            guideline,
        )

    def _dispatch_minecraft_tool(self, name: str, args: dict) -> str:
        """Run one Minecraft tool through the session.

        There is no say tool: her reply is mirrored into the world once,
        by _mirror_reply_in_game, so a tool that said the same sentence
        again could only ever duplicate it.
        """
        return minecraft_tools.dispatch(self.minecraft, name, args)

    # --- launch / close -------------------------------------

    def launch_minecraft(self) -> None:
        if not bool(self.minecraft_options.get("minecraft_enabled", False)):
            QMessageBox.information(
                self,
                "Minecraft",
                "Tick \"Enable the Minecraft bridge\" first, then press Launch.",
            )
            return

        if self.minecraft.bridge.is_running() or self.minecraft.runtime.state == "launching":
            self._append_minecraft_log("Minecraft is already running.", "#f2c37c")
            return

        self._append_minecraft_log(
            "Checking the world, the tooling and the ports before starting…"
        )
        self._sync_minecraft_widgets()
        self.minecraft.launch()

    def close_minecraft(self) -> None:
        if not self.minecraft.bridge.is_running():
            self._append_minecraft_log("Nothing to close.", "#858b99")
            self._sync_minecraft_widgets()
            return

        self._append_minecraft_log("Closing Minecraft…")
        self.agent.set_extra_tools(None, None, "")
        self.minecraft.close()

    def handle_launch_report(self, ok, errors, warnings) -> None:
        for warning in list(warnings or []):
            self._append_minecraft_log(f"note: {warning}", "#f2c37c")

        if bool(ok):
            self._append_minecraft_log(
                "mindcraft is up; Historia's body is on its way in."
            )
            self._apply_minecraft_tools()
        else:
            problems = list(errors or [])
            for error in problems:
                self._append_minecraft_log(f"{error}", "#ff8d8d")
            if problems:
                QMessageBox.warning(
                    self,
                    "Minecraft could not start",
                    "\n".join(problems),
                )

        self._sync_minecraft_widgets()

    def handle_game_closed(self, message: str) -> None:
        if message:
            self._append_minecraft_log(f"closing problem: {message}", "#ff8d8d")
        else:
            self._append_minecraft_log("Minecraft closed.", "#858b99")
        self._sync_minecraft_widgets()

    def handle_game_state(self, state: str, note: str) -> None:
        if state == "online":
            self._append_minecraft_log(f"In the world ({note})", "#B8FFF5")
            self._apply_minecraft_tools()
        elif state == "error":
            self._append_minecraft_log(f"Minecraft error: {note}", "#ff8d8d")
            self._apply_minecraft_tools()
        elif state in ("offline", "off"):
            self._apply_minecraft_tools()

        self._sync_minecraft_widgets()

    def handle_game_status(self, snapshot: dict) -> None:
        if getattr(self, "minecraft_hud_label", None) is not None:
            self.minecraft_hud_label.setText(
                "\n".join(self.minecraft.hud_lines())
            )

    # --- what the game says ---------------------------------

    def handle_player_game_message(self, username: str, text: str) -> None:
        """A line typed inside Minecraft.

        It goes into the conversation as a user turn, because it is the
        user talking to Historia — just from a different window.
        """
        clean = str(text or "").strip()
        if not clean:
            return

        if self._is_repeated_from_game(clean):
            return

        line = f"{username}: {clean}" if username else clean

        self._append_minecraft_log(f"You (in game): {line}")
        self.append_user_message(line)
        self.messages.append(ChatMessage("user", line))

        # The first in-game name seen is usually the player: remember it so
        # commands like !followPlayer can be written without guessing.
        if (
            username
            and not str(self.minecraft_options.get("player_name", ""))
            and username != str(self.minecraft_options.get("bot_name", "Historia"))
        ):
            self.player_name_edit.setText(username)
            self._update_minecraft_options_from_widgets()
            self._apply_minecraft_tools()
            self._append_minecraft_log(
                f"Noted your in-game name as {username}.", "#B8FFF5"
            )

        # And now answer it: the line is a message, not a log entry.
        self._queue_game_turn()

    # ========================================================
    # Turning a game line into a request
    # ========================================================

    def _queue_game_turn(self) -> None:
        """Start the reply that a line typed inside Minecraft deserves.

        Deferral follows the screenshot rule: while Historia is answering,
        the request is remembered instead of cutting her off, and only the
        newest one is kept. Nothing is lost, because every game line has
        already been appended to ``self.messages``, so the older ones ride
        along with the next request as history.
        """
        if self.worker is not None and self.worker.isRunning():
            self._pending_game_turn = True
            return

        if self.input_box.toPlainText().strip():
            # The user is writing something themselves: their own Send
            # click will carry this game line as history. Stealing the
            # input mid-sentence would be rude.
            self._pending_game_turn = True
            return

        self._send_game_turn()

    def _send_game_turn(self) -> None:
        """Ask Historia about the game line that was just appended.

        The user turn is already in the history, so this only opens her
        mouth: same banner, same buttons, same worker as ``send_message``,
        except that the input box is left alone (it is empty by then
        anyway) and nothing is cleared from it.
        """
        self.tts.stop()
        self.stop_viewer_speech()

        if self._vrm_thinking_active:
            self._vrm_thinking_active = False
            self.return_viewer_to_idle()
        self._turn_tag_filter = None
        self._vrm_last_activity = time.monotonic()
        self._pcm_chunks.clear()
        self._audio_sent_to_browser = False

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

        self._start_chat_worker(self._build_request_history())

    def _flush_pending_game_turn(self) -> None:
        if not self._pending_game_turn:
            return

        self._pending_game_turn = False
        # Re-enters the deferral test, so a pending line waits again
        # instead of being dropped when something else just started.
        self._queue_game_turn()

    def handle_game_message(self, kind: str, text: str) -> None:
        """kind: 'Historia' = her own words inside the game,
        'world' = what the world answers to the body."""
        clean = str(text or "").strip()
        if not clean:
            return

        if kind == "Historia":
            # Her reply is already spoken and shown; only the game copy
            # needs logging.
            self._append_minecraft_log(f"Historia (in game): {clean}", "#B8FFF5")
            return

        self._append_minecraft_log(f"World: {clean}")

        # Display only. A world line is never pushed into self.messages:
        # the model reads the world through tool results and the HUD, and
        # one system message per game line is what filled the chat before.
        if bool(self.minecraft_options.get("echo_results_in_chat", False)):
            self.append_system_message(f"(in the game) {clean}")

        self._react_game_expression("world", clean)

        if bool(self.minecraft_options.get("speak_events", True)):
            self._speak_game_line(clean)

    def handle_game_result(self, kind: str, text: str) -> None:
        """mindcraft's own report after a command: STATS, INVENTORY,
        CRAFTABLE_ITEMS, \"Action output: ...\".

        Kept out of the chat panel and out of the conversation by default:
        Historia already read it as the tool's return value, so showing it
        again is noise twice over. The Gaming tab log still carries it, and
        the chat checkbox can display it without ever feeding it back.
        """
        clean = " ".join(str(text or "").split())
        if not clean:
            return

        self._append_minecraft_log(f"Result: {clean[:400]}", "#6d7480")

        if bool(self.minecraft_options.get("echo_results_in_chat", False)):
            self.append_system_message(f"(in the game) {clean[:400]}")

    def handle_game_problem(self, text: str) -> None:
        """A failure, a kick, an ejection: the chat page says this one.

        Silence about a real problem is worse than one extra line, which is
        why routine news (skin notes, the body joining) stays in the Gaming
        tab while trouble is allowed onto the chat.
        """
        self._append_minecraft_log(text, "#ff8d8d")
        self.append_system_message(f"Minecraft: {text}")

    def handle_game_notice(self, text: str) -> None:
        self._append_minecraft_log(text, "#f2c37c")

    def handle_game_console(self, stream: str, line: str) -> None:
        if not bool(self.minecraft_options.get("show_raw_output", False)):
            return
        self._append_minecraft_log(
            f"[{stream}] {line}",
            "#6d7480",
        )

    # --- display, voice, face --------------------------------

    def _append_minecraft_log(self, text: str, color: str = "") -> None:
        if getattr(self, "minecraft_log_view", None) is None:
            return

        safe = self._escape_game_text(text)
        if color:
            safe = f'<span style="color:{color};">{safe}</span>'

        self.minecraft_log_view.append(safe)

        # The log is kept small and pinned to the newest line.
        if self.minecraft_log_view.document().blockCount() > 400:
            cursor = self.minecraft_log_view.textCursor()
            cursor.movePosition(QTextCursor.StartOfDocument)
            cursor.movePosition(
                QTextCursor.Down,
                QTextCursor.KeepAnchor,
                250,
            )
            self.minecraft_log_view.setFocus(cursor)
            cursor.deleteSelection()

        cursor = self.minecraft_log_view.textCursor()
        cursor.movePosition(QTextCursor.End)
        self.minecraft_log_view.setTextCursor(cursor)

    def _sync_minecraft_widgets(self) -> None:
        if getattr(self, "minecraft_launch_button", None) is None:
            return

        running = self.minecraft.bridge.is_running()
        state = self.minecraft.runtime.state
        launching = state == "launching"
        enabled = bool(self.minecraft_options.get("minecraft_enabled", False))

        self.minecraft_launch_button.setEnabled(enabled and not running and not launching)
        self.minecraft_close_button.setEnabled(running or launching)

        self.minecraft_status_label.setText(self.minecraft.summary())
        self.minecraft_hud_label.setText("\n".join(self.minecraft.hud_lines()))
        self._update_skin_widgets()

    def _update_skin_widgets(self) -> None:
        """Show the body's face in the Gaming panel.

        The thumbnail is the file Historia publishes; the line next to it is
        what the game was actually told, which only exists once a body joined
        and asked for it. Neither of them belongs to the chat page.
        """
        if getattr(self, "minecraft_skin_label", None) is None:
            return

        self.minecraft_skin_label.setText(self.minecraft.skin_line())

        skin_file = str(self.minecraft_options.get("minecraft_skin_file", "")).strip()
        pixmap = QPixmap(skin_file) if skin_file else QPixmap()

        if pixmap.isNull():
            self.minecraft_skin_preview.setPixmap(QPixmap())
            self.minecraft_skin_preview.setText("no skin file")
        else:
            self.minecraft_skin_preview.setPixmap(
                pixmap.scaled(64, 64, Qt.KeepAspectRatio)
            )

    def _speak_game_line(self, text: str) -> None:
        """Read a game line out loud, unless Historia is busy answering."""
        if not bool(self.system_options.get("tts_enabled", True)):
            return
        if self.worker is not None:
            return

        self.tts.feed_text(text)
        self.tts.finish_response()

    def _react_game_expression(self, kind: str, text: str) -> None:
        """A face reaction to what the game just reported.

        Expression names come from the VRM file; unknown names are ignored
        by the renderer, so this stays safe if Historia's model uses a
        different set (see the note in gaming/minecraft/README.md).
        """
        lowered = str(text or "").lower()

        if kind != "world":
            return

        if any(word in lowered for word in ("could not", "not found", "error", "no ")):
            name, weight = "surprise", 0.6
        elif any(word in lowered for word in ("attack", "hurt", "kill", "died")):
            name, weight = "angry", 0.7
        elif any(word in lowered for word in ("success", "arrived", "crafted", "collected", "placed")):
            name, weight = "happy", 0.7
        elif any(word in lowered for word in ("hunger", "starving")):
            name, weight = "sad", 0.6
        else:
            return

        self._run_viewer_javascript(
            "window.HistoriaVRM?.setExpression('" + name + "', " + str(weight) + ");"
        )

    # --- what the game hears of her reply ------------------

    def _remember_game_said(self, text: str) -> None:
        """Remember a sentence that was put into the game chat.

        The dedupe window is what stops the same words from being sent
        twice in one turn; it is per sentence and short on purpose, so
        Historia repeating herself a minute later is still her own doing.
        """
        clean = " ".join(str(text or "").split()).lower()
        if not clean:
            return

        self._minecraft_game_said.append((clean, time.monotonic()))
        if len(self._minecraft_game_said) > 40:
            self._minecraft_game_said = self._minecraft_game_said[-40:]

    def _already_said_in_game(self, text: str) -> bool:
        clean = " ".join(str(text or "").split()).lower()
        if not clean:
            return False

        cutoff = time.monotonic() - 12.0
        for seen, when in self._minecraft_game_said:
            if when < cutoff:
                continue
            if seen == clean or clean in seen or seen in clean:
                return True
        return False

    def _mirror_reply_in_game(self, reply: str) -> None:
        """Say Historia's chat reply inside Minecraft as well.

        Her ordinary reply used to exist only on the chat panel: the body
        stayed silent while she talked about what it had just done. The
        words go through the plugin's !historiaSay, so nothing costs a
        model call and the sentence is exactly hers.

        A reply longer than one bubble is split into two or three bubbles
        rather than clipped: losing the end of a sentence is worse than
        the game showing her own words as connected remarks.
        """
        if not self.minecraft.is_in_world():
            return

        clean = " ".join(str(reply or "").split())
        if not clean:
            return

        if self._game_said_this_turn:
            # Already spoken inside the world this turn.
            return

        if self._already_said_in_game(clean):
            return

        # bridge.say_bubbles owns the size rule (GAME_CHAT_LIMIT per
        # bubble, broken at sentence ends) and returns the bubbles sent.
        sent = self.minecraft.say_bubbles(clean)

        unfinished = [item for item in sent if str(item).startswith("(")]
        if unfinished:
            self._append_minecraft_log(
                f"Her reply stayed on the chat panel: {unfinished[0]}",
                "#f2c37c",
            )

        for bubble in sent:
            if str(bubble).startswith("("):
                continue
            self._remember_game_said(bubble)

    # --- both inputs, one conversation ---------------------

    def _remember_local_message(self, text: str) -> None:
        clean = " ".join(str(text or "").split()).lower()
        if not clean:
            return

        self._minecraft_local_said.append((clean, time.monotonic()))
        if len(self._minecraft_local_said) > 40:
            self._minecraft_local_said = self._minecraft_local_said[-40:]

    def _is_repeated_from_game(self, text: str) -> bool:
        clean = " ".join(str(text or "").split()).lower()
        if not clean:
            return False

        cutoff = time.monotonic() - 6.0
        for seen, when in self._minecraft_local_said:
            if when < cutoff:
                continue
            if seen == clean or clean in seen or seen in clean:
                return True
        return False

    @staticmethod
    def _escape_game_text(text: str) -> str:
        return (
            str(text)
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )

    # ========================================================
    # VIEWER SERVER LIFECYCLE & MINI PANEL INTEGRATION
    # ========================================================

    def acquire_viewer_server(self, owner: str) -> None:
        """Ensure the local HTTP server is running while ``owner`` needs it."""
        if not self._viewer_server_owners:
            self.viewer_server.start()
        self._viewer_server_owners.add(owner)

    def release_viewer_server(self, owner: str) -> None:
        """Stop the local HTTP server once no viewer owner remains."""
        self._viewer_server_owners.discard(owner)
        if not self._viewer_server_owners:
            self.viewer_server.stop()

    def suspend_main_model_viewer(self) -> None:
        """Unload main window's 3D viewer while hidden in Mini Mode."""
        if self.pages.currentIndex() == 1:
            self._main_viewer_suspended = True
            self.stop_viewer_speech()
            self.model_webview.setUrl(QUrl("about:blank"))
            self.release_viewer_server("main")

    def resume_main_model_viewer_if_needed(self) -> None:
        """Reload main window's 3D viewer if returning directly to Model tab."""
        if self._main_viewer_suspended and self.pages.currentIndex() == 1:
            self._main_viewer_suspended = False
            try:
                self.acquire_viewer_server("main")
            except RuntimeError as exc:
                QMessageBox.warning(self, "VRM Viewer Server", str(exc))
                return
            self.model_webview.setUrl(QUrl(self.viewer_url()))
            self.model_overlay.raise_()
        else:
            self._main_viewer_suspended = False

    def enter_mini_mode(self) -> None:
        if getattr(self, "mini_panel", None) is not None:
            self.mini_panel.enter_mini_mode()

    def quit_application(self) -> None:
        """Completely shut down Historia (called from tray/edge Close)."""
        self._force_quit = True
        try:
            self.close()
        finally:
            app = QApplication.instance()
            if app is not None:
                app.quit()

    def send_from_mini(self, text: str) -> None:
        """Send a message (and any staged image) from the mini floating bar."""
        if self.worker is not None and self.worker.isRunning():
            if getattr(self, "mini_panel", None) is not None:
                self.mini_panel.on_system_notice(
                    "Wait for the current reply to finish first."
                )
            return

        clean = str(text or "").strip()
        if not clean and self._staged_image is None:
            return

        self.input_box.setPlainText(clean)
        self.send_message()

    def _read_clipboard_pil_image(self):
        """Read a clipboard image via Pillow, falling back to Qt's clipboard on Linux."""
        try:
            image = read_clipboard_image()
        except Exception:
            image = None

        if image is not None:
            return image

        try:
            import io
            from PIL import Image
            from PySide6.QtCore import QBuffer, QIODevice
            from PySide6.QtGui import QGuiApplication

            clipboard = QGuiApplication.clipboard()
            if clipboard is None:
                return None

            qimage = clipboard.image()
            if qimage is None or qimage.isNull():
                return None

            buf = QBuffer()
            buf.open(QIODevice.OpenModeFlag.WriteOnly)
            if not qimage.save(buf, "PNG"):
                return None
            raw = bytes(buf.data())
            buf.close()
            if not raw:
                return None
            pil_img = Image.open(io.BytesIO(raw))
            pil_img.load()
            return pil_img
        except Exception:
            return None

    def try_stage_clipboard_image_from_mini(self) -> bool:
        """Stage the current clipboard image if one exists; return True if staged."""
        image = self._read_clipboard_pil_image()
        if image is None:
            return False

        self.stage_image(image, "paste")
        return True

    # ========================================================
    # PAGE SWITCH
    # ========================================================

    def switch_page(
        self,
        page: int,
    ) -> None:

        if page == 1:

            try:

                self.acquire_viewer_server("main")

            except RuntimeError as exc:

                QMessageBox.warning(
                    self,
                    "VRM Viewer Server",
                    str(exc),
                )

                return

            self._main_viewer_suspended = False
            self.model_webview.setUrl(
                QUrl(
                    self.viewer_url()
                )
            )

            self.model_overlay.raise_()

        else:

            self._main_viewer_suspended = False
            self.stop_viewer_speech()
            self.release_viewer_server("main")

            self.model_webview.setUrl(
                QUrl(
                    "about:blank"
                )
            )

        self.pages.setCurrentIndex(page)

        self.chat_tab_button.setProperty("active", page == 0)
        self.model_tab_button.setProperty("active", page == 1)
        self.options_tab_button.setProperty("active", page == 2)
        self.gaming_tab_button.setProperty("active", page == 3)

        for button in (
            self.chat_tab_button,
            self.model_tab_button,
            self.options_tab_button,
            self.gaming_tab_button,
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

                image = self._read_clipboard_pil_image()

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

        if self.worker is not None and self.worker.isRunning():
            self.abort_current_turn()
            return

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

        if self._vrm_thinking_active:
            self._vrm_thinking_active = False
            self.return_viewer_to_idle()
        self._turn_tag_filter = None
        self._vrm_last_activity = time.monotonic()
        self._pcm_chunks.clear()
        self._audio_sent_to_browser = False

        # A new session starts with no messages at all. The seeded
        # "helpful local assistant" line is gone for the same reason it
        # was dropped at startup: it contradicts the character.
        self.messages = []

        # Minecraft is deliberately untouched: resetting the chat does not
        # mean leaving the world. Close it from the Gaming tab instead.
        self._minecraft_local_said.clear()
        self._minecraft_game_said.clear()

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
        enabled = state == Qt.CheckState.Checked.value
        self.system_options["memory_enabled"] = enabled
        self.save_system_options()
        if getattr(self, "memory_options_tab", None) is not None:
            self.memory_options_tab.set_memory_enabled_state(enabled)

    def _on_memory_options_enabled_changed(
        self,
        enabled: bool,
    ) -> None:
        """Keep the top-bar Memory toggle and system_options.json in sync
        when toggled from Options -> Memory Options."""
        self.system_options["memory_enabled"] = bool(enabled)
        self.save_system_options()
        if getattr(self, "memory_toggle", None) is not None:
            was_blocked = self.memory_toggle.blockSignals(True)
            self.memory_toggle.setChecked(bool(enabled))
            self.memory_toggle.blockSignals(was_blocked)

    def _on_options_tab_changed(self, index: int) -> None:
        if (
            getattr(self, "memory_options_tab", None) is not None
            and self.options_tabs.widget(index) is self.memory_options_tab
        ):
            self.memory_options_tab.refresh_memories(silent=True)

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
        if getattr(self, "memory_options_tab", None) is not None:
            self.memory_options_tab.refresh_memories(silent=True)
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
    # VOICE (PUSH-TO-TALK + AUTO-VAD)
    # ========================================================

    def _is_ptt_mode(self) -> bool:
        return (
            str(self.system_options.get("voice_input_mode", "ptt"))
            .strip()
            .lower()
            != "vad"
        )

    def _sync_voice_button_labels(self) -> None:
        if self._is_ptt_mode():
            self.voice_button.setText("Hold Voice")
            self.voice_button.setToolTip(
                "Press and hold to speak; release to send (Push-to-Talk)."
            )
            self.hud_voice_button.setText("Hold")
            self.hud_voice_button.setToolTip(
                "Press and hold to speak; release to send (Push-to-Talk)."
            )
        else:
            self.voice_button.setText("Voice")
            self.voice_button.setToolTip(
                "Click to start/stop automatic voice detection."
            )
            self.hud_voice_button.setText("Voice")
            self.hud_voice_button.setToolTip(
                "Click to start/stop automatic voice detection."
            )

    def _on_voice_button_pressed(self) -> None:
        if self._is_ptt_mode():
            self.start_ptt_capture(source="main")

    def _on_voice_button_released(self) -> None:
        if self._is_ptt_mode():
            self.finish_ptt_capture()

    def _on_voice_button_clicked(self) -> None:
        if not self._is_ptt_mode():
            self.toggle_voice_capture()

    def start_ptt_capture(self, source: str = "main") -> None:
        if self.ptt_worker is not None and self.ptt_worker.isRunning():
            return
        if self.voice_worker is not None and self.voice_worker.isRunning():
            return
        if self.worker is not None and self.worker.isRunning():
            if source == "mini" and getattr(self, "mini_panel", None) is not None:
                self.mini_panel.on_system_notice(
                    "Wait for the current reply before speaking."
                )
            elif not (
                getattr(self, "mini_panel", None) is not None
                and self.mini_panel.is_in_mini_mode
            ):
                QMessageBox.information(
                    self,
                    "Busy",
                    "Wait for the current reply before starting voice capture.",
                )
            return

        self._ptt_source = source
        self.prewarm_llm("push-to-talk")
        self.voice_input_backup = self.input_box.toPlainText()
        self.voice_placeholder_backup = self.input_box.placeholderText()

        self.input_box.setPlaceholderText(
            "Recording (Push-to-Talk)... release to send."
        )
        self.voice_button.setText("Recording...")
        self.hud_voice_button.setText("Rec...")

        self.send_button.setEnabled(False)
        self.hud_send_button.setEnabled(False)
        self.screenshot_button.setEnabled(False)
        self.hud_screenshot_button.setEnabled(False)
        self.reset_button.setEnabled(False)

        if getattr(self, "mini_panel", None) is not None:
            self.mini_panel.set_ptt_state("recording", 0.0)

        worker = PushToTalkWorker()
        worker.audio_level.connect(self._on_ptt_audio_level)
        worker.transcribing.connect(self._on_ptt_transcribing)
        worker.final_text.connect(self._on_ptt_final_text)
        worker.no_speech.connect(self._on_ptt_no_speech)
        worker.failed.connect(self._on_ptt_failed)
        worker.finished.connect(self._on_ptt_finished)
        self.ptt_worker = worker
        worker.start()

    def finish_ptt_capture(self) -> None:
        if self.ptt_worker is not None and self.ptt_worker.isRunning():
            self.ptt_worker.finish_recording()

    def cancel_ptt_if_recording(self) -> None:
        if self.ptt_worker is not None and self.ptt_worker.isRunning():
            self.ptt_worker.cancel()

    def _on_ptt_audio_level(self, level: float) -> None:
        if getattr(self, "mini_panel", None) is not None:
            self.mini_panel.set_ptt_state("recording", level)

    def _on_ptt_transcribing(self) -> None:
        self.input_box.setPlaceholderText("Transcribing...")
        self.voice_button.setText("Transcribing...")
        self.voice_button.setEnabled(False)
        self.hud_voice_button.setText("...")
        self.hud_voice_button.setEnabled(False)
        if getattr(self, "mini_panel", None) is not None:
            self.mini_panel.set_ptt_state("transcribing")

    def _on_ptt_final_text(self, text: str) -> None:
        transcript = str(text or "").strip()
        self.input_box.setPlaceholderText(self.voice_placeholder_backup)
        if not transcript:
            self._on_ptt_no_speech()
            return

        self.input_box.setPlainText(transcript)
        self.hud_input.setPlainText(transcript)
        if getattr(self, "mini_panel", None) is not None:
            self.mini_panel.set_ptt_state("busy")
        self.send_message()

    def _on_ptt_no_speech(self) -> None:
        self.input_box.setPlaceholderText(self.voice_placeholder_backup)
        self.input_box.setPlainText(self.voice_input_backup)
        if self._ptt_source == "mini" and getattr(self, "mini_panel", None) is not None:
            self.mini_panel.on_system_notice(
                "Hold the Push-to-Talk button while speaking."
            )
        else:
            self.append_system_message(
                "No speech detected (hold the button while speaking)."
            )
        self.restore_buttons()

    def _on_ptt_failed(self, message: str) -> None:
        self.input_box.setPlaceholderText(self.voice_placeholder_backup)
        self.input_box.setPlainText(self.voice_input_backup)
        self.append_system_message(f"Speech recognition failed: {message}")
        if (
            getattr(self, "mini_panel", None) is not None
            and (self._ptt_source == "mini" or self.mini_panel.is_in_mini_mode)
        ):
            self.mini_panel.on_system_notice(
                f"Speech recognition failed: {message}"
            )
        else:
            QMessageBox.warning(
                self,
                "Speech recognition error",
                message,
            )
        self.restore_buttons()

    def _on_ptt_finished(self) -> None:
        self.ptt_worker = None
        if self.worker is None or not self.worker.isRunning():
            self.restore_buttons()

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

        self._sync_voice_button_labels()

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

        self.send_button.setText("Send")
        self.send_button.setEnabled(
            True
        )

        self.hud_send_button.setText("Send")
        self.hud_send_button.setEnabled(
            True
        )

        if getattr(self, "agent_status_bar", None) is not None:
            self.agent_status_bar.hide()

        self.screenshot_button.setEnabled(
            True
        )

        self.hud_screenshot_button.setEnabled(
            True
        )

        self.reset_button.setEnabled(
            True
        )

        self._sync_voice_button_labels()
        self._stop_thinking_indicator()

        if getattr(self, "mini_panel", None) is not None:
            self.mini_panel.sync_busy_state(False)
            self.mini_panel.set_ptt_state("idle")

    def _start_thinking_indicator(self) -> None:
        self._thinking_dots = 0
        self._tick_thinking_indicator()
        self._thinking_ui_timer.start()

    def _tick_thinking_indicator(self) -> None:
        self._thinking_dots = (self._thinking_dots % 3) + 1
        text = "Thinking" + ("." * self._thinking_dots)
        self.input_box.setPlaceholderText(text)
        self.hud_input.setPlaceholderText(text)

    def _set_replying_indicator(self) -> None:
        if self._thinking_ui_timer.isActive():
            self._thinking_ui_timer.stop()
            self.input_box.setPlaceholderText("Replying...")
            self.hud_input.setPlaceholderText("Replying...")

    def _stop_thinking_indicator(self) -> None:
        if self._thinking_ui_timer.isActive():
            self._thinking_ui_timer.stop()
        self.input_box.setPlaceholderText("Write a message...")
        self.hud_input.setPlaceholderText("Write a message...")

    # ========================================================
    # VRM SPEECH / LIP SYNC
    # ========================================================

    def _active_model_webview(self) -> QWebEngineView | None:
        if getattr(self, "mini_panel", None) is not None:
            mini_view = self.mini_panel.active_model_webview()
            if mini_view is not None:
                return mini_view
        if getattr(self, "pages", None) is not None and self.pages.currentIndex() == 1:
            return self.model_webview
        return None

    def _run_viewer_javascript(
        self,
        javascript: str,
    ) -> None:

        target_view = self._active_model_webview()
        if target_view is None:
            return

        try:

            target_view.page().runJavaScript(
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

    # ========================================================
    # VRM ANIMATIONS, EXPRESSIONS & DEV TOOL
    # ========================================================

    def toggle_vrm_dev_panel(self, checked: bool) -> None:
        if checked:
            self.vrm_dev_panel.show()
            self.vrm_dev_panel.refresh_all()
        else:
            self.vrm_dev_panel.hide()

    def _on_model_webview_load_finished(self, ok: bool) -> None:
        if not ok:
            return
        # Give the VRM model a moment to finish async loading, then refresh expressions.
        if getattr(self, "vrm_dev_panel", None) is not None and self.vrm_dev_panel.isVisible():
            QTimer.singleShot(
                1800,
                lambda: self.query_viewer_expressions(
                    self.vrm_dev_panel.update_available_expressions
                ),
            )

    def play_viewer_animation(
        self,
        filename: str,
        *,
        loop: bool = False,
        return_to_idle: bool = True,
        clear_emotion_on_idle: bool = False,
        with_expression: bool = False,
    ) -> None:
        self._vrm_last_activity = time.monotonic()

        if with_expression:
            em, weight = get_animation_expression(filename)
            if em != "neutral":
                self.set_viewer_emotion(em, weight, hold_ms=0 if loop else 12000)
            else:
                self.reset_viewer_expressions()

        encoded_name = json.dumps(str(filename), ensure_ascii=False)
        if loop and str(filename).lower() == THINKING_ANIMATION.lower():
            self._run_viewer_javascript(
                f"window.HistoriaVRM?.playHoldLoop({encoded_name});"
            )
            return

        loop_js = "true" if loop else "false"
        idle_js = "true" if return_to_idle else "false"
        clear_js = "true" if clear_emotion_on_idle else "false"
        self._run_viewer_javascript(
            f"window.HistoriaVRM?.playEmote({encoded_name}, "
            f"{{ loop: {loop_js}, returnToIdle: {idle_js}, "
            f"clearEmotionOnIdle: {clear_js} }});"
        )

    def _on_vrm_idle_tick(self) -> None:
        if not self.vrm_anim_config.auto_react_enabled:
            return
        if self.worker is not None or self._vrm_thinking_active:
            return
        if self._active_model_webview() is None:
            return

        elapsed = time.monotonic() - self._vrm_last_activity
        # Must wait more than 1 minute before playing an idle animation
        if elapsed <= 60.0:
            return

        # Random chance on each 15s tick after 60s (guaranteed by 120s)
        if elapsed < 120.0 and random.random() > 0.35:
            return

        anim = self.vrm_anim_config.pick_random_idle_animation(
            self._vrm_last_idle_anim
        )
        if not anim:
            return

        self._vrm_last_idle_anim = anim
        self._vrm_last_activity = time.monotonic()
        em, _w = get_animation_expression(anim)
        self.play_viewer_animation(
            anim,
            loop=False,
            return_to_idle=True,
            clear_emotion_on_idle=True,
            with_expression=True,
        )
        if getattr(self, "vrm_dev_panel", None) is not None:
            self.vrm_dev_panel.set_status(
                f"Idle animation: {Path(anim).stem} | face={em}"
            )

    def return_viewer_to_idle(self) -> None:
        self._run_viewer_javascript(
            "window.HistoriaVRM?.returnToIdle();"
        )

    def pause_viewer_animation(self) -> None:
        self._run_viewer_javascript(
            "window.HistoriaVRM?.pauseAnimation();"
        )

    def resume_viewer_animation(self) -> None:
        self._run_viewer_javascript(
            "window.HistoriaVRM?.resumeAnimation();"
        )

    def stop_viewer_animation(self) -> None:
        self._run_viewer_javascript(
            "window.HistoriaVRM?.stopAnimation();"
        )

    def set_viewer_emotion(
        self,
        emotion: str,
        weight: float = 0.75,
        *,
        hold_ms: int = 12000,
    ) -> None:
        encoded_emotion = json.dumps(str(emotion), ensure_ascii=False)
        clamped = max(0.0, min(1.0, float(weight)))
        self._run_viewer_javascript(
            f"window.HistoriaVRM?.setEmotion({encoded_emotion}, {clamped:.3f}, "
            f"{{ holdMs: {int(hold_ms)} }});"
        )

    def set_viewer_expression(
        self,
        name: str,
        weight: float,
    ) -> None:
        encoded_name = json.dumps(str(name), ensure_ascii=False)
        clamped = max(0.0, min(1.0, float(weight)))
        self._run_viewer_javascript(
            f"window.HistoriaVRM?.setExpression({encoded_name}, {clamped:.3f});"
        )

    def reset_viewer_expressions(self) -> None:
        self._run_viewer_javascript(
            "window.HistoriaVRM?.clearEmotions();"
        )

    def query_viewer_expressions(self, callback) -> None:
        target_view = self._active_model_webview()
        if target_view is None:
            return
        try:
            target_view.page().runJavaScript(
                "window.HistoriaVRM?.getAvailableExpressions?.() || []",
                lambda res: callback(list(res)) if isinstance(res, list) else None,
            )
        except Exception:
            pass

    def _apply_vrm_reaction(self, reaction: VrmReaction) -> None:
        was_thinking = self._vrm_thinking_active
        self._vrm_thinking_active = False
        self._vrm_last_activity = time.monotonic()

        if not self.vrm_anim_config.auto_react_enabled:
            if was_thinking:
                self.return_viewer_to_idle()
            return

        self.set_viewer_emotion(
            reaction.emotion,
            reaction.weight,
            hold_ms=12000,
        )

        if reaction.animation and self.vrm_anim_config.is_enabled(reaction.animation):
            self.play_viewer_animation(
                reaction.animation,
                loop=False,
                return_to_idle=True,
                clear_emotion_on_idle=False,
                with_expression=False,
            )
        elif was_thinking:
            # Thinking finished with no body emote — exit the Thinking loop smoothly
            self.return_viewer_to_idle()

        if getattr(self, "vrm_dev_panel", None) is not None:
            anim_note = (
                f", anim={Path(reaction.animation).stem}"
                if reaction.animation
                else ""
            )
            self.vrm_dev_panel.set_status(
                f"Chat reaction ({reaction.source}): mood={reaction.emotion}{anim_note}"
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

        if self.worker is not None and self.worker.isRunning():
            self.abort_current_turn()
            return

        text = self.input_box.toPlainText().strip()
        staged_image = self._staged_image

        if not text and staged_image is None:
            return

        # Remembered so the same line, typed inside Minecraft instead,
        # is not appended to the conversation twice.
        self._remember_local_message(text)

        self.tts.stop()
        self.stop_viewer_speech()

        if self._vrm_thinking_active:
            self._vrm_thinking_active = False
            self.return_viewer_to_idle()
        self._turn_tag_filter = None
        self._vrm_last_activity = time.monotonic()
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
            if getattr(self, "mini_panel", None) is not None:
                self.mini_panel.sync_staged_image(None)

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

        self.send_button.setText("Stop")
        self.send_button.setEnabled(True)
        self.hud_send_button.setText("Stop")
        self.hud_send_button.setEnabled(True)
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

        # Minecraft persona block: empty unless the body is connected AND
        # the Gaming tab option is ticked (gaming/minecraft/prompt.py).
        game_notice = minecraft_prompt.mode_notice(
            self.minecraft,
            self.minecraft_options,
            str(self.minecraft_options.get("bot_name", "Historia")),
        )
        if game_notice:
            extra_system.append(
                {
                    "role": "system",
                    "content": game_notice,
                }
            )

        if self.vrm_anim_config.auto_react_enabled:
            extra_system.append(
                {
                    "role": "system",
                    "content": build_vrm_prompt_instruction(
                        self.vrm_anim_config.enabled_chat_animations()
                    ),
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

        # A new turn: she has not spoken in the game for it yet, which is what
        # decides later whether her reply is mirrored into the world too.
        self._game_said_this_turn = False
        self._turn_tag_filter = StreamingTagFilter(
            self.vrm_anim_config.enabled_chat_animations()
        )
        self._turn_reaction_applied = False
        self._vrm_last_activity = time.monotonic()
        self._start_thinking_indicator()

        # Enter smooth hold-loop Thinking animation while generating a reply
        if (
            self.vrm_anim_config.auto_react_enabled
            and self.vrm_anim_config.thinking_enabled()
        ):
            self._vrm_thinking_active = True
            self.play_viewer_animation(
                THINKING_ANIMATION,
                loop=True,
                return_to_idle=False,
                clear_emotion_on_idle=False,
                with_expression=True,
            )
            if getattr(self, "vrm_dev_panel", None) is not None:
                self.vrm_dev_panel.set_status("Thinking... (Thinking.vrma)")
        else:
            self._vrm_thinking_active = False

        mini_reply_status = "Thinking..."
        if self.llama_server.is_managed:
            status = self.llama_server.status_snapshot()
            if status.state in (STATE_STOPPED, STATE_STARTING, STATE_ERROR):
                mini_reply_status = "Loading LLM..."
                self.append_system_message(
                    "Loading local LLM into VRAM..."
                )

        if getattr(self, "mini_panel", None) is not None:
            self.mini_panel.sync_busy_state(True)
            self.mini_panel.on_reply_started(status=mini_reply_status)

        self.worker = ChatWorker(
            self.agent,
            history_dicts,
        )

        self.worker.token_received.connect(self.handle_token)
        self.worker.status_changed.connect(self.handle_agent_status)
        self.worker.finished_with_reply.connect(self.handle_reply)
        self.worker.cancelled.connect(self.handle_cancelled)
        self.worker.failed.connect(self.handle_error)
        self.worker.finished.connect(self.worker.deleteLater)

        self.send_button.setText("Stop")
        self.send_button.setEnabled(True)
        self.hud_send_button.setText("Stop")
        self.hud_send_button.setEnabled(True)
        if getattr(self, "agent_status_bar", None) is not None:
            self.agent_status_label.setText(mini_reply_status)
            self.agent_stop_button.setEnabled(True)
            self.agent_status_bar.show()

        self.worker.start()

    def abort_current_turn(self) -> None:
        """Emergency kill-switch: stop the active agent turn immediately."""
        if self.worker is None or not self.worker.isRunning():
            return
        self.worker.abort()
        self.tts.stop()
        self.stop_viewer_speech()
        if getattr(self, "agent_status_bar", None) is not None:
            self.agent_status_label.setText("Stopping...")
            self.agent_stop_button.setEnabled(False)
        if getattr(self, "mini_panel", None) is not None:
            self.mini_panel.on_status_update("Stopping...")

    def handle_agent_status(self, status_text: str) -> None:
        """Update the quiet live status strip while Historia runs tools."""
        text = str(status_text or "").strip() or "Thinking..."
        if self._thinking_ui_timer.isActive() and text != "Thinking...":
            self._thinking_ui_timer.stop()
        self.input_box.setPlaceholderText(text)
        self.hud_input.setPlaceholderText(text)
        if getattr(self, "agent_status_bar", None) is not None:
            self.agent_status_label.setText(text)
            self.agent_status_bar.show()
        if getattr(self, "mini_panel", None) is not None:
            self.mini_panel.on_status_update(text)

    def handle_cancelled(self, partial_reply: str) -> None:
        """Clean up cleanly when the user aborts an active turn."""
        self.tts.stop()
        self.stop_viewer_speech()

        if self._vrm_thinking_active:
            self._vrm_thinking_active = False
            self.return_viewer_to_idle()
        self._turn_tag_filter = None
        self._vrm_last_activity = time.monotonic()

        if partial_reply:
            self.messages.append(ChatMessage("assistant", partial_reply))
        self.append_system_message("Stopped by user.")

        if getattr(self, "mini_panel", None) is not None:
            self.mini_panel.on_status_update("Stopped")
            self.mini_panel.on_reply_finished()

        self.restore_buttons()
        self.worker = None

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

        if self._vrm_thinking_active:
            self._vrm_thinking_active = False
            self.return_viewer_to_idle()
        self._turn_tag_filter = None
        self._vrm_last_activity = time.monotonic()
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
        self.prewarm_llm("screenshot")
        self._staged_source = str(source)
        self._update_image_preview()

    def clear_staged_image(self) -> None:
        """Remove the staged image (Remove button / reset / send)."""
        self._staged_image = None
        self._staged_source = ""
        self.image_preview_frame.hide()
        if getattr(self, "mini_panel", None) is not None:
            self.mini_panel.sync_staged_image(None)

    def _update_image_preview(self) -> None:
        """Refresh the preview frame for the currently staged image."""
        if self._staged_image is None:
            self.image_preview_frame.hide()
            if getattr(self, "mini_panel", None) is not None:
                self.mini_panel.sync_staged_image(None)
            return

        pixmap = self._pil_to_scaled_pixmap(
            self._staged_image,
            max_width=220,
        )
        self.image_preview_label.setPixmap(pixmap)
        self.image_preview_frame.show()
        if getattr(self, "mini_panel", None) is not None:
            self.mini_panel.sync_staged_image(pixmap)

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

        display_token = token
        if self._turn_tag_filter is not None:
            display_token = self._turn_tag_filter.feed(token)
            if (
                self._turn_tag_filter.reaction is not None
                and not self._turn_reaction_applied
            ):
                self._turn_reaction_applied = True
                self._apply_vrm_reaction(self._turn_tag_filter.reaction)

        if not display_token:
            return

        self._set_replying_indicator()

        self.chat_view.insertPlainText(
            display_token
        )

        self.hud_log.insertPlainText(
            display_token
        )

        self.scroll_chat_to_bottom()

        if getattr(self, "mini_panel", None) is not None:
            self.mini_panel.on_reply_token(display_token)

        if self.system_options.get("tts_enabled", True):
            self.tts.feed_text(display_token)

    # ========================================================
    # REPLY
    # ========================================================

    def handle_reply(
        self,
        reply: str,
    ) -> None:

        if self._turn_tag_filter is not None:
            leftover = self._turn_tag_filter.flush()
            if leftover:
                self.chat_view.insertPlainText(leftover)
                self.hud_log.insertPlainText(leftover)
                self.scroll_chat_to_bottom()
                if getattr(self, "mini_panel", None) is not None:
                    self.mini_panel.on_reply_token(leftover)
                if self.system_options.get("tts_enabled", True):
                    self.tts.feed_text(leftover)

        chat_anims = self.vrm_anim_config.enabled_chat_animations()
        clean_reply, parsed_reaction = parse_reply_directive(
            reply,
            chat_anims,
        )
        reply = clean_reply

        if self.vrm_anim_config.auto_react_enabled and not self._turn_reaction_applied:
            self._turn_reaction_applied = True
            if parsed_reaction is not None:
                self._apply_vrm_reaction(parsed_reaction)
            else:
                fallback_reaction = infer_fallback_reaction(
                    self._latest_user_text(),
                    reply,
                    chat_anims,
                )
                self._apply_vrm_reaction(fallback_reaction)
        elif self._vrm_thinking_active:
            self._vrm_thinking_active = False
            self.return_viewer_to_idle()

        self._turn_tag_filter = None
        self._vrm_last_activity = time.monotonic()

        self.messages.append(
            ChatMessage(
                "assistant",
                reply,
            )
        )

        # Her words belong to the world too: say the reply in-game while a
        # body is standing there.
        self._mirror_reply_in_game(reply)

        self._report_turn_cost()

        self.tts.finish_response()

        if getattr(self, "mini_panel", None) is not None:
            self.mini_panel.on_reply_finished()

        self.restore_buttons()

        self.worker = None

        self._flush_pending_screenshot()
        self._flush_pending_game_turn()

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

    def _report_turn_cost(self) -> None:
        """One line about what the turn cost, when it cost something.

        Rounds and tool names are the loop metric. A plain answer is one
        model call and no tools; that is silent. Anything beyond that is
        written where it can be checked, so "is she looping?" is a question
        with a readable answer instead of something to guess at from her
        tone.
        """
        rounds = getattr(self.agent, "last_rounds", 0)
        tools = list(getattr(self.agent, "last_tool_names", []) or [])
        guard = str(getattr(self.agent, "last_guard", "") or "")

        if rounds <= 1 and not tools and not guard:
            return

        line = (
            f"turn: {rounds} round(s), "
            f"{', '.join(tools) if tools else 'no tools'}"
        )
        if guard:
            line += f", stopped by {guard}"

        if self.minecraft.is_in_world():
            # The Gaming tab already owns everything game-shaped.
            self._append_minecraft_log(line, "#858b99")
        elif guard:
            # Outside the game, only a guard that had to end a turn is worth
            # interrupting the chat with.
            self.append_system_message(line)

    # ========================================================
    # ERROR
    # ========================================================

    def handle_error(
        self,
        message: str,
    ) -> None:

        self.tts.stop()
        self.stop_viewer_speech()

        if self._vrm_thinking_active:
            self._vrm_thinking_active = False
            self.return_viewer_to_idle()
        self._turn_tag_filter = None
        self._vrm_last_activity = time.monotonic()

        self.append_system_message(
            f"Request failed: {message}"
        )

        if (
            getattr(self, "mini_panel", None) is not None
            and self.mini_panel.is_in_mini_mode
        ):
            self.mini_panel.on_system_notice(f"Request failed: {message}")
        else:
            QMessageBox.warning(
                self,
                "Request failed",
                message,
            )

        self.restore_buttons()

        self.worker = None

        self._flush_pending_screenshot()
        self._flush_pending_game_turn()

    # ========================================================
    # RESIZE
    # ========================================================

    def _sync_main_excluded_rect(self) -> None:
        """Keep Historia's Main Window excluded from desktop OCR/vision ONLY
        while it is the active foreground window (never when behind another app)."""
        try:
            from agent_tools import desktop
            from ui.linux_panel_helper import is_wayland_platform

            if is_wayland_platform():
                return
            if self.isVisible() and self.isActiveWindow() and not self.isMinimized():
                g = self.frameGeometry()
                desktop.set_excluded_rect(
                    "qt_main",
                    (g.left(), g.top(), g.right() + 1, g.bottom() + 1),
                )
            else:
                desktop.set_excluded_rect("qt_main", None)
        except Exception:
            pass

    def moveEvent(self, event) -> None:
        super().moveEvent(event)
        self._sync_main_excluded_rect()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        try:
            from agent_tools import desktop

            desktop.set_excluded_rect("qt_main", None)
            desktop.set_excluded_rect("kwin_main", None)
        except Exception:
            pass

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange:
            self._sync_main_excluded_rect()

    def resizeEvent(
        self,
        event,
    ) -> None:

        super().resizeEvent(
            event
        )
        self._sync_main_excluded_rect()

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

        # When minimize-to-tray is enabled and the user pressed the window X
        # button (not Quit from the tray/edge dock), hide into background Mini
        # Mode instead of terminating Historia.
        if (
            not self._force_quit
            and bool(self.system_options.get("minimize_to_tray_on_close", True))
            and getattr(self, "mini_panel", None) is not None
        ):
            event.ignore()
            self.enter_mini_mode()
            return

        if getattr(self, "_reminder_bridge", None) is not None:
            try:
                reminder_scheduler.remove_listener(
                    self._reminder_bridge.reminder_fired.emit
                )
            except Exception:
                pass
        try:
            reminder_scheduler.stop()
        except Exception as exc:
            print(f"Error stopping reminder scheduler: {exc}")

        if getattr(self, "mini_panel", None) is not None:
            self.mini_panel.shutdown()

        self._viewer_server_owners.clear()
        self.viewer_server.stop()

        # The mindcraft process tree goes down with the app: the bridge
        # owns the process group, so no node process survives a closed
        # window.
        if getattr(self, "minecraft", None) is not None:
            try:
                self.minecraft.bridge.stop()
            except Exception as exc:
                print(f"Error stopping Minecraft bridge: {exc}")

        if (
            getattr(self, "screenshot_bridge", None)
            is not None
        ):
            try:
                self.screenshot_bridge.stop()
            except Exception as exc:
                print(f"Error stopping screenshot watcher: {exc}")

        if (
            getattr(self, "_abort_hotkey_bridge", None)
            is not None
        ):
            try:
                self._abort_hotkey_bridge.stop()
            except Exception as exc:
                print(f"Error stopping abort hotkey: {exc}")

        self.tts.stop()
        self.stop_viewer_speech()

        if self._vrm_thinking_active:
            self._vrm_thinking_active = False
            self.return_viewer_to_idle()
        self._turn_tag_filter = None
        self._vrm_last_activity = time.monotonic()

        if (
            self.ptt_worker is not None
            and self.ptt_worker.isRunning()
        ):

            self.ptt_worker.cancel()

            self.ptt_worker.wait(
                2000
            )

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

            self.worker.abort()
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

        if getattr(self, "_llama_status_timer", None) is not None:
            self._llama_status_timer.stop()

        if getattr(self, "llama_server", None) is not None:
            self.llama_server.shutdown()

        event.accept()

    # ========================================================
    # LLAMA.CPP LOCAL SERVER LIFECYCLE
    # ========================================================

    def apply_llama_server_options(self, *, initial: bool = False) -> None:
        """Apply ``llm_*`` options to the managed server, LLM client, and memory extractor."""
        settings = LlamaServerSettings.from_options(self.system_options)
        self.client.config.base_url = settings.active_base_url
        self.client.config.model = settings.model_name
        if getattr(self, "memory_extractor", None) is not None:
            self.memory_extractor.sync_main_llm_config(
                settings.active_base_url,
                settings.model_name,
            )

        self.llama_server.apply_settings(
            settings,
            auto_start_if_always_open=(
                initial or settings.unload_policy == POLICY_ALWAYS_OPEN
            ),
        )
        self._on_llama_status_changed(self.llama_server.status_snapshot())

    def on_llama_options_changed(self, updated: dict) -> None:
        self.system_options.update(updated)
        self.save_system_options()
        self.apply_llama_server_options(initial=False)

    def _on_reminder_fired(self, reminder: dict, notified_externally: bool) -> None:
        title = str(reminder.get("title") or "Historia Reminder")
        message = str(
            reminder.get("display_message") or reminder.get("message") or "Reminder"
        )
        if not notified_externally:
            mini = getattr(self, "mini_panel", None)
            tray = getattr(mini, "tray_icon", None) if mini is not None else None
            if tray is not None and QSystemTrayIcon.isSystemTrayAvailable():
                tray.showMessage(
                    title,
                    message,
                    QSystemTrayIcon.MessageIcon.Information,
                    10000,
                )

    def on_agent_tools_changed(self, tool_states: dict) -> None:
        resolved = agent_tools.resolve_enabled_map(tool_states)
        self.system_options["agent_tools_enabled"] = resolved
        self.agent.set_enabled_agent_tools(resolved)
        self.save_system_options()

    def prewarm_llm(self, reason: str = "") -> None:
        """Trigger non-blocking background warm-up if managed + pre-warm enabled."""
        if getattr(self, "llama_server", None) is None:
            return
        self.llama_server.prewarm(reason)

    def _on_main_input_text_changed(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        if self.input_box.toPlainText().strip():
            self.prewarm_llm("typing")

    def _on_hud_input_text_changed(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        if self.hud_input.toPlainText().strip():
            self.prewarm_llm("typing")

    def start_llm_now(self) -> None:
        if getattr(self, "llama_server", None) is None:
            return
        self.llama_server.start_async()

    def unload_llm_now(self) -> None:
        if getattr(self, "llama_server", None) is None:
            return
        status = self.llama_server.status_snapshot()
        if not status.is_managed:
            return
        if status.state == STATE_STOPPED:
            return
        if status.state == STATE_RUNNING and status.active_leases > 0:
            msg = "Wait for the current reply/memory task to finish before unloading the LLM."
            self.append_system_message(msg)
            if getattr(self, "mini_panel", None) is not None:
                self.mini_panel.on_system_notice("LLM is busy — wait for reply to finish.")
            return

        force_stop = status.state == STATE_STARTING
        threading.Thread(
            target=self.llama_server.unload_now,
            kwargs={"force": force_stop},
            daemon=True,
            name="llama-server-unload",
        ).start()

    def restart_llm_now(self) -> None:
        if getattr(self, "llama_server", None) is None:
            return
        self.llama_server.restart_async()

    def _on_llama_status_changed(self, status: LlamaServerStatus) -> None:
        if getattr(self, "llama_options_tab", None) is not None:
            self.llama_options_tab.update_status(status)

        if getattr(self, "unload_llm_button", None) is not None:
            self.unload_llm_button.setVisible(status.is_managed)
            if status.is_managed:
                if status.state == STATE_RUNNING:
                    self.unload_llm_button.setText("Unload LLM")
                    self.unload_llm_button.setEnabled(True)
                    if (
                        status.policy == POLICY_IDLE
                        and status.idle_remaining_seconds is not None
                    ):
                        total = max(0, int(round(status.idle_remaining_seconds)))
                        mins, secs = divmod(total, 60)
                        countdown = f"{mins}m {secs:02d}s" if mins else f"{secs}s"
                        self.unload_llm_button.setToolTip(
                            f"LLM is loaded in VRAM (auto-unload in {countdown}). Click to unload now."
                        )
                    elif status.policy == POLICY_ALWAYS_OPEN:
                        self.unload_llm_button.setToolTip(
                            "LLM is loaded (Always Open). Click to unload from VRAM now."
                        )
                    else:
                        self.unload_llm_button.setToolTip(
                            "LLM is loaded in VRAM. Click to unload now."
                        )
                elif status.state == STATE_STARTING:
                    self.unload_llm_button.setText("Loading LLM...")
                    self.unload_llm_button.setEnabled(True)
                    self.unload_llm_button.setToolTip(
                        "llama-server is loading the model into VRAM. Click to cancel."
                    )
                elif status.state == STATE_STOPPING:
                    self.unload_llm_button.setText("Unloading...")
                    self.unload_llm_button.setEnabled(False)
                    self.unload_llm_button.setToolTip("Stopping llama-server...")
                elif status.state == STATE_ERROR:
                    self.unload_llm_button.setText("LLM Error")
                    self.unload_llm_button.setEnabled(False)
                    self.unload_llm_button.setToolTip(status.detail)
                else:
                    self.unload_llm_button.setText("LLM Sleeping")
                    self.unload_llm_button.setEnabled(False)
                    self.unload_llm_button.setToolTip(
                        "LLM is unloaded (VRAM free). It opens automatically when you chat."
                    )

                self.unload_llm_button.setProperty("llmState", status.state)
                self.unload_llm_button.style().unpolish(self.unload_llm_button)
                self.unload_llm_button.style().polish(self.unload_llm_button)

        if getattr(self, "mini_panel", None) is not None and hasattr(
            self.mini_panel, "sync_llm_status"
        ):
            self.mini_panel.sync_llm_status(status)

        # Tick countdown once per second only while an idle timer is actively counting down.
        needs_tick = (
            status.is_managed
            and status.state == STATE_RUNNING
            and status.idle_remaining_seconds is not None
        )
        if getattr(self, "_llama_status_timer", None) is not None:
            if needs_tick and not self._llama_status_timer.isActive():
                self._llama_status_timer.start()
            elif not needs_tick and self._llama_status_timer.isActive():
                self._llama_status_timer.stop()

    def _on_llama_countdown_tick(self) -> None:
        if getattr(self, "llama_server", None) is None:
            return
        self._on_llama_status_changed(self.llama_server.status_snapshot())

    def _on_llama_log_line(self, line: str) -> None:
        if getattr(self, "llama_options_tab", None) is not None:
            self.llama_options_tab.append_log(line)

    # ========================================================
    # OPTIONS & CONFIGURATION
    # ========================================================

    def on_tts_toggled(self, state: int) -> None:
        enabled = (state == Qt.CheckState.Checked.value)
        self.system_options["tts_enabled"] = enabled
        self.save_system_options()

    # --- Mini Panel Options handlers ---
    def on_mini_panel_option_changed(self, *_args) -> None:
        self.system_options["minimize_to_tray_on_close"] = (
            self.minimize_to_tray_checkbox.isChecked()
        )
        self.system_options["edge_dock_hover_expand"] = (
            self.edge_hover_checkbox.isChecked()
        )
        self.system_options["mini_show_reply_strip"] = (
            self.mini_reply_strip_checkbox.isChecked()
        )
        self.system_options["mini_show_clipboard_shot_button"] = (
            self.mini_clipboard_btn_checkbox.isChecked()
        )
        self.system_options["mini_panel_hotkey"] = (
            self.mini_hotkey_edit.text().strip()
        )
        ptt_hotkey_enabled = self.mini_ptt_hotkey_checkbox.isChecked()
        self.system_options["mini_ptt_hotkey_enabled"] = ptt_hotkey_enabled
        self.mini_ptt_hotkey_edit.setEnabled(ptt_hotkey_enabled)
        self.system_options["mini_ptt_hotkey"] = (
            self.mini_ptt_hotkey_edit.text().strip()
        )

        if getattr(self, "mini_panel", None) is not None:
            self.mini_panel.apply_options(self.system_options)
        self.save_system_options()

    def on_voice_mode_changed(self, index: int) -> None:
        if index < 0:
            return
        mode = self.voice_mode_combo.itemData(index)
        if not mode:
            return
        self.system_options["voice_input_mode"] = str(mode)
        self._sync_voice_button_labels()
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
        folder when it points somewhere else.

        ``avatar/system`` and ``avatar/prompt_old`` hold app files rather
        than a character, and an empty folder is of no use either, so
        ``is_character_dir`` decides what counts as a character.
        """
        self.character_folder_combo.clear()

        if self.avatar_root.is_dir():
            for folder in sorted(
                self.avatar_root.iterdir(),
                key=lambda p: p.name.lower(),
            ):
                if LlamaCppClient.is_character_dir(folder):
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

    def viewer_url(self, transparent: bool = False) -> str:
        """Build the viewer page URL with the selected VRM model."""
        model = self.selected_vrm_model or self.default_vrm_model
        url = (
            "http://127.0.0.1:8000/ui/viewer.html?model="
            f"{urllib.parse.quote(model, safe='')}"
        )
        if transparent:
            url += "&transparent=1"
        return url

    def _reload_model_viewer_if_active(self) -> None:
        """Reload the model page (with the new model) when it is the
        page the user is currently looking at."""
        if getattr(self, "mini_panel", None) is not None:
            self.mini_panel.reload_model_if_active()
        if getattr(self, "pages", None) is None:
            return
        if self.pages.currentIndex() == 1 and not self._main_viewer_suspended:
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
    app.setQuitOnLastWindowClosed(False)
    app.setWindowIcon(
        create_historia_tray_icon(bundle_dir())
    )

    window = ChatWindow()

    window.show()

    app.exec()


if __name__ == "__main__":
    run_app()