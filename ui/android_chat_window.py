"""Android port of the Historia-chan chat UI (PySide6).

This module is the companion of ``ui/chat_window.py``: it keeps the same
chat experience (chat view, streaming replies, chat instructions,
options, character customization) but runs on the Android build of
PySide6. See ``README-android.md`` for how the APK is built.

Desktop-only features are kept in the UI so the port stays 1:1 with the
PC app, but they report "not available on Android yet" instead of
breaking the app. Their backend code is NOT imported here, because its
dependencies (sounddevice, faster-whisper, kokoro, pynput, PIL,
lancedb, QtWebEngine) are not part of the Android deployment:

    * TTS (Kokoro voice output)           -> silent stub
    * STT (faster-whisper voice input)    -> "not available yet"
    * Screenshot vision (pynput / PIL)    -> "not available yet"
    * 3D VRM model tab (QtWebEngine)      -> dropped (WebEngine is not
                                              available on Android)
    * Long-term memory (LanceDB)          -> read: nothing, store: never

Everything else works on Android: chat with the llama.cpp server
(streaming, agent + web search tools), chat instructions, options and
character customization. llama.cpp keeps running on the PC and is
reached over the network, so the Options page has a "Model Server"
section where the phone points at the PC.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from html import escape
from pathlib import Path

from PySide6.QtCore import (
    QEvent,
    QObject,
    QStandardPaths,
    Qt,
    QThread,
    QTimer,
    Signal,
)

from PySide6.QtGui import QTextCursor

from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QGridLayout,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from llm.client import LlamaCppClient, LlamaCppConfig
from llm.safe_web_tool import SEARCH_PROVIDERS, get_available_search_providers


# ============================================================
# CONSTANTS
# ============================================================

DEFAULT_LLM_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_LLM_MODEL = "local-model"

# The stylesheet below was authored on a phone: Qt for Android lays widgets out
# in *logical* pixels (physical pixels divided by the screen's pixel ratio), so
# a Samsung A-series screen with a 1080x2340 panel at ratio 2.25 gives the app
# roughly 480x1040 units, not 1080x2340. Desktop windows are much wider, hence
# the same design is scaled up there. Everything fixed-size in the UI is derived
# from these numbers, which is what keeps the buttons on the screen.
PHONE_BASELINE_WIDTH = 480


def viewport_metrics() -> tuple[int, int, float]:
    """The real drawing area and its pixel ratio, in Qt logical pixels."""

    app = QApplication.instance()
    screen = app.primaryScreen() if app is not None else None

    if screen is not None:
        try:
            logical = screen.logicalSize()
            ratio = float(screen.devicePixelRatio())
            if logical.width() > 0 and logical.height() > 0:
                return int(logical.width()), int(logical.height()), ratio
        except Exception:
            pass

    return PHONE_BASELINE_WIDTH, 1040, 1.0


def ui_scale_for(width: int, pixel_ratio: float) -> float:
    """Font/spacing multiplier for the current viewport.

    A phone reports a *small* logical width precisely because its pixels are
    dense, so the desktop-authored sizes come out tiny on it: the multiplier
    grows with the pixel ratio and is capped so that layouts stay roomy. A desktop
    window (ratio 1) keeps the original sizes.
    """
    return max(0.85, min(1.35, width / PHONE_BASELINE_WIDTH * 0.5 + pixel_ratio * 0.42))


def scaled_stylesheet(css: str, scale: float) -> str:
    """Rescale every pixel size in a Qt stylesheet.

    Keeps the phone-first stylesheet readable on a desktop window instead of
    duplicating the whole style sheet per platform.
    """

    def _scale_match(match: re.Match) -> str:
        value = int(match.group("value"))
        return f"{max(1, round(value * scale))}px"

    return re.sub(
        r"(?P<value>\d+)px",
        _scale_match,
        css,
    )


def grid_row(
    grid: QGridLayout,
    widgets: list,
    available_width: int,
    minimum_item_width: int = 96,
    spacing: int = 6,
) -> int:
    """Lay widgets out in a row that wraps to fit the viewport.

    QtWidgets has no wrapping row: a plain QHBoxLayout of six controls asks for
    more width than a phone has, and the controls past the right edge are simply
    not drawn. A QGridLayout with a column count derived from the viewport keeps
    everything reachable.
    """

    columns = max(
        1,
        int((available_width + spacing) // (minimum_item_width + spacing)),
    )

    grid.setSpacing(spacing)

    for index, widget in enumerate(widgets):
        grid.addWidget(widget, index // columns, index % columns, 1, 1)

    return columns

ANDROID_NOTES_TEXT = (
    "Android port: TTS, voice input, screenshot vision, the 3D model "
    "tab and the long-term memory database are not available on "
    "Android yet. Chat and web search work over the network."
)


# ============================================================
# PATH / CONFIG HELPERS
# ============================================================

def project_root() -> Path:
    """The folder that contains llm/, avatar/, config/, ... .

    On the PC that is the repository root; on Android it is the app's
    bundled Python directory (the same layout is copied into the APK,
    see android/build.py).
    """
    return Path(__file__).resolve().parent.parent


def writable_config_dir() -> Path:
    """A directory the app may write its config files into.

    Prefers the project's config/ folder (the bundled one is writable
    on the app's data directory); when that is not writable (e.g. the
    code sits on a read-only asset area) it falls back to the Qt
    application data location, which is always writable on Android.
    """
    candidates: list[Path] = [project_root() / "config"]

    app_data = QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.AppDataLocation
    )
    if app_data:
        candidates.append(Path(app_data) / "config")

    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            test_file = candidate / ".writetest"
            test_file.write_text("ok", encoding="utf-8")
            test_file.unlink()
            return candidate
        except OSError:
            continue

    return candidates[0]


# ============================================================
# CHAT MESSAGE
# ============================================================

@dataclass
class ChatMessage:
    role: str
    content: str


# ============================================================
# STREAM CLEANUP
# ============================================================

class StreamCleaner:
    """Hides the model's private output and tool-call syntax in a streamed reply.

    The Android chat worker calls ``LlamaCppClient.chat_stream()``, which yields
    raw SSE deltas; the desktop path cleans text inside ``WebAgent.ask_stream()``
    instead. Chat-format templates also wrap each turn and can emit pseudo tool
    calls, so the stripping has to be piecewise: deltas split tags apart
    one tag can straddle two deltas, and a hidden region spans many of them.

    The marker literals below are written as adjacent string literals on purpose:
    they are ChatML control sequences that some editors and patch pipelines rewrite.
    """

    _THINK = "<" "think>"
    _THINK_CLOSE = "<" "/think>"
    _REASONING = "<" "reasoning>"
    _REASONING_CLOSE = "<" "/reasoning>"
    _FUNCTION = "<" "function="
    _FUNCTION_CLOSE = "<" "/function>"
    _TURN_OPEN = "<" "|im_start|>"
    _TURN_CLOSE = "<" "|im_end|>"

    # Opening marker -> the marker that ends the hidden region it starts.
    _REGIONS = {
        _THINK: _THINK_CLOSE,
        _REASONING: _REASONING_CLOSE,
        _FUNCTION: _FUNCTION_CLOSE,
        _TURN_OPEN: _TURN_CLOSE,
    }
    # A closing marker with no opener is junk from a previous turn: drop it.
    _CLOSE_ONLY = (_THINK_CLOSE, _REASONING_CLOSE, _FUNCTION_CLOSE, _TURN_CLOSE)
    _MARKERS = tuple(_REGIONS) + _CLOSE_ONLY
    # The capture group is required: re.split() without one would drop the
    # markers themselves and the region state could not be reconstructed.
    _MARKER_RE = re.compile("(" + "|".join(re.escape(m) for m in _MARKERS) + ")")
    _LONGEST = max(len(m) for m in _MARKERS)

    def __init__(self):
        self._buffer = ""
        # Non-None while inside a region that has not closed yet. Kept between
        # feed() calls, because a hidden region easily spans many deltas.
        self._region_close: str | None = None

    def feed(self, delta: str) -> str:
        """Add one delta and return the part of it that is safe to display."""
        self._buffer += delta
        visible, pending = self._clean(self._buffer, final=False)
        self._buffer = pending
        return visible

    def finish(self) -> str:
        """Flush whatever is left when the stream ends."""
        visible, _pending = self._clean(self._buffer, final=True)
        self._buffer = ""
        return visible

    def _partial_suffix(self, text: str) -> str:
        """Trailing text that could be the start of a marker; hold it back."""
        for length in range(min(self._LONGEST, len(text)), 1, -1):
            suffix = text[-length:]
            if any(marker.startswith(suffix) for marker in self._MARKERS):
                return suffix
        return ""

    def _clean(self, text: str, final: bool) -> tuple[str, str]:
        """Return (text safe to display now, text kept for the next delta)."""
        hold = "" if final else self._partial_suffix(text)
        head = text[:len(text) - len(hold)] if hold else text

        parts = self._MARKER_RE.split(head)
        visible: list[str] = []
        for part in parts:
            if self._region_close:
                if part == self._region_close:
                    self._region_close = None
                continue  # inside a hidden region
            closing = self._REGIONS.get(part)
            if closing:
                self._region_close = closing
                continue
            if part in self._CLOSE_ONLY:
                continue
            visible.append(part)

        joined = "".join(visible)
        if not final:
            # The last visible chunk may itself end with a fresh marker prefix.
            suffix = self._partial_suffix(joined)
            if suffix:
                return (joined[:len(joined) - len(suffix)],
                        hold + suffix)
        return joined, hold

class ChatWorker(QThread):

    token_received = Signal(str)
    finished_with_reply = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        client: LlamaCppClient,
        history: list[dict[str, str]],
    ) -> None:

        super().__init__()

        self.client = client
        self.history = history

    def run(self) -> None:

        cleaner = StreamCleaner()
        reply = ""

        try:
            # No agent on Android: chat goes straight to the model server,
            # without the tool schemas, and the SSE deltas are cleaned as they
            # arrive (see StreamCleaner).
            for delta in self.client.chat_stream(self.history):
                shown = cleaner.feed(delta)
                if shown:
                    reply += shown
                    self.token_received.emit(shown)

            shown = cleaner.finish()
            if shown:
                reply += shown
                self.token_received.emit(shown)

            self.finished_with_reply.emit(reply.strip())

        except Exception as exc:
            self.failed.emit(str(exc))


# ============================================================
# TTS STUB
# ============================================================

class AndroidTtsStub(QObject):
    """Stands in for ``speech.tts.KokoroTTS`` on Android.

    It exposes the same signal / method surface as the desktop TTS so
    the chat window's TTS code paths stay identical to the PC
    implementation, but nothing is ever spoken. Replace this with a
    real Android TTS backend later without touching the window.
    """

    failed = Signal(str)
    audio_data_ready = Signal(bytes, int)
    sentence_started = Signal(str)
    sentence_finished = Signal(str)
    speech_started = Signal(str)
    speech_finished = Signal(str)

    def feed_text(self, text: str) -> None:
        pass

    def finish_response(self) -> None:
        pass

    def stop(self) -> None:
        pass


# ============================================================
# MAIN WINDOW
# ============================================================

class AndroidChatWindow(QMainWindow):

    def __init__(self) -> None:

        super().__init__()

        self.setWindowTitle("Historia-chan")

        # The Qt for Android surface is the whole screen; asking for a window
        # size of our own is what pushed the right-hand controls off the phone.
        metrics = viewport_metrics()
        self.viewport_width = metrics[0]
        self.viewport_height = metrics[1]
        self.device_pixel_ratio = metrics[2]
        self.ui_scale = ui_scale_for(self.viewport_width, self.device_pixel_ratio)
        self.setMinimumSize(
            min(320, self.viewport_width),
            min(520, self.viewport_height),
        )

        # --- Paths ---
        self.project_root_path = project_root()
        self.avatar_root = self.project_root_path / "avatar"
        self.default_vrm_model = "assets/vrm/Historia.vrm"

        self.config_dir = writable_config_dir()
        self.config_dir.mkdir(exist_ok=True)

        self.system_options_file = self.config_dir / "system_options.json"
        self.character_customization_file = (
            self.config_dir / "character_customization.json"
        )

        # --- System options (same keys as the PC app, plus the model
        # server address - on Android the llama.cpp server always runs
        # somewhere else on the network). ---
        self.system_options = {
            "llm_base_url": DEFAULT_LLM_BASE_URL,
            "llm_model": DEFAULT_LLM_MODEL,
            "tts_enabled": True,
            "web_search_api_enabled": False,
            "web_search_provider": "tavily",
            "web_search_api_key": "",
            # Kept in sync with the PC option files; the backends behind
            # these options are not available on Android yet.
            "vision_enabled": False,
            "memory_enabled": True,
        }
        self.character_customization: dict = {}

        if self.system_options_file.exists():
            try:
                with open(self.system_options_file, "r", encoding="utf-8") as f:
                    self.system_options.update(json.load(f))
            except Exception as e:
                print(f"Error loading system options: {e}")

        if self.character_customization_file.exists():
            try:
                with open(
                    self.character_customization_file,
                    "r",
                    encoding="utf-8",
                ) as f:
                    self.character_customization.update(json.load(f))
            except Exception as e:
                print(f"Error loading character customization: {e}")

        # --- LLM client / agent (network-based, works on Android) ---
        self.client = LlamaCppClient(
            config=self._llm_config_from_options(),
        )

        self.selected_character_dir = self._load_selected_character_dir()
        self.client.character_dir = self.selected_character_dir

        # No web agent in the phone build: web search is desktop-only here, so
        # the agent / SafeWebTool object is never created. The option widgets
        # below stay visible and disabled to mirror the PC app.
        self.agent = None

        self.apply_web_search_options()

        # --- TTS (stub on Android; the code paths below stay the same) ---
        self.tts = AndroidTtsStub()
        self.tts.failed.connect(self.handle_tts_error)

        # --- Long-term memory: no LanceDB backend on Android yet ---
        self._memory_available = False

        # No seeded system message: the character definition loaded by
        # LlamaCppClient already says who she is, and a generic
        # "helpful local assistant" line would contradict it.
        self.messages: list[ChatMessage] = []

        self.worker: ChatWorker | None = None

        # --- Chat view ---
        self.chat_view = QTextEdit()
        self.chat_view.setReadOnly(True)
        self.chat_view.setObjectName("chatView")

        # --- Input ---
        self.input_box = QPlainTextEdit()
        self.input_box.setPlaceholderText("Write a message...")
        self.input_box.installEventFilter(self)

        self.send_button = QPushButton("Send")
        self.send_button.clicked.connect(self.send_message)

        self.voice_button = QPushButton("Voice")
        self.voice_button.setToolTip(
            "Voice input is not available on Android yet."
        )
        self.voice_button.clicked.connect(self.toggle_voice_capture)

        self.screenshot_button = QPushButton("Screenshot")
        self.screenshot_button.setToolTip(
            "Screenshot vision is not available on Android yet."
        )
        self.screenshot_button.clicked.connect(self.manual_screenshot_send)

        self.reset_button = QPushButton("Reset Chat")
        self.reset_button.clicked.connect(self.reset_chat)

        # --- Memory toggle (preference is stored; the backend comes
        # with the later database port). ---
        self.memory_toggle = QCheckBox("Memory")
        self.memory_toggle.setObjectName("memoryToggle")
        self.memory_toggle.setToolTip(
            "Long-term memory. The preference is saved here; the "
            "memory database itself is not available on Android yet."
        )
        self.memory_toggle.setChecked(
            bool(self.system_options.get("memory_enabled", True))
        )
        self.memory_toggle.stateChanged.connect(self.on_memory_toggled)

        # --- Chat Instructions (collapsible panel above the input) ---
        self.instructions_button = QPushButton("Chat Instructions")
        self.instructions_button.setObjectName("instructionsButton")
        self.instructions_button.setCheckable(True)
        self.instructions_button.toggled.connect(self.toggle_chat_instructions)

        self._instructions_open = False

        self.instructions_panel = QWidget()
        self.instructions_panel.setObjectName("instructionsPanel")
        self.instructions_panel.hide()

        panel_layout = QVBoxLayout(self.instructions_panel)
        panel_layout.setContentsMargins(12, 12, 12, 12)
        panel_layout.setSpacing(6)

        instructions_title = QLabel("Chat Instructions")
        instructions_title.setObjectName("instructionsTitle")
        panel_layout.addWidget(instructions_title)

        instructions_hint = QLabel(
            "Read before every message you send. Leave empty to ignore."
        )
        instructions_hint.setObjectName("instructionsHint")
        instructions_hint.setWordWrap(True)
        panel_layout.addWidget(instructions_hint)

        self.instructions_edit = QPlainTextEdit()
        self.instructions_edit.setObjectName("instructionsEdit")
        self.instructions_edit.setPlaceholderText(
            "Write session instructions here..."
        )
        panel_layout.addWidget(self.instructions_edit, 1)

        panel_button_row = QHBoxLayout()
        panel_button_row.setSpacing(6)

        self.instructions_clear_button = QPushButton("Clear")
        self.instructions_clear_button.clicked.connect(
            self.clear_chat_instructions
        )
        self.instructions_close_button = QPushButton("Close")
        self.instructions_close_button.clicked.connect(
            lambda: self.instructions_button.toggle()
        )

        panel_button_row.addStretch(1)
        panel_button_row.addWidget(self.instructions_clear_button)
        panel_button_row.addWidget(self.instructions_close_button)
        panel_layout.addLayout(panel_button_row)

        # --- Pages (Chat / Options; no Model tab - QtWebEngine is not
        # available on Android) ---
        self.chat_tab_button = QPushButton("Chat")
        self.options_tab_button = QPushButton("Options")
        self.chat_tab_button.setObjectName("tabButton")
        self.options_tab_button.setObjectName("tabButton")
        self.chat_tab_button.clicked.connect(lambda: self.switch_page(0))
        self.options_tab_button.clicked.connect(lambda: self.switch_page(1))

        self.pages = QStackedWidget()

        self.chat_page = QWidget()
        chat_layout = QVBoxLayout(self.chat_page)
        chat_layout.setContentsMargins(0, 0, 0, 0)
        chat_layout.setSpacing(8)

        # The chat log gets the flexible part of the page; the input keeps a
        # share of the screen height and the action buttons go into a row that
        # wraps. A side-by-side input + button column was the desktop shape and
        # is what ran past the phone's right and bottom edges.
        self.chat_view.setMinimumHeight(int(self.viewport_height * 0.28))
        chat_layout.addWidget(self.chat_view, 1)
        chat_layout.addWidget(self.instructions_panel)

        self.input_box.setMinimumHeight(
            max(60, int(self.viewport_height * 0.10))
        )
        self.input_box.setMaximumHeight(
            max(120, int(self.viewport_height * 0.24))
        )
        chat_layout.addWidget(self.input_box)

        action_grid = QGridLayout()
        grid_row(
            action_grid,
            [self.send_button, self.voice_button, self.screenshot_button],
            self.viewport_width - 40,
            minimum_item_width=int(104 * self.ui_scale),
        )
        chat_layout.addLayout(action_grid)

        self.options_page = self._build_options_page()

        # Vertical scroll as the safety net: if a page ever asks for more
        # height than the screen has, it scrolls instead of losing its bottom
        # row. Horizontal scrolling stays off, so nothing can hide sideways.
        self.chat_scroll = QScrollArea()
        self.chat_scroll.setWidgetResizable(True)
        self.chat_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.chat_scroll.setWidget(self.chat_page)

        self.pages.addWidget(self.chat_scroll)
        self.pages.addWidget(self.options_page)

        # --- Top bar ---
        # Five controls in a row need more width than a phone has; the ones
        # past the right edge were not drawn at all. grid_row wraps them.
        top_bar = QGridLayout()
        grid_row(
            top_bar,
            [
                self.chat_tab_button,
                self.options_tab_button,
                self.instructions_button,
                self.memory_toggle,
                self.reset_button,
            ],
            self.viewport_width - 24,
            minimum_item_width=int(96 * self.ui_scale),
            spacing=4,
        )

        layout = QVBoxLayout()
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        layout.addLayout(top_bar)
        layout.addWidget(self.pages, 1)

        container = QWidget()
        self.central_container = container
        container.setLayout(layout)
        self.setCentralWidget(container)

        self.setStyleSheet(scaled_stylesheet(self._stylesheet(), self.ui_scale))

        self.switch_page(0)

        # Welcome note about the features that come with the next port
        # round (TTS, STT, vision, model tab, memory database).
        self.append_system_message(ANDROID_NOTES_TEXT)

    # ========================================================
    # OPTIONS PAGE
    # ========================================================

    def _build_options_page(self) -> QWidget:

        page = QWidget()
        page_layout = QVBoxLayout(page)
        page_layout.setContentsMargins(0, 0, 0, 0)

        self.options_tabs = QTabWidget()

        # ---- Sub-tab: System Options ----
        system_options_tab = QScrollArea()
        system_options_tab.setWidgetResizable(True)
        system_tab_inner = QWidget()
        system_options_tab.setWidget(system_tab_inner)
        system_options_layout = QVBoxLayout(system_tab_inner)
        system_options_layout.setContentsMargins(12, 12, 12, 12)
        system_options_layout.setSpacing(8)

        # --- Model server (llama.cpp runs on the PC) ---
        model_server_title = QLabel("Model Server (llama.cpp)")
        model_server_title.setObjectName("optionsSectionTitle")
        system_options_layout.addWidget(model_server_title)

        self.llm_base_url_edit = QLineEdit()
        self.llm_base_url_edit.setPlaceholderText("http://192.168.1.10:8080")
        self.llm_base_url_edit.setText(
            str(
                self.system_options.get(
                    "llm_base_url",
                    DEFAULT_LLM_BASE_URL,
                )
            )
        )
        self.llm_base_url_edit.editingFinished.connect(
            self.on_llm_base_url_changed
        )
        system_options_layout.addWidget(self.llm_base_url_edit)

        self.llm_model_edit = QLineEdit()
        self.llm_model_edit.setPlaceholderText(DEFAULT_LLM_MODEL)
        self.llm_model_edit.setText(
            str(self.system_options.get("llm_model", DEFAULT_LLM_MODEL))
        )
        self.llm_model_edit.editingFinished.connect(
            self.on_llm_model_changed
        )
        system_options_layout.addWidget(self.llm_model_edit)

        model_server_hint = QLabel(
            "llama.cpp keeps running on your PC. Use the PC's Wi-Fi "
            "address, e.g. http://192.168.1.10:8080 (phone and PC on "
            "the same network). On the Android emulator use "
            "http://10.0.2.2:8080 for the PC's localhost."
        )
        model_server_hint.setObjectName("optionsHint")
        model_server_hint.setWordWrap(True)
        system_options_layout.addWidget(model_server_hint)

        # --- TTS (stub on Android) ---
        self.tts_checkbox = QCheckBox("Enable TTS")
        self.tts_checkbox.setChecked(
            self.system_options.get("tts_enabled", True)
        )
        self.tts_checkbox.stateChanged.connect(self.on_tts_toggled)
        system_options_layout.addWidget(self.tts_checkbox)

        tts_hint = QLabel(
            "Voice output is not available on Android yet."
        )
        tts_hint.setObjectName("optionsHint")
        tts_hint.setWordWrap(True)
        system_options_layout.addWidget(tts_hint)

        # --- Web search (kept for parity with the PC app, not in this build)
        web_search_title = QLabel("Web Search")
        web_search_title.setObjectName("optionsSectionTitle")
        system_options_layout.addWidget(web_search_title)

        web_search_hint = QLabel(
            "Web search is not available on Android yet: the search back end "
            "is desktop-only in this build. The options are kept so the phone "
            "app matches the PC app."
        )
        web_search_hint.setObjectName("optionsHint")
        web_search_hint.setWordWrap(True)
        system_options_layout.addWidget(web_search_hint)

        self.web_search_api_checkbox = QCheckBox("Enable Web Search API")
        self.web_search_api_checkbox.setEnabled(False)
        self.web_search_api_checkbox.setChecked(
            self.system_options.get("web_search_api_enabled", False)
        )
        system_options_layout.addWidget(self.web_search_api_checkbox)

        web_search_provider_label = QLabel("Search Provider")
        self.web_search_provider_combo = QComboBox()
        for provider_key in get_available_search_providers():
            provider_cls = SEARCH_PROVIDERS[provider_key]
            self.web_search_provider_combo.addItem(
                provider_cls.display_name,
                provider_key,
            )

        saved_provider = str(
            self.system_options.get("web_search_provider", "")
        )
        provider_index = self.web_search_provider_combo.findData(
            saved_provider
        )
        if provider_index < 0:
            provider_index = 0
        self.web_search_provider_combo.setCurrentIndex(provider_index)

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
        self._sync_web_search_widgets()

        # Connect AFTER the initial setChecked()/setCurrentIndex()/
        # setText() so loading the saved values does not re-trigger
        # the handlers at startup.
        self.web_search_api_checkbox.stateChanged.connect(
            self.on_web_search_api_toggled
        )
        self.web_search_provider_combo.currentIndexChanged.connect(
            self.on_web_search_provider_changed
        )
        self.web_search_api_key_edit.textChanged.connect(
            self.on_web_search_api_key_changed
        )

        system_options_layout.addWidget(web_search_provider_label)
        system_options_layout.addWidget(self.web_search_provider_combo)
        system_options_layout.addWidget(self.web_search_key_label)
        system_options_layout.addWidget(self.web_search_api_key_edit)

        system_options_layout.addStretch()

        # Push the options into the agent now that the widgets exist.
        self.apply_web_search_options()

        # ---- Sub-tab: Vision Options (desktop only) ----
        vision_tab_inner = QWidget()
        vision_options_tab = QScrollArea()
        vision_options_tab.setWidgetResizable(True)
        vision_options_tab.setWidget(vision_tab_inner)
        vision_options_layout = QVBoxLayout(vision_tab_inner)
        vision_options_layout.setContentsMargins(12, 12, 12, 12)
        vision_options_layout.setSpacing(8)

        self.vision_checkbox = QCheckBox("Enable screenshot vision")
        self.vision_checkbox.setChecked(False)
        self.vision_checkbox.setEnabled(False)
        vision_options_layout.addWidget(self.vision_checkbox)

        vision_hint = QLabel(
            "Screenshot vision needs desktop display APIs (pynput, "
            "clipboard image reading) and is not available on Android."
        )
        vision_hint.setObjectName("optionsHint")
        vision_hint.setWordWrap(True)
        vision_options_layout.addWidget(vision_hint)

        vision_options_layout.addStretch()

        # ---- Sub-tab: Character Customization ----
        character_tab_inner = QWidget()
        character_customization_tab = QScrollArea()
        character_customization_tab.setWidgetResizable(True)
        character_customization_tab.setWidget(character_tab_inner)
        character_customization_layout = QVBoxLayout(character_tab_inner)
        character_customization_layout.setContentsMargins(12, 12, 12, 12)
        character_customization_layout.setSpacing(8)

        character_label = QLabel("Character")
        character_label.setObjectName("optionsSectionTitle")
        character_customization_layout.addWidget(character_label)

        self.character_folder_combo = QComboBox()
        self.character_folder_combo.setObjectName("characterFolderCombo")
        character_customization_layout.addWidget(
            self.character_folder_combo
        )

        self.character_status_label = QLabel("")
        self.character_status_label.setObjectName("characterStatusLabel")
        self.character_status_label.setWordWrap(True)
        character_customization_layout.addWidget(
            self.character_status_label
        )

        vrm_model_label = QLabel("VRM Model")
        vrm_model_label.setObjectName("optionsSectionTitle")
        character_customization_layout.addWidget(vrm_model_label)

        self.vrm_model_combo = QComboBox()
        self.vrm_model_combo.setObjectName("vrmModelCombo")
        self.vrm_model_combo.setEnabled(False)
        character_customization_layout.addWidget(self.vrm_model_combo)

        vrm_hint = QLabel(
            "The 3D model viewer is not available on Android yet."
        )
        vrm_hint.setObjectName("optionsHint")
        vrm_hint.setWordWrap(True)
        character_customization_layout.addWidget(vrm_hint)

        character_customization_layout.addStretch()

        # Fill the combos and restore the saved selection BEFORE
        # connecting the handlers so startup does not re-trigger them.
        self.populate_character_folder_combo()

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

        self._sync_character_status()

        self.character_folder_combo.currentIndexChanged.connect(
            self.on_character_folder_changed
        )

        # ---- Assemble ----
        # A QTabBar cannot wrap: on a narrow phone the last tab would be
        # clipped, so the longest caption is shortened (the page itself still
        # shows the full section titles).
        narrow = self.viewport_width < 620

        self.options_tabs.addTab(
            system_options_tab,
            "System Options" if not narrow else "System",
        )
        self.options_tabs.addTab(
            vision_options_tab,
            "Vision Options" if not narrow else "Vision",
        )
        self.options_tabs.addTab(
            character_customization_tab,
            "Character Customization"
            if not narrow
            else "Character",
        )

        page_layout.addWidget(self.options_tabs)
        return page

    # ========================================================
    # STYLESHEET
    # ========================================================

    def _stylesheet(self) -> str:

        return """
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

        /* OPTIONS PAGE */
        QTabWidget::pane { border: none; }
        QTabBar::tab {
            background: #1b1e26;
            color: #858b99;
            border: 1px solid #383d49;
            border-radius: 8px;
            padding: 7px 14px;
            font-size: 13px;
            margin-right: 4px;
        }
        QTabBar::tab:selected { color: #ffffff; border: 1px solid #b8fff5; }

        QLabel#optionsSectionTitle {
            font-size: 13px;
            font-weight: 700;
            color: #B8FFF5;
        }
        QLabel#optionsHint {
            background: transparent;
            color: #858b99;
            font-size: 11px;
        }

        /* COMBO BOX */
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

        /* LINE EDIT */
        QLineEdit {
            background: #17191f;
            color: #eeeeee;
            border: 1px solid #30343d;
            border-radius: 9px;
            padding: 8px 12px;
            font-size: 13px;
        }
        QLineEdit:disabled { color: #777d88; background: #17191e; }

        /* NORMAL CHAT */
        QTextEdit#chatView, QPlainTextEdit {
            background: #17191f;
            color: #eeeeee;
            border: 1px solid #30343d;
            border-radius: 10px;
            padding: 10px;
            font-size: 14px;
        }

        /* SCROLLBAR */
        QScrollBar:vertical { background: transparent; width: 7px; margin: 4px; }
        QScrollBar::handle:vertical { background: rgba(184, 255, 245, 100); border-radius: 3px; min-height: 25px; }
        QScrollBar::handle:vertical:hover { background: rgba(184, 255, 245, 160); }
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
        QScrollBar:horizontal { background: transparent; height: 7px; margin: 4px; }
        QScrollBar::handle:horizontal { background: rgba(184, 255, 245, 100); border-radius: 3px; min-width: 25px; }
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0px; }

        /* CHAT INSTRUCTIONS BUTTON */
        QPushButton#instructionsButton:checked {
            background: #282c36;
            border: 1px solid #b8fff5;
            color: #eafffc;
        }

        /* MEMORY TOGGLE (top bar) */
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

        /* CHARACTER STATUS */
        QLabel#characterStatusLabel {
            color: #858b99;
            font-size: 11px;
        }
        """

    # ========================================================
    # LLM CONFIG
    # ========================================================

    def _llm_config_from_options(self) -> LlamaCppConfig:

        base_url = str(
            self.system_options.get(
                "llm_base_url",
                DEFAULT_LLM_BASE_URL,
            )
        ).strip() or DEFAULT_LLM_BASE_URL

        model = str(
            self.system_options.get("llm_model", DEFAULT_LLM_MODEL)
        ).strip() or DEFAULT_LLM_MODEL

        return LlamaCppConfig(base_url=base_url, model=model)

    # ========================================================
    # PAGE SWITCH
    # ========================================================

    def switch_page(self, page: int) -> None:

        self.pages.setCurrentIndex(page)

        self.chat_tab_button.setProperty("active", page == 0)
        self.options_tab_button.setProperty("active", page == 1)

        for button in (self.chat_tab_button, self.options_tab_button):
            button.style().unpolish(button)
            button.style().polish(button)
            button.update()

    # ========================================================
    # EVENT FILTER (Enter sends the message)
    # ========================================================

    def eventFilter(self, obj, event) -> bool:

        if not hasattr(self, "input_box"):
            return super().eventFilter(obj, event)

        if obj is self.input_box and event.type() == QEvent.Type.KeyPress:

            if (
                event.key()
                in (Qt.Key_Return, Qt.Key_Enter)
                and not event.modifiers()
            ):
                self.send_message()
                return True

        return super().eventFilter(obj, event)

    # ========================================================
    # CHAT DISPLAY
    # ========================================================

    # Every chat entry is written through _append_html, which parks the caret
    # at the end of the document first. QTextEdit.append() leaves the caret where
    # it was, and QTextEdit.insertPlainText() writes at the caret: that is how
    # the streaming answer ended up inside the text that was just typed.

    def _append_html(self, html: str) -> None:

        if not self.chat_view.document().isEmpty():
            # Turns are separated by a line break, but the log must not start
            # with an empty line.
            html = f"<br>{html}"

        self.scroll_chat_to_bottom()

        cursor = self.chat_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertHtml(html)

        self.scroll_chat_to_bottom()

    def append_system_message(self, text: str) -> None:

        self._append_html(f"<br><b>System:</b> {escape(text)}")

    def append_user_message(self, text: str) -> None:

        self._append_html(f"<br><b>You:</b> {escape(text)}")

    def begin_reply_label(self) -> None:
        """Opens the assistant's turn, on its own line."""
        self._append_html("<br><b>Historia:</b> ")

    def scroll_chat_to_bottom(self) -> None:

        cursor = self.chat_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.chat_view.setTextCursor(cursor)

    # ========================================================
    # RESET CHAT
    # ========================================================

    def reset_chat(self) -> None:

        self.tts.stop()
        self._pcm_reset()

        self.messages = []

        self.chat_view.clear()
        self.append_system_message("Chat reset.")

    def _pcm_reset(self) -> None:
        # Kept for parity with the PC window (the desktop version
        # flushes the audio buffer here).
        pass

    # ========================================================
    # LONG-TERM MEMORY (no backend on Android yet)
    # ========================================================

    def on_memory_toggled(self, state: int) -> None:
        self.system_options["memory_enabled"] = (
            state == Qt.CheckState.Checked.value
        )
        self.save_system_options()

    @staticmethod
    def _message_text(message: ChatMessage) -> str:
        content = message.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            return " ".join(parts)
        return str(content or "")

    def _latest_user_text(self) -> str:
        for message in reversed(self.messages):
            if message.role == "user":
                return self._message_text(message)
        return ""

    def _retrieve_memories(self, query: str) -> str:
        """No LanceDB backend on Android yet - always nothing to offer."""
        if not self._memory_available:
            return ""
        return ""

    def _start_memory_check(self, user_text: str, reply_text: str) -> None:
        """The background memory check runs with the later database
        port; on Android this is a no-op."""
        return

    # ========================================================
    # CHAT INSTRUCTIONS
    # ========================================================

    def toggle_chat_instructions(self, checked: bool = False) -> None:

        self._instructions_open = self.instructions_button.isChecked()

        if self._instructions_open:
            self.instructions_panel.show()
        else:
            self.instructions_panel.hide()

    def clear_chat_instructions(self) -> None:
        self.instructions_edit.clear()

    # ========================================================
    # VOICE (not available on Android yet)
    # ========================================================

    def toggle_voice_capture(self) -> None:
        self.append_system_message(
            "Voice input is not available on Android yet."
        )

    # ========================================================
    # SCREENSHOT (not available on Android yet)
    # ========================================================

    def manual_screenshot_send(self) -> None:
        self.append_system_message(
            "Screenshot vision is not available on Android yet."
        )

    # ========================================================
    # TTS ERROR
    # ========================================================

    def handle_tts_error(self, message: str) -> None:
        self.append_system_message(f"Text-to-speech failed: {message}")

    # ========================================================
    # SEND MESSAGE
    # ========================================================

    def send_message(self) -> None:

        text = self.input_box.toPlainText().strip()

        if not text:
            return

        self.tts.stop()
        self._pcm_reset()

        self.input_box.clear()

        self.append_user_message(text)
        self.messages.append(ChatMessage("user", text))

        self.begin_reply_label()

        self._set_buttons_busy(True)

        self._start_chat_worker(self._build_request_history())

    # ========================================================
    # REQUEST HISTORY
    # ========================================================

    def _build_request_history(self) -> list[dict]:

        """Build the message list for the next request.

        Mirrors the PC version: the session instructions from the
        Chat Instructions panel are read fresh on every message and
        added as an extra system message. The memory block is always
        empty on Android (no database yet).
        """

        history_dicts = [
            {"role": m.role, "content": m.content}
            for m in self.messages
        ]

        extra_system: list[dict] = []

        memory_block = self._retrieve_memories(self._latest_user_text())
        if memory_block:
            extra_system.append(
                {"role": "system", "content": memory_block}
            )

        instruction = self.instructions_edit.toPlainText().strip()
        if instruction:
            extra_system.append(
                {"role": "system", "content": instruction}
            )

        for offset, block in enumerate(extra_system):
            history_dicts.insert(1 + offset, block)

        return history_dicts

    # ========================================================
    # CHAT WORKER
    # ========================================================

    def _start_chat_worker(self, history_dicts: list[dict]) -> None:

        self.worker = ChatWorker(self.client, history_dicts)

        self.worker.token_received.connect(self.handle_token)
        self.worker.finished_with_reply.connect(self.handle_reply)
        self.worker.failed.connect(self.handle_error)
        self.worker.finished.connect(self.worker.deleteLater)

        self.worker.start()

    # ========================================================
    # TOKEN
    # ========================================================

    def handle_token(self, token: str) -> None:

        # Caret first, then write: insertPlainText always writes at the caret,
        # so the answer can never land in the middle of another turn.
        self.scroll_chat_to_bottom()
        self.chat_view.insertPlainText(token)
        self.scroll_chat_to_bottom()

        if self.system_options.get("tts_enabled", True):
            self.tts.feed_text(token)

    # ========================================================
    # REPLY
    # ========================================================

    def handle_reply(self, reply: str) -> None:

        self.messages.append(ChatMessage("assistant", reply))

        self.tts.finish_response()

        self._set_buttons_busy(False)

        self.worker = None

        # Long-term memory: no-op on Android (no database yet).
        user_message = next(
            (m for m in reversed(self.messages) if m.role == "user"),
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

    def handle_error(self, message: str) -> None:

        self.tts.stop()

        self.append_system_message(f"Request failed: {message}")
        self._set_buttons_busy(False)

        self.worker = None

    # ========================================================
    # BUTTON STATES
    # ========================================================

    def _set_buttons_busy(self, busy: bool) -> None:

        enabled = not busy

        self.send_button.setEnabled(enabled)
        self.voice_button.setEnabled(enabled)
        self.screenshot_button.setEnabled(enabled)
        self.reset_button.setEnabled(enabled)

    # ========================================================
    # CLOSE
    # ========================================================

    def closeEvent(self, event) -> None:

        self.tts.stop()

        if self.worker is not None and self.worker.isRunning():
            self.worker.requestInterruption()
            self.worker.wait(2000)

        event.accept()

    # ========================================================
    # OPTIONS & CONFIGURATION
    # ========================================================

    def on_llm_base_url_changed(self) -> None:
        self.system_options["llm_base_url"] = (
            self.llm_base_url_edit.text().strip()
            or DEFAULT_LLM_BASE_URL
        )
        self._apply_llm_config()
        self.save_system_options()

    def on_llm_model_changed(self) -> None:
        self.system_options["llm_model"] = (
            self.llm_model_edit.text().strip()
            or DEFAULT_LLM_MODEL
        )
        self._apply_llm_config()
        self.save_system_options()

    def _apply_llm_config(self) -> None:
        """Push the Model Server options into the LLM client so the
        next message uses the new address immediately."""
        config = self._llm_config_from_options()
        self.client.config.base_url = config.base_url
        self.client.config.model = config.model

    def on_tts_toggled(self, state: int) -> None:
        self.system_options["tts_enabled"] = (
            state == Qt.CheckState.Checked.value
        )
        self.save_system_options()

    # --- Web Search API options (same as the PC app) ---

    def on_web_search_api_toggled(self, state: int) -> None:
        enabled = state == Qt.CheckState.Checked.value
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
        # Web search is not part of the Android build: the three widgets stay
        # greyed out no matter what the stored options say.
        self.web_search_api_checkbox.setEnabled(False)
        self.web_search_provider_combo.setEnabled(False)
        self.web_search_api_key_edit.setEnabled(False)

        provider_key = self.web_search_provider_combo.currentData()
        provider_cls = SEARCH_PROVIDERS.get(provider_key or "")
        if provider_cls is not None:
            self.web_search_key_label.setText(provider_cls.api_key_label)
            self.web_search_api_key_edit.setPlaceholderText(
                provider_cls.api_key_placeholder
            )

    def apply_web_search_options(self) -> None:
        """Push the web-search options into the agent's SafeWebTool."""
        if getattr(self, "agent", None) is None:
            return

        self.agent.web.use_search_api = bool(
            self.system_options.get("web_search_api_enabled", False)
        )
        self.agent.web.search_provider = str(
            self.system_options.get("web_search_provider", "tavily")
        )
        self.agent.web.search_api_key = str(
            self.system_options.get("web_search_api_key", "")
        )

    # ========================================================
    # CHARACTER CUSTOMIZATION
    # ========================================================

    def _load_selected_character_dir(self) -> Path | None:
        value = self.character_customization.get("character_folder")
        if not value:
            return None

        path = Path(str(value))
        if not path.is_absolute():
            path = self.project_root_path / path

        return path

    @staticmethod
    def _select_combo_by_data(combo: QComboBox, data: str) -> None:
        index = combo.findData(data)
        if index >= 0:
            combo.setCurrentIndex(index)

    def populate_character_folder_combo(self) -> None:
        """List every character folder found in the bundled avatar/.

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

    def _sync_character_status(self) -> None:
        if self.selected_character_dir is not None:
            character_text = str(self.selected_character_dir)
        else:
            character_text = str(self.client.active_character_dir)

        self.character_status_label.setText(
            f"Active character folder:\n{character_text}"
        )

    def on_character_folder_changed(self, index: int) -> None:
        if index < 0:
            return

        data = self.character_folder_combo.itemData(index)
        if not data:
            return

        folder = Path(str(data))
        self.selected_character_dir = folder

        self.client.character_dir = folder

        self._save_selected_character_folder()
        self._sync_character_status()

        if not folder.is_dir():
            QMessageBox.warning(
                self,
                "Character folder",
                f"Character folder not found:\n{folder}\n\n"
                "Messages will fail until another character is "
                "selected.",
            )

    def _save_selected_character_folder(self) -> None:
        if self.selected_character_dir is None:
            self.character_customization.pop("character_folder", None)
        else:
            folder = Path(self.selected_character_dir)
            try:
                self.character_customization["character_folder"] = (
                    folder.relative_to(self.project_root_path).as_posix()
                )
            except ValueError:
                self.character_customization["character_folder"] = (
                    str(folder)
                )

        self.save_character_customization()

    # ========================================================
    # SAVE / LOAD CONFIG
    # ========================================================

    def save_system_options(self) -> None:
        try:
            with open(
                self.system_options_file,
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(self.system_options, f)
        except Exception as e:
            print(f"Error saving system options: {e}")

    def save_character_customization(self) -> None:
        try:
            with open(
                self.character_customization_file,
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(self.character_customization, f)
        except Exception as e:
            print(f"Error saving character customization: {e}")


# ============================================================
# RUN
# ============================================================

def run_app() -> None:

    app = QApplication([])

    # Needed before QStandardPaths-based paths are resolved.
    app.setApplicationName("Historia-chan")
    app.setOrganizationName("Historia")

    window = AndroidChatWindow()

    window.show()

    app.exec()


if __name__ == "__main__":
    run_app()
