"""Dedicated ``llama.cpp`` configuration sub-tab for Historia-chan Options.

Supports both:
  * **Managed Local llama.cpp**: Historia launches ``llama-server`` on demand,
    pre-warms on user input/PTT/vision, and unloads it after an idle timeout
    (or keeps it always open, or unloads right after each reply).
  * **External llama.cpp Server**: Connects to an already-running local or LAN
    OpenAI-compatible ``llama.cpp`` server URL.
"""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from llm.server_manager import (
    DEFAULT_CTX_SIZE,
    DEFAULT_EXTERNAL_BASE_URL,
    DEFAULT_HOST,
    DEFAULT_IDLE_TIMEOUT_MINUTES,
    DEFAULT_MODEL_NAME,
    DEFAULT_PORT,
    DEFAULT_VRAM_RESERVE_MB,
    LlamaServerStatus,
    MODE_EXTERNAL,
    MODE_MANAGED,
    POLICY_ALWAYS_OPEN,
    POLICY_IDLE,
    POLICY_IMMEDIATE,
    STATE_ERROR,
    STATE_EXTERNAL,
    STATE_RUNNING,
    STATE_STARTING,
    STATE_STOPPED,
    STATE_STOPPING,
    detect_default_llama_server,
)


def _format_countdown(seconds: float | None) -> str:
    if seconds is None:
        return ""
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    if mins > 0:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


class LlamaOptionsTab(QWidget):
    """Options -> ``llama.cpp`` sub-tab widget."""

    options_changed = Signal(dict)
    start_requested = Signal()
    unload_requested = Signal()
    restart_requested = Signal()

    def __init__(
        self,
        options: dict,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._loading = True

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setObjectName("llamaScrollArea")

        content = QWidget()
        content.setObjectName("llamaScrollContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        # ----------------------------------------------------
        # 1. LIVE STATUS & QUICK ACTIONS
        # ----------------------------------------------------
        status_card = QWidget()
        status_card.setObjectName("llamaStatusCard")
        status_layout = QHBoxLayout(status_card)
        status_layout.setContentsMargins(12, 10, 12, 10)
        status_layout.setSpacing(8)

        self.status_label = QLabel("Status: External server")
        self.status_label.setObjectName("llamaStatusLabel")
        self.status_label.setWordWrap(True)

        self.start_btn = QPushButton("Load Now")
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.clicked.connect(self.start_requested.emit)

        self.unload_btn = QPushButton("Unload Now")
        self.unload_btn.setObjectName("llamaUnloadBtn")
        self.unload_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.unload_btn.clicked.connect(self.unload_requested.emit)

        self.restart_btn = QPushButton("Restart")
        self.restart_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.restart_btn.clicked.connect(self.restart_requested.emit)

        status_layout.addWidget(self.status_label, 1)
        status_layout.addWidget(self.start_btn)
        status_layout.addWidget(self.unload_btn)
        status_layout.addWidget(self.restart_btn)
        layout.addWidget(status_card)

        # ----------------------------------------------------
        # 2. CONNECTION MODE
        # ----------------------------------------------------
        mode_label = QLabel("LLM Server Mode")
        mode_label.setObjectName("llamaSectionTitle")

        self.mode_combo = QComboBox()
        self.mode_combo.addItem(
            "Managed Local llama.cpp (Auto-open & Unload when idle)",
            MODE_MANAGED,
        )
        self.mode_combo.addItem(
            "External llama.cpp Server (Already running / Network URL)",
            MODE_EXTERNAL,
        )

        layout.addWidget(mode_label)
        layout.addWidget(self.mode_combo)

        # ----------------------------------------------------
        # 3. EXTERNAL SERVER SETTINGS
        # ----------------------------------------------------
        self.external_container = QWidget()
        ext_layout = QVBoxLayout(self.external_container)
        ext_layout.setContentsMargins(0, 4, 0, 4)
        ext_layout.setSpacing(6)

        ext_url_label = QLabel("External llama.cpp Server URL")
        self.external_url_edit = QLineEdit()
        self.external_url_edit.setPlaceholderText(DEFAULT_EXTERNAL_BASE_URL)

        ext_model_label = QLabel("Model Name (optional, sent in API payload)")
        self.external_model_edit = QLineEdit()
        self.external_model_edit.setPlaceholderText(DEFAULT_MODEL_NAME)

        ext_hint = QLabel(
            "Historia connects to an already-running llama.cpp server at this URL "
            "and does not start or stop it."
        )
        ext_hint.setObjectName("llamaHintLabel")
        ext_hint.setWordWrap(True)

        ext_layout.addWidget(ext_url_label)
        ext_layout.addWidget(self.external_url_edit)
        ext_layout.addWidget(ext_model_label)
        ext_layout.addWidget(self.external_model_edit)
        ext_layout.addWidget(ext_hint)
        layout.addWidget(self.external_container)

        # ----------------------------------------------------
        # 4. MANAGED LOCAL LLAMA.CPP SETTINGS
        # ----------------------------------------------------
        self.managed_container = QWidget()
        mgd_layout = QVBoxLayout(self.managed_container)
        mgd_layout.setContentsMargins(0, 4, 0, 4)
        mgd_layout.setSpacing(8)

        # Executable path
        exe_label = QLabel("llama-server Executable Path")
        exe_row = QHBoxLayout()
        exe_row.setSpacing(6)
        self.server_path_edit = QLineEdit()
        self.server_path_edit.setPlaceholderText(
            r"C:\path\to\llama-server.exe" if os.name == "nt" else "/usr/local/bin/llama-server"
        )
        self.browse_server_btn = QPushButton("Browse...")
        self.browse_server_btn.clicked.connect(self._browse_server_executable)
        self.detect_server_btn = QPushButton("Auto-Detect")
        self.detect_server_btn.setToolTip("Look for llama-server on system PATH")
        self.detect_server_btn.clicked.connect(self._auto_detect_server)
        exe_row.addWidget(self.server_path_edit, 1)
        exe_row.addWidget(self.browse_server_btn)
        exe_row.addWidget(self.detect_server_btn)

        # Model GGUF path
        model_label = QLabel("Model File (.gguf)")
        model_row = QHBoxLayout()
        model_row.setSpacing(6)
        self.model_path_edit = QLineEdit()
        self.model_path_edit.setPlaceholderText(r"C:\models\your-model.gguf")
        self.browse_model_btn = QPushButton("Browse...")
        self.browse_model_btn.clicked.connect(self._browse_model_file)
        model_row.addWidget(self.model_path_edit, 1)
        model_row.addWidget(self.browse_model_btn)

        # mmproj GGUF path (optional)
        mmproj_label = QLabel("Vision Projector (--mmproj, optional)")
        mmproj_row = QHBoxLayout()
        mmproj_row.setSpacing(6)
        self.mmproj_path_edit = QLineEdit()
        self.mmproj_path_edit.setPlaceholderText("Leave empty if not using a vision projector")
        self.browse_mmproj_btn = QPushButton("Browse...")
        self.browse_mmproj_btn.clicked.connect(self._browse_mmproj_file)
        self.clear_mmproj_btn = QPushButton("Clear")
        self.clear_mmproj_btn.clicked.connect(self._clear_mmproj)
        mmproj_row.addWidget(self.mmproj_path_edit, 1)
        mmproj_row.addWidget(self.browse_mmproj_btn)
        mmproj_row.addWidget(self.clear_mmproj_btn)

        mmproj_hint = QLabel(
            "Select the matching mmproj .gguf file for multimodal models so "
            "screenshot and pasted-image vision works automatically."
        )
        mmproj_hint.setObjectName("llamaHintLabel")
        mmproj_hint.setWordWrap(True)

        # MTP draft model GGUF path (optional)
        mtp_label = QLabel("MTP Draft Model (--spec-draft-model, optional)")
        mtp_row = QHBoxLayout()
        mtp_row.setSpacing(6)
        self.mtp_path_edit = QLineEdit()
        self.mtp_path_edit.setPlaceholderText("Leave empty if not using an MTP draft model")
        self.browse_mtp_btn = QPushButton("Browse...")
        self.browse_mtp_btn.clicked.connect(self._browse_mtp_file)
        self.clear_mtp_btn = QPushButton("Clear")
        self.clear_mtp_btn.clicked.connect(self._clear_mtp)
        mtp_row.addWidget(self.mtp_path_edit, 1)
        mtp_row.addWidget(self.browse_mtp_btn)
        mtp_row.addWidget(self.clear_mtp_btn)

        mtp_hint = QLabel(
            "Select the matching MTP .gguf draft model for faster generation "
            "via speculative decoding (passes --spec-draft-model and --spec-type draft-mtp "
            "unless overridden in extra CLI arguments)."
        )
        mtp_hint.setObjectName("llamaHintLabel")
        mtp_hint.setWordWrap(True)

        # Host / Port / Context / GPU Layers grid
        params_grid = QGridLayout()
        params_grid.setHorizontalSpacing(10)
        params_grid.setVerticalSpacing(6)

        self.host_edit = QLineEdit()
        self.host_edit.setPlaceholderText(DEFAULT_HOST)

        self.port_spin = QSpinBox()
        self.port_spin.setRange(1, 65535)

        self.ctx_spin = QSpinBox()
        self.ctx_spin.setRange(0, 1048576)
        self.ctx_spin.setSingleStep(1024)
        self.ctx_spin.setSpecialValueText("Server Default")

        self.ngl_spin = QSpinBox()
        self.ngl_spin.setRange(-1, 9999)
        self.ngl_spin.setSpecialValueText("Auto (Default)")
        self.ngl_spin.setToolTip(
            "Number of model layers offloaded to GPU (-ngl). "
            "Leave on 'Auto' to let llama-server decide, or set e.g. 99 for all layers."
        )

        params_grid.addWidget(QLabel("Host"), 0, 0)
        params_grid.addWidget(QLabel("Port"), 0, 1)
        params_grid.addWidget(QLabel("Context Size (-c)"), 0, 2)
        params_grid.addWidget(QLabel("GPU Layers (-ngl)"), 0, 3)

        params_grid.addWidget(self.host_edit, 1, 0)
        params_grid.addWidget(self.port_spin, 1, 1)
        params_grid.addWidget(self.ctx_spin, 1, 2)
        params_grid.addWidget(self.ngl_spin, 1, 3)

        # Free VRAM Headroom (--fit-target)
        vram_row = QHBoxLayout()
        vram_row.setSpacing(10)
        vram_label = QLabel("Keep Free VRAM (--fit-target):")
        self.vram_reserve_spin = QDoubleSpinBox()
        self.vram_reserve_spin.setRange(0.0, 64.0)
        self.vram_reserve_spin.setSingleStep(0.5)
        self.vram_reserve_spin.setDecimals(1)
        self.vram_reserve_spin.setSuffix(" GB")
        self.vram_reserve_spin.setSpecialValueText("Default (1.0 GB)")
        self.vram_reserve_spin.setToolTip(
            "Target free VRAM margin left unused by llama-server (--fit on --fit-target <MiB>).\n"
            "Example: set 2.0 GB on a 16 GB GPU so your desktop, browser, games, and 3D avatar\n"
            "always have at least 2 GB of VRAM headroom. Keep GPU Layers on 'Auto (Default)'."
        )
        vram_row.addWidget(vram_label)
        vram_row.addWidget(self.vram_reserve_spin)
        vram_row.addStretch(1)

        self.vram_reserve_hint = QLabel("")
        self.vram_reserve_hint.setObjectName("llamaHintLabel")
        self.vram_reserve_hint.setWordWrap(True)

        # Extra CLI args
        extra_label = QLabel("Extra llama-server CLI Arguments (optional)")
        self.extra_args_edit = QLineEdit()
        self.extra_args_edit.setPlaceholderText(
            "e.g. --flash-attn on --cache-type-k q8_0 --jinja"
        )

        # Lifecycle & Unload Policy
        lifecycle_title = QLabel("Auto-Open, Idle Unload & Pre-Warming")
        lifecycle_title.setObjectName("llamaSectionTitle")

        policy_row = QHBoxLayout()
        policy_row.setSpacing(10)

        self.policy_combo = QComboBox()
        self.policy_combo.addItem("Auto-unload after idle timeout", POLICY_IDLE)
        self.policy_combo.addItem("Keep always open (never auto-unload)", POLICY_ALWAYS_OPEN)
        self.policy_combo.addItem("Unload immediately after reply", POLICY_IMMEDIATE)

        self.idle_label = QLabel("Idle timeout:")
        self.idle_minutes_spin = QSpinBox()
        self.idle_minutes_spin.setRange(1, 240)
        self.idle_minutes_spin.setSuffix(" min")

        policy_row.addWidget(self.policy_combo, 1)
        policy_row.addWidget(self.idle_label)
        policy_row.addWidget(self.idle_minutes_spin)

        self.prewarm_checkbox = QCheckBox(
            "Pre-warm LLM when I press Push-to-Talk, start typing, or capture a screenshot"
        )
        prewarm_hint = QLabel(
            "Pre-warming starts loading the model into VRAM as soon as you begin "
            "speaking or typing, hiding most of the 5-10s load time before you send. "
            "You can also click 'Unload Now' anytime in the top bar, Mini Panel, or tray."
        )
        prewarm_hint.setObjectName("llamaHintLabel")
        prewarm_hint.setWordWrap(True)

        # Server Logs
        log_header = QHBoxLayout()
        log_title = QLabel("llama-server Output Log")
        log_title.setObjectName("llamaSectionTitle")
        self.clear_log_btn = QPushButton("Clear Log")
        self.clear_log_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_log_btn.clicked.connect(self._clear_logs)
        log_header.addWidget(log_title)
        log_header.addStretch(1)
        log_header.addWidget(self.clear_log_btn)

        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setObjectName("llamaLogView")
        self.log_view.setMinimumHeight(130)
        self.log_view.setMaximumHeight(220)

        mgd_layout.addWidget(exe_label)
        mgd_layout.addLayout(exe_row)
        mgd_layout.addWidget(model_label)
        mgd_layout.addLayout(model_row)
        mgd_layout.addWidget(mmproj_label)
        mgd_layout.addLayout(mmproj_row)
        mgd_layout.addWidget(mmproj_hint)
        mgd_layout.addWidget(mtp_label)
        mgd_layout.addLayout(mtp_row)
        mgd_layout.addWidget(mtp_hint)
        mgd_layout.addLayout(params_grid)
        mgd_layout.addLayout(vram_row)
        mgd_layout.addWidget(self.vram_reserve_hint)
        mgd_layout.addWidget(extra_label)
        mgd_layout.addWidget(self.extra_args_edit)
        mgd_layout.addWidget(lifecycle_title)
        mgd_layout.addLayout(policy_row)
        mgd_layout.addWidget(self.prewarm_checkbox)
        mgd_layout.addWidget(prewarm_hint)
        mgd_layout.addLayout(log_header)
        mgd_layout.addWidget(self.log_view)

        layout.addWidget(self.managed_container)
        layout.addStretch(1)

        scroll.setWidget(content)
        outer.addWidget(scroll)

        self.setStyleSheet(
            """
            QScrollArea#llamaScrollArea, QWidget#llamaScrollContent {
                background: transparent;
            }
            QWidget#llamaStatusCard {
                background: #171a22;
                border: 1px solid #2d3340;
                border-radius: 10px;
            }
            QLabel#llamaStatusLabel {
                font-size: 13px;
                font-weight: 600;
                color: #cfd5e0;
                background: transparent;
            }
            QLabel#llamaStatusLabel[llmState="running"] {
                color: #9bf7e8;
            }
            QLabel#llamaStatusLabel[llmState="starting"] {
                color: #ffd580;
            }
            QLabel#llamaStatusLabel[llmState="error"] {
                color: #ff8d8d;
            }
            QLabel#llamaStatusLabel[llmState="stopped"] {
                color: #9aa2b1;
            }
            QLabel#llamaSectionTitle {
                color: #b8fff5;
                font-size: 13px;
                font-weight: 600;
                margin-top: 4px;
            }
            QLabel#llamaHintLabel {
                color: #8f97a6;
                font-size: 12px;
            }
            QPushButton#llamaUnloadBtn {
                background: #2e1f24;
                color: #ffd6dc;
                border: 1px solid #6b3b44;
            }
            QPushButton#llamaUnloadBtn:hover:enabled {
                background: #46262f;
                border-color: #ff8d9e;
                color: #ffffff;
            }
            QPushButton#llamaUnloadBtn:disabled {
                background: #17191e;
                color: #6b717c;
                border-color: #2a2e38;
            }
            QTextEdit#llamaLogView {
                background: #0d0f14;
                color: #cfd5e0;
                border: 1px solid #2a2f3a;
                border-radius: 8px;
                padding: 6px;
                font-family: Consolas, "Courier New", monospace;
                font-size: 11px;
            }
            """
        )

        self.load_from_options(options)
        self._connect_signals()
        self._loading = False
        self._sync_visibility()

    # --------------------------------------------------------
    # INITIALIZATION & SIGNAL WIRING
    # --------------------------------------------------------

    def load_from_options(self, options: dict) -> None:
        self._loading = True
        try:
            mode = str(options.get("llm_mode", MODE_EXTERNAL)).strip().lower()
            idx = self.mode_combo.findData(mode)
            self.mode_combo.setCurrentIndex(idx if idx >= 0 else 1)

            self.external_url_edit.setText(
                str(options.get("llm_base_url", DEFAULT_EXTERNAL_BASE_URL))
            )
            self.external_model_edit.setText(
                str(options.get("llm_model", DEFAULT_MODEL_NAME))
            )

            self.server_path_edit.setText(
                str(options.get("llm_server_path", ""))
            )
            self.model_path_edit.setText(
                str(options.get("llm_model_path", ""))
            )
            self.mmproj_path_edit.setText(
                str(options.get("llm_mmproj_path", ""))
            )
            self.mtp_path_edit.setText(
                str(options.get("llm_mtp_path", ""))
            )
            self.host_edit.setText(
                str(options.get("llm_server_host", DEFAULT_HOST))
            )
            try:
                self.port_spin.setValue(int(options.get("llm_server_port", DEFAULT_PORT)))
            except (TypeError, ValueError):
                self.port_spin.setValue(DEFAULT_PORT)

            try:
                self.ctx_spin.setValue(int(options.get("llm_ctx_size", DEFAULT_CTX_SIZE)))
            except (TypeError, ValueError):
                self.ctx_spin.setValue(DEFAULT_CTX_SIZE)

            try:
                self.ngl_spin.setValue(int(options.get("llm_gpu_layers", -1)))
            except (TypeError, ValueError):
                self.ngl_spin.setValue(-1)

            try:
                reserve_mb = max(
                    0, int(options.get("llm_vram_reserve_mb", DEFAULT_VRAM_RESERVE_MB))
                )
            except (TypeError, ValueError):
                reserve_mb = DEFAULT_VRAM_RESERVE_MB
            self.vram_reserve_spin.setValue(round(reserve_mb / 1024.0, 1))

            self.extra_args_edit.setText(
                str(options.get("llm_extra_args", ""))
            )

            policy = str(options.get("llm_unload_policy", POLICY_IDLE)).strip().lower()
            p_idx = self.policy_combo.findData(policy)
            self.policy_combo.setCurrentIndex(p_idx if p_idx >= 0 else 0)

            try:
                self.idle_minutes_spin.setValue(
                    int(options.get("llm_idle_timeout_minutes", DEFAULT_IDLE_TIMEOUT_MINUTES))
                )
            except (TypeError, ValueError):
                self.idle_minutes_spin.setValue(DEFAULT_IDLE_TIMEOUT_MINUTES)

            self.prewarm_checkbox.setChecked(
                bool(options.get("llm_prewarm_enabled", True))
            )
        finally:
            self._loading = False
        self._sync_visibility()

    def _connect_signals(self) -> None:
        self.mode_combo.currentIndexChanged.connect(self._on_any_change)
        self.external_url_edit.editingFinished.connect(self._on_any_change)
        self.external_model_edit.editingFinished.connect(self._on_any_change)
        self.server_path_edit.editingFinished.connect(self._on_any_change)
        self.model_path_edit.editingFinished.connect(self._on_any_change)
        self.mmproj_path_edit.editingFinished.connect(self._on_any_change)
        self.mtp_path_edit.editingFinished.connect(self._on_any_change)
        self.host_edit.editingFinished.connect(self._on_any_change)
        self.port_spin.valueChanged.connect(self._on_any_change)
        self.ctx_spin.valueChanged.connect(self._on_any_change)
        self.ngl_spin.valueChanged.connect(self._on_any_change)
        self.vram_reserve_spin.valueChanged.connect(self._on_any_change)
        self.extra_args_edit.editingFinished.connect(self._on_any_change)
        self.policy_combo.currentIndexChanged.connect(self._on_any_change)
        self.idle_minutes_spin.valueChanged.connect(self._on_any_change)
        self.prewarm_checkbox.stateChanged.connect(self._on_any_change)

    def collect_options(self) -> dict:
        return {
            "llm_mode": str(self.mode_combo.currentData() or MODE_EXTERNAL),
            "llm_base_url": self.external_url_edit.text().strip() or DEFAULT_EXTERNAL_BASE_URL,
            "llm_model": self.external_model_edit.text().strip() or DEFAULT_MODEL_NAME,
            "llm_server_path": self.server_path_edit.text().strip(),
            "llm_model_path": self.model_path_edit.text().strip(),
            "llm_mmproj_path": self.mmproj_path_edit.text().strip(),
            "llm_mtp_path": self.mtp_path_edit.text().strip(),
            "llm_server_host": self.host_edit.text().strip() or DEFAULT_HOST,
            "llm_server_port": int(self.port_spin.value()),
            "llm_ctx_size": int(self.ctx_spin.value()),
            "llm_gpu_layers": int(self.ngl_spin.value()),
            "llm_vram_reserve_mb": int(round(self.vram_reserve_spin.value() * 1024)),
            "llm_extra_args": self.extra_args_edit.text().strip(),
            "llm_unload_policy": str(self.policy_combo.currentData() or POLICY_IDLE),
            "llm_idle_timeout_minutes": int(self.idle_minutes_spin.value()),
            "llm_prewarm_enabled": self.prewarm_checkbox.isChecked(),
        }

    def _sync_visibility(self) -> None:
        is_managed = self.mode_combo.currentData() == MODE_MANAGED
        self.external_container.setVisible(not is_managed)
        self.managed_container.setVisible(is_managed)

        policy = self.policy_combo.currentData()
        idle_enabled = is_managed and policy == POLICY_IDLE
        self.idle_label.setEnabled(idle_enabled)
        self.idle_minutes_spin.setEnabled(idle_enabled)

        self.start_btn.setVisible(is_managed)
        self.unload_btn.setVisible(is_managed)
        self.restart_btn.setVisible(is_managed)
        self._update_vram_reserve_hint()

    def _update_vram_reserve_hint(self) -> None:
        reserve_mb = int(round(self.vram_reserve_spin.value() * 1024))
        ngl = int(self.ngl_spin.value())
        if reserve_mb <= 0:
            self.vram_reserve_hint.setText(
                "Uses llama-server's default 1.0 GB VRAM margin. Increase this "
                "(e.g. 2.0 GB) to always keep free VRAM for your desktop, games, "
                "and 3D avatar so VRAM never maxes out."
            )
        elif ngl >= 0:
            self.vram_reserve_hint.setText(
                f"Will pass --fit on --fit-target {reserve_mb} (~{self.vram_reserve_spin.value():.1f} GB free). "
                "Tip: set GPU Layers (-ngl) to 'Auto (Default)' so llama-server can "
                "automatically offload excess layers to RAM to keep that VRAM free."
            )
        else:
            self.vram_reserve_hint.setText(
                f"Will pass --fit on --fit-target {reserve_mb} — leaves at least "
                f"{self.vram_reserve_spin.value():.1f} GB ({reserve_mb} MiB) of VRAM free "
                "by offloading overflow layers to system RAM automatically."
            )

    def _on_any_change(self, *_args) -> None:
        if self._loading:
            return
        self._sync_visibility()
        self.options_changed.emit(self.collect_options())

    # --------------------------------------------------------
    # FILE BROWSERS
    # --------------------------------------------------------

    def _start_dir(self, current_path: str) -> str:
        text = (current_path or "").strip()
        if text:
            p = Path(text)
            if p.is_dir():
                return str(p)
            if p.parent.is_dir():
                return str(p.parent)
        return str(Path.home())

    def _browse_server_executable(self) -> None:
        filt = (
            "Executable Files (*.exe);;All Files (*)"
            if os.name == "nt"
            else "All Files (*)"
        )
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select llama-server Executable",
            self._start_dir(self.server_path_edit.text()),
            filt,
        )
        if path:
            self.server_path_edit.setText(path)
            self._on_any_change()

    def _auto_detect_server(self) -> None:
        found = detect_default_llama_server()
        if found:
            self.server_path_edit.setText(found)
            self._on_any_change()
        else:
            self.append_log(
                "[historia] Could not find llama-server on PATH. Please browse to llama-server.exe."
            )

    def _browse_model_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select GGUF Model File",
            self._start_dir(self.model_path_edit.text()),
            "GGUF Models (*.gguf);;All Files (*)",
        )
        if path:
            self.model_path_edit.setText(path)
            self._on_any_change()

    def _browse_mmproj_file(self) -> None:
        initial = self.mmproj_path_edit.text().strip() or self.model_path_edit.text().strip()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Vision Projector (--mmproj) GGUF File",
            self._start_dir(initial),
            "GGUF Files (*.gguf);;All Files (*)",
        )
        if path:
            self.mmproj_path_edit.setText(path)
            self._on_any_change()

    def _clear_mmproj(self) -> None:
        if self.mmproj_path_edit.text():
            self.mmproj_path_edit.clear()
            self._on_any_change()

    def _browse_mtp_file(self) -> None:
        initial = self.mtp_path_edit.text().strip() or self.model_path_edit.text().strip()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select MTP Draft Model (--spec-draft-model) GGUF File",
            self._start_dir(initial),
            "GGUF Files (*.gguf);;All Files (*)",
        )
        if path:
            self.mtp_path_edit.setText(path)
            self._on_any_change()

    def _clear_mtp(self) -> None:
        if self.mtp_path_edit.text():
            self.mtp_path_edit.clear()
            self._on_any_change()

    # --------------------------------------------------------
    # LIVE STATUS & LOG UPDATES
    # --------------------------------------------------------

    def update_status(self, status: LlamaServerStatus) -> None:
        if not status.is_managed:
            text = f"Status: {status.detail}"
        elif status.state == STATE_RUNNING:
            if status.active_leases > 0:
                text = "Status: Ready (in use)"
            elif status.policy == POLICY_ALWAYS_OPEN:
                text = "Status: Ready (Always Open)"
            elif status.idle_remaining_seconds is not None:
                countdown = _format_countdown(status.idle_remaining_seconds)
                text = f"Status: Ready — auto-unload in {countdown}"
            else:
                text = f"Status: {status.detail}"
        else:
            text = f"Status: {status.detail}"

        self.status_label.setText(text)
        self.status_label.setProperty("llmState", status.state)
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)

        is_managed = status.is_managed
        self.start_btn.setVisible(is_managed)
        self.unload_btn.setVisible(is_managed)
        self.restart_btn.setVisible(is_managed)

        if is_managed:
            can_start = status.state in (STATE_STOPPED, STATE_ERROR)
            can_unload = status.state in (STATE_RUNNING, STATE_STARTING)
            can_restart = status.state in (STATE_RUNNING, STATE_STOPPED, STATE_ERROR)
            self.start_btn.setEnabled(can_start)
            self.unload_btn.setEnabled(can_unload)
            self.restart_btn.setEnabled(can_restart)

    def append_log(self, line: str) -> None:
        if not line:
            return
        self.log_view.append(line)
        cursor = self.log_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.log_view.setTextCursor(cursor)

    def _clear_logs(self) -> None:
        self.log_view.clear()
