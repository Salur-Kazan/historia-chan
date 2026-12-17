"""Reusable LanceDB Memory Workbench & Recall Debugger widget.

Designed to work in two places with zero duplicated logic:
1. Embedded inside Historia-chan's Options page as the **Memory Options**
   sub-tab (sharing ``ChatWindow.memory_store`` and syncing the
   ``memory_enabled`` setting).
2. Launched standalone outside Historia-chan via
   ``python -m tools.memory_workbench`` or ``python memory_workbench.py``
   without starting the LLM, TTS, STT, Vision, Minecraft, or 3D viewer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from memory.store import (
    CATEGORY_DESCRIPTIONS,
    MEMORY_CATEGORIES,
    Memory,
    MemoryStore,
    default_database_root,
)

CATEGORY_COLORS: dict[str, str] = {
    "USER_FACT": "#8be9fd",
    "USER_PREFERENCE": "#b8fff5",
    "PROJECT": "#bd93f9",
    "RELATIONSHIP": "#ff92c2",
    "IMPORTANT_EVENT": "#f2c37c",
    "GOAL": "#98f59a",
    "NOSTALGIA": "#ffd6a5",
}

MEMORY_WORKBENCH_STYLESHEET = """
QWidget#memoryWorkbench {
    background: #101218;
    color: #eeeeee;
}
QWidget#memoryWorkbench QFrame#wbCard {
    background: #17191f;
    border: 1px solid #2b303b;
    border-radius: 10px;
}
QWidget#memoryWorkbench QLabel#wbTitle {
    color: #ffffff;
    font-size: 14px;
    font-weight: 700;
    background: transparent;
}
QWidget#memoryWorkbench QLabel#wbHint {
    color: #858b99;
    font-size: 11px;
    background: transparent;
}
QWidget#memoryWorkbench QLabel#wbStatus {
    color: #b8fff5;
    font-size: 12px;
    background: transparent;
}
QWidget#memoryWorkbench QLineEdit,
QWidget#memoryWorkbench QSpinBox,
QWidget#memoryWorkbench QPlainTextEdit {
    background: #13151b;
    color: #eeeeee;
    border: 1px solid #30343d;
    border-radius: 8px;
    padding: 6px 8px;
    font-size: 12px;
}
QWidget#memoryWorkbench QLineEdit:focus,
QWidget#memoryWorkbench QSpinBox:focus,
QWidget#memoryWorkbench QPlainTextEdit:focus {
    border: 1px solid #b8fff5;
}
QWidget#memoryWorkbench QComboBox {
    background: #13151b;
    color: #eeeeee;
    border: 1px solid #30343d;
    border-radius: 8px;
    padding: 6px 10px;
    font-size: 12px;
}
QWidget#memoryWorkbench QComboBox:hover {
    background: #1d2027;
}
QWidget#memoryWorkbench QComboBox QAbstractItemView {
    background: #1b1e26;
    color: #eeeeee;
    border: 1px solid #383d49;
    selection-background-color: #282c36;
}
QWidget#memoryWorkbench QPushButton {
    background: #1b1e26;
    color: #eeeeee;
    border: 1px solid #383d49;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 12px;
}
QWidget#memoryWorkbench QPushButton:hover {
    background: #282c36;
}
QWidget#memoryWorkbench QPushButton:pressed {
    background: #343945;
}
QWidget#memoryWorkbench QPushButton:disabled {
    color: #6b717d;
    background: #15171c;
    border-color: #252932;
}
QWidget#memoryWorkbench QPushButton#wbPrimary {
    background: #1f3335;
    border: 1px solid #7ce6d7;
    color: #eafffc;
    font-weight: 600;
}
QWidget#memoryWorkbench QPushButton#wbPrimary:hover {
    background: #274447;
}
QWidget#memoryWorkbench QPushButton#wbDanger {
    background: #2b1a1d;
    border: 1px solid #6b333c;
    color: #ffb3bc;
}
QWidget#memoryWorkbench QPushButton#wbDanger:hover {
    background: #3d2227;
    border-color: #a64a58;
}
QWidget#memoryWorkbench QTabWidget::pane {
    border: 1px solid #2b303b;
    border-radius: 8px;
    background: #12141b;
    top: -1px;
}
QWidget#memoryWorkbench QTabBar::tab {
    background: #17191f;
    color: #858b99;
    border: 1px solid #2b303b;
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 7px 14px;
    margin-right: 4px;
    font-size: 12px;
    font-weight: 600;
}
QWidget#memoryWorkbench QTabBar::tab:selected {
    background: #1f232d;
    color: #b8fff5;
    border-color: #3e4554;
}
QWidget#memoryWorkbench QTabBar::tab:hover:!selected {
    color: #ffffff;
}
QWidget#memoryWorkbench QTableWidget {
    background: #13151b;
    alternate-background-color: #171a22;
    color: #eeeeee;
    border: 1px solid #2b303b;
    border-radius: 8px;
    gridline-color: #232732;
    selection-background-color: #25343c;
    selection-color: #ffffff;
    font-size: 12px;
}
QWidget#memoryWorkbench QHeaderView::section {
    background: #1b1e26;
    color: #9aa2b1;
    border: none;
    border-right: 1px solid #2b303b;
    border-bottom: 1px solid #2b303b;
    padding: 6px 8px;
    font-size: 11px;
    font-weight: 600;
}
QWidget#memoryWorkbench QSplitter::handle {
    background: #232732;
    width: 3px;
    height: 3px;
}
QWidget#memoryWorkbench QCheckBox {
    background: transparent;
    color: #eeeeee;
    font-size: 12px;
    spacing: 8px;
}
QWidget#memoryWorkbench QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #3e4554;
    background: #13151b;
}
QWidget#memoryWorkbench QCheckBox::indicator:hover {
    border-color: #b8fff5;
}
QWidget#memoryWorkbench QCheckBox::indicator:checked {
    background: #7ce6d7;
    border: 1px solid #b8fff5;
}
"""

STANDALONE_WINDOW_STYLESHEET = (
    "QMainWindow { background: #101218; color: #ffffff; }\n"
    "QScrollBar:vertical { background: transparent; width: 7px; margin: 4px; }\n"
    "QScrollBar::handle:vertical { background: rgba(184, 255, 245, 100); border-radius: 3px; min-height: 25px; }\n"
    "QScrollBar::handle:vertical:hover { background: rgba(184, 255, 245, 160); }\n"
    "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }\n"
    + MEMORY_WORKBENCH_STYLESHEET
)


def format_memories_prompt_block(memories: list[Memory]) -> str:
    """Format recalled memories identically to ``ChatWindow._retrieve_memories``."""
    if not memories:
        return ""
    lines = [
        "Relevant long-term memories from earlier "
        "conversations. Use them naturally when they fit; "
        "do not announce them unless asked:"
    ]
    for memory in memories:
        lines.append(f"- [{memory.category}] {memory.content}")
    return "\n".join(lines)


def _format_timestamp(iso_text: str) -> str:
    if not iso_text:
        return "-"
    return iso_text.replace("T", " ").replace("+00:00", " UTC")


def _default_system_options_path() -> Path:
    from app_paths import config_dir
    return config_dir() / "system_options.json"


class MemoryWorkbenchWidget(QWidget):
    """Browse, edit, test recall, deduplicate, and back up LanceDB memories."""

    memory_enabled_changed = Signal(bool)
    memories_modified = Signal()

    def __init__(
        self,
        store: MemoryStore | None = None,
        *,
        standalone: bool = False,
        memory_enabled: bool | None = None,
        system_options_path: Path | None = None,
        on_memory_enabled_changed: Callable[[bool], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("memoryWorkbench")
        self.setStyleSheet(MEMORY_WORKBENCH_STYLESHEET)

        self.standalone = standalone
        self.store = store if store is not None else MemoryStore()
        self.system_options_path = (
            system_options_path
            if system_options_path is not None
            else _default_system_options_path()
        )
        self._external_memory_enabled_cb = on_memory_enabled_changed

        self._all_memories: list[Memory] = []
        self._filtered_memories: list[Memory] = []
        self._editing_memory_id: str | None = None
        self._duplicate_pairs: list[tuple[Memory, Memory, float]] = []
        self._recall_results: list[tuple[Memory, float, float]] = []

        if memory_enabled is None:
            memory_enabled = self._load_memory_enabled_from_disk()

        self._build_ui(memory_enabled=memory_enabled)
        self.refresh_memories(silent=True)

    # ========================================================
    # UI CONSTRUCTION
    # ========================================================

    def _build_ui(self, *, memory_enabled: bool) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # --- Top header card (options + DB stats + global actions) ---
        header_card = QFrame()
        header_card.setObjectName("wbCard")
        header_layout = QVBoxLayout(header_card)
        header_layout.setContentsMargins(12, 10, 12, 10)
        header_layout.setSpacing(6)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        self.memory_enabled_checkbox = QCheckBox(
            "Save new memories automatically after every turn"
        )
        self.memory_enabled_checkbox.setChecked(bool(memory_enabled))
        self.memory_enabled_checkbox.setToolTip(
            "Synced with Historia's top-bar Memory toggle and "
            "config/system_options.json. Reading stored memories always stays on."
        )
        self.memory_enabled_checkbox.stateChanged.connect(
            self._on_memory_enabled_toggled
        )
        top_row.addWidget(self.memory_enabled_checkbox)
        top_row.addStretch()

        if self.standalone:
            self.change_db_button = QPushButton("Change DB Folder...")
            self.change_db_button.clicked.connect(self._choose_db_folder)
            top_row.addWidget(self.change_db_button)

        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.clicked.connect(lambda: self.refresh_memories(silent=False))
        top_row.addWidget(self.refresh_button)

        self.export_button = QPushButton("Export JSON")
        self.export_button.clicked.connect(self._export_json)
        top_row.addWidget(self.export_button)

        self.import_button = QPushButton("Import JSON")
        self.import_button.clicked.connect(self._import_json)
        top_row.addWidget(self.import_button)

        header_layout.addLayout(top_row)

        meta_row = QHBoxLayout()
        meta_row.setSpacing(12)
        self.stats_label = QLabel("Loading memories...")
        self.stats_label.setObjectName("wbStatus")
        meta_row.addWidget(self.stats_label)
        meta_row.addStretch()

        self.db_path_label = QLabel(f"DB: {self.store.root}")
        self.db_path_label.setObjectName("wbHint")
        self.db_path_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        meta_row.addWidget(self.db_path_label)
        header_layout.addLayout(meta_row)

        root.addWidget(header_card)

        # --- Inner sub-tabs ---
        self.inner_tabs = QTabWidget()
        self.inner_tabs.addTab(self._build_browse_tab(), "Browse && Edit")
        self.inner_tabs.addTab(self._build_recall_tab(), "Recall Debugger")
        self.inner_tabs.addTab(
            self._build_duplicates_tab(),
            "Duplicates && Maintenance",
        )
        root.addWidget(self.inner_tabs, stretch=1)

        # --- Bottom status bar ---
        self.status_bar_label = QLabel("")
        self.status_bar_label.setObjectName("wbHint")
        root.addWidget(self.status_bar_label)

    def _build_browse_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Filter bar
        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)

        self.category_filter_combo = QComboBox()
        self.category_filter_combo.setMinimumWidth(190)
        self.category_filter_combo.currentIndexChanged.connect(
            self._apply_filters
        )
        filter_row.addWidget(self.category_filter_combo)

        self.keyword_filter_edit = QLineEdit()
        self.keyword_filter_edit.setPlaceholderText(
            "Filter memories by keyword or ID..."
        )
        self.keyword_filter_edit.setClearButtonEnabled(True)
        self.keyword_filter_edit.textChanged.connect(self._apply_filters)
        filter_row.addWidget(self.keyword_filter_edit, stretch=1)

        self.sort_combo = QComboBox()
        self.sort_combo.addItem("Newest updated", "updated_desc")
        self.sort_combo.addItem("Oldest created", "created_asc")
        self.sort_combo.addItem("Newest created", "created_desc")
        self.sort_combo.addItem("Category", "category_asc")
        self.sort_combo.addItem("A → Z", "content_asc")
        self.sort_combo.currentIndexChanged.connect(self._apply_filters)
        filter_row.addWidget(self.sort_combo)

        self.new_memory_button = QPushButton("+ New Memory")
        self.new_memory_button.setObjectName("wbPrimary")
        self.new_memory_button.clicked.connect(self._start_new_memory)
        filter_row.addWidget(self.new_memory_button)

        layout.addLayout(filter_row)

        # Main splitter: table on left, inspector/editor on right
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Table
        self.memory_table = QTableWidget(0, 4)
        self.memory_table.setHorizontalHeaderLabels(
            ["Category", "Memory", "Updated", "ID"]
        )
        self.memory_table.setAlternatingRowColors(True)
        self.memory_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.memory_table.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self.memory_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.memory_table.verticalHeader().setVisible(False)
        self.memory_table.setWordWrap(False)
        header = self.memory_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        self.memory_table.itemSelectionChanged.connect(
            self._on_table_selection_changed
        )
        splitter.addWidget(self.memory_table)

        # Inspector / Editor card
        editor_card = QFrame()
        editor_card.setObjectName("wbCard")
        editor_layout = QVBoxLayout(editor_card)
        editor_layout.setContentsMargins(12, 12, 12, 12)
        editor_layout.setSpacing(8)

        self.editor_title_label = QLabel("New Memory")
        self.editor_title_label.setObjectName("wbTitle")
        editor_layout.addWidget(self.editor_title_label)

        cat_label = QLabel("Category")
        cat_label.setObjectName("wbHint")
        editor_layout.addWidget(cat_label)

        self.editor_category_combo = QComboBox()
        for category in MEMORY_CATEGORIES:
            self.editor_category_combo.addItem(category, category)
        self.editor_category_combo.currentIndexChanged.connect(
            self._sync_category_description
        )
        editor_layout.addWidget(self.editor_category_combo)

        self.editor_category_desc_label = QLabel("")
        self.editor_category_desc_label.setObjectName("wbHint")
        self.editor_category_desc_label.setWordWrap(True)
        editor_layout.addWidget(self.editor_category_desc_label)

        content_label = QLabel("Memory Content")
        content_label.setObjectName("wbHint")
        editor_layout.addWidget(content_label)

        self.editor_content_edit = QPlainTextEdit()
        self.editor_content_edit.setPlaceholderText(
            "Write one short, self-contained sentence (e.g. User is building "
            "a Victoria 3 Touhou mod)."
        )
        editor_layout.addWidget(self.editor_content_edit, stretch=1)

        self.editor_meta_label = QLabel("ID: (new memory)")
        self.editor_meta_label.setObjectName("wbHint")
        self.editor_meta_label.setWordWrap(True)
        self.editor_meta_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        editor_layout.addWidget(self.editor_meta_label)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)

        self.save_memory_button = QPushButton("Add Memory")
        self.save_memory_button.setObjectName("wbPrimary")
        self.save_memory_button.clicked.connect(self._save_editor)
        btn_row.addWidget(self.save_memory_button)

        self.copy_id_button = QPushButton("Copy ID")
        self.copy_id_button.setEnabled(False)
        self.copy_id_button.clicked.connect(self._copy_selected_id)
        btn_row.addWidget(self.copy_id_button)

        self.delete_memory_button = QPushButton("Delete Selected")
        self.delete_memory_button.setObjectName("wbDanger")
        self.delete_memory_button.setEnabled(False)
        self.delete_memory_button.clicked.connect(self._delete_selected)
        btn_row.addWidget(self.delete_memory_button)

        editor_layout.addLayout(btn_row)

        splitter.addWidget(editor_card)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([560, 360])

        layout.addWidget(splitter, stretch=1)
        self._sync_category_description()
        return tab

    def _build_recall_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        hint = QLabel(
            "Test what Historia's LanceDB vector search recalls for any sample "
            "user message using the exact same feature-hashing embeddings and "
            "prompt formatting as live chat (runs 100% locally on CPU)."
        )
        hint.setObjectName("wbHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        query_row = QHBoxLayout()
        query_row.setSpacing(8)
        self.recall_query_edit = QLineEdit()
        self.recall_query_edit.setPlaceholderText(
            "Type a sample user message (e.g. 'How is my Victoria 3 mod going?')..."
        )
        self.recall_query_edit.returnPressed.connect(self._run_recall_test)
        query_row.addWidget(self.recall_query_edit, stretch=1)

        self.recall_run_button = QPushButton("Run Recall Test")
        self.recall_run_button.setObjectName("wbPrimary")
        self.recall_run_button.clicked.connect(self._run_recall_test)
        query_row.addWidget(self.recall_run_button)
        layout.addLayout(query_row)

        params_row = QHBoxLayout()
        params_row.setSpacing(10)

        params_row.addWidget(QLabel("Scope:"))
        self.recall_scope_combo = QComboBox()
        self.recall_scope_combo.addItem("All Categories (live chat)", None)
        for category in MEMORY_CATEGORIES:
            self.recall_scope_combo.addItem(category, category)
        params_row.addWidget(self.recall_scope_combo)

        params_row.addWidget(QLabel("k / category:"))
        self.recall_k_spin = QSpinBox()
        self.recall_k_spin.setRange(1, 25)
        self.recall_k_spin.setValue(3)
        params_row.addWidget(self.recall_k_spin)

        params_row.addWidget(QLabel("Max total:"))
        self.recall_total_spin = QSpinBox()
        self.recall_total_spin.setRange(1, 50)
        self.recall_total_spin.setValue(8)
        params_row.addWidget(self.recall_total_spin)

        params_row.addStretch()
        self.recall_summary_label = QLabel("")
        self.recall_summary_label.setObjectName("wbHint")
        params_row.addWidget(self.recall_summary_label)
        layout.addLayout(params_row)

        splitter = QSplitter(Qt.Orientation.Vertical)

        self.recall_table = QTableWidget(0, 6)
        self.recall_table.setHorizontalHeaderLabels(
            ["#", "Match %", "Cosine", "L2 Dist", "Category", "Memory"]
        )
        self.recall_table.setAlternatingRowColors(True)
        self.recall_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.recall_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.recall_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.recall_table.verticalHeader().setVisible(False)
        r_header = self.recall_table.horizontalHeader()
        for col in range(5):
            r_header.setSectionResizeMode(
                col, QHeaderView.ResizeMode.ResizeToContents
            )
        r_header.setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.recall_table.cellDoubleClicked.connect(
            self._jump_to_recalled_memory
        )
        splitter.addWidget(self.recall_table)

        prompt_card = QFrame()
        prompt_card.setObjectName("wbCard")
        prompt_layout = QVBoxLayout(prompt_card)
        prompt_layout.setContentsMargins(10, 8, 10, 8)
        prompt_layout.setSpacing(6)

        prompt_hdr = QHBoxLayout()
        prompt_title = QLabel("Exact System-Prompt Block Injected Into Historia")
        prompt_title.setObjectName("wbTitle")
        prompt_hdr.addWidget(prompt_title)
        prompt_hdr.addStretch()
        self.recall_prompt_chars_label = QLabel("0 chars")
        self.recall_prompt_chars_label.setObjectName("wbHint")
        prompt_hdr.addWidget(self.recall_prompt_chars_label)
        prompt_layout.addLayout(prompt_hdr)

        self.recall_prompt_preview = QPlainTextEdit()
        self.recall_prompt_preview.setReadOnly(True)
        self.recall_prompt_preview.setPlaceholderText(
            "Run a recall test above to inspect the exact memory block "
            "Historia will receive (double-click any result row to edit it)."
        )
        prompt_layout.addWidget(self.recall_prompt_preview)

        splitter.addWidget(prompt_card)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([300, 180])

        layout.addWidget(splitter, stretch=1)
        return tab

    def _build_duplicates_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Controls row
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(8)

        ctrl_row.addWidget(QLabel("Similarity threshold:"))
        self.dup_threshold_slider = QSlider(Qt.Orientation.Horizontal)
        self.dup_threshold_slider.setRange(35, 95)
        self.dup_threshold_slider.setValue(60)
        self.dup_threshold_slider.setFixedWidth(180)
        self.dup_threshold_slider.valueChanged.connect(
            lambda v: self.dup_threshold_label.setText(f"{v}%")
        )
        ctrl_row.addWidget(self.dup_threshold_slider)

        self.dup_threshold_label = QLabel("60%")
        self.dup_threshold_label.setObjectName("wbStatus")
        self.dup_threshold_label.setFixedWidth(40)
        ctrl_row.addWidget(self.dup_threshold_label)

        self.dup_scan_button = QPushButton("Scan for Similar Memories")
        self.dup_scan_button.setObjectName("wbPrimary")
        self.dup_scan_button.clicked.connect(self._scan_duplicates)
        ctrl_row.addWidget(self.dup_scan_button)

        ctrl_row.addStretch()
        self.dup_count_label = QLabel("Click Scan to check for duplicates.")
        self.dup_count_label.setObjectName("wbHint")
        ctrl_row.addWidget(self.dup_count_label)
        layout.addLayout(ctrl_row)

        splitter = QSplitter(Qt.Orientation.Vertical)

        self.dup_table = QTableWidget(0, 5)
        self.dup_table.setHorizontalHeaderLabels(
            ["Match %", "Category A", "Memory A", "Category B", "Memory B"]
        )
        self.dup_table.setAlternatingRowColors(True)
        self.dup_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.dup_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.dup_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.dup_table.verticalHeader().setVisible(False)
        d_header = self.dup_table.horizontalHeader()
        d_header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        d_header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        d_header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        d_header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        d_header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.dup_table.itemSelectionChanged.connect(
            self._on_duplicate_selected
        )
        splitter.addWidget(self.dup_table)

        # Resolution panel
        resolve_card = QFrame()
        resolve_card.setObjectName("wbCard")
        resolve_layout = QVBoxLayout(resolve_card)
        resolve_layout.setContentsMargins(10, 10, 10, 10)
        resolve_layout.setSpacing(6)

        compare_row = QHBoxLayout()
        compare_row.setSpacing(10)

        self.dup_a_label = QLabel("Memory A: (select a pair above)")
        self.dup_a_label.setWordWrap(True)
        self.dup_a_label.setObjectName("wbHint")
        compare_row.addWidget(self.dup_a_label, stretch=1)

        self.dup_b_label = QLabel("Memory B: (select a pair above)")
        self.dup_b_label.setWordWrap(True)
        self.dup_b_label.setObjectName("wbHint")
        compare_row.addWidget(self.dup_b_label, stretch=1)
        resolve_layout.addLayout(compare_row)

        merge_lbl = QLabel("Merged text (used if you click Merge):")
        merge_lbl.setObjectName("wbHint")
        resolve_layout.addWidget(merge_lbl)

        self.dup_merge_edit = QPlainTextEdit()
        self.dup_merge_edit.setMaximumHeight(68)
        self.dup_merge_edit.setPlaceholderText(
            "Select a duplicate pair to keep one or merge them into one clean memory..."
        )
        resolve_layout.addWidget(self.dup_merge_edit)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)

        self.dup_keep_a_button = QPushButton("Keep A (Delete B)")
        self.dup_keep_a_button.setEnabled(False)
        self.dup_keep_a_button.clicked.connect(lambda: self._resolve_duplicate("keep_a"))
        action_row.addWidget(self.dup_keep_a_button)

        self.dup_keep_b_button = QPushButton("Keep B (Delete A)")
        self.dup_keep_b_button.setEnabled(False)
        self.dup_keep_b_button.clicked.connect(lambda: self._resolve_duplicate("keep_b"))
        action_row.addWidget(self.dup_keep_b_button)

        self.dup_merge_button = QPushButton("Merge (Update A & Delete B)")
        self.dup_merge_button.setObjectName("wbPrimary")
        self.dup_merge_button.setEnabled(False)
        self.dup_merge_button.clicked.connect(lambda: self._resolve_duplicate("merge"))
        action_row.addWidget(self.dup_merge_button)

        action_row.addStretch()
        resolve_layout.addLayout(action_row)

        splitter.addWidget(resolve_card)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([260, 190])
        layout.addWidget(splitter, stretch=1)

        # Maintenance strip: clear single category
        maint_card = QFrame()
        maint_card.setObjectName("wbCard")
        maint_row = QHBoxLayout(maint_card)
        maint_row.setContentsMargins(10, 8, 10, 8)
        maint_row.setSpacing(8)

        maint_lbl = QLabel("Category Maintenance:")
        maint_lbl.setObjectName("wbHint")
        maint_row.addWidget(maint_lbl)

        self.clear_cat_combo = QComboBox()
        for category in MEMORY_CATEGORIES:
            self.clear_cat_combo.addItem(category, category)
        maint_row.addWidget(self.clear_cat_combo)

        self.clear_cat_button = QPushButton("Clear Category...")
        self.clear_cat_button.setObjectName("wbDanger")
        self.clear_cat_button.clicked.connect(self._clear_selected_category)
        maint_row.addWidget(self.clear_cat_button)
        maint_row.addStretch()
        layout.addWidget(maint_card)

        return tab

    # ========================================================
    # SYNC WITH SYSTEM OPTIONS / HOST WINDOW
    # ========================================================

    def _load_memory_enabled_from_disk(self) -> bool:
        try:
            if self.system_options_path.exists():
                data = json.loads(
                    self.system_options_path.read_text(encoding="utf-8")
                )
                return bool(data.get("memory_enabled", True))
        except Exception:
            pass
        return True

    def _save_memory_enabled_to_disk(self, enabled: bool) -> None:
        try:
            data: dict = {}
            if self.system_options_path.exists():
                data = json.loads(
                    self.system_options_path.read_text(encoding="utf-8")
                )
            data["memory_enabled"] = bool(enabled)
            self.system_options_path.parent.mkdir(parents=True, exist_ok=True)
            self.system_options_path.write_text(
                json.dumps(data), encoding="utf-8"
            )
        except Exception as exc:
            self._set_status(f"Could not save system_options.json: {exc}")

    def set_memory_enabled_state(self, enabled: bool) -> None:
        """Update the checkbox without firing recursive change signals."""
        was_blocked = self.memory_enabled_checkbox.blockSignals(True)
        self.memory_enabled_checkbox.setChecked(bool(enabled))
        self.memory_enabled_checkbox.blockSignals(was_blocked)

    def _on_memory_enabled_toggled(self, state: int) -> None:
        enabled = state == Qt.CheckState.Checked.value
        if self._external_memory_enabled_cb is not None:
            self._external_memory_enabled_cb(enabled)
        elif self.standalone:
            self._save_memory_enabled_to_disk(enabled)
        self.memory_enabled_changed.emit(enabled)
        mode_text = "auto-save ON" if enabled else "read-only mode"
        self._set_status(f"Long-term memory set to {mode_text}.")

    # ========================================================
    # DATA LOADING & FILTERING
    # ========================================================

    def refresh_memories(
        self,
        *,
        silent: bool = False,
        select_id: str | None = None,
    ) -> None:
        """Reload every memory from LanceDB and rebuild the table."""
        keep_id = select_id or self._editing_memory_id
        try:
            self.store.refresh()
            self._all_memories = self.store.list_all()
            counts = self.store.count_by_category()
        except Exception as exc:
            self._set_status(f"Failed to read LanceDB memory store: {exc}")
            return

        total = len(self._all_memories)
        non_empty = sum(1 for c in counts.values() if c > 0)
        self.stats_label.setText(
            f"{total} memor{'y' if total == 1 else 'ies'} across "
            f"{non_empty}/{len(MEMORY_CATEGORIES)} categories"
        )
        self.db_path_label.setText(f"DB: {self.store.root}")

        # Rebuild category filter dropdown while preserving current choice
        current_filter = self.category_filter_combo.currentData()
        was_blocked = self.category_filter_combo.blockSignals(True)
        self.category_filter_combo.clear()
        self.category_filter_combo.addItem(f"All Categories ({total})", None)
        for category in MEMORY_CATEGORIES:
            cnt = counts.get(category, 0)
            self.category_filter_combo.addItem(f"{category} ({cnt})", category)
        idx = self.category_filter_combo.findData(current_filter)
        self.category_filter_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.category_filter_combo.blockSignals(was_blocked)

        self._apply_filters(preserve_id=keep_id)
        if not silent:
            self._set_status(f"Refreshed {total} memories from disk.")

    def _apply_filters(self, *_args, preserve_id: str | None = None) -> None:
        selected_cat = self.category_filter_combo.currentData()
        keyword = self.keyword_filter_edit.text().strip().lower()
        sort_mode = self.sort_combo.currentData() or "updated_desc"

        filtered = [
            m
            for m in self._all_memories
            if (selected_cat is None or m.category == selected_cat)
            and (
                not keyword
                or keyword in m.content.lower()
                or keyword in m.category.lower()
                or keyword in m.id.lower()
            )
        ]

        if sort_mode == "updated_desc":
            filtered.sort(key=lambda m: m.updated_at or m.created_at, reverse=True)
        elif sort_mode == "created_asc":
            filtered.sort(key=lambda m: m.created_at)
        elif sort_mode == "created_desc":
            filtered.sort(key=lambda m: m.created_at, reverse=True)
        elif sort_mode == "category_asc":
            filtered.sort(key=lambda m: (m.category, m.content.lower()))
        elif sort_mode == "content_asc":
            filtered.sort(key=lambda m: m.content.lower())

        self._filtered_memories = filtered

        was_blocked = self.memory_table.blockSignals(True)
        self.memory_table.setRowCount(len(filtered))
        target_row = -1
        for row_idx, mem in enumerate(filtered):
            cat_item = QTableWidgetItem(mem.category)
            cat_item.setForeground(
                QColor(CATEGORY_COLORS.get(mem.category, "#eeeeee"))
            )
            cat_item.setData(Qt.ItemDataRole.UserRole, mem.id)

            content_item = QTableWidgetItem(mem.content)
            content_item.setToolTip(mem.content)

            updated_item = QTableWidgetItem(
                _format_timestamp(mem.updated_at or mem.created_at)
            )
            updated_item.setForeground(QColor("#9aa2b1"))

            id_item = QTableWidgetItem(mem.id[:8])
            id_item.setToolTip(mem.id)
            id_item.setForeground(QColor("#858b99"))

            self.memory_table.setItem(row_idx, 0, cat_item)
            self.memory_table.setItem(row_idx, 1, content_item)
            self.memory_table.setItem(row_idx, 2, updated_item)
            self.memory_table.setItem(row_idx, 3, id_item)

            if preserve_id and mem.id == preserve_id:
                target_row = row_idx

        self.memory_table.blockSignals(was_blocked)

        if target_row >= 0:
            self.memory_table.selectRow(target_row)
            self._load_memory_into_editor(filtered[target_row])
        elif not preserve_id:
            self._sync_selection_buttons()

    def _selected_memories(self) -> list[Memory]:
        rows = sorted({idx.row() for idx in self.memory_table.selectedIndexes()})
        return [
            self._filtered_memories[r]
            for r in rows
            if 0 <= r < len(self._filtered_memories)
        ]

    def _sync_selection_buttons(self) -> None:
        selected = self._selected_memories()
        self.delete_memory_button.setEnabled(bool(selected))
        if len(selected) > 1:
            self.delete_memory_button.setText(f"Delete ({len(selected)})")
        else:
            self.delete_memory_button.setText("Delete Selected")
        self.copy_id_button.setEnabled(self._editing_memory_id is not None)

    def _on_table_selection_changed(self) -> None:
        selected = self._selected_memories()
        if len(selected) == 1:
            self._load_memory_into_editor(selected[0])
        elif len(selected) > 1:
            self._editing_memory_id = None
            self.editor_title_label.setText(
                f"{len(selected)} Memories Selected"
            )
            self.editor_content_edit.clear()
            self.editor_meta_label.setText(
                "Select a single memory to edit, or click Delete to remove "
                "all selected rows."
            )
            self.save_memory_button.setText("Add Memory")
        self._sync_selection_buttons()

    def _sync_category_description(self) -> None:
        cat = self.editor_category_combo.currentData()
        desc = CATEGORY_DESCRIPTIONS.get(str(cat), "")
        self.editor_category_desc_label.setText(desc)

    def _load_memory_into_editor(self, memory: Memory) -> None:
        self._editing_memory_id = memory.id
        self.editor_title_label.setText("Edit Memory")
        idx = self.editor_category_combo.findData(memory.category)
        if idx >= 0:
            self.editor_category_combo.setCurrentIndex(idx)
        self.editor_content_edit.setPlainText(memory.content)
        self.editor_meta_label.setText(
            f"ID: {memory.id}\n"
            f"Created: {_format_timestamp(memory.created_at)}\n"
            f"Updated: {_format_timestamp(memory.updated_at)}"
        )
        self.save_memory_button.setText("Save Changes")
        self._sync_selection_buttons()

    def _start_new_memory(self) -> None:
        self.memory_table.clearSelection()
        self._editing_memory_id = None
        self.editor_title_label.setText("New Memory")
        current_filter = self.category_filter_combo.currentData()
        if current_filter in MEMORY_CATEGORIES:
            idx = self.editor_category_combo.findData(current_filter)
            if idx >= 0:
                self.editor_category_combo.setCurrentIndex(idx)
        self.editor_content_edit.clear()
        self.editor_content_edit.setFocus()
        self.editor_meta_label.setText("ID: (will be generated on save)")
        self.save_memory_button.setText("Add Memory")
        self._sync_selection_buttons()

    def _save_editor(self) -> None:
        category = str(self.editor_category_combo.currentData() or "")
        content = self.editor_content_edit.toPlainText().strip()
        if not content:
            QMessageBox.warning(
                self,
                "Empty Memory",
                "Please enter memory text before saving.",
            )
            return

        try:
            if self._editing_memory_id is None:
                created = self.store.add(category, content)
                self._editing_memory_id = created.id
                self.refresh_memories(silent=True, select_id=created.id)
                self._set_status(f"Added new memory in {category}.")
            else:
                updated = self.store.update(
                    self._editing_memory_id,
                    content,
                    new_category=category,
                )
                if updated is None:
                    QMessageBox.warning(
                        self,
                        "Memory Not Found",
                        "This memory no longer exists on disk. Refreshing.",
                    )
                    self.refresh_memories(silent=True)
                    return
                self.refresh_memories(silent=True, select_id=updated.id)
                self._set_status(f"Updated memory {updated.id[:8]} ({category}).")
            self.memories_modified.emit()
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Save Failed",
                f"Could not save memory:\n{exc}",
            )

    def _delete_selected(self) -> None:
        selected = self._selected_memories()
        if not selected:
            return
        if len(selected) == 1:
            preview = selected[0].content[:120]
            prompt = f"Delete this memory?\n\n[{selected[0].category}] {preview}"
        else:
            prompt = f"Delete {len(selected)} selected memories? This cannot be undone."

        reply = QMessageBox.question(
            self,
            "Confirm Delete",
            prompt,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        removed = 0
        for mem in selected:
            try:
                if self.store.remove(mem.id):
                    removed += 1
            except Exception as exc:
                self._set_status(f"Error deleting {mem.id[:8]}: {exc}")

        self._editing_memory_id = None
        self._start_new_memory()
        self.refresh_memories(silent=True)
        self.memories_modified.emit()
        self._set_status(
            f"Deleted {removed} memor{'y' if removed == 1 else 'ies'}."
        )

    def _copy_selected_id(self) -> None:
        if not self._editing_memory_id:
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self._editing_memory_id)
            self._set_status(f"Copied ID {self._editing_memory_id} to clipboard.")

    # ========================================================
    # RECALL DEBUGGER
    # ========================================================

    def _run_recall_test(self) -> None:
        query = self.recall_query_edit.text().strip()
        if not query:
            self.recall_table.setRowCount(0)
            self.recall_prompt_preview.clear()
            self.recall_prompt_chars_label.setText("0 chars")
            self.recall_summary_label.setText("Enter a query to test recall.")
            return

        scope = self.recall_scope_combo.currentData()
        k = int(self.recall_k_spin.value())
        total = int(self.recall_total_spin.value())

        try:
            self.store.refresh()
            hits = self.store.search_with_scores(
                query,
                category=scope,
                k=k,
                total=total,
            )
        except Exception as exc:
            self._set_status(f"Recall search failed: {exc}")
            return

        self._recall_results = hits
        self.recall_table.setRowCount(len(hits))
        for rank, (mem, dist, cos) in enumerate(hits, start=1):
            pct = max(0.0, cos) * 100.0
            rank_item = QTableWidgetItem(str(rank))
            pct_item = QTableWidgetItem(f"{pct:5.1f}%")
            if pct >= 45.0:
                pct_item.setForeground(QColor("#98f59a"))
            elif pct >= 20.0:
                pct_item.setForeground(QColor("#f2c37c"))
            else:
                pct_item.setForeground(QColor("#858b99"))

            cos_item = QTableWidgetItem(f"{cos:.4f}")
            dist_item = QTableWidgetItem(f"{dist:.4f}")

            cat_item = QTableWidgetItem(mem.category)
            cat_item.setForeground(
                QColor(CATEGORY_COLORS.get(mem.category, "#eeeeee"))
            )
            content_item = QTableWidgetItem(mem.content)
            content_item.setToolTip(mem.content)

            row_idx = rank - 1
            self.recall_table.setItem(row_idx, 0, rank_item)
            self.recall_table.setItem(row_idx, 1, pct_item)
            self.recall_table.setItem(row_idx, 2, cos_item)
            self.recall_table.setItem(row_idx, 3, dist_item)
            self.recall_table.setItem(row_idx, 4, cat_item)
            self.recall_table.setItem(row_idx, 5, content_item)

        prompt_block = format_memories_prompt_block([m for m, _, _ in hits])
        self.recall_prompt_preview.setPlainText(prompt_block)
        self.recall_prompt_chars_label.setText(f"{len(prompt_block)} chars")
        self.recall_summary_label.setText(
            f"{len(hits)} hit{'s' if len(hits) != 1 else ''} returned"
        )
        self._set_status(
            f"Recall test returned {len(hits)} memories for query."
        )

    def _jump_to_recalled_memory(self, row: int, _col: int) -> None:
        if not (0 <= row < len(self._recall_results)):
            return
        mem = self._recall_results[row][0]
        # Clear filters so the jumped-to memory is guaranteed to be visible
        self.category_filter_combo.setCurrentIndex(0)
        self.keyword_filter_edit.clear()
        self._apply_filters(preserve_id=mem.id)
        self.inner_tabs.setCurrentIndex(0)
        self._set_status(f"Jumped to memory {mem.id[:8]} ({mem.category}).")

    # ========================================================
    # DUPLICATES & MAINTENANCE
    # ========================================================

    def _scan_duplicates(self) -> None:
        threshold = self.dup_threshold_slider.value() / 100.0
        try:
            self.store.refresh()
            pairs = self.store.find_duplicates(threshold=threshold)
        except Exception as exc:
            self._set_status(f"Duplicate scan failed: {exc}")
            return

        self._duplicate_pairs = pairs
        self.dup_table.setRowCount(len(pairs))
        for row_idx, (mem_a, mem_b, sim) in enumerate(pairs):
            sim_item = QTableWidgetItem(f"{sim * 100.0:5.1f}%")
            sim_item.setForeground(
                QColor("#ff92c2" if sim >= 0.80 else "#f2c37c")
            )
            cat_a = QTableWidgetItem(mem_a.category)
            cat_a.setForeground(
                QColor(CATEGORY_COLORS.get(mem_a.category, "#eeeeee"))
            )
            text_a = QTableWidgetItem(mem_a.content)
            text_a.setToolTip(mem_a.content)

            cat_b = QTableWidgetItem(mem_b.category)
            cat_b.setForeground(
                QColor(CATEGORY_COLORS.get(mem_b.category, "#eeeeee"))
            )
            text_b = QTableWidgetItem(mem_b.content)
            text_b.setToolTip(mem_b.content)

            self.dup_table.setItem(row_idx, 0, sim_item)
            self.dup_table.setItem(row_idx, 1, cat_a)
            self.dup_table.setItem(row_idx, 2, text_a)
            self.dup_table.setItem(row_idx, 3, cat_b)
            self.dup_table.setItem(row_idx, 4, text_b)

        self.dup_count_label.setText(
            f"{len(pairs)} similar pair{'s' if len(pairs) != 1 else ''} "
            f"at ≥ {int(threshold * 100)}%"
        )
        self._reset_duplicate_inspector()
        self._set_status(f"Duplicate scan found {len(pairs)} candidate pair(s).")

    def _reset_duplicate_inspector(self) -> None:
        self.dup_a_label.setText("Memory A: (select a pair above)")
        self.dup_b_label.setText("Memory B: (select a pair above)")
        self.dup_merge_edit.clear()
        self.dup_keep_a_button.setEnabled(False)
        self.dup_keep_b_button.setEnabled(False)
        self.dup_merge_button.setEnabled(False)

    def _selected_duplicate_pair(self) -> tuple[Memory, Memory, float] | None:
        rows = sorted({idx.row() for idx in self.dup_table.selectedIndexes()})
        if not rows:
            return None
        row = rows[0]
        if 0 <= row < len(self._duplicate_pairs):
            return self._duplicate_pairs[row]
        return None

    def _on_duplicate_selected(self) -> None:
        pair = self._selected_duplicate_pair()
        if pair is None:
            self._reset_duplicate_inspector()
            return
        mem_a, mem_b, sim = pair
        self.dup_a_label.setText(
            f"A [{mem_a.category} · {mem_a.id[:8]}]: {mem_a.content}"
        )
        self.dup_b_label.setText(
            f"B [{mem_b.category} · {mem_b.id[:8]}]: {mem_b.content}"
        )
        # Pre-fill merge box with the longer (usually more detailed) memory
        preferred = (
            mem_a.content
            if len(mem_a.content) >= len(mem_b.content)
            else mem_b.content
        )
        self.dup_merge_edit.setPlainText(preferred)
        self.dup_keep_a_button.setEnabled(True)
        self.dup_keep_b_button.setEnabled(True)
        self.dup_merge_button.setEnabled(True)

    def _resolve_duplicate(self, action: str) -> None:
        pair = self._selected_duplicate_pair()
        if pair is None:
            return
        mem_a, mem_b, _ = pair

        try:
            if action == "keep_a":
                self.store.remove(mem_b.id)
                msg = f"Kept A ({mem_a.id[:8]}), deleted B ({mem_b.id[:8]})."
            elif action == "keep_b":
                self.store.remove(mem_a.id)
                msg = f"Kept B ({mem_b.id[:8]}), deleted A ({mem_a.id[:8]})."
            elif action == "merge":
                merged_text = self.dup_merge_edit.toPlainText().strip()
                if not merged_text:
                    QMessageBox.warning(
                        self,
                        "Empty Merge Text",
                        "Enter merged text before clicking Merge.",
                    )
                    return
                self.store.update(mem_a.id, merged_text)
                self.store.remove(mem_b.id)
                msg = (
                    f"Merged into A ({mem_a.id[:8]}) and deleted B "
                    f"({mem_b.id[:8]})."
                )
            else:
                return
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Action Failed",
                f"Could not update memory store:\n{exc}",
            )
            return

        self.refresh_memories(silent=True)
        self._scan_duplicates()
        self.memories_modified.emit()
        self._set_status(msg)

    def _clear_selected_category(self) -> None:
        category = str(self.clear_cat_combo.currentData() or "")
        if not category:
            return
        counts = self.store.count_by_category()
        count = counts.get(category, 0)
        if count == 0:
            self._set_status(f"{category} is already empty.")
            return

        reply = QMessageBox.warning(
            self,
            "Clear Category",
            f"Delete ALL {count} memories in '{category}'?\n\n"
            "Consider exporting a JSON backup first. This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        removed = self.store.clear_category(category)
        self._editing_memory_id = None
        self._start_new_memory()
        self.refresh_memories(silent=True)
        self.memories_modified.emit()
        self._set_status(f"Cleared {removed} memories from {category}.")

    # ========================================================
    # IMPORT / EXPORT / DB FOLDER
    # ========================================================

    def _export_json(self) -> None:
        default_name = str(
            Path(self.store.root).parent / "historia_memories_backup.json"
        )
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Memories to JSON",
            default_name,
            "JSON Files (*.json);;All Files (*)",
        )
        if not path:
            return
        try:
            count = self.store.export_json(path)
            self._set_status(f"Exported {count} memories to {path}.")
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Export Failed",
                f"Could not export memories:\n{exc}",
            )

    def _import_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Memories from JSON",
            str(Path(self.store.root).parent),
            "JSON Files (*.json);;All Files (*)",
        )
        if not path:
            return

        msg = QMessageBox(self)
        msg.setWindowTitle("Import Mode")
        msg.setText(
            "How should the imported memories be applied?\n\n"
            "• Merge: keep existing memories and add only new ones.\n"
            "• Replace All: wipe every category and restore from this file."
        )
        merge_btn = msg.addButton("Merge", QMessageBox.ButtonRole.AcceptRole)
        replace_btn = msg.addButton(
            "Replace All", QMessageBox.ButtonRole.DestructiveRole
        )
        msg.addButton(QMessageBox.StandardButton.Cancel)
        msg.exec()

        clicked = msg.clickedButton()
        if clicked == merge_btn:
            mode = "merge"
        elif clicked == replace_btn:
            mode = "replace"
        else:
            return

        try:
            stats = self.store.import_json(path, mode=mode)
            self.refresh_memories(silent=True)
            self.memories_modified.emit()
            self._set_status(
                f"Import ({mode}): added {stats['added']}, "
                f"skipped {stats['skipped']}, invalid {stats['invalid']}."
            )
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Import Failed",
                f"Could not import memories:\n{exc}",
            )

    def _choose_db_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select memory_databases Folder",
            str(self.store.root),
        )
        if not folder:
            return
        self.store = MemoryStore(root=Path(folder))
        self._editing_memory_id = None
        self._start_new_memory()
        self.refresh_memories(silent=False)

    def _set_status(self, text: str) -> None:
        self.status_bar_label.setText(text)


class MemoryWorkbenchWindow(QMainWindow):
    """Standalone host window for :class:`MemoryWorkbenchWidget`."""

    def __init__(
        self,
        db_root: str | Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Historia-chan — Memory Workbench")
        self.resize(1040, 720)
        self.setStyleSheet(STANDALONE_WINDOW_STYLESHEET)

        store = MemoryStore(
            root=Path(db_root) if db_root is not None else default_database_root()
        )
        self.workbench = MemoryWorkbenchWidget(
            store=store,
            standalone=True,
            parent=self,
        )
        self.setCentralWidget(self.workbench)
