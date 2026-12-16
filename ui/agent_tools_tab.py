"""Dedicated ``Agent Tools`` sub-tab for Historia-chan Options.

Dynamically lists every tool registered in ``agent_tools/`` with an
on/off toggle so the user can choose which agent tools Historia is
allowed to use in the current session. Adding a new tool module to
``agent_tools/`` automatically makes it appear here.
"""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

import agent_tools


class AgentToolsTab(QWidget):
    """Options -> ``Agent Tools`` sub-tab widget."""

    #: Emitted with ``{tool_name: bool}`` whenever any tool toggle changes.
    tools_changed = Signal(dict)

    def __init__(
        self,
        saved_states: dict[str, bool] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._loading = True
        self._checkboxes: dict[str, QCheckBox] = {}
        self._badges: dict[str, QLabel] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setObjectName("agentToolsScrollArea")

        content = QWidget()
        content.setObjectName("agentToolsScrollContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        # ----------------------------------------------------
        # 1. HEADER / SUMMARY CARD
        # ----------------------------------------------------
        header_card = QWidget()
        header_card.setObjectName("agentToolsHeaderCard")
        header_layout = QHBoxLayout(header_card)
        header_layout.setContentsMargins(12, 10, 12, 10)
        header_layout.setSpacing(8)

        self.summary_label = QLabel("Active agent tools: 0 / 0")
        self.summary_label.setObjectName("agentToolsSummaryLabel")
        self.summary_label.setWordWrap(True)

        self.enable_all_btn = QPushButton("Enable All")
        self.enable_all_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.enable_all_btn.clicked.connect(lambda: self._set_all(True))

        self.disable_all_btn = QPushButton("Disable All")
        self.disable_all_btn.setObjectName("agentToolsDisableAllBtn")
        self.disable_all_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.disable_all_btn.clicked.connect(lambda: self._set_all(False))

        header_layout.addWidget(self.summary_label, 1)
        header_layout.addWidget(self.enable_all_btn)
        header_layout.addWidget(self.disable_all_btn)
        layout.addWidget(header_card)

        hint = QLabel(
            "Choose which agent tools Historia can use during this session. "
            "Disabled tools are hidden from her prompt and cannot be called."
        )
        hint.setObjectName("agentToolsHintLabel")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        # ----------------------------------------------------
        # 2. DYNAMIC TOOL CARDS
        # ----------------------------------------------------
        self._cards_layout = QVBoxLayout()
        self._cards_layout.setSpacing(8)
        layout.addLayout(self._cards_layout)

        resolved = agent_tools.resolve_enabled_map(saved_states)
        tools = agent_tools.list_tools()

        if not tools:
            empty_label = QLabel("No agent tools are registered yet.")
            empty_label.setObjectName("agentToolsHintLabel")
            self._cards_layout.addWidget(empty_label)
        else:
            for item in tools:
                name = item["name"]
                enabled = bool(resolved.get(name, True))
                self._add_tool_card(item, enabled)

        layout.addStretch()
        scroll.setWidget(content)
        outer.addWidget(scroll)

        self.setStyleSheet(
            """
            QScrollArea#agentToolsScrollArea, QWidget#agentToolsScrollContent {
                background: transparent;
            }
            QWidget#agentToolsHeaderCard, QWidget#agentToolCard {
                background: #171a22;
                border: 1px solid #2d3340;
                border-radius: 10px;
            }
            QLabel#agentToolsSummaryLabel {
                font-size: 13px;
                font-weight: 600;
                color: #b8fff5;
                background: transparent;
            }
            QLabel#agentToolsHintLabel {
                color: #8f97a6;
                font-size: 12px;
                background: transparent;
            }
            QCheckBox#agentToolCheckbox {
                color: #e6ebf5;
                font-size: 13px;
                font-weight: 600;
                background: transparent;
            }
            QLabel#agentToolIdBadge {
                color: #9aa2b1;
                font-family: Consolas, "Courier New", monospace;
                font-size: 11px;
                background: #10131a;
                border: 1px solid #2a2f3a;
                border-radius: 6px;
                padding: 2px 6px;
            }
            QLabel#agentToolStateBadge {
                font-size: 11px;
                font-weight: 600;
                border-radius: 6px;
                padding: 2px 8px;
            }
            QLabel#agentToolStateBadge[toolState="on"] {
                color: #9bf7e8;
                background: #142b29;
                border: 1px solid #2a6660;
            }
            QLabel#agentToolStateBadge[toolState="off"] {
                color: #9aa2b1;
                background: #1d2028;
                border: 1px solid #313643;
            }
            QLabel#agentToolDescLabel {
                color: #a9b2c2;
                font-size: 12px;
                background: transparent;
                padding-left: 24px;
            }
            QPushButton#agentToolsDisableAllBtn {
                background: #2e1f24;
                color: #ffd6dc;
                border: 1px solid #6b3b44;
            }
            QPushButton#agentToolsDisableAllBtn:hover:enabled {
                background: #46262f;
                border-color: #ff8d9e;
                color: #ffffff;
            }
            """
        )

        self._loading = False
        self._update_summary()

    def _add_tool_card(self, item: dict, enabled: bool) -> None:
        name = item["name"]
        label = item.get("label") or name
        description = item.get("description") or ""

        card = QWidget()
        card.setObjectName("agentToolCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 10, 12, 10)
        card_layout.setSpacing(6)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        checkbox = QCheckBox(label)
        checkbox.setObjectName("agentToolCheckbox")
        checkbox.setChecked(enabled)
        checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        checkbox.toggled.connect(
            lambda checked, tool_name=name: self._on_tool_toggled(
                tool_name, checked
            )
        )

        id_badge = QLabel(name)
        id_badge.setObjectName("agentToolIdBadge")

        state_badge = QLabel("ON" if enabled else "OFF")
        state_badge.setObjectName("agentToolStateBadge")
        state_badge.setProperty("toolState", "on" if enabled else "off")

        top_row.addWidget(checkbox)
        top_row.addWidget(id_badge)
        top_row.addStretch()
        top_row.addWidget(state_badge)
        card_layout.addLayout(top_row)

        if description:
            desc_label = QLabel(description)
            desc_label.setObjectName("agentToolDescLabel")
            desc_label.setWordWrap(True)
            card_layout.addWidget(desc_label)

        self._checkboxes[name] = checkbox
        self._badges[name] = state_badge
        self._cards_layout.addWidget(card)

    def current_states(self) -> dict[str, bool]:
        """Return ``{tool_name: bool}`` for every displayed tool."""
        return {
            name: cb.isChecked()
            for name, cb in self._checkboxes.items()
        }

    def _set_badge_state(self, tool_name: str, enabled: bool) -> None:
        badge = self._badges.get(tool_name)
        if badge is None:
            return
        badge.setText("ON" if enabled else "OFF")
        badge.setProperty("toolState", "on" if enabled else "off")
        badge.style().unpolish(badge)
        badge.style().polish(badge)

    def _update_summary(self) -> None:
        total = len(self._checkboxes)
        active = sum(1 for cb in self._checkboxes.values() if cb.isChecked())
        self.summary_label.setText(f"Active agent tools: {active} / {total}")
        self.enable_all_btn.setEnabled(total > 0 and active < total)
        self.disable_all_btn.setEnabled(total > 0 and active > 0)

    def _on_tool_toggled(self, tool_name: str, checked: bool) -> None:
        self._set_badge_state(tool_name, checked)
        self._update_summary()
        if not self._loading:
            self.tools_changed.emit(self.current_states())

    def _set_all(self, enabled: bool) -> None:
        self._loading = True
        try:
            for name, cb in self._checkboxes.items():
                cb.setChecked(enabled)
                self._set_badge_state(name, enabled)
        finally:
            self._loading = False
        self._update_summary()
        self.tools_changed.emit(self.current_states())
