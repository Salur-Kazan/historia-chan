"""Agent tools that Historia can invoke directly during a chat turn.

Unlike ``tools/`` (which holds app utilities such as hotkeys, prompt reports,
and the memory workbench), this package holds the LLM-callable tools exposed
through ``llm/agent.py``.

To add a new agent tool later:
  1. Create a module in ``agent_tools/`` implementing ``TOOL_NAMES``,
     ``get_tool_schemas()``, ``handles(name)``, ``dispatch(name, args)``,
     and optionally ``TOOL_INFO`` for custom UI labels and prompt lines.
  2. Add that module to ``_TOOL_MODULES`` below.
  3. It will automatically appear in the Agent Tools UI sub-panel with a
     toggle and in Historia's prompt whenever enabled.
"""

from __future__ import annotations

from typing import Iterable
import threading

from . import desktop, files, scheduler, shell

_TOOL_MODULES = (
    shell,
    files,
    scheduler,
    desktop,
)

TOOL_NAMES: frozenset[str] = frozenset().union(
    *(mod.TOOL_NAMES for mod in _TOOL_MODULES)
)

STATEFUL_TOOL_NAMES: frozenset[str] = frozenset().union(
    *(getattr(mod, "STATEFUL_TOOL_NAMES", frozenset()) for mod in _TOOL_MODULES)
)


def list_tools() -> list[dict]:
    """Return metadata for every registered agent tool in display order.

    If a future tool module omits ``TOOL_INFO``, metadata is derived
    automatically from its OpenAI schemas so it still shows up in the UI.
    """
    entries: list[dict] = []
    seen: set[str] = set()

    for mod in _TOOL_MODULES:
        info_list = getattr(mod, "TOOL_INFO", None) or ()
        for item in info_list:
            name = str(item.get("name", "")).strip()
            if not name or name in seen:
                continue
            seen.add(name)
            entries.append(
                {
                    "name": name,
                    "label": str(item.get("label") or name),
                    "description": str(item.get("description") or "").strip(),
                    "default_enabled": bool(item.get("default_enabled", True)),
                    "prompt_line": str(item.get("prompt_line") or "").strip(),
                    "usage_note": str(item.get("usage_note") or "").strip(),
                }
            )

        for schema in mod.get_tool_schemas():
            fn = schema.get("function") or {}
            name = str(fn.get("name", "")).strip()
            if not name or name in seen:
                continue
            seen.add(name)
            desc = str(fn.get("description") or "").strip()
            entries.append(
                {
                    "name": name,
                    "label": name.replace("_", " ").title(),
                    "description": desc,
                    "default_enabled": True,
                    "prompt_line": f"{name}  {desc}" if desc else name,
                    "usage_note": "",
                }
            )

    return entries


def default_enabled_map() -> dict[str, bool]:
    """Return ``{tool_name: default_enabled}`` for all registered tools."""
    return {item["name"]: bool(item["default_enabled"]) for item in list_tools()}


def default_enabled_names() -> set[str]:
    """Return the set of tool names enabled by default."""
    return {
        item["name"]
        for item in list_tools()
        if bool(item["default_enabled"])
    }


def resolve_enabled_map(saved: dict[str, bool] | None = None) -> dict[str, bool]:
    """Merge saved user toggle states with current registered tools."""
    resolved = default_enabled_map()
    if isinstance(saved, dict):
        for name in list(resolved):
            if name in saved:
                resolved[name] = bool(saved[name])
    return resolved


def get_tool_schemas(
    enabled_tools: Iterable[str] | None = None,
) -> list[dict]:
    """Return OpenAI-style schemas for all (or only enabled) agent tools."""
    allowed = None if enabled_tools is None else set(enabled_tools)
    schemas: list[dict] = []
    for mod in _TOOL_MODULES:
        for schema in mod.get_tool_schemas():
            name = (schema.get("function") or {}).get("name", "")
            if allowed is None or name in allowed:
                schemas.append(schema)
    return schemas


def build_guideline(enabled_tools: Iterable[str] | None = None) -> str:
    """Build a short, calm prompt note for currently enabled agent tools.

    Returns an empty string when no agent tools are enabled so disabled
    tools are never mentioned in Historia's system prompt.
    """
    allowed = None if enabled_tools is None else set(enabled_tools)
    lines: list[str] = []
    notes: list[str] = []

    for item in list_tools():
        if allowed is not None and item["name"] not in allowed:
            continue
        prompt_line = item.get("prompt_line") or item["name"]
        lines.append(prompt_line)
        note = item.get("usage_note")
        if note:
            notes.append(note)

    if not lines:
        return ""

    parts = ["Agent tools active in this session", "\n".join(lines)]
    if notes:
        parts.append("\n".join(notes))
    return "\n\n".join(parts)


def handles(tool_name: str) -> bool:
    """Return True if any registered agent tool module owns ``tool_name``."""
    return tool_name in TOOL_NAMES


def is_stateful(tool_name: str) -> bool:
    """Return True if ``tool_name`` inspects or mutates live state and may be
    legitimately called again with the same arguments later in the same turn."""
    return tool_name in STATEFUL_TOOL_NAMES


def format_status(tool_name: str, arguments: dict) -> str:
    """Return a short human-readable status message for the live UI strip."""
    for mod in _TOOL_MODULES:
        if mod.handles(tool_name):
            formatter = getattr(mod, "format_status", None)
            if callable(formatter):
                try:
                    return str(formatter(tool_name, arguments))
                except Exception:
                    pass
    return f"Running {tool_name}..."


def dispatch(
    tool_name: str,
    arguments: dict,
    abort_event: threading.Event | None = None,
    enabled_tools: set[str] | frozenset[str] | None = None,
) -> str | list[dict]:
    """Route one tool call to the module that owns it."""
    for mod in _TOOL_MODULES:
        if mod.handles(tool_name):
            try:
                return mod.dispatch(
                    tool_name,
                    arguments,
                    abort_event=abort_event,
                    enabled_tools=enabled_tools,
                )
            except TypeError:
                try:
                    return mod.dispatch(tool_name, arguments, abort_event=abort_event)
                except TypeError:
                    return mod.dispatch(tool_name, arguments)
    return f"Unknown agent tool: {tool_name}"
