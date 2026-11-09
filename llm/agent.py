"""
Agent loop: connects LlamaCppClient + SafeWebTool.

Usage:
    from llm.agent import WebAgent
    agent = WebAgent()
    answer = agent.ask("What are the latest Python 3.13 features?")
    print(answer)
"""

from __future__ import annotations

import json
import logging
import re

from .client import LlamaCppClient, LlamaCppConfig
from .safe_web_tool import SafeWebTool, get_tool_schemas, dispatch

logger = logging.getLogger(__name__)

MAX_TOOL_ROUNDS = 8

#: Tools owned by this agent, as opposed to the extra ones other subsystems
#: register (see WebAgent.set_extra_tools).
_WEB_TOOL_NAMES: frozenset[str] = frozenset(
    schema["function"]["name"] for schema in get_tool_schemas()
)


# ──────────────────────────────────────────────────────────────
# RECOVERY & CLEANUP HELPERS
# ──────────────────────────────────────────────────────────────

def _strip_tool_markup(text: str) -> str:
    """
    Removes any leftover <function=...> or </function> tags from text.
    This ensures that if a tool call is malformed, the user never sees
    the raw markup.
    """
    if not text:
        return ""
    # Remove <function=name> and </function> tags
    text = re.sub(r"<function=\w+>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"</function>", "", text, flags=re.IGNORECASE)
    # Also clean up common "broken" tokens often seen in leaks
    text = text.replace(">", "").replace("<", "")
    return text.strip()


def _message_content_text(content) -> str:
    """
    Extract plain text from a message content value.

    Content is normally a plain string, but a multimodal message
    (see vision/vision.py) uses a list of parts like
    [{"type": "text", "text": ...}, {"type": "image_url", ...}].
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return " ".join(parts)
    return str(content)


def _salvage_json_args(raw_args: str) -> dict | None:
    """
    Last-resort recovery for broken JSON arguments.
    It tries to extract "key": "value" pairs even if the JSON is 
    malformed or contains trailing garbage.
    """
    pairs: dict = {}
    # Clean up common garbage characters first
    clean_args = re.sub(r"[<|>|/|»|«]", "", raw_args)

    # 1. Handle the specific case where the user has: {"query: "value"} 
    # (Missing the closing quote for the key)
    clean_args = re.sub(r'"(\w+)\s*:\s*"', r'"\1": "', clean_args)

    # 2. Try to find standard "key": "value" patterns
    for m in re.finditer(r'"(\w+)"\s*:\s*"((?:[^"\\]|\\.)*)"', clean_args):
        key = m.group(1)
        if key not in pairs:
            pairs[key] = m.group(2)

    # 3. Try to find "key": ["item1", "item2"] patterns
    for m in re.finditer(r'"(\w+)"\s*:\s*\[([^\]]*)\]', clean_args):
        items = [
            i.strip().strip('"') 
            for i in re.findall(r'"([^"]*)"', m.group(2))
        ]
        if items:
            pairs[m.group(1)] = items

    return pairs or None


# ──────────────────────────────────────────────────────────────
# TOOL CALL PARSING
# ──────────────────────────────────────────────────────────────

def _parse_text_tool_calls(content: str) -> list[dict] | None:
    """Extract tool calls from plain-text model output.
    Now includes aggressive salvage for malformed/broken JSON.
    """
    if not content:
        return None

    # ── PATTERN 1 (Most common): <function=name>{json}</function> ──
    m = re.search(
        r"<function=(\w+)>([\s\S]*?)(?:</function>|$)",
        content,
        re.DOTALL,
    )
    if m:
        name = m.group(1).strip()
        raw_args = m.group(2).strip()
        logger.debug("  [parse] Detected tool call: %s", name)
        return _build_call(name, raw_args)

    # ── PATTERN 2: <name>{json}</name> ──
    m = re.search(
        r"<(\w+)>\s*(\{.*?\})\s*</\1>",
        content,
        re.DOTALL,
    )
    if m:
        name = m.group(1).strip()
        raw_args = m.group(2).strip()
        return _build_call(name, raw_args)

    # ── PATTERN 3: [tool_name] {json} ──
    m = re.search(
        r"\[(?:tool:\s*)?(\w+)\]\s*(\{.*?\})",
        content,
        re.DOTALL,
    )
    if m:
        name = m.group(1).strip()
        raw_args = m.group(2).strip()
        return _build_call(name, raw_args)

    return None


def _build_call(name: str, raw_args: str) -> list[dict] | None:
    """Parse the raw args string into a valid tool-call dict."""
    try:
        clean_args = raw_args.strip()
        last_brace = clean_args.rfind('}')
        if last_brace != -1:
            clean_args = clean_args[:last_brace+1]

        json.loads(clean_args)
        final_args = clean_args
    except (json.JSONDecodeError, TypeError):
        # Changed from warning to info so it doesn't look like an error
        logger.info("  [parse] JSON malformed for %s, attempting salvage...", name)
        salvaged = _salvage_json_args(raw_args)
        if salvaged:
            final_args = json.dumps(salvaged)
        else:
            logger.error("  [parse] Salvage failed for %s", name)
            return None

    return [{
        "id": "call_text_0",
        "type": "function",
        "function": {
            "name": name,
            "arguments": final_args.strip(),
        },
    }]


# ──────────────────────────────────────────────────────────────
# NUDGE: detect when model TALKS about searching without calling
# ──────────────────────────────────────────────────────────────

_SEARCH_PROMISE_PATTERNS = re.compile(
    r"(?:"
    r"\bI(?:'ll| will| tried|'m having trouble)\s+(?:check|search|look\s+up|find|verify|fetch|read|grab|pull up|access)\b"
    r"|\blet\s+me\s+(?:check|search|look|find|verify|see|try)\b"
    r"|\brather\s+than\s+(?:guess|risk)\b"
    r"|\bhere'?s?\s+(?:a|the)\s+(?:clean|safe|official)\s+(?:search|link)\b"
    r"|\bto\s+(?:avoid|risk|prevent).*(?:wrong|stale|fake|incorrect)\b"
    r"|\barchives\s+are\s+(?:acting|stubborn|failing)\b"
    r"|\bresearch\s+is\s+(?:stubborn|failing|acting)\b"
    r")",
    re.IGNORECASE,
)


# ──────────────────────────────────────────────────────────────
# AGENT
# ──────────────────────────────────────────────────────────────

class WebAgent:
    """A safe, read-only web agent built on top of LlamaCppClient.

    ``extra_*`` is how a feature outside ``llm/`` adds its own tools without
    this class knowing anything about them (Minecraft does it in
    gaming/minecraft/tools.py). They are only advertised to the model while
    the feature is live, so an unavailable feature is never suggested.
    """

    def __init__(self, config: LlamaCppConfig | None = None) -> None:
        self.client = LlamaCppClient(config=config)
        self.web = SafeWebTool()
        self.tools = get_tool_schemas()

        self.extra_tools: list[dict] = []
        self.extra_guideline: str = ""
        self.extra_dispatch = None

    # ========================================================
    # Extra tools (installed by other subsystems)
    # ========================================================

    def set_extra_tools(
        self,
        tools: list[dict] | None,
        dispatcher,
        guideline: str = "",
    ) -> None:
        """Register (or clear) tools that are not the web tools.

        Pass ``None``/``[]`` to remove them again.
        """
        self.extra_tools = list(tools or [])
        self.extra_dispatch = dispatcher if self.extra_tools else None
        self.extra_guideline = str(guideline or "") if self.extra_tools else ""

    def _all_tools(self) -> list[dict]:
        return self.tools + self.extra_tools

    def _call_tools(self, messages: list[dict]):
        return self.client.chat_with_tools(
            messages,
            self._all_tools(),
            extra_guideline=self.extra_guideline,
        )

    def _run_tool(self, name: str, args: dict) -> str:
        """Web tools stay in this class; anything else goes to the extra
        dispatcher."""
        if self.extra_dispatch is not None and name not in _WEB_TOOL_NAMES:
            try:
                return self.extra_dispatch(name, args)
            except Exception as exc:  # noqa: BLE001
                logger.exception("  [extra tool] %s failed", name)
                return f"Tool {name} failed: {exc}"

        return dispatch(self.web, name, args)

    def ask(self, messages: list[dict[str, str]]) -> str:
        """Send messages to the LLM. Now accepts full history."""
        nudge_count = 0

        for round_num in range(MAX_TOOL_ROUNDS):
            logger.debug("=== Agent round %d ===", round_num + 1)

            raw = self._call_tools(messages)
            choice = raw["choices"][0]
            assistant_msg = choice["message"]

            content = assistant_msg.get("content") or ""
            tool_calls = assistant_msg.get("tool_calls")

            logger.debug("  raw content: %r", content[:300])
            logger.debug("  structured tool_calls: %s", "YES" if tool_calls else "None")

            # ── Try to parse text-based tool calls ──
            if not tool_calls and content:
                tool_calls = _parse_text_tool_calls(content)
                if tool_calls:
                    logger.info("  ✓ Parsed text tool call: %s", tool_calls[0]["function"]["name"])

            # ── Nudge: model talks about searching but didn't call ──
            if not tool_calls and content:
                if _SEARCH_PROMISE_PATTERNS.search(content):
                    nudge_count += 1
                    logger.warning("  ⚠ Model avoiding tool usage (nudge %d/3).", nudge_count)

                    messages.append({"role": "assistant", "content": content})

                    if nudge_count >= 3:
                        return _strip_tool_markup(content.strip())

                    # Find the last user message to use for the nudge query
                    last_user_msg = next(
                        (
                            _message_content_text(m.get("content"))
                            for m in reversed(messages)
                            if m["role"] == "user"
                        ),
                        "",
                    )
                    
                    messages.append({
                        "role": "user",
                        "content": (
                            "YOU ARE AVOIDING THE TOOL. Do not apologize or explain why you "
                            "cannot find something. If you do not have a direct answer or link, "
                            "you MUST use the web_search tool immediately. "
                            "Output EXACTLY this and nothing else:\n"
                            "<function=web_search>\n"
                            f"{json.dumps({'query': last_user_msg[:100]})}\n"
                            "</function>"
                        ),
                    })
                    continue

            # ── No tool call → final answer ──
            if not tool_calls:
                return _strip_tool_markup(content.strip())

            # ── Execute tool call(s) ──
            messages.append(assistant_msg)

            if not assistant_msg.get("tool_calls") and tool_calls:
                messages[-1] = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": tool_calls,
                }

            for tc in tool_calls:
                func = tc["function"]
                name = func["name"]
                try:
                    args = json.loads(func["arguments"])
                except (json.JSONDecodeError, TypeError):
                    args = {}

                logger.info("  → EXECUTING: %s(%s)", name, args)
                result_text = self._run_tool(name, args)
                logger.info("  ← Result (%d chars): %s", len(result_text), result_text[:200])

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result_text,
                })

        # Exhausted rounds
        messages.append({
            "role": "user",
            "content": "Give your final answer now based on what you gathered.",
        })
        raw = self._call_tools(messages)
        return _strip_tool_markup((raw["choices"][0]["message"].get("content") or "").strip())

    def ask_stream(self, messages: list[dict[str, str]]):
        """Stream responses from the LLM. Now accepts full history."""
        nudge_count = 0

        for round_num in range(MAX_TOOL_ROUNDS):
            raw = self._call_tools(messages)
            choice = raw["choices"][0]
            assistant_msg = choice["message"]

            content = assistant_msg.get("content") or ""
            tool_calls = assistant_msg.get("tool_calls")

            if not tool_calls and content:
                tool_calls = _parse_text_tool_calls(content)

            if not tool_calls and content:
                if _SEARCH_PROMISE_PATTERNS.search(content):
                    nudge_count += 1
                    messages.append({"role": "assistant", "content": content})
                    
                    # Find the last user message to use for the nudge query
                    last_user_msg = next(
                        (
                            _message_content_text(m.get("content"))
                            for m in reversed(messages)
                            if m["role"] == "user"
                        ),
                        "",
                    )
                    
                    messages.append({
                        "role": "user",
                        "content": (
                            "YOU ARE AVOIDING THE TOOL. Do not apologize. "
                            "Output EXACTLY:\n"
                            "<function=web_search>\n"
                            f"{json.dumps({'query': last_user_msg[:100]})}\n"
                            "</function>"
                        ),
                    })
                    continue

                cleaned_content = _strip_tool_markup(content)
                for token in cleaned_content:
                    yield token
                return

            if not tool_calls:
                return

            messages.append(assistant_msg)
            if not assistant_msg.get("tool_calls") and tool_calls:
                messages[-1] = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": tool_calls,
                }

            for tc in tool_calls:
                func = tc["function"]
                name = func["name"]
                try:
                    args = json.loads(func["arguments"])
                except (json.JSONDecodeError, TypeError):
                    args = {}

                result_text = self._run_tool(name, args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result_text,
                })

        messages.append({"role": "user", "content": "Give your final answer now."})
        raw = self._call_tools(messages)
        final_content = raw["choices"][0]["message"].get("content") or ""
        cleaned_final = _strip_tool_markup(final_content)
        for token in cleaned_final:
            yield token