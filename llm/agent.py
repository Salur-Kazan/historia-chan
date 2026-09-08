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


# ──────────────────────────────────────────────────────────────
# TOOL CALL PARSING
# ──────────────────────────────────────────────────────────────

def _parse_text_tool_calls(content: str) -> list[dict] | None:
    """Extract tool calls from plain-text model output.

    Returns list of dicts in OpenAI tool_calls format, or None.
    """
    if not content:
        return None

    # ── PATTERN 1 (highest priority): <function=name>{json}</function> ──
    # This is the format we instruct the model to use.
    m = re.search(
        r"<function=(\w+)>\s*(\{.*?\})\s*</function>",
        content,
        re.DOTALL,
    )
    if m:
        name = m.group(1).strip()
        raw_args = m.group(2).strip()
        logger.debug("  [parse] Pattern 1 matched: %s(%s)", name, raw_args[:80])
        return _build_call(name, raw_args)

    # ── PATTERN 2: <name>{json}</name> (e.g. <web_search>{...}</web_search>) ──
    m = re.search(
        r"<(\w+)>\s*(\{.*?\})\s*</\1>",
        content,
        re.DOTALL,
    )
    if m:
        name = m.group(1).strip()
        raw_args = m.group(2).strip()
        logger.debug("  [parse] Pattern 2 matched: %s(%s)", name, raw_args[:80])
        return _build_call(name, raw_args)

    # ── PATTERN 3: <tool_call><name>...</invoke> or <tool_call><function=name>...</tool_call> ──
    m = re.search(
        r"<tool_call>\s*(?:<function=(\w+)>|<(\w+)>)\s*(.*?)\s*(?:</(?:function|\2)>)?\s*</tool_call>",
        content,
        re.DOTALL,
    )
    if m:
        name = (m.group(1) or m.group(2)).strip()
        raw_args = m.group(3).strip()
        logger.debug("  [parse] Pattern 3 matched: %s(%s)", name, raw_args[:80])
        return _build_call(name, raw_args)

    # ── PATTERN 4: [tool_name] {json} ──
    m = re.search(
        r"\[(?:tool:\s*)?(\w+)\]\s*(\{.*?\})",
        content,
        re.DOTALL,
    )
    if m:
        name = m.group(1).strip()
        raw_args = m.group(2).strip()
        logger.debug("  [parse] Pattern 4 matched: %s(%s)", name, raw_args[:80])
        return _build_call(name, raw_args)

    # ── PATTERN 5: bare JSON that matches a known tool's params ──
    stripped = content.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
        except (json.JSONDecodeError, TypeError):
            return None

        if isinstance(obj, dict):
            schema_keys: dict[str, str] = {}
            for tool in get_tool_schemas():
                func_name = tool["function"]["name"]
                for pk in tool["function"]["parameters"].get("properties", {}):
                    schema_keys[pk] = func_name

            if obj.keys() and all(k in schema_keys for k in obj.keys()):
                inferred = schema_keys[next(iter(obj))]
                logger.debug("  [parse] Pattern 5 (inferred): %s", inferred)
                return [{
                    "id": "call_text_inferred",
                    "type": "function",
                    "function": {
                        "name": inferred,
                        "arguments": json.dumps(obj),
                    },
                }]

    return None


def _build_call(name: str, raw_args: str) -> list[dict] | None:
    """Parse the raw args string into a valid tool-call dict."""
    # Try direct JSON
    try:
        json.loads(raw_args)
        final_args = raw_args
    except (json.JSONDecodeError, TypeError):
        # Fix common issues: single quotes → double, unquoted keys
        fixed = raw_args.replace("'", '"')
        fixed = re.sub(r"(\w+)\s*:", r'"\1":', fixed)
        try:
            json.loads(fixed)
            final_args = fixed
        except (json.JSONDecodeError, TypeError):
            logger.warning("  [parse] Could not parse args as JSON: %r", raw_args[:200])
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
    r"\bI(?:'ll| will)\s+(?:check|search|look\s+up|find|verify|fetch|read|grab|try)\b"
    r"|\blet\s+me\s+(?:check|search|look|find|verify|see|try)\b"
    r"|\brather\s+than\s+(?:guess|risk)\b"
    r"|\bhere'?s?\s+(?:a|the)\s+(?:clean|safe|official)\s+(?:search|link)\b"
    r"|\bto\s+(?:avoid|risk|prevent).*(?:wrong|stale|fake|incorrect)\b"
    r")",
    re.IGNORECASE,
)


# ──────────────────────────────────────────────────────────────
# AGENT
# ──────────────────────────────────────────────────────────────

class WebAgent:
    """A safe, read-only web agent built on top of LlamaCppClient."""

    def __init__(self, config: LlamaCppConfig | None = None) -> None:
        self.client = LlamaCppClient(config=config)
        self.web = SafeWebTool()
        self.tools = get_tool_schemas()

    def ask(self, user_message: str) -> str:
        messages: list[dict] = [
            {"role": "user", "content": user_message},
        ]

        nudge_count = 0

        for round_num in range(MAX_TOOL_ROUNDS):
            logger.debug("=== Agent round %d ===", round_num + 1)

            raw = self.client.chat_with_tools(messages, self.tools)
            choice = raw["choices"][0]
            assistant_msg = choice["message"]

            content = assistant_msg.get("content") or ""
            tool_calls = assistant_msg.get("tool_calls")

            # Log what we received (helps debug if it breaks again)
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
                    logger.warning("  ⚠ Model promised to search (nudge %d/3).", nudge_count)

                    messages.append({"role": "assistant", "content": content})

                    if nudge_count >= 3:
                        return content.strip()

                    messages.append({
                        "role": "user",
                        "content": (
                            "WRONG. You did not call any tool. "
                            "Output EXACTLY this and nothing else:\n"
                            "<function=web_search>\n"
                            f'{{"query": "{user_message[:100]}"}}\n'
                            "</function>"
                        ),
                    })
                    continue

            # ── No tool call → final answer ──
            if not tool_calls:
                return content.strip()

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
                result_text = dispatch(self.web, name, args)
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
        raw = self.client.chat_with_tools(messages, self.tools)
        return (raw["choices"][0]["message"].get("content") or "").strip()

    def ask_stream(self, user_message: str):
        messages: list[dict] = [
            {"role": "user", "content": user_message},
        ]
        nudge_count = 0

        for round_num in range(MAX_TOOL_ROUNDS):
            raw = self.client.chat_with_tools(messages, self.tools)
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
                    messages.append({
                        "role": "user",
                        "content": (
                            "WRONG. Output EXACTLY:\n"
                            "<function=web_search>\n"
                            f'{{"query": "{user_message[:100]}"}}\n'
                            "</function>"
                        ),
                    })
                    continue

                yield from content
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

                result_text = dispatch(self.web, name, args)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result_text,
                })

        messages.append({"role": "user", "content": "Give your final answer now."})
        raw = self.client.chat_with_tools(messages, self.tools)
        yield from (raw["choices"][0]["message"].get("content") or "")