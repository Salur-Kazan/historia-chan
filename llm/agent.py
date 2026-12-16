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
import threading
import time
from typing import Callable, Iterable, Iterator

import agent_tools
from .client import LlamaCppClient, LlamaCppConfig
from .safe_web_tool import SafeWebTool, get_tool_schemas, dispatch

logger = logging.getLogger(__name__)

#: Rounds inside one user turn. Raised so multi-step agent tasks (such as
#: inspecting folders, creating directories, or multi-step desktop GUI
#: workflows) have room to finish without stopping halfway.
MAX_TOOL_ROUNDS = 20

#: Wall-clock budget for one turn. Multi-step shell/desktop + local model
#: turns need more room than a single web lookup, while still capping a
#: stuck turn.
TURN_BUDGET_SECONDS = 240.0

#: Two tool errors in a row means what she is reaching for is not going
#: to work this turn; answering from what she has beats another attempt.
MAX_CONSECUTIVE_TOOL_FAILURES = 2

#: Tool calls allowed in one turn, counting across rounds.
MAX_TOOL_CALLS = 40

#: Maximum consecutive identical calls allowed for stateful tools (such as
#: taking screenshots or clicking) before the repeat guard steps in.
MAX_CONSECUTIVE_STATEFUL_REPEATS = 3

#: Maximum number of tool-returned images kept verbatim in the active turn's
#: message list; older screenshots are compacted to a short placeholder so
#: multi-step vision loops do not exhaust the context window.
MAX_RETAINED_TOOL_IMAGES = 2

#: Tools owned by this agent, as opposed to the extra ones other subsystems
#: register (see WebAgent.set_extra_tools).
_WEB_TOOL_NAMES: frozenset[str] = frozenset(
    schema["function"]["name"] for schema in get_tool_schemas()
)


# ──────────────────────────────────────────────────────────────
# RECOVERY & CLEANUP HELPERS
# ──────────────────────────────────────────────────────────────

def _strip_tool_markup(text: str) -> str:
    """Remove leftover tool markup, if there is any.

    Only the tags themselves are removed, and only when markup is present.
    The old version deleted every ``<`` and ``>`` in the reply, so a
    perfectly normal sentence such as "fewer than <5 blocks" came back
    mangled.
    """
    if not text:
        return ""

    lowered = text.lower()
    if "<function=" not in lowered and "</function>" not in lowered:
        return text.strip()

    text = re.sub(r"<function=\w+>", "", text, flags=re.IGNORECASE)
    text = re.sub(r"</function>", "", text, flags=re.IGNORECASE)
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
# Turn guards
# ──────────────────────────────────────────────────────────────

#: What a tool answers when the very same call comes in twice in one turn.
ALREADY_RAN_NOTE = (
    "Not run again: this exact call was already made in this turn, and "
    "its answer is already in the conversation."
)

#: What a tool answers when the turn ran out of time before it could run.
OUT_OF_TIME_NOTE = (
    "Not run: this turn has used up its time. Answer from what already "
    "came back."
)

#: What a tool answers when the turn had already reached its call cap.
CALL_CAP_NOTE = (
    "Not run: this turn has already made enough calls to be worth "
    "answering from."
)

#: The tools report trouble in words, so failures are recognised by their
#: wording. A wrong guess here only ever costs one extra round; it can
#: never make a turn run longer than MAX_TOOL_ROUNDS allows.
_FAILURE_MARKERS = (
    "failed",
    "error",
    "unable to",
    "not allowed",
    "not available",
    "not running",
    "unknown tool",
    "no results found",
    "no video results",
)


def _args_of(function: dict) -> dict:
    """The arguments of a tool call, parsed defensively.

    A call whose JSON is broken still needs a key for the repeat guard, so
    an unparseable argument string comes back as an empty dict instead of
    raising.
    """
    raw = function.get("arguments")
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except (json.JSONDecodeError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _is_failure(result: str | list[dict], previous: int) -> int:
    """Consecutive tool failures, 0 meaning "this one worked"."""
    # A multimodal tool result carrying an image (e.g. desktop_view or a
    # post-click verification close-up) succeeded even if OCR text visible on
    # the user's screen happens to contain words like "error" or "failed".
    if isinstance(result, list) and any(
        isinstance(part, dict) and part.get("type") in ("image_url", "image")
        for part in result
    ):
        return 0

    text = _message_content_text(result).strip()
    if text.startswith("[exit_code:"):
        # Shell commands report their exact exit code; a listing that happens
        # to contain a file named "error.log" is not a tool failure.
        if text.startswith("[exit_code: 0 "):
            return 0
        return previous + 1

    lowered = text.lower()
    if any(marker in lowered for marker in _FAILURE_MARKERS):
        return previous + 1
    return 0


def _prune_old_tool_images(
    messages: list[dict],
    keep_last: int = MAX_RETAINED_TOOL_IMAGES,
) -> None:
    """Keep only the most recent ``keep_last`` tool-returned images in place.

    Multi-step desktop loops can capture 5–10 screenshots in a single turn.
    Replacing older base64 image parts with a short placeholder keeps prompt
    evaluation fast and prevents overflowing the model context window while
    still preserving the latest screenshots for before/after comparison.
    """
    image_slots: list[tuple[int, int]] = []
    for msg_idx, msg in enumerate(messages):
        if msg.get("role") != "tool":
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for part_idx, part in enumerate(content):
            if isinstance(part, dict) and part.get("type") in ("image_url", "image"):
                image_slots.append((msg_idx, part_idx))

    if len(image_slots) <= keep_last:
        return

    for msg_idx, part_idx in image_slots[:-keep_last]:
        content = messages[msg_idx]["content"]
        if isinstance(content, list) and part_idx < len(content):
            content[part_idx] = {
                "type": "text",
                "text": "[earlier screenshot omitted to save context]",
            }


def _format_generic_tool_status(name: str, args: dict) -> str:
    """Fallback live status text for built-in web / extra tools."""
    if name.startswith("web_search"):
        q = str(args.get("query") or "").strip()
        if q:
            short = q if len(q) <= 42 else q[:39] + "..."
            return f'Searching web: "{short}"...'
        return "Searching web..."
    if name.startswith("web_"):
        return "Reading web page..."
    return f"Running {name}..."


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

    def __init__(
        self,
        config: LlamaCppConfig | None = None,
        server_manager=None,
    ) -> None:
        self.client = LlamaCppClient(
            config=config,
            server_manager=server_manager,
        )
        self.web = SafeWebTool()
        self.tools = get_tool_schemas()
        self.enabled_agent_tools: set[str] = agent_tools.default_enabled_names()

        self.extra_tools: list[dict] = []
        self.extra_guideline: str = ""
        self.extra_dispatch = None

        #: What the last turn did, for the UI and for a human counting
        #: loops: how many model calls one user message cost, which tools
        #: ran, and whether a guard had to end the turn. A normal chat
        #: answer is 1 call and no tools; anything else is worth a look.
        self.last_rounds = 0
        self.last_tool_names: list[str] = []
        self.last_guard = ""
        self._active_abort_event: threading.Event | None = None

    def request_abort(self) -> None:
        """Signal the currently running turn (if any) to stop immediately."""
        ev = self._active_abort_event
        if ev is not None:
            ev.set()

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

    def set_enabled_agent_tools(
        self,
        enabled: dict[str, bool] | Iterable[str] | None,
    ) -> None:
        """Enable or disable individual tools from ``agent_tools/``."""
        if enabled is None:
            self.enabled_agent_tools = agent_tools.default_enabled_names()
            return
        if isinstance(enabled, dict):
            resolved = agent_tools.resolve_enabled_map(enabled)
            self.enabled_agent_tools = {
                name for name, is_on in resolved.items() if is_on
            }
            return
        self.enabled_agent_tools = {
            name for name in enabled if agent_tools.handles(name)
        }

    def _all_tools(self) -> list[dict]:
        enabled = getattr(self, "enabled_agent_tools", None)
        agent_schemas = (
            agent_tools.get_tool_schemas(enabled)
            if enabled is not None
            else []
        )
        return self.tools + agent_schemas + self.extra_tools

    def _combined_guideline(self) -> str:
        parts: list[str] = []
        enabled = getattr(self, "enabled_agent_tools", None)
        if enabled:
            agent_note = agent_tools.build_guideline(enabled)
            if agent_note:
                parts.append(agent_note)
        if self.extra_guideline:
            parts.append(self.extra_guideline)
        return "\n\n".join(parts)

    def _call_tools_stream(
        self,
        messages: list[dict],
        abort_event: threading.Event | None = None,
    ):
        return self.client.chat_with_tools_stream(
            messages,
            self._all_tools(),
            extra_guideline=self._combined_guideline(),
            abort_event=abort_event,
        )

    def _run_tool(
        self,
        name: str,
        args: dict,
        abort_event: threading.Event | None = None,
    ) -> str | list[dict]:
        """Route tool calls to agent_tools, extra subsystem tools, or web tools."""
        if agent_tools.handles(name):
            enabled = getattr(self, "enabled_agent_tools", set())
            if name not in enabled:
                return f"Tool {name} is not enabled in this session."
            try:
                return agent_tools.dispatch(
                    name,
                    args,
                    abort_event=abort_event,
                    enabled_tools=enabled,
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("  [agent tool] %s failed", name)
                return f"Tool {name} failed: {exc}"

        if self.extra_dispatch is not None and name not in _WEB_TOOL_NAMES:
            try:
                return self.extra_dispatch(name, args)
            except Exception as exc:  # noqa: BLE001
                logger.exception("  [extra tool] %s failed", name)
                return f"Tool {name} failed: {exc}"

        return dispatch(self.web, name, args)

    def _emit_status(
        self,
        on_status: Callable[[str], None] | None,
        text: str,
    ) -> None:
        if on_status is None:
            return
        try:
            on_status(text)
        except Exception:
            logger.debug("on_status callback failed", exc_info=True)

    # ========================================================
    # ONE TURN
    # ========================================================

    def _turn(
        self,
        messages: list[dict],
        abort_event: threading.Event | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> Iterator[str]:
        """Run one user turn: model, tools, model, until she answers.

        Every stop here is the model's own or a guard against repeating
        herself; nothing is ever injected into the conversation to push
        her towards a tool. That was the old "nudge": it invented a user
        message telling her she was avoiding the tool, which she then
        read as something the user had said, searched for a conversation
        about itself, and looped on.

        Stops that end a turn early:
          * user kill-switch / abort_event
          * the same non-stateful tool call again (or 3+ identical stateful
            calls back-to-back with no intervening action)
          * two tool failures in a row
          * the wall-clock budget
        """
        started = time.monotonic()
        used_calls: set[tuple[str, str]] = set()
        last_stateful_key: tuple[str, str] | None = None
        consecutive_stateful = 0
        failures = 0

        self.last_rounds = 0
        self.last_tool_names = []
        self.last_guard = ""
        self._active_abort_event = abort_event

        def _aborted() -> bool:
            return abort_event is not None and abort_event.is_set()

        try:
            for round_num in range(MAX_TOOL_ROUNDS):
                if _aborted():
                    self.last_guard = "aborted"
                    logger.info("  turn aborted before round %d", round_num + 1)
                    return

                self.last_rounds = round_num + 1
                logger.debug("=== Agent round %d ===", round_num + 1)
                if round_num > 0:
                    self._emit_status(on_status, "Thinking...")

                _prune_old_tool_images(messages)

                assistant_msg: dict = {"role": "assistant", "content": "", "tool_calls": None}
                streamed_any = False

                for event_type, payload in self._call_tools_stream(
                    messages, abort_event=abort_event
                ):
                    if _aborted():
                        self.last_guard = "aborted"
                        logger.info("  turn aborted during model stream")
                        return
                    if event_type == "token":
                        if payload:
                            streamed_any = True
                            yield payload
                    elif event_type == "done":
                        assistant_msg = payload

                if _aborted() or assistant_msg.get("finish_reason") == "aborted":
                    self.last_guard = "aborted"
                    logger.info("  turn aborted after model stream")
                    return

                content = assistant_msg.get("content") or ""
                tool_calls = assistant_msg.get("tool_calls")

                logger.debug("  raw content: %r", content[:300])
                logger.debug(
                    "  structured tool_calls: %s",
                    "YES" if tool_calls else "None",
                )

                # Native tool calls are the normal path; the text shape is
                # only ever a fallback, and it is never described to the model.
                if not tool_calls and content:
                    tool_calls = _parse_text_tool_calls(content)
                    if tool_calls:
                        logger.info(
                            "  recovered a text tool call: %s",
                            tool_calls[0]["function"]["name"],
                        )

                # ── No tool call: this is her answer ──
                if not tool_calls:
                    if streamed_any:
                        return
                    answer = _strip_tool_markup(content)
                    if not answer:
                        self.last_guard = "empty reply"
                        logger.warning(
                            "  round %d gave an empty reply", round_num + 1,
                        )
                        return
                    yield answer
                    return

                # ── Repeat guard ──
                # Stateful desktop tools (screenshots, clicks, keypresses) are
                # legitimately called multiple times with the same arguments
                # after intermediate actions, so we only block them when the
                # exact same call repeats back-to-back without anything else.
                fresh: list[dict] = []
                repeats: list[dict] = []
                for call in tool_calls:
                    func = call["function"]
                    name = func["name"]
                    key = (
                        name,
                        json.dumps(_args_of(func), sort_keys=True),
                    )
                    if agent_tools.is_stateful(name):
                        if key == last_stateful_key:
                            consecutive_stateful += 1
                        else:
                            last_stateful_key = key
                            consecutive_stateful = 1
                        if consecutive_stateful > MAX_CONSECUTIVE_STATEFUL_REPEATS:
                            repeats.append(call)
                            continue
                        fresh.append(call)
                    else:
                        last_stateful_key = None
                        consecutive_stateful = 0
                        if key in used_calls:
                            repeats.append(call)
                            continue
                        used_calls.add(key)
                        fresh.append(call)

                messages.append(assistant_msg)
                if not assistant_msg.get("tool_calls") and tool_calls:
                    # A text-shaped call still has to be stored as a real
                    # tool call, or the tool results that follow it would have
                    # nothing to belong to.
                    messages[-1] = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": tool_calls,
                    }

                # A repeat is answered, not executed: the message sequence
                # needs a reply for every call id, and the honest reply is
                # "she already has that answer".
                if repeats:
                    self.last_guard = "repeat guard"

                for call in repeats:
                    logger.info("  already ran %s this turn", call["function"]["name"])
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": ALREADY_RAN_NOTE,
                        }
                    )

                if not fresh:
                    self.last_guard = "repeat guard"
                    logger.info("  every call this turn was a repeat; answering now")
                    yield from self._plain_answer_stream(messages, abort_event=abort_event)
                    return

                # ── Time budget ──
                if time.monotonic() - started > TURN_BUDGET_SECONDS:
                    self.last_guard = "time budget"
                    logger.warning(
                        "  turn passed %.0fs; answering with what she has",
                        TURN_BUDGET_SECONDS,
                    )
                    for call in fresh:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": call["id"],
                                "content": OUT_OF_TIME_NOTE,
                            }
                        )
                    yield from self._plain_answer_stream(messages, abort_event=abort_event)
                    return

                # ── Execute the calls ──
                for idx, call in enumerate(fresh):
                    if _aborted():
                        self.last_guard = "aborted"
                        logger.info("  turn aborted before executing %s", call["function"]["name"])
                        return

                    if len(self.last_tool_names) >= MAX_TOOL_CALLS:
                        logger.info(
                            "  %d calls this turn; answering with what she has",
                            MAX_TOOL_CALLS,
                        )
                        self.last_guard = "call cap"
                        for skipped in fresh[idx:]:
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": skipped["id"],
                                    "content": CALL_CAP_NOTE,
                                }
                            )
                        yield from self._plain_answer_stream(messages, abort_event=abort_event)
                        return

                    func = call["function"]
                    name = func["name"]
                    args = _args_of(func)

                    status_msg = (
                        agent_tools.format_status(name, args)
                        if agent_tools.handles(name)
                        else _format_generic_tool_status(name, args)
                    )
                    self._emit_status(on_status, status_msg)

                    logger.info("  -> %s(%s)", name, args)
                    self.last_tool_names.append(name)
                    result = self._run_tool(name, args, abort_event=abort_event)

                    if _aborted():
                        self.last_guard = "aborted"
                        logger.info("  turn aborted during %s", name)
                        return

                    failures = _is_failure(result, failures)
                    if failures:
                        logger.warning(
                            "  tool %s failed (%d in a row)", name, failures,
                        )
                    preview_text = _message_content_text(result)
                    logger.info(
                        "  result (%d text chars%s): %s",
                        len(preview_text),
                        ", +image" if isinstance(result, list) else "",
                        preview_text[:200],
                    )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "content": result,
                        }
                    )

                if failures >= MAX_CONSECUTIVE_TOOL_FAILURES:
                    self.last_guard = "tool failures"
                    logger.warning(
                        "  %d failures in a row; answering from what she has",
                        failures,
                    )
                    yield from self._plain_answer_stream(messages, abort_event=abort_event)
                    return
            else:
                # Rounds used up without an answer of her own.
                logger.info("  %d rounds used; asking once for an answer", MAX_TOOL_ROUNDS)
                yield from self._plain_answer_stream(messages, abort_event=abort_event)
        finally:
            if self._active_abort_event is abort_event:
                self._active_abort_event = None

    def _plain_answer_stream(
        self,
        messages: list[dict],
        abort_event: threading.Event | None = None,
    ) -> Iterator[str]:
        """Stream a spoken answer with no tools offered."""
        if abort_event is not None and abort_event.is_set():
            return
        _prune_old_tool_images(messages)
        streamed_any = False
        final_msg: dict = {}
        for event_type, payload in self.client.chat_with_tools_stream(
            messages, tools=None, extra_guideline=None, abort_event=abort_event
        ):
            if abort_event is not None and abort_event.is_set():
                return
            if event_type == "token" and payload:
                streamed_any = True
                yield payload
            elif event_type == "done":
                final_msg = payload

        if not streamed_any:
            answer = _strip_tool_markup(final_msg.get("content") or "")
            if answer:
                yield answer
            else:
                logger.warning(
                    "  no words came back without tools (finish: %s, tool_calls: %s); "
                    "staying silent",
                    final_msg.get("finish_reason"),
                    bool(final_msg.get("tool_calls")),
                )

    def ask(
        self,
        messages: list[dict[str, str]],
        abort_event: threading.Event | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> str:
        """One turn, buffered. ``messages`` is the full history."""
        with self.client.lease("agent_turn"):
            return "".join(
                self._turn(messages, abort_event=abort_event, on_status=on_status)
            )

    def ask_stream(
        self,
        messages: list[dict[str, str]],
        abort_event: threading.Event | None = None,
        on_status: Callable[[str], None] | None = None,
    ) -> Iterator[str]:
        """One turn, streamed.

        Chunks are whole answers rather than single characters: the UI
        concatenates them, and a chunk boundary in the middle of a
        sentence would only make Kokoro stutter.
        """
        with self.client.lease("agent_turn"):
            yield from self._turn(
                messages, abort_event=abort_event, on_status=on_status
            )
