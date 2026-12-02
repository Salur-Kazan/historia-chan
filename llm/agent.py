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
import time
from typing import Iterator

from .client import LlamaCppClient, LlamaCppConfig
from .safe_web_tool import SafeWebTool, get_tool_schemas, dispatch

logger = logging.getLogger(__name__)

#: Rounds inside one user turn. Four is plenty for "look, then act, then
# read the answer"; eight only ever meant a stuck model could spend twice
# as many calls before the user gave up waiting.
MAX_TOOL_ROUNDS = 4

#: Wall-clock budget for one turn. llama.cpp answers in seconds, so a turn
# still running after a minute and a half is stuck, and ending it with an
# answer beats hanging until the user kills the server.
TURN_BUDGET_SECONDS = 90.0

#: Two tool errors in a row means what she is reaching for is not going
# to work this turn; answering from what she has beats another attempt.
MAX_CONSECUTIVE_TOOL_FAILURES = 2

#: Tool calls allowed in one turn, counting across rounds. A round cap
# alone is not enough: a model that emits several calls per reply can
# spend 4 rounds on 10 lookups, each a different query, and every one of
# them is legal under the repeat guard. Past this many calls the turn is
# a search that is not converging.
MAX_TOOL_CALLS = 6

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


def _is_failure(result: str, previous: int) -> int:
    """Consecutive tool failures, 0 meaning "this one worked"."""
    lowered = (result or "").lower()
    if any(marker in lowered for marker in _FAILURE_MARKERS):
        return previous + 1
    return 0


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

    # ========================================================
    # ONE TURN
    # ========================================================

    def _turn(self, messages: list[dict]) -> Iterator[str]:
        """Run one user turn: model, tools, model, until she answers.

        Every stop here is the model's own or a guard against repeating
        herself; nothing is ever injected into the conversation to push
        her towards a tool. That was the old "nudge": it invented a user
        message telling her she was avoiding the tool, which she then
        read as something the user had said, searched for a conversation
        about itself, and looped on.

        Stops that end a turn early:
          * the same tool call again (answered from what she already has)
          * two tool failures in a row
          * the wall-clock budget
        """
        started = time.monotonic()
        used_calls: set[tuple[str, str]] = set()
        failures = 0

        self.last_rounds = 0
        self.last_tool_names = []
        self.last_guard = ""

        for round_num in range(MAX_TOOL_ROUNDS):
            self.last_rounds = round_num + 1
            logger.debug("=== Agent round %d ===", round_num + 1)

            raw = self._call_tools(messages)
            assistant_msg = raw["choices"][0]["message"]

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
                answer = _strip_tool_markup(content)
                if not answer:
                    self.last_guard = "empty reply"
                    # She produced markup, a thinking block, or nothing.
                    # Logged rather than invented around: a blank answer is
                    # visible in the HUD instead of a sentence about a
                    # tool she never used.
                    logger.warning(
                        "  round %d gave an empty reply", round_num + 1,
                    )
                    return
                yield answer
                return

            # ── Repeat guard ──
            fresh: list[dict] = []
            repeats: list[dict] = []
            for call in tool_calls:
                func = call["function"]
                key = (
                    func["name"],
                    json.dumps(_args_of(func), sort_keys=True),
                )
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
                yield self._plain_answer(messages)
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
                yield self._plain_answer(messages)
                return

            # ── Execute the calls ──
            for call in fresh:
                if len(self.last_tool_names) >= MAX_TOOL_CALLS:
                    logger.info(
                        "  %d calls this turn; answering with what she has",
                        MAX_TOOL_CALLS,
                    )
                    self.last_guard = "call cap"
                    for skipped in fresh[len(self.last_tool_names):]:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": skipped["id"],
                                "content": CALL_CAP_NOTE,
                            }
                        )
                    yield self._plain_answer(messages)
                    return

                func = call["function"]
                name = func["name"]
                args = _args_of(func)

                logger.info("  -> %s(%s)", name, args)
                self.last_tool_names.append(name)
                result_text = self._run_tool(name, args)
                failures = _is_failure(result_text, failures)
                if failures:
                    logger.warning(
                        "  tool %s failed (%d in a row)", name, failures,
                    )
                logger.info(
                    "  result (%d chars): %s",
                    len(result_text),
                    result_text[:200],
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": result_text,
                    }
                )

            if failures >= MAX_CONSECUTIVE_TOOL_FAILURES:
                self.last_guard = "tool failures"
                logger.warning(
                    "  %d failures in a row; answering from what she has",
                    failures,
                )
                yield self._plain_answer(messages)
                return
        else:
            # Rounds used up without an answer of her own.
            logger.info("  %d rounds used; asking once for an answer", MAX_TOOL_ROUNDS)
            yield self._plain_answer(messages)

    def _plain_answer(self, messages: list[dict]) -> str:
        """Ask once for a spoken answer, with no tools offered.

        Not a nudge: no sentence is added to the conversation. The request
        simply has no tools, so words are the only thing she can produce
        with what she already has in the history.
        """
        raw = self.client.chat_with_tools(messages, tools=None, extra_guideline=None)
        choice = raw["choices"][0]
        message = choice["message"]
        answer = _strip_tool_markup(message.get("content") or "")
        if not answer:
            # finish_reason says which kind of emptiness this is: "length"
            # means the answer was cut off, "tool_calls" that the model
            # reached for a tool anyway, "stop" that it truly said nothing.
            logger.warning(
                "  no words came back without tools (finish: %s, tool_calls: %s); "
                "staying silent",
                choice.get("finish_reason"),
                bool(message.get("tool_calls")),
            )
        return answer

    def ask(self, messages: list[dict[str, str]]) -> str:
        """One turn, buffered. ``messages`` is the full history."""
        with self.client.lease("agent_turn"):
            return "".join(self._turn(messages))

    def ask_stream(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """One turn, streamed.

        Chunks are whole answers rather than single characters: the UI
        concatenates them, and a chunk boundary in the middle of a
        sentence would only make Kokoro stutter.
        """
        with self.client.lease("agent_turn"):
            yield from self._turn(messages)
