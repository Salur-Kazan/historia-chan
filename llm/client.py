from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Iterator

import requests

if TYPE_CHECKING:
    from .server_manager import LlamaServerManager

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class LlamaCppConfig:
    base_url: str = os.environ.get(
        "LLAMACPP_BASE_URL",
        "http://127.0.0.1:8080/v1",
    )

    model: str = os.environ.get(
        "LLAMACPP_MODEL",
        "local-model",
    )

    #: A stuck round should end as an error the app can show, not hang
    #: until the user kills the server out of frustration.
    timeout: float = 120.0


# ------------------------------------------------------------------
# How the system prompt is put together
#
#   1. avatar/<character>/*.txt    who she is            personality
#   2. avatar/system/*.txt         what she can reach    equipment
#   3. a subsystem's own block      the game block, live command list
#   4. per-request system messages  memories, Chat Instructions panel
#
# The character comes first: she should read the notes the way a person
# reads a manual, not as a description of herself. The notes are kept
# short and plainly worded on purpose. A block written in caps and
# absolutes ("MANDATORY", "NEVER", "override all other instructions")
# competes with the personality for the model's attention and wins,
# which is how she began talking about tools nobody had asked for.
#
# There is no text tool-call format in here. This server does structured
# tool calling by itself (see chat_with_tools), so the format never
# needs describing in prose. llm/agent.py keeps a silent parser for the
# <function=...> shape in case a model writes one anyway.
# ------------------------------------------------------------------


class LlamaCppClient:

    #: Folder (inside ``avatar/``) used when no character folder is
    #: explicitly selected by the user.
    DEFAULT_CHARACTER_DIRNAME = "historia"

    #: Folders inside ``avatar/`` that are not characters: the session
    #: notes (``avatar/system``) and the rollback copy
    #: (``avatar/prompt_old``). Both UIs list the folders they find in
    #: ``avatar/``, so they ask ``is_character_dir`` instead of offering
    #: every directory, including an empty one.
    RESERVED_CHARACTER_DIRS: frozenset[str] = frozenset(
        {"system", "prompt_old"}
    )

    #: The session note added while at least one tool is live. The game
    #: note (``avatar/system/game.txt``) is read by
    #: ``gaming/minecraft/prompt.py``, which appends the live command
    #: reference to it.
    TOOLS_NOTE_FILENAME = "tools.txt"

    def __init__(
        self,
        config: LlamaCppConfig | None = None,
        character_dir: str | Path | None = None,
        server_manager: LlamaServerManager | None = None,
    ) -> None:
        self.config = config or LlamaCppConfig()
        from app_paths import avatar_dir as _avatar_dir
        self.avatar_dir = _avatar_dir()
        self.character_dir: str | Path | None = character_dir
        self.server_manager: LlamaServerManager | None = server_manager

    def lease(self, reason: str = "chat"):
        """Acquire the managed local llama-server for a request, if active."""
        if self.server_manager is not None:
            return self.server_manager.lease(reason)
        return contextlib.nullcontext()

    # ========================================================
    # CHARACTER FOLDER
    # ========================================================

    @property
    def active_character_dir(self) -> Path:
        """The character folder the client is currently using.

        Falls back to ``avatar/historia`` when no folder has been
        selected.
        """
        if self.character_dir is None:
            return self.avatar_dir / self.DEFAULT_CHARACTER_DIRNAME
        return Path(self.character_dir)

    @property
    def using_default_character(self) -> bool:
        return self.character_dir is None

    @property
    def system_notes_dir(self) -> Path:
        """``avatar/system``: the fixed notes that are not personality.

        A property rather than a constant so the prompt report (or a
        test) can point it somewhere else.
        """
        return self.avatar_dir / "system"

    # ========================================================
    # STRIP THINKING / REASONING FROM MODEL OUTPUT
    # ========================================================

    @staticmethod
    def _strip_thinking(text: str) -> str:
        """Remove chain-of-thought / reasoning blocks from model output.

        Handles common formats:
          - <think>...</think>
          - 
          - Lines starting with 'Thinking:' or 'Reasoning:'
          - Qwen-style where thinking is before a separator
        """
        if not text:
            return ""

        # Remove <think>...</think> blocks
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

        # Remove  blocks
        text = re.sub(r"", "", text, flags=re.DOTALL)

        # Remove <reasoning>...</reasoning> blocks
        text = re.sub(r"<reasoning>.*?</reasoning>", "", text, flags=re.DOTALL)

        # Some models prefix thinking with a marker line
        # e.g. "Thinking:\n...\n\nActual answer here"
        # If the text has a clear separator like "\n\n---\n" or "\n\nAnswer:"
        # and everything before looks like reasoning, strip it.
        # (Conservative: only strip if we find a known thinking tag above.)

        return text.strip()

    # ========================================================
    # AVATAR / CHARACTER PROMPT
    # ========================================================

    @classmethod
    def is_character_dir(cls, path: Path) -> bool:
        """True when ``path`` is a character folder.

        Reserved names are skipped, and a folder holding no prompt files
        is not offered either: selecting one only ends in the
        "no character prompt files were found" error, so listing it
        would be a trap.
        """
        if not path.is_dir():
            return False
        if path.name.lower() in cls.RESERVED_CHARACTER_DIRS:
            return False
        try:
            has_prompt = any(
                entry.is_file() and entry.suffix.lower() == ".txt"
                for entry in path.iterdir()
            )
        except OSError:
            return False
        return has_prompt

    def _read_character_folder(self, folder: Path) -> list[str]:
        """Read every text file in a character folder (sorted by name).

        Skips sub-folders.

        Raises a ``FileNotFoundError`` / ``RuntimeError`` with a clear,
        user-facing message when the folder is missing or a file cannot
        be read.
        """
        if not folder.is_dir():
            raise FileNotFoundError(
                f"Character folder not found: {folder}"
            )

        try:
            entries = sorted(
                folder.iterdir(),
                key=lambda p: p.name.lower(),
            )
        except OSError as exc:
            raise RuntimeError(
                f"Could not open the character folder {folder}: {exc}"
            ) from exc

        sections: list[str] = []

        for path in entries:
            if not path.is_file():
                continue

            try:
                content = path.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeDecodeError) as exc:
                raise RuntimeError(
                    f"Could not read the character file "
                    f"{path.name} in {folder}: {exc}"
                ) from exc

            if content:
                sections.append(content)

        return sections

    def _read_system_note(self, filename: str) -> str:
        """Read one note from ``avatar/system/``.

        Notes belong to the app rather than to a character, and each one
        is optional: a missing or unreadable note is simply no note, so
        a character can still talk.
        """
        path = self.system_notes_dir / filename
        try:
            return path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError):
            return ""

    def load_avatar_prompt(self) -> str:
        """Load and combine the active character's definition files.

        The character files come from the selected character folder
        (default: ``avatar/historia``). Nothing else is mixed in here:
        the session notes are added by _build_messages, which keeps a
        character definition about the character.
        """
        folder = self.active_character_dir
        sections = self._read_character_folder(folder)

        if not sections:
            raise RuntimeError(
                f"No character prompt files were found in {folder}"
            )

        return "\n\n".join(sections)

    def _build_messages(
        self,
        messages: Iterable[dict[str, str]],
        include_tools: bool = False,
        extra_guideline: str | None = None,
    ) -> list[dict[str, str]]:
        """Add the active character's definition to the system prompt."""
        original_messages = list(messages)
        avatar_prompt = self.load_avatar_prompt()

        system_messages: list[str] = []
        other_messages: list[dict[str, str]] = []

        for message in original_messages:
            if message.get("role") == "system":
                content = message.get("content", "").strip()
                if content:
                    system_messages.append(content)
            else:
                other_messages.append(message)

        # Personality first, then the notes describing what is live right
        # now, then the blocks the app rebuilds every request (memories,
        # the Chat Instructions panel). Fixed text comes first so llama.cpp
        # keeps its prompt cache warm; what changes per turn sits last.
        sections: list[str] = [avatar_prompt]

        if include_tools:
            note = self._read_system_note(self.TOOLS_NOTE_FILENAME)
            if note:
                sections.append(note)

            # A subsystem (Minecraft now, others later) supplies its own
            # block. Empty/None means nothing is registered, which is the
            # whole point: with no world connected there is no game text
            # in the prompt at all.
            if extra_guideline:
                sections.append(str(extra_guideline).strip())

        sections.extend(system_messages)

        return [
            {"role": "system", "content": "\n\n".join(sections)},
            *other_messages,
        ]

    # ========================================================
    # REQUESTS
    # ========================================================

    def _post(self, payload: dict, *, stream: bool = False):
        """POST one chat-completion request, retrying a dead connection once.

        llama.cpp comes back almost immediately, so one retry turns
        "Historia froze, I killed the server" into a request that simply
        works. Nothing streamed is ever replayed: a connection error
        happens before the first byte arrives, and a failure in the middle
        of a stream is left to the caller.

        HTTP status errors are not retried; a 400/404 is a wrong setup,
        not a hiccup, and retrying it would only hide the message.
        """
        url = f"{self.config.base_url}/chat/completions"

        for attempt in (1, 2):
            try:
                response = requests.post(
                    url,
                    json=payload,
                    stream=stream,
                    timeout=self.config.timeout,
                )
            except (
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
            ) as exc:
                if attempt == 2:
                    raise
                logger.warning(
                    "chat request failed (%s); retrying once", exc,
                )
                if (
                    self.server_manager is not None
                    and self.server_manager.is_managed
                ):
                    self.server_manager.ensure_running()
                continue

            response.encoding = "utf-8"
            response.raise_for_status()
            return response

    # ========================================================
    # NORMAL CHAT
    # ========================================================

    def chat(
        self,
        messages: Iterable[dict[str, str]],
    ) -> str:
        payload = {
            "model": self.config.model,
            "messages": self._build_messages(messages),
            "temperature": 0.7,
            "stream": False,
        }

        with self.lease("chat"):
            response = self._post(payload)

        data = response.json()
        content = data["choices"][0]["message"]["content"] or ""
        return self._strip_thinking(content).strip()

    # ========================================================
    # STREAMING CHAT
    # ========================================================

    def chat_stream(
        self,
        messages: Iterable[dict[str, str]],
    ) -> Iterator[str]:
        payload = {
            "model": self.config.model,
            "messages": self._build_messages(messages),
            "temperature": 0.7,
            "stream": True,
        }

        with self.lease("chat_stream"):
            response = self._post(payload, stream=True)

            try:
                for line in response.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices", [])
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    content = delta.get("content")
                    if content:
                        yield content
            finally:
                response.close()

    # ========================================================
    # TOOL-CALLING CHAT (for the web agent)
    # ========================================================

    def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        extra_guideline: str | None = None,
    ) -> dict:
        """Send messages to the LLM while tools are live.

        The tools are passed to the API, which is how this server answers
        them: the format is never described in the prompt. ``extra_guideline``
        is the one block a subsystem adds (the Minecraft note plus the
        live command reference) and only exists while that subsystem is
        running.

        Temperature sits at 0.35, not near zero. A very low temperature
        makes a local model repeat the exact same tokens, which is how a
        tool round turns into the same call over and over.
        """
        payload: dict = {
            "model": self.config.model,
            # The note about tools appears exactly when something is
            # registered. _plain_answer() sends no tools on purpose, so
            # its prompt has no tool text in it either.
            "messages": self._build_messages(
                messages,
                include_tools=bool(tools) or bool(extra_guideline),
                extra_guideline=extra_guideline,
            ),
            "temperature": 0.35,
            "stream": False,
        }

        if tools:
            payload["tools"] = tools

        with self.lease("chat_with_tools"):
            response = self._post(payload)

        data = response.json()
        message = data["choices"][0]["message"]

        # Strip thinking from content before returning
        if message.get("content"):
            message["content"] = self._strip_thinking(message["content"])

        return data

    def chat_with_tools_stream(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        extra_guideline: str | None = None,
        abort_event: threading.Event | None = None,
    ) -> Iterator[tuple[str, object]]:
        """Stream a chat-completion request that may also emit tool calls.

        Yields:
          - ``("token", str)`` for each visible answer chunk as it arrives
            (with ``<think>...</think>`` and ``<reasoning>...</reasoning>``
            blocks filtered out on the fly).
          - ``("done", dict)`` once at the end with the assembled
            ``{"role": "assistant", "content": ..., "tool_calls": ..., "finish_reason": ...}``.
        """
        payload: dict = {
            "model": self.config.model,
            "messages": self._build_messages(
                messages,
                include_tools=bool(tools) or bool(extra_guideline),
                extra_guideline=extra_guideline,
            ),
            "temperature": 0.35,
            "stream": True,
        }

        if tools:
            payload["tools"] = tools

        raw_parts: list[str] = []
        tool_calls_by_index: dict[int, dict] = {}
        finish_reason: str | None = None
        suppress_stream = False

        # Stateful filter for <think>...</think>, <reasoning>...</reasoning>,
        # and text-shaped <function=...> tool calls.
        pending = ""
        in_hidden_tag: str | None = None  # "</think>" or "</reasoning>"

        def _drain_pending(*, final: bool = False) -> str:
            nonlocal pending, in_hidden_tag, suppress_stream
            out: list[str] = []

            while pending:
                if suppress_stream:
                    pending = ""
                    break

                if in_hidden_tag is not None:
                    end_idx = pending.lower().find(in_hidden_tag)
                    if end_idx != -1:
                        pending = pending[end_idx + len(in_hidden_tag):]
                        in_hidden_tag = None
                        continue
                    # Keep tail in case closing tag is split across chunks
                    if not final and len(pending) > len(in_hidden_tag):
                        pending = pending[-len(in_hidden_tag):]
                    elif final:
                        pending = ""
                    break

                lt_idx = pending.find("<")
                if lt_idx == -1:
                    out.append(pending)
                    pending = ""
                    break

                if lt_idx > 0:
                    out.append(pending[:lt_idx])
                    pending = pending[lt_idx:]

                lower_p = pending.lower()
                if lower_p.startswith("<think>"):
                    pending = pending[len("<think>"):]
                    in_hidden_tag = "</think>"
                    continue
                if lower_p.startswith("<reasoning>"):
                    pending = pending[len("<reasoning>"):]
                    in_hidden_tag = "</reasoning>"
                    continue
                if lower_p.startswith("<function="):
                    suppress_stream = True
                    pending = ""
                    break

                # If pending could still become one of the tags above, wait for more chunks
                if not final and any(
                    tag.startswith(lower_p)
                    for tag in ("<think>", "<reasoning>", "<function=")
                ):
                    break

                # Otherwise "<" is ordinary text (e.g. "<5 blocks")
                out.append(pending[0])
                pending = pending[1:]

            return "".join(out)

        with self.lease("chat_with_tools_stream"):
            if abort_event is not None and abort_event.is_set():
                yield (
                    "done",
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": None,
                        "finish_reason": "aborted",
                    },
                )
                return
            response = self._post(payload, stream=True)
            try:
                for line in response.iter_lines(decode_unicode=True):
                    if abort_event is not None and abort_event.is_set():
                        finish_reason = "aborted"
                        break
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[len("data:"):].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue

                    choice = choices[0]
                    if choice.get("finish_reason"):
                        finish_reason = choice.get("finish_reason")

                    delta = choice.get("delta") or {}

                    # Structured tool call deltas
                    tc_deltas = delta.get("tool_calls")
                    if tc_deltas:
                        suppress_stream = True
                        for tc in tc_deltas:
                            idx = int(tc.get("index", 0))
                            entry = tool_calls_by_index.setdefault(
                                idx,
                                {
                                    "id": tc.get("id") or f"call_{idx}",
                                    "type": tc.get("type") or "function",
                                    "function": {"name": "", "arguments": ""},
                                },
                            )
                            if tc.get("id"):
                                entry["id"] = tc["id"]
                            if tc.get("type"):
                                entry["type"] = tc["type"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                entry["function"]["name"] += fn["name"]
                            if fn.get("arguments"):
                                entry["function"]["arguments"] += fn["arguments"]

                    content_piece = delta.get("content")
                    if content_piece:
                        raw_parts.append(content_piece)
                        if not suppress_stream:
                            pending += content_piece
                            safe = _drain_pending(final=False)
                            if safe:
                                yield ("token", safe)

                if not suppress_stream and pending:
                    safe = _drain_pending(final=True)
                    if safe:
                        yield ("token", safe)
            finally:
                response.close()

        raw_full = "".join(raw_parts)
        clean_full = self._strip_thinking(raw_full)
        assembled_calls = [
            tool_calls_by_index[idx]
            for idx in sorted(tool_calls_by_index)
        ] or None

        yield (
            "done",
            {
                "role": "assistant",
                "content": clean_full,
                "tool_calls": assembled_calls,
                "finish_reason": finish_reason,
            },
        )