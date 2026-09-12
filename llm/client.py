from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import requests


@dataclass(slots=True)
class LlamaCppConfig:
    base_url: str = os.environ.get(
        "LLAMACPP_BASE_URL",
        "http://127.0.0.1:8080",
    )

    model: str = os.environ.get(
        "LLAMACPP_MODEL",
        "local-model",
    )

    timeout: float = 120.0


# ──────────────────────────────────────────────────
# Tool-call format we force the model to use in text.
# We do NOT rely on the API's structured `tool_calls`
# field because many local models / llama.cpp builds
# don't implement it correctly.
# ──────────────────────────────────────────────────

TOOL_CALL_FORMAT_INSTRUCTION = """
TOOL USAGE — CRITICAL INSTRUCTIONS:

You have these tools available. When you need to use one, you MUST output
EXACTLY this format as your ENTIRE response (no other text in the same message):

<function=TOOL_NAME>
{"param1": "value1", "param2": "value2"}
</function>

Available tools:

1. web_search — Search the internet.
   Parameters: {"query": "your search query"}

2. web_read_page — Fetch a webpage and get its text.
   Parameters: {"url": "https://example.com"}

3. web_extract_info — Fetch a page focused on a topic.
   Parameters: {"url": "https://example.com", "topic": "what to look for"}

4. web_summarize — Fetch multiple pages for summarisation.
   Parameters: {"urls": ["https://a.com", "https://b.com"]}

5. web_compare — Fetch multiple pages for comparison.
   Parameters: {"urls": ["https://a.com", "https://b.com"], "topic": "comparison topic"}

6. web_search_videos — Search YouTube for a song or video.
   Parameters: {"query": "Mili world.execute"}

RULES:
- If you do NOT know an answer, you MUST call web_search. Do not guess.
- Do NOT say "I'll search", "Let me check", "Rather than guess I'll verify".
  Just OUTPUT THE TOOL CALL. Nothing else in that message.
- The tool call format above is MANDATORY. Use it exactly.
- After you receive the tool result (it will appear as a new message), then answer the user naturally.
- You may call multiple tools across multiple turns.
- NEVER invent URLs or links. If you don't have them, search first.
- For songs, music videos or any YouTube request, use web_search_videos, NOT web_search.
- Search queries must be SHORT keyword lists (2-6 words): no full sentences, no punctuation.
  "Mili - world.execute(me);" becomes "Mili world.execute".
- If a search returns nothing useful, rephrase with different keywords and search again
  before giving up.

EXAMPLE:
User: "What's the capital of France?"
You: Paris. (you know this, no tool needed)

User: "Give me the YouTube link for Mili - world.execute(me);"
You: <function=web_search>
{"query": "Mili world.execute official music video YouTube"}
</function>

(That is your ENTIRE response. No preamble. No "let me search". Just the call.)
"""


class LlamaCppClient:

    AVATAR_FILES = (
        "01-identity.txt",
        "02-personality.txt",
        "03-relationship.txt",
        "04-advisor_role.txt",
        "05-behavior.txt",
        "06-emotional_behavior.txt",
        "07-speech.txt",
        "08-overall.txt",
        "09-tool_guideline.txt"
    )

    def __init__(
        self,
        config: LlamaCppConfig | None = None,
    ) -> None:
        self.config = config or LlamaCppConfig()
        self.avatar_dir = Path(__file__).resolve().parent.parent / "avatar"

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

    def load_avatar_prompt(self) -> str:
        """Load and combine Historia's character definition files."""
        sections: list[str] = []

        for filename in self.AVATAR_FILES:
            path = self.avatar_dir / filename

            if not path.is_file():
                raise FileNotFoundError(
                    f"Historia avatar file not found: {path}"
                )

            content = path.read_text(encoding="utf-8").strip()

            if content:
                sections.append(content)

        if not sections:
            raise RuntimeError(
                f"No Historia avatar instructions were loaded from {self.avatar_dir}"
            )

        return "\n\n".join(sections)

    def _build_messages(
        self,
        messages: Iterable[dict[str, str]],
        include_tools: bool = False,
    ) -> list[dict[str, str]]:
        """Add Historia's character definition to the system prompt."""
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

        combined_system = avatar_prompt

        if system_messages:
            combined_system += (
                "\n\n--- Additional system instructions ---\n\n"
                + "\n\n".join(system_messages)
            )

        # Inject tool format instructions when tools are active.
        # This is the KEY fix: the model gets explicit text-format
        # instructions instead of relying on the API's `tools` field.
        if include_tools:
            combined_system += "\n\n" + TOOL_CALL_FORMAT_INSTRUCTION

        return [
            {"role": "system", "content": combined_system},
            *other_messages,
        ]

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

        response = requests.post(
            f"{self.config.base_url}/chat/completions",
            json=payload,
            timeout=self.config.timeout,
        )
        response.encoding = "utf-8"
        response.raise_for_status()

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

        response = requests.post(
            f"{self.config.base_url}/chat/completions",
            json=payload,
            stream=True,
            timeout=self.config.timeout,
        )
        response.encoding = "utf-8"
        response.raise_for_status()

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
    ) -> dict:
        """Send messages to the LLM with tool instructions in the system prompt.

        We still pass `tools` to the API (in case the model/server does
        support it), but we ALSO inject the format into the system prompt
        so the model has a text-based fallback it can rely on.
        """
        payload: dict = {
            "model": self.config.model,
            "messages": self._build_messages(messages, include_tools=True),
            "temperature": 0.1,  # Low temp = deterministic tool calls
            "stream": False,
        }

        # Include tools in the payload IF provided (some servers handle it)
        if tools:
            payload["tools"] = tools

        response = requests.post(
            f"{self.config.base_url}/chat/completions",
            json=payload,
            timeout=self.config.timeout,
        )
        response.encoding = "utf-8"
        response.raise_for_status()

        data = response.json()
        message = data["choices"][0]["message"]

        # Strip thinking from content before returning
        if message.get("content"):
            message["content"] = self._strip_thinking(message["content"])

        return data