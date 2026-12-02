"""The lightweight memory LLM and the actions it can take.

After every completed user/Historia turn, :class:`MemoryExtractor`
checks only that new turn:

1. it looks up the existing memories similar to the turn,
2. it asks the memory model (a small, deterministic/JSON-oriented
   model - intentionally NOT the main chat model) which durable
   memories should be added, updated or removed,
3. it applies the returned actions to the MemoryStore.

There is no keyword-specific code: the model decides from the
conversation itself.

By default the memory model is the same llama.cpp server as the chat.
Point it at a dedicated lighter model with the environment variables
``MEMORY_LLM_BASE_URL`` and/or ``MEMORY_LLM_MODEL``.
"""

from __future__ import annotations

import contextlib
import json
import os
import re

import requests

from llm.client import LlamaCppConfig

from .store import CATEGORY_DESCRIPTIONS, MEMORY_CATEGORIES, MemoryStore

_TIMEOUT_SECONDS = 180.0


def _memory_llm_config() -> LlamaCppConfig:
    """Defaults to the main chat server; MEMORY_LLM_* env vars override
    so the memory model can be a separate lightweight model."""
    base = LlamaCppConfig()
    return LlamaCppConfig(
        base_url=os.environ.get("MEMORY_LLM_BASE_URL") or base.base_url,
        model=os.environ.get("MEMORY_LLM_MODEL") or base.model,
        timeout=_TIMEOUT_SECONDS,
    )


def _category_block() -> str:
    return "\n".join(
        f"- {name}: {CATEGORY_DESCRIPTIONS[name]}"
        for name in MEMORY_CATEGORIES
    )


_SYSTEM_PROMPT = f"""You are the long-term memory manager of a chat assistant named Historia.

Your ONLY task: read ONE new turn of the conversation and decide whether any of it is worth keeping as a durable long-term memory for future chats.

You receive the new turn and a list of existing memories that are similar to it. Judge from the conversation itself - there are no keyword rules.

Memory categories (pick exactly one per memory):
{_category_block()}

Rules:
- Only act on information that is stated or clearly implied in the new turn.
- If an existing memory already covers the same information and nothing changed, write nothing.
- If an existing memory is still true but outdated or incomplete, update it (keep its id).
- Remove a memory only when the new turn clearly contradicts or cancels it.
- Write each memory as one short self-contained sentence, without quotes or markdown.
- Never store passwords, API keys or other secrets.
- Small talk, greetings and one-off questions are NOT worth storing.
- If nothing needs to be added, updated or removed, return an empty "actions" list.

Respond with ONLY a JSON object in exactly this shape (no extra text, no markdown fences):
{{"actions": [
  {{"action": "add", "category": "USER_FACT", "content": "User's name is Alice."}},
  {{"action": "update", "id": "<existing memory id>", "content": "New memory text."}},
  {{"action": "remove", "id": "<existing memory id>"}}
]}}"""


def build_turn_prompt(
    user_text: str,
    reply_text: str,
    existing: list,
) -> str:
    """The user-side prompt for one turn check."""
    lines = [
        "New turn of the conversation:",
        f"User: {user_text}",
    ]
    if reply_text:
        lines.append(f"Historia: {reply_text}")
    lines.append("")
    if existing:
        lines.append("Existing memories similar to this turn:")
        for memory in existing:
            lines.append(
                f"[id: {memory.id}] ({memory.category}) {memory.content}"
            )
    else:
        lines.append("Existing memories similar to this turn: none")
    return "\n".join(lines)


def _strip_thinking_blocks(text: str) -> str:
    """Remove chain-of-thought blocks small local models add
    (think / reasoning style tags)."""
    for name in ("think", "reasoning"):
        open_tag = "<" + name + ">"
        close_tag = "<" + "/" + name + ">"
        pattern = re.escape(open_tag) + r".*?" + re.escape(close_tag)
        text = re.sub(pattern, "", text, flags=re.DOTALL)
    return text


def parse_actions(raw: str) -> list[dict]:
    """Parse the model output into the list of action dicts.

    Tolerates thinking blocks, markdown fences and surrounding text;
    returns [] when no valid actions object can be found.
    """
    text = (raw or "").strip()

    # Small local models often wrap output in thinking blocks.
    text = _strip_thinking_blocks(text)

    # Strip markdown code fences if the model added them anyway.
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()

    # Find the first balanced JSON object.
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            char = text[i]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        data = json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        data = None
                    if isinstance(data, dict):
                        actions = data.get("actions")
                        if isinstance(actions, list):
                            return [
                                a for a in actions if isinstance(a, dict)
                            ]
                    break
        start = text.find("{", start + 1)

    return []


class MemoryExtractor:
    """One completed turn in, store updates out."""

    def __init__(
        self,
        store: MemoryStore,
        server_manager=None,
    ) -> None:
        self.store = store
        self.config = _memory_llm_config()
        self.server_manager = server_manager
        self._has_env_url_override = bool(os.environ.get("MEMORY_LLM_BASE_URL"))
        self._has_env_model_override = bool(os.environ.get("MEMORY_LLM_MODEL"))

    def sync_main_llm_config(self, base_url: str, model: str) -> None:
        """Follow the main chat server URL/model unless env overrides are set."""
        if not self._has_env_url_override and base_url:
            self.config.base_url = base_url
        if not self._has_env_model_override and model:
            self.config.model = model

    # -------------------------------------------------- LLM call

    def _ask_model(self, user_prompt: str) -> str:
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            # Thinking models (e.g. Qwen3) spend most of this budget on
            # internal reasoning before the JSON answer; 512 cut the
            # JSON off mid-object, which parse_actions silently rejected.
            "max_tokens": 2048,
            "stream": False,
        }
        lease_ctx = (
            self.server_manager.lease("memory")
            if (self.server_manager is not None and not self._has_env_url_override)
            else contextlib.nullcontext()
        )
        with lease_ctx:
            response = requests.post(
                f"{self.config.base_url}/chat/completions",
                json=payload,
                timeout=self.config.timeout,
            )
        response.encoding = "utf-8"
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"] or ""
        return content.strip()

    # -------------------------------------------------- main entry

    def check_turn(
        self,
        user_text: str,
        reply_text: str,
    ) -> dict:
        """Inspect one completed turn and update the store.

        Returns a summary dict with the affected memories:
        ``{"added": [...], "updated": [...], "removed": [...]}``.
        """
        user_text = (user_text or "").strip()
        reply_text = (reply_text or "").strip()
        summary = {"added": [], "updated": [], "removed": []}
        if not user_text and not reply_text:
            return summary

        # 1. What do we already know that is similar to this turn?
        existing = self.store.search_all(
            f"{user_text}\n{reply_text}".strip(),
            k=3,
            total=8,
        )

        # 2. Ask the memory model what to do.
        raw = self._ask_model(
            build_turn_prompt(user_text, reply_text, existing)
        )
        actions = parse_actions(raw)
        if not actions:
            return summary

        # 3. Apply the actions (one bad action never blocks the rest).
        for action in actions:
            kind = str(action.get("action", "")).strip().lower()
            try:
                if kind == "add":
                    category = str(
                        action.get("category", "")
                    ).strip().upper()
                    content = str(action.get("content", "")).strip()
                    if category not in MEMORY_CATEGORIES or not content:
                        continue
                    self.store.add(category, content)
                    summary["added"].append(f"{category}: {content}")

                elif kind == "update":
                    memory_id = str(action.get("id", "")).strip()
                    content = str(action.get("content", "")).strip()
                    if not memory_id or not content:
                        continue
                    if self.store.update(memory_id, content) is not None:
                        summary["updated"].append(content)

                elif kind == "remove":
                    memory_id = str(action.get("id", "")).strip()
                    if memory_id and self.store.remove(memory_id):
                        summary["removed"].append(memory_id)
            except Exception as exc:
                print(f"[memory] failed to apply action {action!r}: {exc}")

        return summary
