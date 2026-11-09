"""Minecraft tools for Historia's agent loop.

Historia already knows how to use tools: ``llm/agent.py`` parses a
``<function=name>{json}</function>`` reply, runs it, and feeds the result back
as a tool message (see ``avatar/09-tool_guideline.txt``). These tools plug
into exactly that path, so the model that chats is the model that moves the
body.

    minecraft_command  run one mindcraft command and report the answer
    minecraft_query    read-only version (stats, inventory, entities…)
    minecraft_say      print Historia's own sentence inside the game
    minecraft_status   what the body looks like right now
"""

from __future__ import annotations

import logging


logger = logging.getLogger(__name__)


TOOL_NAMES: frozenset[str] = frozenset(
    {
        "minecraft_command",
        "minecraft_query",
        "minecraft_say",
        "minecraft_status",
    }
)


def get_tool_schemas() -> list[dict]:
    """OpenAI-style schemas, same shape as ``safe_web_tool.get_tool_schemas``."""
    return [
        {
            "type": "function",
            "function": {
                "name": "minecraft_command",
                "description": (
                    "Make Historia's body do something in Minecraft. Pass one "
                    "mindcraft command exactly as documented, for example "
                    '!collectBlocks("oak_log", 5) or !followPlayer("username", 4). '
                    "Long actions keep running; the answer may say it is still "
                    "working, which is normal."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "One mindcraft command, starting with !",
                        },
                    },
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "minecraft_query",
                "description": (
                    "Look at the world instead of changing it: !stats, "
                    "!inventory, !nearbyBlocks, !entities, !craftable, "
                    "!savedPlaces. Use this before acting when you do not know "
                    "what is around the body."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "One read-only mindcraft command",
                        },
                    },
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "minecraft_say",
                "description": (
                    "Show a sentence inside the Minecraft world, as if the body "
                    "spoke it. Only use it when the words should be visible in "
                    "the game; Historia's normal reply is not printed there."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {
                            "type": "string",
                            "description": "The sentence to display in-game",
                        },
                    },
                    "required": ["text"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "minecraft_status",
                "description": (
                    "Health, hunger, XP, position and whether the body is still "
                    "in the world. No command is sent to the game."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
        },
    ]


def dispatch(session, tool_name: str, arguments: dict) -> str:
    """Run one Minecraft tool and return text for the model to read."""

    if session is None:
        return "Minecraft is not running right now."

    if tool_name == "minecraft_status":
        lines = session.hud_lines()
        return "\n".join(lines) if lines else "No Minecraft status available."

    command = str(arguments.get("command", "") or "").strip()

    if tool_name == "minecraft_command":
        if not command:
            return "No command was given."
        return session.command(command)

    if tool_name == "minecraft_query":
        if not command:
            return "No command was given."
        return session.query(command)

    if tool_name == "minecraft_say":
        text = str(arguments.get("text", "") or "").strip()
        if not text:
            return "Nothing to say."
        said = session.say(text)
        return f"Said in-game: {said}"

    return f"Unknown Minecraft tool: {tool_name}"


def handles(tool_name: str) -> bool:
    return tool_name in TOOL_NAMES
