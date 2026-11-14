"""Minecraft tools for Historia's agent loop.

Historia already knows how to use tools: ``llm/agent.py`` reads a tool call
out of her reply, runs it, and feeds the answer back as a tool message.
These tools plug into exactly that path, so the model that chats is the
model that moves the body.

    minecraft_command  make the body do one thing
    minecraft_query    read the world without changing it
    minecraft_status   what the body looks like right now

``minecraft_say`` is gone on purpose: the app already speaks her reply
inside the world through ``!historiaSay`` once she finishes typing it, so
the tool only ever offered a way to say the same sentence twice.
"""

from __future__ import annotations

import logging


logger = logging.getLogger(__name__)


TOOL_NAMES: frozenset[str] = frozenset(
    {
        "minecraft_command",
        "minecraft_query",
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
                    "Make Historia's body do one thing in Minecraft: one "
                    "mindcraft command such as "
                    '!collectBlocks("oak_log", 5) or !followPlayer("username", 4). '
                    "Long actions keep running after the call; the answer may "
                    "say it is still working, which is normal."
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
                    "Read the world instead of changing it: one read-only "
                    "mindcraft command such as !stats, !inventory, "
                    "!nearbyBlocks or !entities. Worth using before acting "
                    "when the surroundings are unknown."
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
                "name": "minecraft_status",
                "description": (
                    "Health, hunger, XP, position and whether the body is "
                    "still in the world. Sends no command to the game."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
        },
    ]


def dispatch(session, tool_name: str, arguments: dict) -> str:
    """Run one Minecraft tool and return text for the model to read.

    The world check is not decoration: while mindcraft is launching there
    is no body to command, and an error coming back for a body that does
    not exist yet is what sends a small model into repeating itself.
    """
    if session is None or not session.is_in_world():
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

    return f"Unknown Minecraft tool: {tool_name}"


def handles(tool_name: str) -> bool:
    return tool_name in TOOL_NAMES
