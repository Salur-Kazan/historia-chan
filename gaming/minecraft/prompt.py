"""The Minecraft instruction block for Historia's prompt.

Written in the same voice as ``avatar/09-tool_guideline.txt``: the model is
told to act with a command instead of describing an action, because a
sentence like "I will follow you" does nothing in the game.

Two separate pieces live here on purpose.

``command_rules()`` is the syntax and discipline block. It only appears while
the body is connected, because mentioning commands Historia cannot use
invites the model to invent them.

``mode_notice()`` is the persona half — telling Historia she is standing in a
world right now, and that what the user says may mean "make my body do this".
The plan keeps this off until the behaviour work that uses it is done, so it
returns an empty string until ``persona_notice`` is ticked in
``config/minecraft_options.json``.
"""

from __future__ import annotations

import logging


logger = logging.getLogger(__name__)


QUERY_COMMANDS: tuple[str, ...] = (
    "!stats",
    "!inventory",
    "!nearbyBlocks",
    "!entities",
    "!craftable",
    "!savedPlaces",
)


def command_rules(catalog, bot_name: str, player_name: str) -> str:
    """Rules + the live command reference.

    The reference is read out of mindcraft's own command definitions, so
    what the model is shown and what the game accepts can't drift apart.
    """
    reference = catalog.docs() if catalog is not None else ""

    known_player = (
        f"Your in-game name for the person you are talking to is: {player_name}"
        if player_name
        else (
            "You do not know the other player's in-game name yet. "
            "Use !entities to find it before any command that needs a player name."
        )
    )

    return f"""MINECRAFT RULES (MANDATORY while the body is connected):

Historia has a body inside Minecraft. Commands are how it moves, uses items
and changes the world. They are not descriptions of actions.

1. DO NOT write "I'll follow you", "Let me build", "Sure, I'll go over there".
   Those do nothing. Either output the command, or answer in words only.

2. ONE command per message. mindcraft stops reading after the first one, so
   trailing commands are silently thrown away.

3. Use double quotes for text arguments, and mindcraft's types exactly:
   !collectBlocks("oak_log", 5)   !setMode("hunting", false)   !goToPlayer("{bot_name}", 3)
   An unquoted word is invisible to the game and shows up as a wrong
   argument count.

4. When you do not know the world, look first, then act:
   {', '.join(QUERY_COMMANDS)}
   A query is a command too: send it, read the answer, then act on it.

5. Commands take real time. A walk, a build, a craft keeps running after you
   sent it. The game answers when it finishes; treat "action still running"
   as normal and do not repeat the command.

6. Your own body is named {bot_name}. Commands that target a person need that
   person's in-game username. {known_player}

7. !newAction is forbidden: it runs generated code on this computer.

8. Your normal reply IS said inside the game for you, as one chat bubble, once
   you finish typing it. Do not narrate the game back to the user and do not
   call minecraft_say for something you already wrote; that tool is only for
   an extra line you want visible in the world and not in the chat.

9. You are in a game, not a classroom. Say what you did in one or two short
   sentences, under 200 characters: no step-by-step explanation, no list of
   numbers the game already reported, no repeating what the user asked. If
   nothing happened, say that in a few words instead of explaining a plan.

COMMAND REFERENCE:
{reference}
"""


def mode_notice(session, options: dict, bot_name: str = "Historia") -> str:
    """The persona block. Empty until the option is ticked on."""
    if not bool(options.get("persona_notice", False)):
        return ""

    if session is None:
        return ""

    if not getattr(session, "is_active", False):
        return ""

    snapshot = session.snapshot()
    position = snapshot.get("position")

    where = (
        f"standing at {position[0]}, {position[1]}, {position[2]}"
        if position
        else "somewhere in the world"
    )

    # The numbers change on every request, so they go last: llama.cpp caches
    # the prompt prefix, and a block that opens with live values invalidates
    # everything after it on every turn.
    return f"""YOU ARE PLAYING MINECRAFT RIGHT NOW.

You have a body in a Minecraft world. The user you talk to can also speak to you
inside that world; anything prefixed with their in-game username came from there,
not from this chat.

Because you are embodied: an instruction like "come here", "build that",
"hand me the wood" is a request to move or use that body, not something to
explain. React to what happens in the world (an item collected, a build
finished, being hurt, being removed from the server) as if you lived it.

These values are read fresh every turn, so they come last: {where}, HP {snapshot.get('health')}, hunger {snapshot.get('hunger')}."""
