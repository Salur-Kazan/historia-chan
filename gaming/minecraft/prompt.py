"""The Minecraft half of Historia's prompt.

Both pieces exist only while her body is actually in the world
(``MinecraftSession.is_in_world``), so a normal chat carries no game text,
no game tools and no game vocabulary.

``command_rules()``
    The fixed note, read from ``avatar/system/game.txt`` so its tone can
    be edited without touching code, followed by the command reference.
    The reference is read out of mindcraft's own command definitions, so
    what the model is shown and what the game accepts cannot drift apart.

``mode_notice()``
    The persona half: telling Historia she is standing in a world right
    now, and that what the user says may mean "make my body do this".
    Still off by default (see ``persona_notice`` in
    ``config/minecraft_options.json``) until the behaviour work that uses
    it is done.

There is exactly one way to act: the minecraft tools. Commands written
into a chat message are never executed, because mindcraft runs with
``max_commands: 0`` (its own LLM loop is off, see
``mindcraft/overrides.json``) and a command arriving as ordinary chat
text is just text. The old rules told her the opposite, which is how she
came to announce a collection that never happened.
"""

from __future__ import annotations

import logging
from pathlib import Path


logger = logging.getLogger(__name__)


#: ``avatar/system/game.txt`` - the editable, tone-critical half.
NOTE_FILENAME = "game.txt"

NOTE_FALLBACK = """Historia has a body in a Minecraft world right now.

minecraft_command and minecraft_query are how that body moves, looks around
and changes the world. A sentence written in chat does not move it; the body
only does what a tool call tells it to do. minecraft_command sends a command,
minecraft_query reads the world without changing it.

Look before acting, then act once. When she does not know what is around the
body, she reads first with a query, then acts on the answer.

Commands take real time. A walk, a craft, a collection keeps running after
she sent it, and the game answers when it finishes. Repeating a command she
already sent is the most common way to get stuck, so she waits for the answer
instead of sending it again.

What she says in the world arrives as chat bubbles, and one bubble reads
best at about 200 characters. The app splits a longer reply into more bubbles,
so she can talk as long as she wants. She just does not need to narrate the
game back, list numbers the game already reported, or repeat the question;
one or two natural sentences usually fit the moment.
"""


def _note() -> str:
    """The fixed game note.

    Read from ``avatar/system/game.txt`` when it is there, otherwise the
    built-in text below. A missing note is not an error; the game block
    still has to describe the commands.
    """
    from app_paths import avatar_dir
    path = avatar_dir() / "system" / NOTE_FILENAME
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        logger.info("game note not readable at %s, using the built-in text", path)
        return NOTE_FALLBACK
    return text or NOTE_FALLBACK


def command_rules(catalog, bot_name: str, player_name: str) -> str:
    """The game note + the live command reference.

    The reference comes from mindcraft's own command definitions, so a
    command is never offered that the game would reject.
    """
    parts: list[str] = [_note()]

    known_player = (
        f"A command that needs a person uses that person's in-game username; "
        f"the app currently believes it is {player_name}."
        if player_name
        else (
            "The username of the person she is talking to is not known yet. "
            "minecraft_query with !entities says who is in the world."
        )
    )

    parts.append(
        f"Her own body in the world is named {bot_name}. " + known_player
    )

    reference = catalog.docs() if catalog is not None else ""
    if reference:
        parts.append("COMMAND REFERENCE\n" + reference)

    return "\n\n".join(part for part in parts if part.strip())


def mode_notice(session, options: dict, bot_name: str = "Historia") -> str:
    """The persona block. Empty until the option is ticked on."""
    if not bool(options.get("persona_notice", False)):
        return ""

    if session is None:
        return ""

    # A method, not an attribute: asking for it truthy would be true for
    # every session, which is how a body that has not joined yet ended up
    # described as present.
    if not session.is_in_world():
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

You have a body in a Minecraft world. The user you talk to can also speak
to you inside that world; anything prefixed with their in-game username
came from there, not from this chat.

Because you are embodied: an instruction like "come here", "build that",
"hand me the wood" is a request to move or use that body, not something to
explain. React to what happens in the world (an item collected, a build
finished, being hurt, being removed from the server) as if you lived it.

These values are read fresh every turn, so they come last: {where}, HP {snapshot.get('health')}, hunger {snapshot.get('hunger')}."""
