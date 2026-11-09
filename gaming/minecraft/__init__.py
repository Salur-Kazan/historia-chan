"""Historia playing Minecraft through mindcraft-ce.

The division of labour is deliberately narrow:

* **mindcraft-ce / mineflayer** is the body. It owns the Minecraft connection,
  pathfinding, item handling and the whole ``!command`` vocabulary.
* **Historia** is the brain, the voice and the face. The same model that
  answers in the chat box decides what the body does, Kokoro speaks it, and
  the avatar reacts.
* ``bridge_client.js`` is the translator. It starts mindcraft, talks to the
  mindserver over Socket.IO (mindcraft's own client library) and reports
  everything as JSON lines.

mindcraft's own LLM loop is switched off with ``max_commands: 0``
(see mindcraft/overrides.json), so the body never plays on its own: commands
that arrive from outside are executed directly, which is exactly what
``src/agent/agent.js`` does for messages from a non-bot source.

Modules
    options.py     config/minecraft_options.json, TCP probes
    commands.py    the command catalogue read from mindcraft's own sources
    state.py       what "Historia is in Minecraft right now" means
    bridge.py      process tree, event stream, command sending
    qt_bridge.py   the same events as Qt signals for the Gaming tab
    tools.py       minecraft_* tools handed to llm/agent.py
    prompt.py      the command rules + the (still disabled) persona block
    skin.py        the body's face: the PNG check and the link the game gets
    install.py     the one file that goes inside the mindcraft folder
    selftest.py    setup checks and an optional round trip
"""
