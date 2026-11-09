"""Options for the Minecraft bridge.

Everything the Gaming tab needs to know lives here and is saved to
``config/minecraft_options.json``, the same way ``config/system_options.json``
holds the app-wide toggles. Keeping the file separate means the Android
build, which has no Minecraft feature, never reads it.
"""

from __future__ import annotations

import json
import logging
import socket
from pathlib import Path

from gaming.minecraft import skin as mc_skin

logger = logging.getLogger(__name__)


# ============================================================
# Defaults
# ============================================================

DEFAULT_MINECRAFT_OPTIONS: dict[str, object] = {
    # The feature is opt-in: nothing is spawned until the Gaming tab asks.
    "minecraft_enabled": False,

    # Where mindcraft-ce was downloaded to. Only files Historia owns are
    # written; mindcraft itself is not part of this repository.
    "mindcraft_dir": "/home/SalurKazan/Files/LLM/mindcraft",

    # The Minecraft client must already be open to LAN on this address.
    "minecraft_host": "127.0.0.1",
    "minecraft_port": 55916,

    # mindcraft's own UI/agent broker. 8080 is Historia's llama.cpp server.
    "mindserver_port": 8081,

    # In-game name of Historia's body. Must stay a single word: mineflayer
    # uses it as the player name and commands like !goToPlayer refer to it.
    "bot_name": "Historia",

    # Your own in-game username. Left empty it is learned by itself from
    # the first Minecraft chat message or from an !entities query.
    "player_name": "",

    # The body shares Historia's llama.cpp server. Empty llm_model means
    # "ask the server which model id it accepts".
    "llm_base_url": "http://127.0.0.1:8080",
    "llm_model": "",

    # Should Historia's Kokoro voice read out what happens in the game?
    "speak_events": True,

    # Show command results (query output, action reports) in the chat panel.
    # Display only: the model always receives the result as the tool's own
    # return value, so these lines never enter the conversation history, ticked
    # or not. Renamed from "echo_command_results" on purpose - the old key is
    # unknown to this loader, which resets a saved "true" to the new default
    # instead of filling the chat with inventory dumps again.
    "echo_results_in_chat": False,

    # Keep mindcraft's result noise (INVENTORY, NEARBY_BLOCKS, CRAFTABLE_ITEMS,
    # "Action output: ...") out of Minecraft's own chat too. The HistoriaCraft
    # plugin then republishes those lines as command_result events, so the
    # body's answer still reaches Historia even though nothing is written
    # into the world.
    "quiet_game_chat": True,

    # Show mindcraft's raw console output. Mostly for debugging.
    "show_raw_output": False,

    # How long a command may take before Historia stops waiting for the
    # result and simply carries on. Moving and building take a long while.
    "result_timeout_seconds": 25,

    # Step 16 of the plan: the "I am playing Minecraft right now" persona
    # block. Implemented but off until the behaviour work is done.
    "persona_notice": False,

    # --- the body's face (see skin.py) --------------------------
    # Historia can only *ask* the game for a skin: the sentence goes to
    # Fabric Tailor in the client that hosts the world, and only that mod
    # turns it into an appearance. On by default because the repository
    # ships a skin file.
    "minecraft_skin_enabled": True,

    # The PNG shipped in this folder, 64x64. With this setting the plugin
    # says "/skin set upload classic <this path>", which the mod reads from
    # disk — nothing is published and nothing is hosted. The path is read on
    # the machine that hosts the world.
    "minecraft_skin_file": str(mc_skin.default_skin_file()),

    # Instead of the file: a link. It must be openable by *mineskin.org*,
    # not by Minecraft, so a local or LAN address is refused by skin.py.
    "minecraft_skin_url": "",

    # Fabric Tailor's body model: "classic" or "slim" (SkinCommand.register
    # rejects anything else).
    "minecraft_skin_model": "classic",
    # A sandboxed launcher (PrismLauncher from Flathub) cannot see most of the
    # home directory, so skin.py copies the PNG into that launcher's own
    # data folder, which both sides read under the same path. False = send
    # the path as typed and let the mod report a missing file.
    "minecraft_skin_stage_file": True,
}


def minecraft_options_file() -> Path:
    """``config/minecraft_options.json`` (repo root relative)."""
    return (
        Path(__file__).resolve().parent.parent.parent
        / "config"
        / "minecraft_options.json"
    )


def default_minecraft_options() -> dict[str, object]:
    return dict(DEFAULT_MINECRAFT_OPTIONS)


# ============================================================
# Loading / saving
# ============================================================

def load_minecraft_options(path: Path | None = None) -> dict[str, object]:
    options = default_minecraft_options()

    config_path = Path(path) if path else minecraft_options_file()
    if not config_path.exists():
        return options

    try:
        with open(config_path, "r", encoding="utf-8") as handle:
            saved = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read %s (%s), using defaults", config_path, exc)
        return options

    if not isinstance(saved, dict):
        logger.warning("%s is not a JSON object, using defaults", config_path)
        return options

    for key, value in saved.items():
        if key in options:
            options[key] = value

    options["result_timeout_seconds"] = _as_bounded_number(
        options.get("result_timeout_seconds"), low=2.0, high=600.0
    )
    options["minecraft_port"] = _as_int(options.get("minecraft_port"), 55916)
    options["mindserver_port"] = _as_int(options.get("mindserver_port"), 8081)
    options["bot_name"] = _as_name(options.get("bot_name"), "Historia")

    options["minecraft_skin_model"] = mc_skin.normalize_model(
        options.get("minecraft_skin_model")
    )

    return options


def save_minecraft_options(options: dict[str, object], path: Path | None = None) -> bool:
    config_path = Path(path) if path else minecraft_options_file()
    try:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config_path, "w", encoding="utf-8") as handle:
            json.dump(options, handle)
    except OSError as exc:
        logger.error("Could not save Minecraft options to %s: %s", config_path, exc)
        return False
    return True


# ============================================================
# Small normalizers
# ============================================================

def _as_int(value: object, fallback: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def _as_bounded_number(value: object, low: float, high: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(low)
    return min(max(number, low), high)


def _as_name(value: object, fallback: str) -> str:
    """mineflayer player names may not contain spaces."""
    text = str(value or "").strip().replace(" ", "")
    return text or fallback


# ============================================================
# Preflight helpers
# ============================================================

def server_is_reachable(host: str, port: int, timeout: float = 2.0) -> bool:
    """True when a TCP connection to the Minecraft server succeeds.

    This is the gate for the Launch button: without a reachable world
    Historia must refuse to start anything.
    """
    try:
        with socket.create_connection((str(host), int(port)), timeout=timeout):
            return True
    except (OSError, ValueError):
        return False


def port_is_free(port: int, host: str = "127.0.0.1", timeout: float = 1.0) -> bool:
    """True when nothing is listening on the mindserver port.

    A listener there means mindcraft is already running, and starting a
    second copy would fight over the port and the agent registry.
    """
    return not server_is_reachable(host, port, timeout)


def mindcraft_folder(path_value: object) -> Path:
    return Path(str(path_value or "")).expanduser()
