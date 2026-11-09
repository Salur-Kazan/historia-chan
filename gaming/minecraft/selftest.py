"""Setup check and round-trip test for the Minecraft bridge.

Run it without arguments for the safe part, which touches nothing:

    python -m gaming.minecraft.selftest

That checks the mindcraft folder, the plugin, the command catalogue, the
template resolution (placeholders + the model id llama.cpp actually accepts),
the body's skin (the PNG and whether the client runs Fabric Tailor) and the
launch gate.

Add ``--launch`` for the full round trip. It needs a Minecraft world open to
LAN, sends a few read-only commands, says something in-game, then closes:

    python -m gaming.minecraft.selftest --launch
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import time
from pathlib import Path

from gaming.minecraft import install
from gaming.minecraft import skin as mc_skin
from gaming.minecraft.bridge import MinecraftBridge
from gaming.minecraft.commands import CommandCatalog
from gaming.minecraft.options import (
    load_minecraft_options,
    minecraft_options_file,
    server_is_reachable,
)


def _line(label: str, value: str = "") -> None:
    print(f"{label:<34} {value}")


# ============================================================
# Safe checks
# ============================================================

def check_install(options: dict) -> bool:
    print("\n[1] mindcraft folder")

    mindcraft_dir = Path(str(options.get("mindcraft_dir", "")))
    for line in install.describe(mindcraft_dir):
        print("   ", line)

    return install.check_mindcraft_install(mindcraft_dir)[0]


def check_catalog(options: dict) -> bool:
    print("\n[2] command catalogue")

    catalog = CommandCatalog()
    count = catalog.load_from_mindcraft(Path(str(options.get("mindcraft_dir", ""))))
    usable = catalog.usable_names()

    _line("commands read", str(count))
    _line("commands allowed", str(len(usable)))

    has_say = catalog.get("!historiaSay") is not None
    _line("!historiaSay present", "yes" if has_say else "no (plugin not installed)")

    for sample in ('!stats', '!collectBlocks("stone", 10)', '!craftRecipe(stone, 10)', '!newAction("build")'):
        ok, reason, _ = catalog.validate(sample)
        print(f"    validate {sample!r} -> {'ok' if ok else 'rejected'} {reason}")

    return count > 0 and has_say


def check_templates(options: dict) -> bool:
    print("\n[3] template resolution (node, DRY_RUN)")

    environment = {
        "MINECRAFT_DIR": str(options.get("mindcraft_dir", "")),
        "MINECRAFT_HOST": str(options.get("minecraft_host", "127.0.0.1")),
        "MINECRAFT_PORT": str(options.get("minecraft_port", 55916)),
        "MINDSERVER_PORT": str(options.get("mindserver_port", 8081)),
        "MINECRAFT_BOT_NAME": str(options.get("bot_name", "Historia")),
        # The dry run writes the profile too, so it is worth showing what
        # skin the real launch would put in it. Only the player's own link
        # travels here: a local file needs a live server, which a dry run
        # does not start.
        "MINECRAFT_SKIN_URL": str(options.get("minecraft_skin_url", "") or ""),
        "MINECRAFT_SKIN_MODEL": str(options.get("minecraft_skin_model", "classic")),
        "LLM_BASE_URL": str(options.get("llm_base_url", "http://127.0.0.1:8080")),
        "LLM_MODEL": str(options.get("llm_model", "") or ""),
        "DRY_RUN": "1",
    }

    script = Path(__file__).resolve().parent / "bridge_client.js"

    try:
        completed = subprocess.run(
            ["node", str(script)],
            cwd=str(options.get("mindcraft_dir", "")),
            env={**os.environ, **environment},
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        print("   could not run the bridge:", exc)
        return False

    for raw_line in completed.stdout.splitlines():
        try:
            payload = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        kind = payload.get("kind")
        if kind == "model_discovered":
            _line("model id accepted by llama.cpp", str(payload.get("model")))
        elif kind == "runtime_prepared":
            _line("overrides written", str(payload.get("overridesDst")))
            _line("profile written", str(payload.get("profileDst")))
            if payload.get("skinUrl"):
                _line("skin link in the profile", str(payload.get("skinUrl")))
        elif kind == "dry_run_complete":
            _line("dry run", "ok")
        elif kind == "bridge_error":
            print("   bridge error:", payload.get("message"))

    return completed.returncode == 0


def check_skin(options: dict) -> bool:
    print("\n[4] the body's skin")

    _line(
        "enabled",
        "yes" if bool(options.get("minecraft_skin_enabled", True)) else "off",
    )

    decision = mc_skin.plan(options)

    _line("fabric tailor model", decision.model)
    if decision.file:
        _line("file the mod will open", str(decision.file))
    if decision.url:
        _line("link of your own", decision.url)
    _line("sentence to the game", decision.command or "(nothing sent)")

    for folder in mc_skin.client_mod_folders():
        _line("mod folder seen", str(folder))
    for mod in mc_skin.fabric_tailor_mods():
        _line("fabric tailor", str(mod))
    for mod in mc_skin.fabric_api_mods():
        _line("fabric api", str(mod))

    for note in decision.notes:
        print("   ", note)
    for warning in decision.warnings:
        print("    !", warning)

    return not decision.warnings


def check_gate(options: dict) -> None:
    print("\n[5] launch gate")

    host = str(options.get("minecraft_host", "127.0.0.1"))
    port = int(options.get("minecraft_port", 55916))
    mindserver_port = int(options.get("mindserver_port", 8081))

    _line(
        "Minecraft server open to LAN",
        f"{host}:{port} -> {'yes' if server_is_reachable(host, port) else 'no'}",
    )
    _line(
        "mindserver port busy",
        f"{mindserver_port} -> {'yes, mindcraft is already running' if server_is_reachable('127.0.0.1', mindserver_port) else 'no, free'}",
    )

    bridge = MinecraftBridge(options)
    ok, errors, warnings = bridge.preflight()
    _line("preflight", "would launch" if ok else "would refuse")
    for error in errors:
        print("    refuse:", error)
    for warning in warnings:
        print("    note:", warning)


# ============================================================
# Round trip
# ============================================================

def run_round_trip(options: dict) -> bool:
    print("\n[6] round trip")

    bridge = MinecraftBridge(options)

    def on_event_factory(kind: str):
        def handler(payload):
            kind_name = payload.get("kind", kind)
            if kind_name == "log":
                if bool(options.get("show_raw_output", False)):
                    print("    [mindcraft]", payload.get("line", ""))
                return
            text = payload.get("text") or payload.get("message") or ""
            print(f"    <{kind_name}> {text}"[:300])
        return handler

    for kind in (
        "player_said",
        "bot_said",
        "body_message",
        "command_result",
        "command_ack",
        "agent_status",
        "bridge_error",
        "instruction_rejected",
        "mindcraft_exit",
        "spawn",
        "kicked",
        "log",
        "plugin_ready",
        "agents_update",
        "mindserver_connected",
        "skin_applied",
        "skin_note",
        "skin_reply",
        "quiet_chat",
    ):
        bridge.register(kind, on_event_factory(kind))

    _line(
        "result noise in the game chat",
        "hidden (published as <command_result> instead)"
        if bool(options.get("quiet_game_chat", True))
        else "visible, the option is off",
    )

    if not bridge.start():
        print("    refused to start:", bridge.runtime.last_error)
        return False

    deadline = time.time() + 60.0
    while time.time() < deadline and not bridge.runtime.is_in_world:
        time.sleep(0.5)

    print("    state:", bridge.runtime.state)

    if not bridge.runtime.is_in_world:
        print("    the body never joined; stopping.")
        bridge.stop()
        return False

    for command in ("!stats", "!inventory", "!entities", "!nearbyBlocks"):
        print(f"    {command} -> {bridge.query(command)}"[:300])

    print("    say ->", bridge.say("Historia is here."))

    time.sleep(6.0)
    bridge.stop()

    print("    state after stop:", bridge.runtime.state)
    return True


# ============================================================
# Entry
# ============================================================

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Minecraft bridge self-test")
    parser.add_argument(
        "--mindcraft-dir",
        default=None,
        help="override the mindcraft folder for this run",
    )
    parser.add_argument(
        "--launch",
        action="store_true",
        help="actually start mindcraft (needs a Minecraft world open to LAN)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    options = load_minecraft_options(minecraft_options_file())
    if args.mindcraft_dir:
        options["mindcraft_dir"] = args.mindcraft_dir

    _line("options file", str(minecraft_options_file()))

    results = [
        check_install(options),
        check_catalog(options),
        check_templates(options),
        check_skin(options),
    ]

    check_gate(options)

    if args.launch:
        results.append(run_round_trip(options))

    print("\nsummary:", "all checks passed" if all(results) else "something needs attention")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
