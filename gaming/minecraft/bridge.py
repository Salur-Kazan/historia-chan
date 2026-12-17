"""The Minecraft bridge (plain Python, no Qt).

Historia owns one process tree:

    node bridge_client.js      (this folder)
        └── node main.js       (the mindcraft folder, with SETTINGS_PATH set)

``bridge_client.js`` does everything that has to speak JavaScript
(Socket.IO to the mindserver, reading mindcraft's console). This file owns
the other half: starting and stopping the tree, checking the arrangement
before anything is started, turning JSON-line events into something the UI
can show, and handing commands to the body.

Sending a command is only half of the job. mindcraft answers a command
later, sometimes minutes later for a long walk, so :meth:`send_command`
can wait for the answer, and answers that arrive after Historia gave up
waiting are still published as game events.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import signal
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from queue import Empty, Queue
from typing import Callable

from gaming.minecraft import install
from gaming.minecraft import options as mc_options
from gaming.minecraft import skin as mc_skin
from gaming.minecraft.commands import CommandCatalog
from gaming.minecraft.state import OFF, MinecraftRuntime


from app_paths import bundle_dir, data_dir, is_frozen

logger = logging.getLogger(__name__)

BRIDGE_SCRIPT = bundle_dir() / "gaming" / "minecraft" / "bridge_client.js"

# One Minecraft chat line. mineflayer sends a single chat packet per message
# and the game drops anything longer, so a reply has to fit a bubble.
GAME_CHAT_LIMIT = 200

# What send_command returns when the body accepted the command but has not
# finished (or never reports). Historia reads this as "keep going".
PENDING = "(the body is still working on it)"

# What a follow-up call reports while an earlier command is still running.
RESULT_STILL_RUNNING = "(action still running)"

#: Sentence ends a bubble may break after, longest first.
BUBBLE_BREAKS = ".!?:"


def split_game_bubbles(text: str, limit: int = GAME_CHAT_LIMIT) -> list[str]:
    """Cut a reply into chat bubbles, each at most ``limit`` characters.

    Minecraft shows one bubble per line. A reply longer than one bubble is
    not thrown away and not clipped: it arrives as two or three connected
    remarks. The break is taken after the last sentence end inside the limit,
    then at the last space, and only a single word longer than the limit
    gets cut.
    """
    remaining = " ".join(str(text or "").split())
    if not remaining:
        return []

    bubbles: list[str] = []
    while len(remaining) > limit:
        window = remaining[:limit]

        cut = 0
        floor = max(1, len(window) // 3)
        for index in range(len(window) - 1, floor - 1, -1):
            if window[index] in BUBBLE_BREAKS:
                cut = index + 1
                break
        if not cut:
            space = window.rfind(" ")
            if space > floor:
                cut = space
        if not cut:
            # One word longer than a bubble: cut it rather than lose it.
            cut = limit

        bubbles.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()

    if remaining:
        bubbles.append(remaining)
    return bubbles


class MinecraftBridge:

    def __init__(
        self,
        options: dict,
        runtime: MinecraftRuntime | None = None,
    ) -> None:

        self.options = options
        self.runtime = runtime or MinecraftRuntime()

        self.catalog = CommandCatalog()

        # One handler per event kind, installed by the Qt adapter.
        self.handlers: dict[str, Callable] = {}

        self._process: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None

        # True while stop() is closing the tree on purpose. mindcraft_exit
        # fires for a deliberate close too, and the UI must not call that a
        # failure.
        self.closing = False

        self._results: Queue[dict] = Queue()
        self._speech: deque[tuple[str, float]] = deque(maxlen=40)
        self._lock = threading.RLock()

    # ========================================================
    # Preflight
    # ========================================================

    def preflight(self) -> tuple[bool, list[str], list[str]]:
        """Everything must be true before the Launch button may spawn code.

        A Minecraft world that is not open to LAN is a hard stop: mindcraft
        would sit there failing to join and Historia would pretend to be
        playing.
        """
        errors: list[str] = []
        warnings: list[str] = []

        options = self.options

        if shutil.which("node") is None:
            errors.append(
                "node.js was not found on PATH. mindcraft-ce needs Node 18 or newer."
            )

        mindcraft_dir = Path(str(options.get("mindcraft_dir", "")))
        if not mindcraft_dir.is_dir():
            errors.append(f"mindcraft folder not found: {mindcraft_dir}")
        else:
            ok, folder_errors, folder_warnings = install.check_mindcraft_install(mindcraft_dir)
            errors.extend(folder_errors)
            warnings.extend(folder_warnings)

        if not BRIDGE_SCRIPT.is_file():
            errors.append(f"bridge script missing: {BRIDGE_SCRIPT}")

        if self.is_running():
            errors.append("Minecraft is already running.")

        host = str(options.get("minecraft_host", "127.0.0.1"))
        port = int(options.get("minecraft_port", 55916))
        if not mc_options.server_is_reachable(host, port):
            errors.append(
                f"No Minecraft server on {host}:{port}. Open the world to LAN first;"
                " Historia will not start anything until it answers."
            )

        mindserver_port = int(options.get("mindserver_port", 8081))
        if mc_options.server_is_reachable("127.0.0.1", mindserver_port):
            errors.append(
                f"Something already listens on port {mindserver_port}. mindcraft is"
                " probably running already — close it instead of starting a second copy."
            )

        llm_url = str(options.get("llm_base_url", "")).rstrip("/")
        if llm_url and not _llm_reachable(llm_url):
            warnings.append(
                f"No llama.cpp server answered at {llm_url}. Historia's own chat is"
                " using the same address, so this is worth checking, but the body"
                " itself needs no model while you are driving it directly."
            )

        # The skin is never a reason to refuse a launch: the worst it can do
        # is join wearing the default face, and the notes say so. skin.py
        # checks the PNG, which sentence would be sent, and whether the client
        # can hear it at all (Fabric Tailor + Fabric API, in the instance that
        # hosts the world).
        skin_plan = mc_skin.plan(options)
        for note in skin_plan.notes:
            logger.info("Minecraft skin: %s", note)
        warnings.extend(skin_plan.warnings)

        return (len(errors) == 0, errors, warnings)

    # ========================================================
    # Starting / stopping
    # ========================================================

    def start(self) -> bool:
        ok, errors, warnings = self.preflight()

        for warning in warnings:
            logger.info("Minecraft launch note: %s", warning)

        if not ok:
            self.runtime.mark_error("; ".join(errors))
            handler = self.handlers.get("preflight_failed")
            if handler:
                handler(errors, warnings)
            return False

        self.closing = False

        mindcraft_dir = Path(str(self.options.get("mindcraft_dir", "")))

        installed, message = install.ensure_plugin(mindcraft_dir)
        if not installed:
            self.runtime.mark_error(message)
            return False
        logger.info("Minecraft plugin: %s", message)

        self.catalog.load_from_mindcraft(mindcraft_dir)

        skin_plan = mc_skin.plan(self.options)

        environment = dict(os.environ)
        environment.update(
            {
                "MINECRAFT_DIR": str(mindcraft_dir),
                "MINECRAFT_HOST": str(self.options.get("minecraft_host", "127.0.0.1")),
                "MINECRAFT_PORT": str(int(self.options.get("minecraft_port", 55916))),
                "MINDSERVER_HOST": "localhost",
                "MINDSERVER_PORT": str(int(self.options.get("mindserver_port", 8081))),
                "MINECRAFT_BOT_NAME": str(self.options.get("bot_name", "Historia")),
                "LLM_BASE_URL": str(self.options.get("llm_base_url", "http://127.0.0.1:8080")).rstrip("/"),
                "LLM_MODEL": str(self.options.get("llm_model", "") or ""),
                # Which skin sentence bridge_client.js should put into the
                # profile: a public link (mindcraft's profile.skin, sent on
                # login) or a local file (profile.skin_local, sent by the
                # HistoriaCraft plugin at spawn). skin.py picked one and
                # validated it; empty in both means "no skin", and mindcraft
                # then says "/skin clear" instead.
                "MINECRAFT_SKIN_URL": skin_plan.url,
                "MINECRAFT_SKIN_FILE": str(skin_plan.file or ""),
                "MINECRAFT_SKIN_MODEL": skin_plan.model,
                # "Keep result noise out of the game chat" in the Gaming tab.
                # bridge_client.js hands the value to the HistoriaCraft plugin,
                # which then publishes inventory/action dumps as command_result
                # events instead of writing them into the world's chat.
                "MINECRAFT_QUIET_CHAT": (
                    "1" if bool(self.options.get("quiet_game_chat", True)) else "0"
                ),
            }
        )

        if is_frozen():
            environment["HISTORIA_MINECRAFT_RUNTIME_DIR"] = str(
                data_dir() / "minecraft_runtime"
            )

        try:
            self._process = subprocess.Popen(
                ["node", str(BRIDGE_SCRIPT)],
                cwd=str(mindcraft_dir),
                env=environment,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
        except (OSError, FileNotFoundError) as exc:
            self.runtime.mark_error(f"could not start the bridge: {exc}")
            return False

        self._reader = threading.Thread(target=self._pump, name="minecraft-bridge", daemon=True)
        self._reader.start()

        self.runtime.mark_launching()
        return True

    def stop(self, timeout: float = 8.0) -> None:
        self.closing = True
        process = self._process
        with self._lock:
            self._process = None

        if process is None:
            self.runtime.set_state(OFF, "nothing to stop")
            return

        self._send({"op": "shutdown"})

        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _terminate_process_group(process)
            try:
                process.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                _kill_process_group(process)
        except Exception:  # noqa: BLE001 - the process is already gone
            pass

        self.runtime.mark_offline("Minecraft closed from the Gaming tab")

    def is_running(self) -> bool:
        with self._lock:
            process = self._process
        return process is not None and process.poll() is None

    # ========================================================
    # Sending things to the body
    # ========================================================

    def send_command(self, text: str, wait: bool = True, timeout: float | None = None) -> str:
        """Run one mindcraft command and report the answer if it arrives.

        The reply is validated against mindcraft's own command definitions
        first, because a malformed command otherwise comes back as a
        confusing argument-count complaint from the game.
        """
        if not self.is_running():
            return "(Minecraft is not running)"

        ok, reason, parsed = self.catalog.validate(text)
        if not ok:
            logger.info("Minecraft command refused: %s (%r)", reason, text)
            return f"({reason})"

        self._drain_results()

        if not self._send({"op": "command", "text": parsed["text"]}):
            return "(the body is not connected)"

        if not wait:
            return PENDING

        limit = float(timeout if timeout is not None else self.options.get("result_timeout_seconds", 25))

        try:
            result = self._results.get(timeout=limit)
        except Empty:
            return RESULT_STILL_RUNNING

        return str(result.get("text") or "").strip() or "(no answer)"

    def query(self, text: str, timeout: float | None = None) -> str:
        """A read-only command (``!stats``, ``!inventory`` …)."""
        return self.send_command(text, wait=True, timeout=timeout or 15.0)

    def say(self, text: str) -> str:
        """Put one bubble of Historia's own words into the game chat.

        Goes through the plugin action ``!historiaSay``, so the wording is
        exactly hers and no model call is involved. One bubble is already
        what ``say_bubbles`` produces; the clip below stays only as a
        safety net for a caller that forgot to split.
        """
        if not self.is_running():
            return "(Minecraft is not running)"

        clean = " ".join(str(text or "").split())
        if not clean:
            return "(nothing to say)"

        if len(clean) > GAME_CHAT_LIMIT:
            clean = clean[:GAME_CHAT_LIMIT].rstrip()

        if not self._send({"op": "say", "text": clean}):
            return "(the body is not connected)"

        return clean

    def say_bubbles(self, text: str) -> list[str]:
        """Historia's words inside the world, split to fit the bubbles.

        Returns the bubbles actually sent. When one of them comes back
        as a "(...)" note the list ends there, because that note is what
        the Gaming tab should report.
        """
        sent: list[str] = []
        for bubble in split_game_bubbles(text):
            said = self.say(bubble)
            if said.startswith("("):
                return sent + [said]
            sent.append(said)
        return sent

    # ========================================================
    # The event stream
    # ========================================================

    def _send(self, payload: dict) -> bool:
        with self._lock:
            process = self._process

        if process is None or process.stdin is None or process.poll() is not None:
            return False

        try:
            process.stdin.write(json.dumps(payload) + "\n")
            process.stdin.flush()
        except (BrokenPipeError, ValueError):
            return False

        return True

    def _drain_results(self) -> None:
        while True:
            try:
                self._results.get_nowait()
            except Empty:
                return

    def _pump(self) -> None:
        process = self._process
        if process is None or process.stdout is None:
            return

        for raw_line in process.stdout:
            self._dispatch_line(raw_line)

        self._dispatch_line("")
        logger.info("Minecraft bridge stream ended.")

    def _dispatch_line(self, raw_line: str) -> None:
        line = (raw_line or "").strip()
        if not line:
            return

        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            # Anything the bridge prints that is not JSON belongs to
            # troubleshooting, not to the game.
            self._handle("stray_output", {"text": line[:400]})
            return

        if isinstance(payload, dict):
            self._handle(str(payload.get("kind", "")), payload)

    def _handle(self, kind: str, payload: dict) -> None:
        # The speech echo has to be dropped before anything else sees it,
        # otherwise the UI shows Historia's in-game line twice: once as her
        # own words, once as a report from the world.
        if kind in ("body_message", "command_result") and self._is_duplicate_speech(
            str(payload.get("text", ""))
        ):
            return

        handler = self.handlers.get(kind)
        if handler:
            try:
                handler(payload)
            except Exception:  # noqa: BLE001 - the UI must never break the stream
                logger.exception("Minecraft event handler failed for %s", kind)

        self._apply(kind, payload)

    def _apply(self, kind: str, payload: dict) -> None:
        """The shared interpretation, independent of UI handlers."""

        if kind in ("plugin_ready",):
            self.runtime.set_plugin_events(True)

        elif kind == "skin_reply":
            # The mod's own verdict, spoken back to the body. Whatever it says
            # is better evidence than anything on Historia's side.
            note = f"the game answered: {payload.get('text', '')}"
            self.runtime.set_skin_note(note)
            logger.info("Minecraft skin: %s", note)

        elif kind == "skin_note":
            # The plugin reports whether it actually managed to say the sentence:
            # "said" / "nothing to send" / "could not be said" are three
            # different failures to look at.
            note = str(payload.get("state", ""))
            self.runtime.set_skin_note(note)
            logger.info(
                "Minecraft skin: the plugin reported %s (%s)",
                note,
                payload.get("line") or payload.get("profile_keys") or payload.get("reason") or "",
            )

        elif kind == "skin_applied":
            # The bridge reports the sentence it wrote into the profile, so
            # the Gaming tab can show exactly what the game was told.
            self.runtime.set_skin(str(payload.get("command", "")))
            logger.info("Minecraft skin: the game was told: %s", payload.get("command", ""))

        elif kind in ("spawn", "agents_update"):
            if kind == "spawn":
                self.runtime.mark_online(str(payload.get("name", "")))
            else:
                self.runtime.set_agents(list(payload.get("agents", [])))
                if payload.get("agents"):
                    self.runtime.update_status(
                        {
                            "in_game": any(
                                bool(agent.get("in_game"))
                                for agent in payload.get("agents", [])
                            )
                        }
                    )

        elif kind == "agent_status":
            self.runtime.update_status(payload)

            # The snapshot is handed over only after the numbers landed, so
            # the UI never reads half an update.
            status_handler = self.handlers.get("status_updated")
            if status_handler:
                try:
                    status_handler(self.runtime.snapshot())
                except Exception:  # noqa: BLE001
                    logger.exception("Minecraft status handler failed")

        elif kind == "mindserver_connected":
            logger.info("Minecraft bridge reached the mindserver.")

        elif kind == "quiet_chat":
            logger.info(
                "Minecraft result noise: %s",
                "hidden inside the game chat" if payload.get("hidden")
                else "left visible in the game chat",
            )

        elif kind in ("mindcraft_started", "runtime_prepared", "model_discovered", "bridge_boot"):
            logger.info("Minecraft bridge: %s", json.dumps(payload)[:400])

        elif kind == "log":
            if bool(self.options.get("show_raw_output", False)):
                logger.debug("[mindcraft] %s", payload.get("line", ""))
            self._classify_log_line(str(payload.get("line", "")))

        elif kind in ("bot_said",):
            self._speech.append((str(payload.get("text", "")), time.time()))

        elif kind in ("body_message", "command_result"):
            text = str(payload.get("text", ""))
            if self._is_duplicate_speech(text):
                return
            # This is the half of the job that stays: a result must still reach
            # Historia's model as the tool's return value, even when it is
            # hidden from every screen. command_result is what the plugin
            # publishes when it kept the line out of the game chat; body_message
            # remains the fallback for a mindcraft whose plugin did not load.
            self._results.put({"text": text, "kind": kind})

        elif kind == "mindcraft_exit":
            self.runtime.mark_offline(f"mindcraft exited (code {payload.get('code')})")

        elif kind in ("bridge_error", "instruction_rejected"):
            self.runtime.mark_error(str(payload.get("message") or payload.get("reason") or ""))

        elif kind == "kicked":
            self.runtime.mark_offline(f"kicked from the server: {payload.get('reason', '')}")

        elif kind == "bot_error":
            logger.info("Minecraft body error: %s", payload.get("message", ""))

    def _is_duplicate_speech(self, text: str) -> bool:
        """The plugin reports Historia's in-game line and mindcraft also echoes
        it over the ordinary message channel. Show it once."""
        now = time.time()
        for spoken, when in reversed(self._speech):
            if now - when > 8.0:
                break
            if spoken == text:
                return True
        return False

    def _classify_log_line(self, line: str) -> None:
        """mindcraft explains its own failures in the console; pass them on."""
        lowered = line.lower()

        if "econnrefused" in lowered:
            self.runtime.mark_error(
                "Minecraft refused the connection. Is the world open to LAN on "
                f"{self.options.get('minecraft_host')}:{self.options.get('minecraft_port')}?"
            )
        elif "version" in lowered and ("not supported" in lowered or "mismatch" in lowered):
            self.runtime.mark_error(
                "mindcraft could not agree on the Minecraft version. Set the right "
                "minecraft_version in gaming/minecraft/mindcraft/overrides.json."
            )
        elif "loaded plugins:" in lowered:
            if "historiacraft" not in lowered:
                logger.info("mindcraft did not load the HistoriaCraft plugin.")

    # ========================================================
    # Options
    # ========================================================

    def set_options(self, options: dict) -> None:
        self.options = dict(options)

    def register(self, kind: str, handler: Callable) -> None:
        self.handlers[kind] = handler


# ============================================================
# Helpers
# ============================================================

def _llm_reachable(base_url: str) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=3) as response:
            return response.status == 200
    except Exception:  # noqa: BLE001
        return False


def _terminate_process_group(process: subprocess.Popen, sig: int = signal.SIGTERM) -> None:
    try:
        os.killpg(os.getpgid(process.pid), sig)
    except (ProcessLookupError, PermissionError, AttributeError):
        try:
            process.terminate()
        except Exception:  # noqa: BLE001
            pass


def _kill_process_group(process: subprocess.Popen) -> None:
    _terminate_process_group(process, sig=getattr(signal, "SIGKILL", signal.SIGTERM))
