"""Qt adapter for the Minecraft bridge.

Same shape as ``vision/bridge.py``: the plain-Python part does the work and
this QObject re-emits its events as signals, because the bridge reads its
event stream on its own thread and the widgets may only be touched from the
GUI thread.

    session = MinecraftSession(options)
    session.player_said.connect(self.handle_player_message)
    session.launch()
"""

from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal

from gaming.minecraft.bridge import MinecraftBridge
from gaming.minecraft.state import ERROR, LAUNCHING, OFF, MinecraftRuntime


logger = logging.getLogger(__name__)


class MinecraftLaunchWorker(QThread):

    """Preflight + start, off the GUI thread (it probes TCP ports)."""

    report = Signal(bool, object, object)

    def __init__(self, bridge: MinecraftBridge) -> None:
        super().__init__()
        self._bridge = bridge

    def run(self) -> None:
        try:
            started = self._bridge.start()
            if started:
                self.report.emit(True, [], [])
            else:
                runtime = self._bridge.runtime
                errors = [runtime.last_error] if runtime.last_error else ["start failed"]
                self.report.emit(False, errors, [])
        except Exception as exc:  # noqa: BLE001
            logger.exception("Minecraft launch failed")
            self.report.emit(False, [str(exc)], [])


class MinecraftStopWorker(QThread):

    """Closing waits on the process tree, so it must not block the UI."""

    done = Signal(str)

    def __init__(self, bridge: MinecraftBridge) -> None:
        super().__init__()
        self._bridge = bridge

    def run(self) -> None:
        try:
            self._bridge.stop()
        except Exception as exc:  # noqa: BLE001
            logger.exception("Minecraft shutdown failed")
            self.done.emit(str(exc))
            return
        self.done.emit("")


class _EmittingRuntime(MinecraftRuntime):

    """A runtime whose state changes reach the GUI as a signal.

    ``MinecraftRuntime.set_state`` is what every transition goes through
    (mark_online, mark_error, mark_offline all call it), so overriding it
    once catches everything.
    """

    def __init__(self, on_state=None) -> None:
        super().__init__()
        self._on_state = on_state

    def set_state(self, state: str, note: str = "") -> None:
        super().set_state(state, note)
        if self._on_state is not None:
            self._on_state(state, note)


class MinecraftSession(QObject):

    """Owns one bridge and re-emits everything it hears as signals.

    The Gaming tab talks to this object only; it never touches the
    subprocess, and it never reads the runtime from a widget thread.
    """

    # Someone spoke inside Minecraft: (username, message)
    player_said = Signal(str, str)

    # The body said something / reported something: (kind, text)
    game_message = Signal(str, str)

    # A command result (inventory dump, "Action output: ..."). It belongs to
    # the Gaming tab log only: the model already got it as the tool's return
    # value, so repeating it in the chat would be noise twice over.
    game_result = Signal(str, str)

    # Body numbers changed (health, hunger, position…): snapshot dict
    status_changed = Signal(object)

    # off / launching / online / offline / error
    state_changed = Signal(str, str)

    # mindcraft console output, only while the raw-log option is on
    console_line = Signal(str, str)

    # Routine news (the body joined, what happened to the skin sentence):
    # the Gaming tab log is enough.
    noticed = Signal(str)

    # A real problem: the chat page says this one out loud too.
    bothered = Signal(str)

    launch_report = Signal(bool, object, object)
    closed = Signal(str)

    def __init__(
        self,
        options: dict[str, Any],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)

        self.runtime = _EmittingRuntime(
            on_state=lambda state, note: self.state_changed.emit(state, note)
        )
        self.bridge = MinecraftBridge(options=options, runtime=self.runtime)

        self._launch_worker: MinecraftLaunchWorker | None = None
        self._stop_worker: MinecraftStopWorker | None = None

        self._wire_handlers()

    # ========================================================
    # Wiring
    # ========================================================

    def _wire_handlers(self) -> None:
        register = self.bridge.register

        register("player_said", lambda payload: self.player_said.emit(
            str(payload.get("from", "")), str(payload.get("text", ""))
        ))

        register("bot_said", lambda payload: self.game_message.emit(
            "Historia", str(payload.get("text", ""))
        ))

        register("body_message", lambda payload: self.game_message.emit(
            "world", str(payload.get("text", ""))
        ))

        register("command_result", lambda payload: self.game_result.emit(
            "result", str(payload.get("text", ""))
        ))

        register("quiet_chat", lambda payload: logger.info(
            "Minecraft result noise hidden in the game chat: %s",
            bool(payload.get("hidden", False)),
        ))

        # 'agent_status' is interpreted inside bridge.py; the snapshot is
        # handed over as 'status_updated' once the numbers have landed.
        register("status_updated", lambda snapshot: self.status_changed.emit(snapshot))

        register("spawn", lambda payload: self.noticed.emit(
            f"{payload.get('name', 'The body')} joined the world."
        ))

        register("command_ack", lambda payload: logger.debug(
            "Minecraft accepted: %s", payload.get("text", "")
        ))

        # The plugin reports whether it actually kept its promise: without
        # plugin_ready the bridge cannot tell a hidden result from a missing
        # one, so the Gaming tab has to say which case it is in.
        register("plugin_ready", lambda payload: logger.info(
            "HistoriaCraft events are live for %s", payload.get("name", "")
        ))

        register("skin_applied", lambda payload: self.noticed.emit(
            "Skin sentence prepared for the body to say in game: "
            f"{payload.get('command', '')} — only Fabric Tailor + Fabric API in "
            "the instance hosting the world answer that."
        ))

        register("skin_reply", lambda payload: self.noticed.emit(
            f"Fabric Tailor answered ({payload.get('type', 'system')}): "
            f"{payload.get('text', '')}"
        ))

        register("skin_note", lambda payload: self.noticed.emit(
            f"Skin: the plugin says it {payload.get('state', '')}"
            + (f": {payload.get('line')}" if payload.get("line") else "")
            + (f" ({payload.get('reason')})" if payload.get("reason") else "")
            + (f" — profile keys: {payload.get('profile_keys')}" if payload.get("profile_keys") else "")
        ))

        register("bridge_error", lambda payload: self.bothered.emit(
            str(payload.get("message") or payload.get("reason") or "Minecraft bridge error")
        ))

        register("instruction_rejected", lambda payload: self.bothered.emit(
            f"mindcraft did not accept it: {payload.get('reason', 'unknown reason')}"
        ))

        register(
            "mindcraft_exit",
            lambda payload: (
                self.noticed.emit(
                    f"mindcraft stopped (exit code {payload.get('code')})"
                )
                if self.bridge.closing
                else self.bothered.emit(
                    f"mindcraft stopped on its own (exit code "
                    f"{payload.get('code')})"
                )
            ),
        )

        register("kicked", lambda payload: self.bothered.emit(
            f"Removed from the server: {payload.get('reason', 'no reason given')}"
        ))

        register("bot_error", lambda payload: self.bothered.emit(
            f"The body hit an error: {payload.get('message', '')}"
        ))

        register("log", lambda payload: self.console_line.emit(
            str(payload.get("stream", "")), str(payload.get("line", ""))
        ))

    # ========================================================
    # Control
    # ========================================================

    def launch(self) -> None:
        """Start the whole tree. The result arrives on ``launch_report``."""
        if self.bridge.is_running():
            self.noticed.emit("Minecraft is already running.")
            return

        self._launch_worker = MinecraftLaunchWorker(self.bridge)
        self._launch_worker.report.connect(self._on_launch_report)
        self._launch_worker.start()

    def close(self) -> None:
        if not self.bridge.is_running():
            self.runtime.set_state(OFF, "already closed")
            self.closed.emit("")
            return

        self._stop_worker = MinecraftStopWorker(self.bridge)
        self._stop_worker.done.connect(self._on_closed)
        self._stop_worker.start()

    def set_options(self, options: dict[str, Any]) -> None:
        self.bridge.set_options(dict(options))

    # ========================================================
    # Talking to the body
    # ========================================================

    def command(self, text: str, wait: bool = True) -> str:
        return self.bridge.send_command(text, wait=wait)

    def query(self, text: str) -> str:
        return self.bridge.query(text)

    def say(self, text: str) -> str:
        return self.bridge.say(text)

    def say_bubbles(self, text: str) -> list[str]:
        """Her words inside the world, split into game chat bubbles."""
        return self.bridge.say_bubbles(text)

    # ========================================================
    # Reading the state
    # ========================================================

    def summary(self) -> str:
        return self.runtime.summary_line()

    def skin_line(self) -> str:
        return self.runtime.skin_line()

    def hud_lines(self) -> list[str]:
        return self.runtime.hud_lines()

    def snapshot(self) -> dict:
        return self.runtime.snapshot()

    def is_active(self) -> bool:
        return self.runtime.is_active

    def is_in_world(self) -> bool:
        """The body joined: only then does anything said in game land."""
        return self.runtime.is_in_world

    # ========================================================
    # Signal relays that stay on the GUI thread
    # ========================================================

    def _on_launch_report(self, ok: bool, errors, warnings) -> None:
        if ok:
            self.runtime.set_state(LAUNCHING, "spawned")
        else:
            self.runtime.set_state(ERROR, "; ".join(errors or []))
        self.launch_report.emit(bool(ok), list(errors or []), list(warnings or []))

    def _on_closed(self, message: str) -> None:
        self.runtime.set_state(OFF, "closed")
        self.closed.emit(message)
