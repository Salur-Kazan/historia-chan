"""What "Historia is playing Minecraft right now" means.

A single object answers that question for the rest of the app: the Gaming
tab reads it, the chat page shows a strip of it, and the prompt work that
comes later (``prompt.py``) asks it before adding anything to the system
prompt.

It is touched from three threads — the GUI, the bridge reader thread, and
anything that sends a command — so every read/write goes through a lock.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field


logger = logging.getLogger(__name__)


# ============================================================
# States
# ============================================================

OFF = "off"            # nothing running
LAUNCHING = "launching"  # spawned, waiting for the body to join
ONLINE = "online"      # the body is in the world
OFFLINE = "offline"    # it was running and stopped (Minecraft closed, crash)
ERROR = "error"        # refused or failed to start

STATE_LABELS: dict[str, str] = {
    OFF: "Not running",
    LAUNCHING: "Starting…",
    ONLINE: "In the world",
    OFFLINE: "Stopped",
    ERROR: "Failed",
}


@dataclass(slots=True)
class MinecraftStatus:

    """The numbers mindcraft publishes for the body."""

    health: int = 20
    hunger: int = 20
    xp: int = 0
    level: int = 0
    position: tuple[int, int, int] | None = None
    in_game: bool = False
    commands_executed: int = 0
    seen_at: float = 0.0


class MinecraftRuntime:

    def __init__(self) -> None:
        self._lock = threading.RLock()

        self.state: str = OFF
        self.status = MinecraftStatus()
        self.last_error: str = ""
        self.plugin_events: bool = False
        self.joined_at: float = 0.0

        # The sentence the game was told about the body's face (skin.py
        # decides between the URL and the local-file form), plus what the
        # plugin finally reported about saying it.
        self.skin_command: str = ""
        self.skin_note: str = ""

        self._notes: deque[str] = deque(maxlen=60)
        self._state_changed: list = []

    # ========================================================
    # State machine
    # ========================================================

    def set_state(self, state: str, note: str = "") -> None:
        with self._lock:
            if state == self.state and not note:
                return
            self.state = state
            if note:
                self._notes.append(f"{state}: {note}")
                logger.info("Minecraft state → %s (%s)", state, note)

    def mark_launching(self) -> None:
        self.set_state(LAUNCHING, "bridge started")

    def mark_online(self, reason: str = "") -> None:
        with self._lock:
            self.joined_at = time.time()
        self.set_state(ONLINE, reason or "body joined")

    def mark_offline(self, reason: str = "") -> None:
        self.set_state(OFFLINE, reason or "stopped")

    def mark_error(self, reason: str) -> None:
        with self._lock:
            self.last_error = reason
        self.set_state(ERROR, reason)

    # ========================================================
    # Body status
    # ========================================================

    def update_status(self, data: dict) -> None:
        location = data.get("location") or {}

        with self._lock:
            if data.get("health") is not None:
                self.status.health = int(data["health"])
            if data.get("hunger") is not None:
                self.status.hunger = int(data["hunger"])
            if data.get("xp") is not None:
                self.status.xp = int(data["xp"])
            if data.get("level") is not None:
                self.status.level = int(data["level"])
            if data.get("commands_executed") is not None:
                self.status.commands_executed = int(data["commands_executed"])

            if location:
                try:
                    self.status.position = (
                        int(location.get("x", 0)),
                        int(location.get("y", 0)),
                        int(location.get("z", 0)),
                    )
                except (TypeError, ValueError):
                    pass

            self.status.in_game = bool(
                data.get("in_game", data.get("online", self.status.in_game))
            )
            self.status.seen_at = time.time()

    def set_agents(self, agents: list[dict]) -> None:
        with self._lock:
            self.status.in_game = any(
                bool(agent.get("in_game")) for agent in agents
            )

    def set_plugin_events(self, present: bool) -> None:
        with self._lock:
            self.plugin_events = bool(present)

    def set_skin(self, command: str) -> None:
        with self._lock:
            self.skin_command = str(command or "")

    def set_skin_note(self, note: str) -> None:
        with self._lock:
            self.skin_note = str(note or "")

    def skin_line(self) -> str:
        """One line for the Gaming tab: the sentence the game was told.

        Fabric Tailor answers it in the game chat, so the wording here is
        what the player should be able to compare against.
        """
        with self._lock:
            if not self.skin_command:
                return "Skin: nothing sent, the body wears the default skin"
            line = f"Skin: this is what the body says in game:  {self.skin_command}"
            if self.skin_note:
                line += f"\u2261 {self.skin_note}"
            return line + "   (only Fabric Tailor + Fabric API answer it)"

    # ========================================================
    # Reading it
    # ========================================================

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self.state in (LAUNCHING, ONLINE)

    @property
    def is_in_world(self) -> bool:
        with self._lock:
            return self.state == ONLINE

    def hud_lines(self) -> list[str]:
        with self._lock:
            position = self.status.position
            lines = [
                f"Status: {STATE_LABELS.get(self.state, self.state)}",
                f"HP {self.status.health} · hunger {self.status.hunger} · "
                f"XP {self.status.xp} (level {self.status.level})",
            ]
            if position:
                lines.append(
                    f"Position {position[0]}, {position[1]}, {position[2]}"
                )
            lines.append(
                "Commands run: " + str(self.status.commands_executed)
            )
            if self.last_error and self.state == ERROR:
                lines.append(f"Last error: {self.last_error}")
            return lines

    def summary_line(self) -> str:
        """One line for the chat page strip."""
        with self._lock:
            if self.state == OFF:
                return "Minecraft: off"
            if self.state == LAUNCHING:
                return "Minecraft: starting…"
            if self.state != ONLINE:
                return f"Minecraft: {STATE_LABELS.get(self.state, self.state)}"

            position = self.status.position
            where = (
                f" at {position[0]},{position[1]},{position[2]}"
                if position
                else ""
            )
            return (
                f"Minecraft: in the world · HP {self.status.health}"
                f" · hunger {self.status.hunger}{where}"
            )

    def notes(self) -> list[str]:
        with self._lock:
            return list(self._notes)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "state": self.state,
                "health": self.status.health,
                "hunger": self.status.hunger,
                "xp": self.status.xp,
                "level": self.status.level,
                "position": self.status.position,
                "in_game": self.status.in_game,
                "plugin_events": self.plugin_events,
                "skin_command": self.skin_command,
                "skin_note": self.skin_note,
                "joined_at": self.joined_at,
                "last_error": self.last_error,
            }
