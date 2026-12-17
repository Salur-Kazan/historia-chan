"""Timer and reminder scheduler tool for Historia's agent loop.

Exposes three separately toggleable tools in the ``Agent Tools`` UI tab:

* ``set_reminder``    — Schedule a one-shot timer or reminder (by relative
  duration such as 10 minutes or by a local clock time such as ``15:30``).
  When the timer finishes, a desktop notification is displayed.
* ``list_reminders``  — Show all currently pending reminders and remaining time.
* ``cancel_reminder`` — Cancel a pending reminder by ID (or all reminders).

Pending reminders are persisted to ``config/reminders.json`` so they survive
app restarts. A single lightweight daemon worker thread waits until the next
due reminder and fires it, delivering a native desktop notification
(``notify-send`` / ``kdialog`` on Linux, ``osascript`` on macOS) and notifying
any registered UI listeners (e.g. Qt tray icon fallback in ``ChatWindow``).
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from app_paths import assets_dir, config_dir

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# TOOL REGISTRATION METADATA
# ──────────────────────────────────────────────────────────────

TOOL_NAMES: frozenset[str] = frozenset(
    {"set_reminder", "list_reminders", "cancel_reminder"}
)

STATEFUL_TOOL_NAMES: frozenset[str] = TOOL_NAMES

TOOL_INFO: tuple[dict, ...] = (
    {
        "name": "set_reminder",
        "label": "Set Reminder / Timer",
        "description": (
            "Schedule a timer or reminder (e.g. 'in 10 minutes' or 'at 15:30') "
            "that sends a desktop notification when the time is up."
        ),
        "default_enabled": True,
        "prompt_line": (
            "set_reminder(message, delay_minutes, delay_seconds, delay_hours, "
            "at_time, title)  set a timer or reminder that triggers a desktop "
            "notification when due"
        ),
        "usage_note": (
            "When the user asks to be reminded about something or to set a "
            "timer, call set_reminder immediately instead of only saying you "
            "will remind them, then confirm the exact message and time."
        ),
    },
    {
        "name": "list_reminders",
        "label": "List Reminders",
        "description": "List all active pending timers and reminders.",
        "default_enabled": True,
        "prompt_line": "list_reminders()  show all pending reminders and timers",
        "usage_note": "",
    },
    {
        "name": "cancel_reminder",
        "label": "Cancel Reminder",
        "description": "Cancel a pending reminder by its ID or clear all reminders.",
        "default_enabled": True,
        "prompt_line": (
            "cancel_reminder(reminder_id, cancel_all)  cancel a pending "
            "reminder by ID (or all pending reminders)"
        ),
        "usage_note": "",
    },
)

#: Default notification title when the model does not pass one.
DEFAULT_TITLE = "Historia Reminder"

#: Ignore persisted reminders older than this when loading after downtime.
MAX_OVERDUE_SECONDS = 24 * 3600

#: Minimum and maximum allowed timer durations.
MIN_DELAY_SECONDS = 1
MAX_DELAY_SECONDS = 365 * 24 * 3600

_DEFAULT_STORAGE_PATH = config_dir() / "reminders.json"
_DEFAULT_ICON_PATH = assets_dir() / "historia_h_icon.png"

# ──────────────────────────────────────────────────────────────
# OPEN-AI STYLE TOOL SCHEMAS
# ──────────────────────────────────────────────────────────────


def get_tool_schemas() -> list[dict]:
    """Return OpenAI-style schemas for the scheduler tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": "set_reminder",
                "description": (
                    "Set a one-shot timer or reminder that displays a desktop "
                    "notification when time is up. Provide either a relative "
                    "delay (delay_minutes / delay_seconds / delay_hours) or a "
                    "specific local time (at_time)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "message": {
                            "type": "string",
                            "description": (
                                "What to remind the user about, e.g. "
                                "'Check the oven' or 'Take a short break'."
                            ),
                        },
                        "delay_minutes": {
                            "type": "number",
                            "description": (
                                "Minutes from now (e.g. 10 for 10 minutes). "
                                "Can be combined with delay_hours/delay_seconds."
                            ),
                        },
                        "delay_seconds": {
                            "type": "number",
                            "description": "Seconds from now (e.g. 30).",
                        },
                        "delay_hours": {
                            "type": "number",
                            "description": "Hours from now (e.g. 1 or 1.5).",
                        },
                        "at_time": {
                            "type": "string",
                            "description": (
                                "Optional specific local clock time instead of "
                                "a relative delay, e.g. '15:30', '2026-12-17 15:30', "
                                "or ISO '2026-12-17T15:30:00'. If only HH:MM is "
                                "given and it already passed today, it schedules "
                                "for tomorrow."
                            ),
                        },
                        "title": {
                            "type": "string",
                            "description": (
                                f"Optional short notification title "
                                f"(defaults to '{DEFAULT_TITLE}')."
                            ),
                        },
                    },
                    "required": ["message"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "list_reminders",
                "description": (
                    "List all currently pending timers and reminders with "
                    "their IDs, trigger times, remaining durations, and messages."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "cancel_reminder",
                "description": (
                    "Cancel a pending reminder by its ID, or cancel all "
                    "pending reminders when cancel_all is true."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "reminder_id": {
                            "type": "string",
                            "description": (
                                "The reminder ID returned by set_reminder or "
                                "list_reminders."
                            ),
                        },
                        "cancel_all": {
                            "type": "boolean",
                            "description": (
                                "Set to true to cancel every pending reminder."
                            ),
                        },
                    },
                },
            },
        },
    ]


def handles(tool_name: str) -> bool:
    return tool_name in TOOL_NAMES


# ──────────────────────────────────────────────────────────────
# DESKTOP NOTIFICATIONS
# ──────────────────────────────────────────────────────────────


def _resolve_icon_path() -> str | None:
    if _DEFAULT_ICON_PATH.is_file():
        return str(_DEFAULT_ICON_PATH)
    return None


def send_desktop_notification(
    title: str,
    message: str,
    *,
    icon_path: str | None = None,
) -> bool:
    """Send a native OS desktop notification.

    Returns ``True`` when an OS-level notification command succeeded so a UI
    listener (like Qt's ``QSystemTrayIcon.showMessage``) can avoid showing a
    duplicate popup.
    """
    clean_title = (title or DEFAULT_TITLE).strip() or DEFAULT_TITLE
    clean_msg = (message or "Reminder").strip() or "Reminder"
    icon = icon_path if icon_path is not None else _resolve_icon_path()

    try:
        if sys.platform.startswith("linux"):
            notify_bin = shutil.which("notify-send")
            if notify_bin:
                cmd = [
                    notify_bin,
                    "--app-name=Historia-chan",
                    "--urgency=normal",
                    "--expire-time=10000",
                ]
                if icon:
                    cmd.extend(["--icon", icon])
                cmd.extend(["--", clean_title, clean_msg])
                result = subprocess.run(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
                if result.returncode == 0:
                    return True

            kdialog_bin = shutil.which("kdialog")
            if kdialog_bin:
                subprocess.Popen(
                    [kdialog_bin, "--title", clean_title, "--passivepopup", clean_msg, "10"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                return True
            return False

        if sys.platform == "darwin":
            osascript = shutil.which("osascript")
            if osascript:
                esc_title = clean_title.replace("\\", "\\\\").replace('"', '\\"')
                esc_msg = clean_msg.replace("\\", "\\\\").replace('"', '\\"')
                script = f'display notification "{esc_msg}" with title "{esc_title}"'
                result = subprocess.run(
                    [osascript, "-e", script],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
                return result.returncode == 0
            return False
    except Exception as exc:
        logger.warning("[scheduler] Desktop notification failed: %s", exc)
    return False


# ──────────────────────────────────────────────────────────────
# TIME PARSING & FORMATTING HELPERS
# ──────────────────────────────────────────────────────────────

_HHMM_RE = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")


def _parse_float(value: Any, name: str) -> tuple[float, str | None]:
    if value is None or value == "":
        return 0.0, None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return 0.0, f"Invalid number for {name}: {value!r}"
    if num != num or num in (float("inf"), float("-inf")):
        return 0.0, f"Invalid number for {name}: {value!r}"
    return num, None


def _compute_fire_timestamp(
    *,
    delay_seconds: Any = None,
    delay_minutes: Any = None,
    delay_hours: Any = None,
    at_time: Any = None,
    now_dt: datetime | None = None,
) -> tuple[float | None, str | None]:
    now = now_dt if now_dt is not None else datetime.now()

    raw_at = str(at_time).strip() if at_time is not None else ""
    if raw_at:
        target: datetime | None = None
        m = _HHMM_RE.match(raw_at)
        if m:
            hour, minute = int(m.group(1)), int(m.group(2))
            second = int(m.group(3)) if m.group(3) is not None else 0
            if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
                return None, f"Invalid clock time: {raw_at!r}"
            target = now.replace(hour=hour, minute=minute, second=second, microsecond=0)
            if target <= now:
                target += timedelta(days=1)
        else:
            normalized = raw_at.replace("Z", "+00:00")
            try:
                parsed = datetime.fromisoformat(normalized)
                if parsed.tzinfo is not None:
                    parsed = parsed.astimezone().replace(tzinfo=None)
                target = parsed
            except ValueError:
                return (
                    None,
                    f"Could not parse at_time {raw_at!r}. Use 'HH:MM' or 'YYYY-MM-DD HH:MM'.",
                )

        delta = (target - now).total_seconds()
        if delta < MIN_DELAY_SECONDS:
            return None, "The requested reminder time is in the past."
        if delta > MAX_DELAY_SECONDS:
            return None, "Reminder time cannot be more than one year in the future."
        return target.timestamp(), None

    secs, err = _parse_float(delay_seconds, "delay_seconds")
    if err:
        return None, err
    mins, err = _parse_float(delay_minutes, "delay_minutes")
    if err:
        return None, err
    hrs, err = _parse_float(delay_hours, "delay_hours")
    if err:
        return None, err

    total = secs + mins * 60.0 + hrs * 3600.0
    if total <= 0:
        return (
            None,
            "Please specify a positive duration (e.g. delay_minutes=10) or at_time (e.g. '15:30').",
        )
    if total < MIN_DELAY_SECONDS:
        total = float(MIN_DELAY_SECONDS)
    if total > MAX_DELAY_SECONDS:
        return None, "Reminder duration cannot exceed one year."
    return (now + timedelta(seconds=total)).timestamp(), None


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    if total == 0:
        return "now"
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    parts: list[str] = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if secs and not days:
        parts.append(f"{secs}s")
    return " ".join(parts) if parts else "now"


def _format_local_time(ts: float) -> str:
    dt = datetime.fromtimestamp(ts)
    now = datetime.now()
    if dt.date() == now.date():
        return dt.strftime("%H:%M:%S")
    return dt.strftime("%Y-%m-%d %H:%M:%S")


# ──────────────────────────────────────────────────────────────
# SCHEDULER SERVICE (SINGLETON)
# ──────────────────────────────────────────────────────────────

#: Listener signature: ``(reminder_dict, notified_externally: bool) -> None``.
ReminderListener = Callable[[dict[str, Any], bool], None]


class _ReminderScheduler:
    def __init__(self, storage_path: Path = _DEFAULT_STORAGE_PATH) -> None:
        self._storage_path = storage_path
        self._cond = threading.Condition()
        self._reminders: dict[str, dict[str, Any]] = {}
        self._listeners: list[ReminderListener] = []
        self._thread: threading.Thread | None = None
        self._running = False
        self._loaded = False
        self._notifier: Callable[[str, str], bool] = send_desktop_notification

    def set_storage_path(self, path: Path | str) -> None:
        with self._cond:
            self._storage_path = Path(path)
            self._reminders.clear()
            self._loaded = False
            self._cond.notify_all()

    def set_notifier(self, fn: Callable[[str, str], bool] | None) -> None:
        with self._cond:
            self._notifier = fn if fn is not None else send_desktop_notification

    def add_listener(self, listener: ReminderListener) -> None:
        with self._cond:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def remove_listener(self, listener: ReminderListener) -> None:
        with self._cond:
            try:
                self._listeners.remove(listener)
            except ValueError:
                pass

    def _load_locked(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self._storage_path.is_file():
            return
        try:
            raw = json.loads(self._storage_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("[scheduler] Failed to read %s: %s", self._storage_path, exc)
            return
        if not isinstance(raw, list):
            return
        now = time.time()
        changed = False
        for item in raw:
            if not isinstance(item, dict):
                changed = True
                continue
            rid = str(item.get("id") or "").strip()
            msg = str(item.get("message") or "").strip()
            title = str(item.get("title") or DEFAULT_TITLE).strip() or DEFAULT_TITLE
            try:
                fire_at = float(item["fire_at"])
            except (KeyError, TypeError, ValueError):
                changed = True
                continue
            if not rid or not msg:
                changed = True
                continue
            if now - fire_at > MAX_OVERDUE_SECONDS:
                changed = True
                continue
            self._reminders[rid] = {
                "id": rid,
                "title": title,
                "message": msg,
                "fire_at": fire_at,
                "created_at": float(item.get("created_at", now)),
            }
        if changed:
            self._save_locked()

    def _save_locked(self) -> None:
        try:
            self._storage_path.parent.mkdir(parents=True, exist_ok=True)
            data = sorted(self._reminders.values(), key=lambda r: r["fire_at"])
            tmp_path = self._storage_path.with_suffix(".json.tmp")
            tmp_path.write_text(
                json.dumps(data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp_path, self._storage_path)
        except Exception as exc:
            logger.warning("[scheduler] Failed to save %s: %s", self._storage_path, exc)

    def start(self) -> None:
        with self._cond:
            self._load_locked()
            if self._running and self._thread and self._thread.is_alive():
                return
            self._running = True
            self._thread = threading.Thread(
                target=self._run_loop,
                name="HistoriaReminderScheduler",
                daemon=True,
            )
            self._thread.start()

    def stop(self) -> None:
        with self._cond:
            self._running = False
            self._cond.notify_all()
            thread = self._thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.5)

    def add(self, *, message: str, fire_at: float, title: str = DEFAULT_TITLE) -> dict[str, Any]:
        clean_msg = message.strip()
        clean_title = (title or DEFAULT_TITLE).strip() or DEFAULT_TITLE
        rid = uuid.uuid4().hex[:8]
        entry = {
            "id": rid,
            "title": clean_title,
            "message": clean_msg,
            "fire_at": float(fire_at),
            "created_at": time.time(),
        }
        with self._cond:
            self._load_locked()
            while rid in self._reminders:
                rid = uuid.uuid4().hex[:8]
                entry["id"] = rid
            self._reminders[rid] = entry
            self._save_locked()
            need_start = not (self._running and self._thread and self._thread.is_alive())
            self._cond.notify_all()
        if need_start:
            self.start()
        return dict(entry)

    def list_all(self) -> list[dict[str, Any]]:
        with self._cond:
            self._load_locked()
            return [
                dict(r)
                for r in sorted(self._reminders.values(), key=lambda x: x["fire_at"])
            ]

    def cancel(self, reminder_id: str) -> dict[str, Any] | None:
        rid = reminder_id.strip()
        with self._cond:
            self._load_locked()
            removed = self._reminders.pop(rid, None)
            if removed is not None:
                self._save_locked()
                self._cond.notify_all()
            return dict(removed) if removed is not None else None

    def cancel_all(self) -> int:
        with self._cond:
            self._load_locked()
            count = len(self._reminders)
            if count:
                self._reminders.clear()
                self._save_locked()
                self._cond.notify_all()
            return count

    def _run_loop(self) -> None:
        while True:
            due: list[dict[str, Any]] = []
            listeners: list[ReminderListener] = []
            notifier: Callable[[str, str], bool] = send_desktop_notification
            with self._cond:
                while self._running:
                    now = time.time()
                    if not self._reminders:
                        self._cond.wait()
                        continue
                    next_ts = min(r["fire_at"] for r in self._reminders.values())
                    wait_s = next_ts - now
                    if wait_s > 0:
                        self._cond.wait(timeout=wait_s)
                        continue
                    break
                if not self._running:
                    return
                now = time.time()
                due_ids = [
                    rid for rid, r in self._reminders.items() if r["fire_at"] <= now
                ]
                for rid in sorted(due_ids, key=lambda k: self._reminders[k]["fire_at"]):
                    due.append(self._reminders.pop(rid))
                if due:
                    self._save_locked()
                listeners = list(self._listeners)
                notifier = self._notifier

            for item in due:
                self._deliver(item, notifier, listeners)

    @staticmethod
    def _deliver(
        item: dict[str, Any],
        notifier: Callable[[str, str], bool],
        listeners: list[ReminderListener],
    ) -> None:
        title = item["title"]
        message = item["message"]
        overdue = time.time() - item["fire_at"]
        if overdue > 60:
            due_str = _format_local_time(item["fire_at"])
            message = f"(Missed — due {due_str}) {message}"

        logger.info("[scheduler] Firing reminder %s: %s", item["id"], message)
        notified = False
        try:
            notified = bool(notifier(title, message))
        except Exception as exc:
            logger.warning("[scheduler] Notifier callback raised: %s", exc)

        delivered = dict(item)
        delivered["display_message"] = message
        for listener in listeners:
            try:
                listener(delivered, notified)
            except Exception as exc:
                logger.warning("[scheduler] Listener callback raised: %s", exc)


_scheduler = _ReminderScheduler()


def start() -> None:
    """Start the background reminder thread and load persisted reminders."""
    _scheduler.start()


def stop() -> None:
    """Stop the background reminder thread cleanly."""
    _scheduler.stop()


def add_listener(listener: ReminderListener) -> None:
    """Register a callback invoked whenever a reminder fires."""
    _scheduler.add_listener(listener)


def remove_listener(listener: ReminderListener) -> None:
    """Unregister a previously added reminder listener."""
    _scheduler.remove_listener(listener)


def set_storage_path(path: Path | str) -> None:
    """Override the JSON persistence path (primarily for tests)."""
    _scheduler.set_storage_path(path)


def set_notifier(fn: Callable[[str, str], bool] | None) -> None:
    """Override the notification function (primarily for tests)."""
    _scheduler.set_notifier(fn)


# ──────────────────────────────────────────────────────────────
# TOOL ENTRYPOINTS
# ──────────────────────────────────────────────────────────────


def set_reminder(
    message: str,
    *,
    delay_minutes: Any = None,
    delay_seconds: Any = None,
    delay_hours: Any = None,
    at_time: Any = None,
    title: str | None = None,
) -> str:
    clean_msg = str(message or "").strip()
    if not clean_msg:
        return "Error: reminder message cannot be empty."

    fire_at, err = _compute_fire_timestamp(
        delay_seconds=delay_seconds,
        delay_minutes=delay_minutes,
        delay_hours=delay_hours,
        at_time=at_time,
    )
    if err or fire_at is None:
        return f"Error: {err}"

    clean_title = str(title or DEFAULT_TITLE).strip() or DEFAULT_TITLE
    entry = _scheduler.add(message=clean_msg, fire_at=fire_at, title=clean_title)
    remaining = _format_duration(entry["fire_at"] - time.time())
    when = _format_local_time(entry["fire_at"])
    return (
        f"Reminder set [id: {entry['id']}] for {when} (in {remaining}).\n"
        f"Title: {entry['title']}\n"
        f"Message: {entry['message']}"
    )


def list_reminders() -> str:
    items = _scheduler.list_all()
    if not items:
        return "No pending reminders."
    now = time.time()
    lines = [f"Pending reminders ({len(items)}):"]
    for item in items:
        when = _format_local_time(item["fire_at"])
        remaining = _format_duration(item["fire_at"] - now)
        lines.append(
            f"- [{item['id']}] {when} (in {remaining}) — {item['message']}"
        )
    return "\n".join(lines)


def cancel_reminder(
    reminder_id: str | None = None,
    *,
    cancel_all: bool = False,
) -> str:
    if cancel_all:
        count = _scheduler.cancel_all()
        if count == 0:
            return "No pending reminders to cancel."
        return f"Cancelled all {count} pending reminder(s)."

    rid = str(reminder_id or "").strip()
    if not rid:
        return "Error: provide reminder_id (or set cancel_all=true)."

    removed = _scheduler.cancel(rid)
    if removed is None:
        return f"No pending reminder found with id '{rid}'."
    return f"Cancelled reminder [{removed['id']}]: {removed['message']}"


def format_status(tool_name: str, arguments: dict) -> str:
    if tool_name == "set_reminder":
        msg = str(arguments.get("message") or "").strip()
        short = msg if len(msg) <= 32 else msg[:29] + "..."
        return f"Setting reminder: {short}" if short else "Setting reminder..."
    if tool_name == "list_reminders":
        return "Checking reminders..."
    if tool_name == "cancel_reminder":
        return "Cancelling reminder..."
    return f"Running {tool_name}..."


def dispatch(tool_name: str, arguments: dict, abort_event=None) -> str:
    """Dispatch a scheduler tool call from ``WebAgent``."""
    args = arguments if isinstance(arguments, dict) else {}
    if tool_name == "set_reminder":
        return set_reminder(
            message=args.get("message", ""),
            delay_minutes=args.get("delay_minutes"),
            delay_seconds=args.get("delay_seconds"),
            delay_hours=args.get("delay_hours"),
            at_time=args.get("at_time"),
            title=args.get("title"),
        )
    if tool_name == "list_reminders":
        return list_reminders()
    if tool_name == "cancel_reminder":
        return cancel_reminder(
            reminder_id=args.get("reminder_id"),
            cancel_all=bool(args.get("cancel_all", False)),
        )
    return f"Unknown scheduler tool: {tool_name}"
