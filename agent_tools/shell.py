"""Bash / shell execution tool for Historia's agent loop.

Gives Historia a single, general-purpose ``run_shell`` tool for working with
files, folders, and local commands (listing, searching, creating, moving,
renaming, organizing, etc.) with sensible safety guardrails, timeouts, and
output truncation so a noisy command cannot overflow the context window.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import time
from pathlib import Path

logger = logging.getLogger(__name__)

TOOL_NAMES: frozenset[str] = frozenset({"run_shell"})

TOOL_INFO: tuple[dict, ...] = (
    {
        "name": "run_shell",
        "label": "Shell / Bash",
        "description": (
            "Run bash commands on this computer to list, search, create, "
            "move, rename, or organize files and folders."
        ),
        "default_enabled": True,
        "prompt_line": (
            "run_shell(command, working_dir, background)  run a bash command "
            "on the user's computer (list, search, create, move, organize "
            "files/folders, check processes/windows, or launch apps)"
        ),
        "usage_note": (
            "A sentence written in chat does not run anything on the computer; "
            "when the user asks to open an app, inspect processes or windows, "
            "or list, search, create, move, or organize files and folders, she "
            "calls run_shell directly right away instead of only promising to "
            "do it. When launching a GUI app (such as Steam or a browser), she "
            "sets background to true so it detaches immediately. When "
            "organizing or moving files, she checks what is in a folder before "
            "moving or deleting things, and confirms back what she did."
        ),
    },
)

#: Default and maximum timeout (seconds) for a single shell command.
DEFAULT_TIMEOUT_SECONDS = 30
MAX_TIMEOUT_SECONDS = 120

#: Combined stdout/stderr cap so one command cannot blow up the prompt.
MAX_OUTPUT_CHARS = 12_000

#: Obviously destructive or interactive-hang command patterns blocked upfront.
_BLOCKED_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\brm\s+[^\n]*-[a-zA-Z]*[rR][^\n]*\s+(/+|/\*|~|\"~\"|\$HOME|\"\$HOME\")(\s|$|;|&|\|)"
        ),
        "refusing to recursively delete root or the entire home directory",
    ),
    (
        re.compile(r"\brm\s+[^\n]*--no-preserve-root\b"),
        "refusing to run rm with --no-preserve-root",
    ),
    (
        re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"),
        "refusing to run a fork bomb",
    ),
    (
        re.compile(r"\b(mkfs(?:\.[a-z0-9]+)?|wipefs|fdisk|parted)\b"),
        "refusing to run disk partitioning or formatting commands",
    ),
    (
        re.compile(r"\bdd\b[^\n]*\bof=/dev/(?:sd|nvme|vd|hd|mmcblk|loop)"),
        "refusing to write raw data directly to a block device",
    ),
    (
        re.compile(r">\s*/dev/(?:sd|nvme|vd|hd|mmcblk)"),
        "refusing to redirect output directly to a block device",
    ),
    (
        re.compile(r"\b(shutdown|reboot|poweroff|halt)\b"),
        "refusing to shut down or reboot the machine",
    ),
    (
        re.compile(r"(^|[;&|\n]\s*)(sudo|su|pkexec)\b"),
        "privilege escalation (sudo/su/pkexec) is not allowed",
    ),
)


def get_tool_schemas() -> list[dict]:
    """OpenAI-style tool schema for ``run_shell``."""
    return [
        {
            "type": "function",
            "function": {
                "name": "run_shell",
                "description": (
                    "Run a bash shell command on the user's computer and "
                    "return its exit code and output. Use this to list, "
                    "search, inspect, create, move, rename, or organize "
                    "files and folders, or check local system/project state."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": (
                                "The bash command to execute, e.g. "
                                "'ls -la ~/Downloads', "
                                "'mkdir -p ~/Documents/Archive', or "
                                "'find ~/Files -maxdepth 2 -iname \"*notes*\"'."
                            ),
                        },
                        "working_dir": {
                            "type": "string",
                            "description": (
                                "Optional directory to run the command in "
                                "(supports ~). Defaults to the user's home "
                                "directory."
                            ),
                        },
                        "timeout": {
                            "type": "integer",
                            "description": (
                                "Optional timeout in seconds "
                                f"(default {DEFAULT_TIMEOUT_SECONDS}, "
                                f"max {MAX_TIMEOUT_SECONDS})."
                            ),
                        },
                        "background": {
                            "type": "boolean",
                            "description": (
                                "Set to true when launching GUI apps or "
                                "long-running background programs (such as "
                                "steam, firefox, discord, code) so the "
                                "command detaches immediately and returns "
                                "without timing out."
                            ),
                        },
                    },
                    "required": ["command"],
                },
            },
        }
    ]


def handles(tool_name: str) -> bool:
    return tool_name in TOOL_NAMES


def _check_blocked(command: str) -> str | None:
    for pattern, reason in _BLOCKED_PATTERNS:
        if pattern.search(command):
            return reason
    return None


def _resolve_working_dir(raw_dir: str | None) -> tuple[Path | None, str | None]:
    if not raw_dir or not str(raw_dir).strip():
        return Path.home(), None

    expanded = os.path.expandvars(os.path.expanduser(str(raw_dir).strip()))
    path = Path(expanded).resolve()
    if not path.exists():
        return None, f"Working directory does not exist: {path}"
    if not path.is_dir():
        return None, f"Working directory is not a folder: {path}"
    return path, None


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return f"{text[:limit]}\n... [truncated {omitted} chars]"


def _shell_executable() -> str | None:
    if os.name == "posix" and Path("/bin/bash").is_file():
        return "/bin/bash"
    return None


#: Matches a command that ends with a single backgrounding ``&`` (not ``&&``).
_TRAILING_BG_RE = re.compile(r"(?<!&)&(?!&)\s*$")


def _run_background(cmd: str, cwd: Path, env: dict[str, str]) -> str:
    """Launch a detached background command so GUI apps don't hold pipes open."""
    try:
        proc = subprocess.Popen(
            cmd,
            shell=True,
            executable=_shell_executable(),
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )
    except OSError as exc:
        return f"Error: failed to start background command: {exc}"

    # Brief pause to catch immediate launch failures (e.g. command not found).
    time.sleep(0.4)
    exit_code = proc.poll()
    if exit_code is not None and exit_code != 0:
        return (
            f"[exit_code: {exit_code} | cwd: {cwd}]\n"
            f"Background command exited immediately with code {exit_code}."
        )

    return (
        f"[exit_code: 0 | cwd: {cwd}]\n"
        f"Started in background (pid: {proc.pid})."
    )


def run_shell(
    command: str,
    working_dir: str | None = None,
    timeout: int | None = None,
    background: bool = False,
) -> str:
    """Execute one bash command safely and return a readable summary."""
    cmd = str(command or "").strip()
    if not cmd:
        return "Error: no shell command was provided."

    blocked_reason = _check_blocked(cmd)
    if blocked_reason:
        logger.warning("[run_shell] Blocked command (%s): %s", blocked_reason, cmd)
        return f"Command not allowed: {blocked_reason}."

    cwd, cwd_error = _resolve_working_dir(working_dir)
    if cwd_error or cwd is None:
        return f"Error: {cwd_error}"

    env = os.environ.copy()
    env.setdefault("TERM", "dumb")
    env["PAGER"] = "cat"

    # Detach automatically when background=True OR when the command ends with
    # a standalone "&" (e.g. "steam &"), so GUI children cannot hold pipes open.
    is_bg = bool(background) or bool(_TRAILING_BG_RE.search(cmd))
    if is_bg:
        logger.info("[run_shell:bg] cwd=%s cmd=%s", cwd, cmd)
        return _run_background(cmd, cwd, env)

    try:
        effective_timeout = (
            DEFAULT_TIMEOUT_SECONDS
            if timeout is None
            else max(1, min(int(timeout), MAX_TIMEOUT_SECONDS))
        )
    except (TypeError, ValueError):
        effective_timeout = DEFAULT_TIMEOUT_SECONDS

    logger.info("[run_shell] cwd=%s cmd=%s", cwd, cmd)

    try:
        completed = subprocess.run(
            cmd,
            shell=True,
            executable=_shell_executable(),
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=effective_timeout,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        partial_out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        partial_err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        parts = [f"Error: command timed out after {effective_timeout}s (cwd: {cwd})."]
        if partial_out.strip():
            parts.append(_truncate(partial_out.strip(), MAX_OUTPUT_CHARS // 2))
        if partial_err.strip():
            parts.append("[stderr]\n" + _truncate(partial_err.strip(), MAX_OUTPUT_CHARS // 2))
        return "\n".join(parts)
    except OSError as exc:
        return f"Error: failed to start shell command: {exc}"

    stdout = (completed.stdout or "").strip()
    stderr = (completed.stderr or "").strip()

    header = f"[exit_code: {completed.returncode} | cwd: {cwd}]"
    if not stdout and not stderr:
        return f"{header}\n(no output)"

    body_parts: list[str] = [header]
    remaining = MAX_OUTPUT_CHARS
    if stdout:
        trimmed_out = _truncate(stdout, remaining)
        body_parts.append(trimmed_out)
        remaining = max(1000, remaining - len(trimmed_out))
    if stderr:
        body_parts.append("[stderr]\n" + _truncate(stderr, remaining))

    return "\n".join(body_parts)


def format_status(tool_name: str, arguments: dict) -> str:
    cmd = str(arguments.get("command") or "").strip()
    if cmd:
        short = cmd if len(cmd) <= 40 else cmd[:37] + "..."
        return f"Running command: {short}"
    return "Running shell command..."


def dispatch(tool_name: str, arguments: dict, abort_event=None) -> str:
    """Dispatch a shell tool call from ``WebAgent``."""
    if tool_name != "run_shell":
        return f"Unknown shell tool: {tool_name}"

    return run_shell(
        command=arguments.get("command", ""),
        working_dir=arguments.get("working_dir"),
        timeout=arguments.get("timeout"),
        background=bool(arguments.get("background", False)),
    )
