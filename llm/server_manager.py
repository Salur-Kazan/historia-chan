"""Managed local ``llama-server`` lifecycle controller for Historia-chan.

Provides on-demand launching, readiness polling, reference-counted leases,
idle-timeout unloading, background pre-warming, and guaranteed child-process
cleanup (including a Windows Job Object so ``llama-server.exe`` never lingers
in VRAM if Historia exits abnormally).

This module has zero Qt dependencies so it can be shared cleanly between
``llm/client.py``, ``llm/agent.py``, ``memory/extractor.py``, desktop UI
code, and standalone tests.
"""

from __future__ import annotations

import atexit
import collections
import contextlib
import ctypes
import logging
import os
import shlex
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import requests

logger = logging.getLogger(__name__)


# ============================================================
# CONSTANTS & SETTINGS
# ============================================================

MODE_EXTERNAL = "external"
MODE_MANAGED = "managed"

POLICY_IDLE = "idle"
POLICY_ALWAYS_OPEN = "always_open"
POLICY_IMMEDIATE = "immediate"

STATE_EXTERNAL = "external"
STATE_STOPPED = "stopped"
STATE_STARTING = "starting"
STATE_RUNNING = "running"
STATE_STOPPING = "stopping"
STATE_ERROR = "error"

DEFAULT_EXTERNAL_BASE_URL = "http://127.0.0.1:8080"
DEFAULT_MODEL_NAME = "local-model"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080
DEFAULT_CTX_SIZE = 8192
DEFAULT_IDLE_TIMEOUT_MINUTES = 5
#: ``0`` uses llama-server's own default free-VRAM margin (1024 MiB).
DEFAULT_VRAM_RESERVE_MB = 0

#: Small grace period for ``immediate`` unload policy so back-to-back callers
#: (e.g. ``ChatWorker`` finishing and ``MemoryWorker`` starting right after)
#: can reuse the already-warm server without thrashing.
IMMEDIATE_UNLOAD_GRACE_SECONDS = 2.0

#: If a pre-warm finishes in ``immediate`` mode and the user never sends a
#: prompt (e.g. cancelled typing/PTT), unload after this safety timeout.
PREWARM_IMMEDIATE_SAFETY_SECONDS = 45.0


def normalize_base_url(url: str) -> str:
    """Normalize a user-supplied base URL to end with ``/v1``."""
    cleaned = (url or "").strip().rstrip("/")
    if not cleaned:
        cleaned = DEFAULT_EXTERNAL_BASE_URL
    if not cleaned.endswith("/v1"):
        cleaned = f"{cleaned}/v1"
    return cleaned


def strip_v1_suffix(url: str) -> str:
    """Return the server root URL without a trailing ``/v1``."""
    cleaned = (url or "").strip().rstrip("/")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[:-3].rstrip("/")
    return cleaned or DEFAULT_EXTERNAL_BASE_URL


def detect_default_llama_server() -> str:
    """Try to find ``llama-server`` on PATH (empty string if not found)."""
    for candidate in ("llama-server", "llama-server.exe", "server.exe"):
        found = shutil.which(candidate)
        if found:
            return found
    return ""


@dataclass(slots=True)
class LlamaServerSettings:
    """Configuration for connecting to or managing ``llama-server``."""

    mode: str = MODE_EXTERNAL
    external_base_url: str = DEFAULT_EXTERNAL_BASE_URL
    model_name: str = DEFAULT_MODEL_NAME

    # Managed local server fields
    server_executable: str = ""
    model_path: str = ""
    mmproj_path: str = ""
    mtp_path: str = ""
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    ctx_size: int = DEFAULT_CTX_SIZE
    #: ``-1`` omits ``-ngl`` (uses llama-server's own default / auto GPU offload).
    gpu_layers: int = -1
    #: Free VRAM headroom in MiB passed to ``--fit-target`` (``0`` = server default).
    vram_reserve_mb: int = DEFAULT_VRAM_RESERVE_MB
    extra_args: str = ""

    # Lifecycle options
    unload_policy: str = POLICY_IDLE
    idle_timeout_minutes: int = DEFAULT_IDLE_TIMEOUT_MINUTES
    prewarm_enabled: bool = True
    startup_timeout_seconds: float = 120.0

    @classmethod
    def from_options(cls, options: dict) -> "LlamaServerSettings":
        """Build normalized settings from ``system_options.json``."""
        raw_mode = str(options.get("llm_mode", MODE_EXTERNAL)).strip().lower()
        mode = MODE_MANAGED if raw_mode == MODE_MANAGED else MODE_EXTERNAL

        raw_policy = str(
            options.get("llm_unload_policy", POLICY_IDLE)
        ).strip().lower()
        if raw_policy not in (POLICY_IDLE, POLICY_ALWAYS_OPEN, POLICY_IMMEDIATE):
            raw_policy = POLICY_IDLE

        def _safe_int(value, default: int, minimum: int, maximum: int) -> int:
            try:
                parsed = int(value)
            except (TypeError, ValueError):
                return default
            return max(minimum, min(maximum, parsed))

        def _safe_float(value, default: float, minimum: float, maximum: float) -> float:
            try:
                parsed = float(value)
            except (TypeError, ValueError):
                return default
            return max(minimum, min(maximum, parsed))

        host = str(options.get("llm_server_host", DEFAULT_HOST)).strip() or DEFAULT_HOST
        external_url = (
            str(options.get("llm_base_url", DEFAULT_EXTERNAL_BASE_URL)).strip()
            or DEFAULT_EXTERNAL_BASE_URL
        )
        model_name = (
            str(options.get("llm_model", DEFAULT_MODEL_NAME)).strip()
            or DEFAULT_MODEL_NAME
        )

        return cls(
            mode=mode,
            external_base_url=strip_v1_suffix(external_url),
            model_name=model_name,
            server_executable=str(options.get("llm_server_path", "")).strip(),
            model_path=str(options.get("llm_model_path", "")).strip(),
            mmproj_path=str(options.get("llm_mmproj_path", "")).strip(),
            mtp_path=str(options.get("llm_mtp_path", "")).strip(),
            host=host,
            port=_safe_int(options.get("llm_server_port", DEFAULT_PORT), DEFAULT_PORT, 1, 65535),
            ctx_size=_safe_int(options.get("llm_ctx_size", DEFAULT_CTX_SIZE), DEFAULT_CTX_SIZE, 0, 1048576),
            gpu_layers=_safe_int(options.get("llm_gpu_layers", -1), -1, -1, 9999),
            vram_reserve_mb=_safe_int(
                options.get("llm_vram_reserve_mb", DEFAULT_VRAM_RESERVE_MB),
                DEFAULT_VRAM_RESERVE_MB,
                0,
                131072,
            ),
            extra_args=str(options.get("llm_extra_args", "")).strip(),
            unload_policy=raw_policy,
            idle_timeout_minutes=_safe_int(
                options.get("llm_idle_timeout_minutes", DEFAULT_IDLE_TIMEOUT_MINUTES),
                DEFAULT_IDLE_TIMEOUT_MINUTES,
                1,
                240,
            ),
            prewarm_enabled=bool(options.get("llm_prewarm_enabled", True)),
            startup_timeout_seconds=_safe_float(
                options.get("llm_startup_timeout_seconds", 120.0),
                120.0,
                10.0,
                600.0,
            ),
        )

    @property
    def is_managed(self) -> bool:
        return self.mode == MODE_MANAGED

    @property
    def connect_host(self) -> str:
        """Loopback-safe host for local HTTP calls even if bound to 0.0.0.0."""
        if self.host in ("0.0.0.0", "::", ""):
            return "127.0.0.1"
        return self.host

    @property
    def managed_root_url(self) -> str:
        return f"http://{self.connect_host}:{self.port}"

    @property
    def active_base_url(self) -> str:
        """OpenAI-compatible ``.../v1`` URL for the active mode."""
        if self.is_managed:
            return normalize_base_url(self.managed_root_url)
        return normalize_base_url(self.external_base_url)

    def launch_signature(self) -> tuple:
        """Subset of settings that require restarting ``llama-server`` if changed."""
        return (
            self.server_executable,
            self.model_path,
            self.mmproj_path,
            self.mtp_path,
            self.host,
            self.port,
            self.ctx_size,
            self.gpu_layers,
            self.vram_reserve_mb,
            self.extra_args,
        )

    def build_command(self) -> list[str]:
        """Validate managed settings and construct the ``llama-server`` argv."""
        exe = self.server_executable.strip()
        if not exe:
            raise RuntimeError(
                "No llama-server executable is configured. "
                "Set the llama-server path in Options -> llama.cpp."
            )

        resolved_exe = exe
        if not Path(exe).is_file():
            from_path = shutil.which(exe)
            if from_path:
                resolved_exe = from_path
            else:
                raise FileNotFoundError(
                    f"llama-server executable not found: {exe}"
                )

        model = self.model_path.strip()
        if not model:
            raise RuntimeError(
                "No GGUF model file is configured. "
                "Select a model file in Options -> llama.cpp."
            )
        if not Path(model).is_file():
            raise FileNotFoundError(
                f"Model file not found: {model}"
            )

        cmd: list[str] = [
            resolved_exe,
            "-m",
            model,
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]

        mmproj = self.mmproj_path.strip()
        if mmproj:
            if not Path(mmproj).is_file():
                raise FileNotFoundError(
                    f"Vision projector (--mmproj) file not found: {mmproj}"
                )
            cmd.extend(["--mmproj", mmproj])

        mtp = self.mtp_path.strip()
        if mtp:
            if not Path(mtp).is_file():
                raise FileNotFoundError(
                    f"MTP draft model (--spec-draft-model) file not found: {mtp}"
                )

        if self.ctx_size > 0:
            cmd.extend(["-c", str(self.ctx_size)])

        if self.gpu_layers >= 0:
            cmd.extend(["-ngl", str(self.gpu_layers)])

        extra_tokens: list[str] = []
        extra = self.extra_args.strip()
        if extra:
            extra_tokens = shlex.split(extra, posix=(os.name != "nt"))
            if os.name == "nt":
                # On Windows, shlex.split(posix=False) keeps surrounding quotes.
                cleaned_tokens: list[str] = []
                for tok in extra_tokens:
                    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in ('"', "'"):
                        tok = tok[1:-1]
                    if tok:
                        cleaned_tokens.append(tok)
                extra_tokens = cleaned_tokens

        if mtp:
            cmd.extend(["--spec-draft-model", mtp])
            has_spec_type = any(
                tok == "--spec-type" or tok.startswith("--spec-type=")
                for tok in extra_tokens
            )
            if not has_spec_type:
                cmd.extend(["--spec-type", "draft-mtp"])

        if self.vram_reserve_mb > 0:
            has_fit = any(
                tok in ("-fit", "--fit") or tok.startswith("--fit=") or tok.startswith("-fit=")
                for tok in extra_tokens
            )
            has_fit_target = any(
                tok in ("-fitt", "--fit-target")
                or tok.startswith("--fit-target=")
                or tok.startswith("-fitt=")
                for tok in extra_tokens
            )
            if not has_fit:
                cmd.extend(["--fit", "on"])
            if not has_fit_target:
                cmd.extend(["--fit-target", str(self.vram_reserve_mb)])

        if extra_tokens:
            cmd.extend(extra_tokens)

        return cmd


@dataclass(slots=True)
class LlamaServerStatus:
    """Immutable snapshot of the server state for UI rendering."""

    state: str
    detail: str
    is_managed: bool
    active_leases: int
    idle_remaining_seconds: float | None
    policy: str


# ============================================================
# WINDOWS JOB OBJECT (GUARANTEED CHILD CLEANUP)
# ============================================================

class _WindowsJobGuard:
    """Assigns child processes to a Kill-on-Close Windows Job Object.

    If Python crashes or is terminated from Task Manager, Windows closes
    the job handle automatically and terminates ``llama-server.exe`` so
    VRAM is immediately freed.
    """

    def __init__(self) -> None:
        self._handle = None
        if os.name != "nt":
            return
        try:
            kernel32 = ctypes.windll.kernel32
            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return

            class _IO_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64),
                ]

            class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", ctypes.c_uint32),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", ctypes.c_uint32),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", ctypes.c_uint32),
                    ("SchedulingClass", ctypes.c_uint32),
                ]

            class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
            JobObjectExtendedLimitInformation = 9

            info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE

            ok = kernel32.SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                ctypes.byref(info),
                ctypes.sizeof(info),
            )
            if ok:
                self._handle = job
            else:
                kernel32.CloseHandle(job)
        except Exception as exc:
            logger.debug("Could not initialize Windows Job Object: %s", exc)
            self._handle = None

    def assign_process(self, proc: subprocess.Popen) -> None:
        if not self._handle or os.name != "nt":
            return
        try:
            # subprocess.Popen._handle is the Win32 PROCESS HANDLE on Windows.
            proc_handle = getattr(proc, "_handle", None)
            if proc_handle:
                ctypes.windll.kernel32.AssignProcessToJobObject(
                    self._handle,
                    int(proc_handle),
                )
        except Exception as exc:
            logger.debug("Could not assign child to Windows Job Object: %s", exc)

    def terminate_all(self) -> bool:
        """Terminate every process in this job (kills full process trees, e.g. .bat wrappers)."""
        if not self._handle or os.name != "nt":
            return False
        try:
            return bool(ctypes.windll.kernel32.TerminateJobObject(self._handle, 0))
        except Exception as exc:
            logger.debug("Could not terminate Windows Job Object: %s", exc)
            return False

    def close(self) -> None:
        if self._handle and os.name == "nt":
            try:
                ctypes.windll.kernel32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None


# ============================================================
# MANAGER
# ============================================================

class LlamaServerManager:
    """Controls on-demand startup, leasing, pre-warming, and idle unloading
    of a local ``llama-server`` process."""

    def __init__(
        self,
        settings: LlamaServerSettings | None = None,
        *,
        idle_grace_immediate: float = IMMEDIATE_UNLOAD_GRACE_SECONDS,
        prewarm_immediate_safety: float = PREWARM_IMMEDIATE_SAFETY_SECONDS,
        health_poll_interval: float = 0.25,
    ) -> None:
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)

        self._settings = settings or LlamaServerSettings()
        self._idle_grace_immediate = max(0.05, float(idle_grace_immediate))
        self._prewarm_immediate_safety = max(0.2, float(prewarm_immediate_safety))
        self._health_poll_interval = max(0.05, float(health_poll_interval))

        self._process: subprocess.Popen | None = None
        self._process_job: _WindowsJobGuard | None = None
        self._running_signature: tuple | None = None
        self._state: str = (
            STATE_STOPPED if self._settings.is_managed else STATE_EXTERNAL
        )
        self._detail: str = (
            "Sleeping (VRAM free)"
            if self._settings.is_managed
            else f"External ({self._settings.external_base_url})"
        )
        self._last_error: str = ""

        self._active_leases: int = 0
        self._starting: bool = False
        self._cancel_start: bool = False
        self._start_generation: int = 0
        self._shutdown_called: bool = False

        self._idle_timer: threading.Timer | None = None
        self._idle_deadline: float | None = None

        self._log_lines: collections.deque[str] = collections.deque(maxlen=250)
        self._state_listeners: list[Callable[[LlamaServerStatus], None]] = []
        self._log_listeners: list[Callable[[str], None]] = []

        atexit.register(self.shutdown)

    # --------------------------------------------------------
    # PROPERTIES & LISTENERS
    # --------------------------------------------------------

    @property
    def settings(self) -> LlamaServerSettings:
        with self._lock:
            return self._settings

    @property
    def is_managed(self) -> bool:
        with self._lock:
            return self._settings.is_managed

    def add_state_listener(
        self, callback: Callable[[LlamaServerStatus], None]
    ) -> None:
        with self._lock:
            if callback not in self._state_listeners:
                self._state_listeners.append(callback)

    def remove_state_listener(
        self, callback: Callable[[LlamaServerStatus], None]
    ) -> None:
        with self._lock:
            if callback in self._state_listeners:
                self._state_listeners.remove(callback)

    def add_log_listener(self, callback: Callable[[str], None]) -> None:
        with self._lock:
            if callback not in self._log_listeners:
                self._log_listeners.append(callback)

    def remove_log_listener(self, callback: Callable[[str], None]) -> None:
        with self._lock:
            if callback in self._log_listeners:
                self._log_listeners.remove(callback)

    def recent_logs(self) -> list[str]:
        with self._lock:
            return list(self._log_lines)

    def status_snapshot(self) -> LlamaServerStatus:
        with self._lock:
            remaining: float | None = None
            if self._idle_deadline is not None and self._state == STATE_RUNNING:
                remaining = max(0.0, self._idle_deadline - time.monotonic())
            return LlamaServerStatus(
                state=self._state,
                detail=self._detail,
                is_managed=self._settings.is_managed,
                active_leases=self._active_leases,
                idle_remaining_seconds=remaining,
                policy=self._settings.unload_policy,
            )

    def is_process_alive(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def _emit_state(self) -> None:
        snapshot = self.status_snapshot()
        with self._lock:
            listeners = list(self._state_listeners)
        for cb in listeners:
            try:
                cb(snapshot)
            except Exception as exc:
                logger.debug("State listener error: %s", exc)

    def _append_log(self, line: str) -> None:
        clean = line.rstrip("\r\n")
        if not clean:
            return
        with self._lock:
            self._log_lines.append(clean)
            listeners = list(self._log_listeners)
        for cb in listeners:
            try:
                cb(clean)
            except Exception as exc:
                logger.debug("Log listener error: %s", exc)

    def _set_state(self, state: str, detail: str) -> None:
        with self._lock:
            self._state = state
            self._detail = detail
        self._emit_state()

    # --------------------------------------------------------
    # CONFIGURATION UPDATES
    # --------------------------------------------------------

    def apply_settings(
        self,
        new_settings: LlamaServerSettings,
        *,
        auto_start_if_always_open: bool = False,
    ) -> None:
        """Apply updated settings safely without disrupting active requests."""
        should_stop = False
        should_start_async = False

        with self._lock:
            old = self._settings
            self._settings = new_settings

            if not new_settings.is_managed:
                self._cancel_idle_timer_locked()
                if self._process is not None or self._starting:
                    should_stop = True
                else:
                    self._state = STATE_EXTERNAL
                    self._detail = f"External ({new_settings.external_base_url})"
            else:
                # Switched from external -> managed
                if not old.is_managed:
                    self._state = STATE_STOPPED
                    self._detail = "Sleeping (VRAM free)"

                # Update idle timer behavior if currently running
                if self._is_running_locked():
                    if new_settings.unload_policy == POLICY_ALWAYS_OPEN:
                        self._cancel_idle_timer_locked()
                        self._detail = "Ready (Always Open)"
                    elif self._active_leases == 0:
                        self._schedule_idle_unload_locked(from_prewarm=False)
                elif (
                    auto_start_if_always_open
                    and new_settings.unload_policy == POLICY_ALWAYS_OPEN
                    and new_settings.server_executable
                    and new_settings.model_path
                ):
                    should_start_async = True

        if should_stop:
            self.unload_now(force=True)
            with self._lock:
                if not self._settings.is_managed:
                    self._state = STATE_EXTERNAL
                    self._detail = f"External ({self._settings.external_base_url})"
            self._emit_state()
        else:
            self._emit_state()

        if should_start_async:
            self.start_async()

    # --------------------------------------------------------
    # IDLE TIMER
    # --------------------------------------------------------

    def _cancel_idle_timer_locked(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None
        self._idle_deadline = None

    def _schedule_idle_unload_locked(self, *, from_prewarm: bool = False) -> None:
        self._cancel_idle_timer_locked()

        if not self._settings.is_managed or not self._is_running_locked():
            return
        if self._active_leases > 0:
            return

        policy = self._settings.unload_policy
        if policy == POLICY_ALWAYS_OPEN:
            self._detail = "Ready (Always Open)"
            return

        if policy == POLICY_IMMEDIATE:
            delay = (
                self._prewarm_immediate_safety
                if from_prewarm
                else self._idle_grace_immediate
            )
        else:
            delay = max(1.0, float(self._settings.idle_timeout_minutes) * 60.0)

        self._idle_deadline = time.monotonic() + delay
        timer = threading.Timer(delay, self._on_idle_timer_fired)
        timer.daemon = True
        self._idle_timer = timer
        timer.start()

        if policy == POLICY_IMMEDIATE and not from_prewarm:
            self._detail = "Unloading after reply..."
        else:
            mins = max(1, int(round(delay / 60.0)))
            self._detail = (
                f"Ready (auto-unload in {int(delay)}s)"
                if delay < 60
                else f"Ready (auto-unload in {mins}m)"
            )

    def _on_idle_timer_fired(self) -> None:
        with self._lock:
            self._idle_timer = None
            self._idle_deadline = None
            if (
                self._shutdown_called
                or not self._settings.is_managed
                or self._active_leases > 0
                or self._settings.unload_policy == POLICY_ALWAYS_OPEN
            ):
                return
        logger.info("llama-server idle timeout reached; unloading model from VRAM.")
        self._append_log("[historia] Idle timeout reached — unloading llama-server.")
        self.unload_now(force=False)

    # --------------------------------------------------------
    # PROCESS LIFECYCLE
    # --------------------------------------------------------

    def _is_running_locked(self) -> bool:
        return (
            self._process is not None
            and self._process.poll() is None
            and self._state == STATE_RUNNING
        )

    def _check_health(self, root_url: str) -> str:
        """Probe llama-server readiness.

        Returns:
            ``"ready"`` when HTTP 200 is returned,
            ``"loading"`` when HTTP 503 (model still loading into VRAM),
            ``"down"`` on connection error or other transient failure.
        """
        try:
            resp = requests.get(f"{root_url}/health", timeout=1.5)
            if resp.status_code == 200:
                return "ready"
            if resp.status_code == 503:
                return "loading"
            # Older builds without /health might return 404: fall back to /v1/models
            if resp.status_code == 404:
                alt = requests.get(f"{root_url}/v1/models", timeout=1.5)
                if alt.status_code == 200:
                    return "ready"
        except requests.RequestException:
            return "down"
        return "down"

    def _log_reader_loop(self, proc: subprocess.Popen) -> None:
        stream = proc.stdout
        if stream is None:
            return
        try:
            for raw_line in iter(stream.readline, ""):
                if not raw_line:
                    break
                self._append_log(raw_line)
        except Exception:
            pass
        finally:
            try:
                stream.close()
            except Exception:
                pass

    def _terminate_process(
        self,
        proc: subprocess.Popen | None,
        job: _WindowsJobGuard | None = None,
    ) -> None:
        if job is not None:
            job.terminate_all()
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                    proc.wait(timeout=3.0)
                except Exception:
                    pass
            except Exception:
                pass
        elif proc is not None:
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass
        if job is not None:
            job.close()

    def ensure_running(
        self,
        *,
        from_prewarm: bool = False,
        raise_on_error: bool = True,
    ) -> bool:
        """Ensure the managed ``llama-server`` is loaded and ready for requests.

        Thread-safe and deduplicated: if multiple threads call ``ensure_running``
        at once, only one process is spawned and the others wait for it.
        """
        while True:
            with self._lock:
                if self._shutdown_called or not self._settings.is_managed:
                    return True

                current_sig = self._settings.launch_signature()

                # Already running with matching configuration?
                if (
                    self._process is not None
                    and self._process.poll() is None
                    and self._state == STATE_RUNNING
                    and self._running_signature == current_sig
                ):
                    self._cancel_idle_timer_locked()
                    return True

                # Another thread is currently starting it: wait for completion.
                if self._starting:
                    waited_gen = self._start_generation
                    while self._starting and self._start_generation == waited_gen:
                        self._cond.wait(timeout=0.5)
                    if (
                        self._process is not None
                        and self._process.poll() is None
                        and self._state == STATE_RUNNING
                        and self._running_signature == current_sig
                    ):
                        self._cancel_idle_timer_locked()
                        return True
                    if self._state == STATE_ERROR and self._last_error:
                        err_msg = self._last_error
                        if raise_on_error:
                            raise RuntimeError(err_msg)
                        return False
                    if self._state == STATE_STOPPED or self._shutdown_called:
                        if raise_on_error:
                            raise RuntimeError("llama-server startup was cancelled.")
                        return False
                    continue

                # Config changed while running (and no other leases): restart cleanly.
                old_proc = None
                old_job = None
                if (
                    self._process is not None
                    and self._process.poll() is None
                    and self._running_signature != current_sig
                ):
                    old_proc = self._process
                    old_job = self._process_job
                    self._process = None
                    self._process_job = None
                    self._running_signature = None

                # Clean up dead process handle if llama-server crashed earlier.
                if self._process is not None and self._process.poll() is not None:
                    dead_job = self._process_job
                    self._process = None
                    self._process_job = None
                    self._running_signature = None
                    if dead_job is not None:
                        dead_job.close()

                # Claim startup ownership
                self._starting = True
                self._cancel_start = False
                self._start_generation += 1
                my_gen = self._start_generation
                settings_snapshot = self._settings
                self._cancel_idle_timer_locked()
                self._state = STATE_STARTING
                self._detail = "Starting llama-server & loading model..."
                self._last_error = ""

            if old_proc is not None:
                self._append_log("[historia] Configuration changed — restarting llama-server.")
                self._terminate_process(old_proc, old_job)

            self._emit_state()

            proc: subprocess.Popen | None = None
            job: _WindowsJobGuard | None = None
            try:
                cmd = settings_snapshot.build_command()
                self._append_log(f"[historia] Launching: {' '.join(cmd)}")

                popen_kwargs: dict = {
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.STDOUT,
                    "stdin": subprocess.DEVNULL,
                    "text": True,
                    "encoding": "utf-8",
                    "errors": "replace",
                    "bufsize": 1,
                }
                if os.name == "nt":
                    popen_kwargs["creationflags"] = getattr(
                        subprocess, "CREATE_NO_WINDOW", 0x08000000
                    )

                exe_dir = Path(cmd[0]).resolve().parent
                if exe_dir.is_dir():
                    popen_kwargs["cwd"] = str(exe_dir)

                job = _WindowsJobGuard()
                proc = subprocess.Popen(cmd, **popen_kwargs)
                job.assign_process(proc)

                reader = threading.Thread(
                    target=self._log_reader_loop,
                    args=(proc,),
                    daemon=True,
                    name="llama-server-logs",
                )
                reader.start()

                with self._lock:
                    self._process = proc
                    self._process_job = job
                    self._running_signature = settings_snapshot.launch_signature()

                root_url = settings_snapshot.managed_root_url
                deadline = time.monotonic() + settings_snapshot.startup_timeout_seconds
                announced_loading = False

                while True:
                    with self._lock:
                        if (
                            self._cancel_start
                            or self._shutdown_called
                            or my_gen != self._start_generation
                        ):
                            raise RuntimeError("llama-server startup was cancelled.")

                    rc = proc.poll()
                    if rc is not None:
                        tail = "\n".join(self.recent_logs()[-8:])
                        msg = f"llama-server exited early (code {rc})."
                        if tail:
                            msg = f"{msg}\n{tail}"
                        raise RuntimeError(msg)

                    health = self._check_health(root_url)
                    if health == "ready":
                        break
                    if health == "loading" and not announced_loading:
                        announced_loading = True
                        self._set_state(
                            STATE_STARTING,
                            "Loading model into VRAM...",
                        )

                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"llama-server did not become ready within "
                            f"{int(settings_snapshot.startup_timeout_seconds)}s."
                        )

                    time.sleep(self._health_poll_interval)

                with self._lock:
                    self._starting = False
                    self._state = STATE_RUNNING
                    self._detail = (
                        "Ready (Always Open)"
                        if self._settings.unload_policy == POLICY_ALWAYS_OPEN
                        else "Ready"
                    )
                    if self._active_leases == 0:
                        self._schedule_idle_unload_locked(from_prewarm=from_prewarm)
                    self._cond.notify_all()

                self._append_log("[historia] llama-server is ready.")
                self._emit_state()
                return True

            except Exception as exc:
                self._terminate_process(proc, job)
                err_msg = str(exc)
                with self._lock:
                    if self._process is proc:
                        self._process = None
                        self._process_job = None
                        self._running_signature = None
                    was_cancelled = self._cancel_start or self._shutdown_called
                    self._starting = False
                    self._cancel_start = False
                    if was_cancelled:
                        self._state = (
                            STATE_STOPPED
                            if self._settings.is_managed
                            else STATE_EXTERNAL
                        )
                        self._detail = (
                            "Sleeping (VRAM free)"
                            if self._settings.is_managed
                            else f"External ({self._settings.external_base_url})"
                        )
                    else:
                        self._state = STATE_ERROR
                        self._last_error = err_msg
                        self._detail = f"Error: {err_msg.splitlines()[0][:90]}"
                    self._cond.notify_all()

                if not was_cancelled:
                    self._append_log(f"[historia] Failed to start llama-server: {err_msg}")
                self._emit_state()

                if raise_on_error:
                    raise
                return False

    # --------------------------------------------------------
    # LEASE CONTEXT (REFERENCE-COUNTED)
    # --------------------------------------------------------

    @contextlib.contextmanager
    def lease(self, reason: str = "request") -> Iterator[None]:
        """Acquire the managed server for the duration of a request/turn.

        Ensures ``llama-server`` is running before entering the block and
        starts the idle unload timer once the last active lease exits.
        """
        with self._lock:
            if not self._settings.is_managed:
                managed_for_call = False
            else:
                managed_for_call = True
                self._active_leases += 1
                self._cancel_idle_timer_locked()

        if not managed_for_call:
            yield
            return

        try:
            self.ensure_running(from_prewarm=False, raise_on_error=True)
            yield
        finally:
            with self._lock:
                self._active_leases = max(0, self._active_leases - 1)
                if self._active_leases == 0 and self._is_running_locked():
                    self._schedule_idle_unload_locked(from_prewarm=False)
            self._emit_state()

    # --------------------------------------------------------
    # PRE-WARM / ASYNC START / UNLOAD / RESTART
    # --------------------------------------------------------

    def prewarm(self, reason: str = "") -> None:
        """Warm up ``llama-server`` asynchronously if managed + pre-warm enabled.

        Safe to call frequently from UI events (PTT press, typing, screenshot):
        if already running it merely resets the idle timer; if already starting
        it is a cheap no-op.
        """
        with self._lock:
            if (
                self._shutdown_called
                or not self._settings.is_managed
                or not self._settings.prewarm_enabled
            ):
                return
            if not self._settings.server_executable or not self._settings.model_path:
                return

            # Already running: refresh idle timer so it stays warm while user types/speaks.
            if self._is_running_locked():
                if self._active_leases == 0:
                    self._schedule_idle_unload_locked(from_prewarm=True)
                return

            # Already starting: nothing extra to do.
            if self._starting:
                return

        if reason:
            self._append_log(f"[historia] Pre-warming llama-server ({reason})...")
        thread = threading.Thread(
            target=self.ensure_running,
            kwargs={"from_prewarm": True, "raise_on_error": False},
            daemon=True,
            name="llama-server-prewarm",
        )
        thread.start()

    def start_async(self) -> None:
        """Start ``llama-server`` in a background thread (used by UI Start button)."""
        with self._lock:
            if self._shutdown_called or not self._settings.is_managed:
                return
            if self._is_running_locked() or self._starting:
                return

        thread = threading.Thread(
            target=self.ensure_running,
            kwargs={"from_prewarm": True, "raise_on_error": False},
            daemon=True,
            name="llama-server-start",
        )
        thread.start()

    def unload_now(self, *, force: bool = False) -> bool:
        """Stop ``llama-server`` immediately to free VRAM and RAM.

        Returns ``True`` if unloaded (or already stopped), ``False`` if refused
        because a request is actively using the server and ``force=False``.
        """
        with self._lock:
            if not force and self._active_leases > 0:
                return False

            self._cancel_idle_timer_locked()

            if self._starting:
                self._cancel_start = True
                self._cond.notify_all()

            proc = self._process
            job = self._process_job
            self._running_signature = None

            if proc is None:
                if job is not None:
                    self._process_job = None
                if self._settings.is_managed:
                    self._state = STATE_STOPPED
                    self._detail = "Sleeping (VRAM free)"
                else:
                    self._state = STATE_EXTERNAL
                    self._detail = f"External ({self._settings.external_base_url})"
                notify = True
            else:
                self._state = STATE_STOPPING
                self._detail = "Unloading model..."
                notify = True

        if notify:
            self._emit_state()

        if proc is not None:
            self._append_log("[historia] Stopping llama-server...")
            self._terminate_process(proc, job)
            with self._lock:
                if self._process is proc:
                    self._process = None
                    self._process_job = None
                if not self._starting:
                    if self._settings.is_managed:
                        self._state = STATE_STOPPED
                        self._detail = "Sleeping (VRAM free)"
                    else:
                        self._state = STATE_EXTERNAL
                        self._detail = f"External ({self._settings.external_base_url})"
            self._append_log("[historia] llama-server stopped (VRAM freed).")
            self._emit_state()
        elif job is not None:
            job.close()

        return True

    def restart_async(self) -> None:
        """Unload and immediately re-launch ``llama-server`` in the background."""
        def _worker() -> None:
            self.unload_now(force=True)
            self.ensure_running(from_prewarm=True, raise_on_error=False)

        thread = threading.Thread(
            target=_worker,
            daemon=True,
            name="llama-server-restart",
        )
        thread.start()

    def shutdown(self) -> None:
        """Final cleanup on application exit."""
        with self._lock:
            if self._shutdown_called:
                return
            self._shutdown_called = True
        self.unload_now(force=True)
