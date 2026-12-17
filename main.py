"""Historia-chan entry point.

Runs the desktop UI (ui/chat_window.py) on the PC and the Android UI
(ui/android_chat_window.py) on the PySide6 Android runtime. The imports
are deliberate inside the branches: the desktop UI pulls in desktop-only
dependencies (sounddevice, pynput, lancedb, QtWebEngine, ...) that are
not part of the Android deployment, and vice versa.
"""

import os
import sys
from pathlib import Path


def _use_bundled_http_dependencies() -> None:
    """Make the chat's HTTP client importable on the phone.

    ``llm/client.py`` talks to llama.cpp with ``requests``, which is not part
    of the Python bundled into the APK. The pure-Python packages it needs
    (requests, urllib3, idna, certifi, charset_normalizer) are vendored under
    ``vendor/`` by the Android build, so they are added to the path only
    when the interpreter cannot import requests on its own. On the PC the installed
    copies are used and nothing here changes.
    """
    try:
        import requests  # noqa: F401
        return
    except ImportError:
        pass

    vendor_dir = Path(__file__).resolve().parent / "vendor"
    if vendor_dir.is_dir():
        sys.path.insert(0, str(vendor_dir))


def _is_android() -> bool:
    """True when running on the PySide6 Android runtime.

    The Android build of CPython may report ``sys.platform`` as
    ``"linux"``, so the checks are layered: the platform string, the
    Qt platform plugin, the Android runtime environment variables and
    ``platform.system()``. On a desktop machine all of them are false.

    ``HISTORIA_PLATFORM=android`` forces the Android UI (useful to
    preview it on the PC).
    """

    forced = os.environ.get("HISTORIA_PLATFORM", "").strip().lower()
    if forced == "android":
        return True
    if forced == "pc":
        return False

    if "android" in sys.platform.lower():
        return True

    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "android":
        return True

    # Set by the Android runtime (zygote) for every app process.
    if os.environ.get("ANDROID_ROOT") or os.environ.get("ANDROID_DATA"):
        return True

    try:
        import platform

        if platform.system() == "Android":
            return True
    except Exception:
        pass

    return False


def _require_desktop_dependencies() -> None:
    """Say which interpreter to use, instead of a deep ModuleNotFoundError.

    The desktop dependencies are installed for **Python 3.12**
    (``~/.local/lib/python3.12/site-packages``, as ``requirements.txt``
    states). Launching the app with another interpreter - ``/usr/bin/python``
    is 3.14 on this machine - fails inside ``memory/embeddings.py``, which
    hides the actual cause: the wrong Python was started.
    """
    if _is_android() or bool(getattr(sys, "frozen", False)):
        # Android and PyInstaller standalone bundles carry their own deps.
        return

    try:
        import numpy  # noqa: F401

        return
    except ImportError:
        pass

    version = f"{sys.version_info[0]}.{sys.version_info[1]}"

    # The version the dependencies were installed for, from requirements.txt.
    for other in ("3.12", "3.11", "3.13"):
        if other == version:
            continue
        site = Path.home() / ".local" / "lib" / f"python{other}" / "site-packages"
        if site.is_dir():
            raise SystemExit(
                "Historia's dependencies are not installed for this interpreter.\n"
                f"  running: {sys.executable} (Python {version})\n"
                f"  found them under: Python {other} ({site})\n"
                f"  start it with: python{other} main.py\n"
                "  (a virtualenv deliberately ignores ~/.local: run the plain"
                " interpreter, or install requirements.txt inside the venv)"
            )

    raise SystemExit(
        "Historia's dependencies are not installed for this interpreter.\n"
        f"  running: {sys.executable} (Python {version})\n"
        "  install them with: pip install -r requirements.txt"
    )


def run_app() -> None:
    if bool(getattr(sys, "frozen", False)):
        import multiprocessing
        multiprocessing.freeze_support()

    _use_bundled_http_dependencies()
    _require_desktop_dependencies()

    if _is_android():
        from ui.android_chat_window import run_app as platform_run_app
    else:
        from ui.chat_window import run_app as platform_run_app

    platform_run_app()


if __name__ == "__main__":
    if bool(getattr(sys, "frozen", False)):
        try:
            run_app()
        except BaseException as exc:
            if not isinstance(exc, (SystemExit, KeyboardInterrupt)):
                try:
                    import traceback
                    from app_paths import data_dir
                    log_dir = data_dir()
                    log_dir.mkdir(parents=True, exist_ok=True)
                    (log_dir / "crash.log").write_text(
                        traceback.format_exc(), encoding="utf-8"
                    )
                except Exception:
                    pass
            raise
    else:
        run_app()
