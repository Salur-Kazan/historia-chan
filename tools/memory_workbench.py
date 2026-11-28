"""Standalone launcher for Historia-chan's LanceDB Memory Workbench.

Opens the exact same Memory Options panel found inside Historia-chan
(``ui/memory_workbench.py``) in its own window, without starting the LLM
client, TTS/STT, screenshot vision, Minecraft bridge, or 3D VRM viewer.

Usage:
    python -m tools.memory_workbench
    python -m tools.memory_workbench --db /path/to/memory_databases
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly via ``python tools/memory_workbench.py`` as well as
# ``python -m tools.memory_workbench``.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _check_dependencies() -> str | None:
    missing: list[str] = []
    for mod in ("PySide6", "lancedb", "numpy"):
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    if not missing:
        return None
    return (
        f"Missing required package(s): {', '.join(missing)}.\n"
        "Run with the Python environment that has Historia-chan's desktop "
        "dependencies installed (e.g. `python3.12 -m tools.memory_workbench` "
        "or install `PySide6 lancedb numpy`)."
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Open Historia-chan's LanceDB Memory Workbench without starting "
            "the full assistant."
        )
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="Optional path to a memory_databases directory.",
    )
    args = parser.parse_args(argv)

    dep_error = _check_dependencies()
    if dep_error is not None:
        print(dep_error, file=sys.stderr)
        return 1

    from PySide6.QtWidgets import QApplication

    from ui.memory_workbench import MemoryWorkbenchWindow

    app = QApplication(sys.argv)
    window = MemoryWorkbenchWindow(db_root=args.db)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
