"""Convenience root launcher for Historia-chan's Memory Workbench.

Opens the same Memory Options workbench available inside Historia-chan
(Options -> Memory Options) as a standalone window, without starting
Historia's LLM, TTS/STT, vision, Minecraft, or 3D viewer subsystems.

Usage:
    python memory_workbench.py
    python memory_workbench.py --db /path/to/memory_databases
"""

from __future__ import annotations

from tools.memory_workbench import main


if __name__ == "__main__":
    raise SystemExit(main())
