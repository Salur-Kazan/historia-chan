"""Run the memory check on a background thread.

The chat UI must never wait for the memory model, so every completed
turn is handed to a :class:`MemoryWorker` (a QThread) which does the
memory-LLM call and the store writes, then reports back with a summary
dict (or the error message when something went wrong).
"""

from __future__ import annotations

from PySide6.QtCore import QThread, Signal

from .extractor import MemoryExtractor


class MemoryWorker(QThread):

    check_done = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        extractor: MemoryExtractor,
        user_text: str,
        reply_text: str,
    ) -> None:
        super().__init__()
        self.extractor = extractor
        self.user_text = user_text
        self.reply_text = reply_text

    def run(self) -> None:
        try:
            summary = self.extractor.check_turn(
                self.user_text,
                self.reply_text,
            )
            print(f"[memory] check done: {summary}")
            self.check_done.emit(summary)
        except Exception as exc:
            print(f"[memory] check failed: {exc}")
            self.failed.emit(str(exc))
