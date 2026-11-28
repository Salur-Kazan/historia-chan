"""Historia-chan long-term memory.

LanceDB-backed vector store (one database directory per memory
category inside ``memory/memory_databases/``) plus the lightweight
memory-LLM extraction that runs after every completed chat turn.
"""

from .embeddings import EMBEDDING_DIM, embed_text
from .store import (
    CATEGORY_DESCRIPTIONS,
    MEMORY_CATEGORIES,
    Memory,
    MemoryStore,
    default_database_root,
)

__all__ = [
    "EMBEDDING_DIM",
    "embed_text",
    "Memory",
    "MemoryStore",
    "MemoryExtractor",
    "MemoryWorker",
    "MEMORY_CATEGORIES",
    "CATEGORY_DESCRIPTIONS",
    "default_database_root",
]


def __getattr__(name: str):
    """Lazily expose LLM/Qt-dependent helpers so ``memory.store`` works
    standalone without pulling in ``requests`` or ``llm.client``."""
    if name == "MemoryExtractor":
        from .extractor import MemoryExtractor

        return MemoryExtractor
    if name == "MemoryWorker":
        from .worker import MemoryWorker

        return MemoryWorker
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
