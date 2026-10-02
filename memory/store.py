"""LanceDB-backed long-term memory store.

Every memory category has its own LanceDB database directory inside
``memory/memory_databases/``:

    memory/memory_databases/USER_FACT/
    memory/memory_databases/USER_PREFERENCE/
    memory/memory_databases/PROJECT/
    ...

Each directory holds a single LanceDB table named ``memories`` with the
columns ``id``, ``content``, ``category``, ``created_at``, ``updated_at``
and the 512-dim ``vector``. Keeping one database per category means a
lookup only ever touches the databases it needs.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import lancedb
import pyarrow as pa

from .embeddings import EMBEDDING_DIM, embed_text

#: The durable memory categories. Every category is stored in its own
#: LanceDB database directory (see the module docstring).
MEMORY_CATEGORIES: tuple[str, ...] = (
    "USER_FACT",
    "USER_PREFERENCE",
    "PROJECT",
    "RELATIONSHIP",
    "IMPORTANT_EVENT",
    "GOAL",
    "NOSTALGIA",
)

#: Short descriptions, used in the memory-LLM prompt.
CATEGORY_DESCRIPTIONS: dict[str, str] = {
    "USER_FACT": "durable facts about the user (name, age, job, city, ...)",
    "USER_PREFERENCE": "stable likes, dislikes and preferences",
    "PROJECT": "ongoing projects or continuing work the user is doing",
    "RELATIONSHIP": "durable interaction / relationship context between the user and Historia",
    "IMPORTANT_EVENT": "significant events that happened or were mentioned",
    "GOAL": "active goals the user is pursuing",
    "NOSTALGIA": "meaningful past experiences worth remembering",
}

#: Name of the single table inside every category database.
TABLE_NAME = "memories"


def default_database_root() -> Path:
    """The folder that holds one LanceDB directory per category."""
    return Path(__file__).resolve().parent / "memory_databases"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _schema() -> pa.Schema:
    return pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("content", pa.string()),
            pa.field("category", pa.string()),
            pa.field("created_at", pa.string()),
            pa.field("updated_at", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), EMBEDDING_DIM)),
        ]
    )


@dataclass(slots=True)
class Memory:
    """One durable memory row (without its vector)."""

    id: str
    content: str
    category: str
    created_at: str
    updated_at: str


class MemoryStore:
    """Add / update / remove / search durable memories, per category."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = (
            Path(root) if root is not None else default_database_root()
        )
        self.root.mkdir(parents=True, exist_ok=True)
        self._connections: dict[str, "lancedb.DBConnection"] = {}
        self._tables: dict[str, object] = {}

    # ========================================================
    # CONNECTION / TABLE (lazy, one per category)
    # ========================================================

    def _connection(self, category: str) -> "lancedb.DBConnection":
        self._validate(category)
        if category not in self._connections:
            self._connections[category] = lancedb.connect(
                str(self.root / category)
            )
        return self._connections[category]

    def _table(self, category: str) -> object:
        if category not in self._tables:
            db = self._connection(category)
            if TABLE_NAME in db.table_names():
                table = db.open_table(TABLE_NAME)
            else:
                table = db.create_table(TABLE_NAME, schema=_schema())
            self._tables[category] = table
        return self._tables[category]

    @staticmethod
    def _validate(category: str) -> None:
        if category not in MEMORY_CATEGORIES:
            raise ValueError(
                f"Unknown memory category {category!r}. "
                f"Expected one of: {', '.join(MEMORY_CATEGORIES)}."
            )

    @staticmethod
    def _rows(table: object) -> list[dict]:
        """Every row of a table as plain dicts.

        Recent lancedb releases dropped ``LanceTable.to_list()``, so go
        through the arrow table instead (search results still have
        their own ``to_list()`` and are unaffected)."""
        return table.to_arrow().to_pylist()

    # ========================================================
    # ROW HELPERS
    # ========================================================

    @staticmethod
    def _row(memory: Memory) -> dict:
        return {
            "id": memory.id,
            "content": memory.content,
            "category": memory.category,
            "created_at": memory.created_at,
            "updated_at": memory.updated_at,
            "vector": embed_text(memory.content),
        }

    @staticmethod
    def _to_memory(row: dict) -> Memory:
        return Memory(
            id=str(row["id"]),
            content=str(row["content"]),
            category=str(row.get("category", "")),
            created_at=str(row.get("created_at", "")),
            updated_at=str(row.get("updated_at", "")),
        )

    # ========================================================
    # WRITE
    # ========================================================

    def add(self, category: str, content: str) -> Memory:
        """Store a new memory. Returns the created Memory."""
        content = content.strip()
        if not content:
            raise ValueError("Memory content must not be empty.")
        now = _now()
        memory = Memory(
            id=uuid.uuid4().hex,
            content=content,
            category=category,
            created_at=now,
            updated_at=now,
        )
        self._table(category).add([self._row(memory)])
        return memory

    def remove(self, memory_id: str) -> bool:
        """Delete a memory by id, no matter which category holds it."""
        for category in MEMORY_CATEGORIES:
            table = self._table(category)
            for row in self._rows(table):
                if row["id"] == memory_id:
                    table.delete(f"id = '{memory_id}'")
                    return True
        return False

    def update(self, memory_id: str, content: str) -> Memory | None:
        """Replace the content (and vector) of an existing memory.

        Returns the updated Memory, or None when the id was not found.
        """
        content = content.strip()
        if not content:
            return None
        for category in MEMORY_CATEGORIES:
            table = self._table(category)
            for row in self._rows(table):
                if row["id"] != memory_id:
                    continue
                table.delete(f"id = '{memory_id}'")
                memory = Memory(
                    id=memory_id,
                    content=content,
                    category=category,
                    created_at=str(row.get("created_at") or _now()),
                    updated_at=_now(),
                )
                table.add([self._row(memory)])
                return memory
        return None

    # ========================================================
    # READ
    # ========================================================

    def find(self, memory_id: str) -> dict | None:
        """Return the raw stored row with this id, or None."""
        for category in MEMORY_CATEGORIES:
            for row in self._rows(self._table(category)):
                if row["id"] == memory_id:
                    return row
        return None

    def list_all(self) -> list[Memory]:
        """Every stored memory, oldest first."""
        all_memories: list[Memory] = []
        for category in MEMORY_CATEGORIES:
            for row in self._rows(self._table(category)):
                all_memories.append(self._to_memory(row))
        all_memories.sort(key=lambda m: m.created_at)
        return all_memories

    # ========================================================
    # VECTOR SEARCH
    # ========================================================

    def search(
        self,
        query: str,
        category: str,
        k: int = 3,
    ) -> list[Memory]:
        """The k most similar memories of one category.

        Search is read-only and must never break the chat, so any
        failure (empty table, missing index, ...) just yields no hits.
        """
        if not query or not query.strip():
            return []
        self._validate(category)
        table = self._table(category)
        try:
            count = int(table.count_rows())
            if count <= 0:
                return []
            results = table.search(
                embed_text(query)
            ).limit(k).to_list()
        except Exception as exc:  # pragma: no cover - defensive
            print(f"Memory search in {category} failed: {exc}")
            return []
        return [self._to_memory(row) for row in results]

    def search_all(
        self,
        query: str,
        k: int = 3,
        total: int = 8,
    ) -> list[Memory]:
        """Search every category and return the best overall hits,
        most similar first (capped at ``total``)."""
        if not query or not query.strip():
            return []
        scored: list[tuple[float, Memory]] = []
        for category in MEMORY_CATEGORIES:
            table = self._table(category)
            try:
                count = int(table.count_rows())
                if count <= 0:
                    continue
                results = table.search(
                    embed_text(query)
                ).limit(k).to_list()
            except Exception as exc:  # pragma: no cover - defensive
                print(f"Memory search in {category} failed: {exc}")
                continue
            for row in results:
                # L2 distance on normalised vectors: lower = closer.
                distance = float(row.get("_distance", 0.0))
                scored.append((distance, self._to_memory(row)))
        scored.sort(key=lambda pair: pair[0])
        return [memory for _, memory in scored[:total]]
