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

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import lancedb
import numpy as np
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
    from app_paths import memory_dir
    return memory_dir() / "memory_databases"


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

    def refresh(self) -> None:
        """Drop cached table/database handles so subsequent reads see
        changes written by another process (e.g. the standalone Memory
        Workbench running alongside Historia)."""
        self._connections.clear()
        self._tables.clear()

    @staticmethod
    def _escape_sql_literal(value: str) -> str:
        return value.replace("'", "''")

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
        safe_id = self._escape_sql_literal(memory_id)
        for category in MEMORY_CATEGORIES:
            table = self._table(category)
            for row in self._rows(table):
                if row["id"] == memory_id:
                    table.delete(f"id = '{safe_id}'")
                    return True
        return False

    def update(
        self,
        memory_id: str,
        content: str,
        *,
        new_category: str | None = None,
    ) -> Memory | None:
        """Replace the content (and optionally category) of an existing
        memory, re-computing its vector.

        Returns the updated Memory, or None when the id was not found.
        """
        content = content.strip()
        if not content:
            return None
        if new_category is not None:
            self._validate(new_category)
        safe_id = self._escape_sql_literal(memory_id)
        for category in MEMORY_CATEGORIES:
            table = self._table(category)
            for row in self._rows(table):
                if row["id"] != memory_id:
                    continue
                target_category = new_category or category
                table.delete(f"id = '{safe_id}'")
                memory = Memory(
                    id=memory_id,
                    content=content,
                    category=target_category,
                    created_at=str(row.get("created_at") or _now()),
                    updated_at=_now(),
                )
                self._table(target_category).add([self._row(memory)])
                return memory
        return None

    def clear_category(self, category: str) -> int:
        """Delete every memory in a single category. Returns count removed."""
        self._validate(category)
        table = self._table(category)
        count = int(table.count_rows())
        if count > 0:
            table.delete("id IS NOT NULL")
        return count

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

    def list_by_category(self, category: str) -> list[Memory]:
        """Every stored memory in a single category, oldest first."""
        self._validate(category)
        memories = [
            self._to_memory(row)
            for row in self._rows(self._table(category))
        ]
        memories.sort(key=lambda m: m.created_at)
        return memories

    def count_by_category(self) -> dict[str, int]:
        """Row count per category without loading vectors."""
        counts: dict[str, int] = {}
        for category in MEMORY_CATEGORIES:
            try:
                counts[category] = int(self._table(category).count_rows())
            except Exception:
                counts[category] = 0
        return counts

    def list_all(self) -> list[Memory]:
        """Every stored memory, oldest first."""
        all_memories: list[Memory] = []
        for category in MEMORY_CATEGORIES:
            for row in self._rows(self._table(category)):
                all_memories.append(self._to_memory(row))
        all_memories.sort(key=lambda m: m.created_at)
        return all_memories

    # ========================================================
    # VECTOR SEARCH & ANALYSIS
    # ========================================================

    def search_with_scores(
        self,
        query: str,
        category: str | None = None,
        k: int = 3,
        total: int = 8,
    ) -> list[tuple[Memory, float, float]]:
        """Search one category (or all categories when ``category`` is None)
        and return ``(memory, l2_distance, cosine_similarity)`` tuples
        ordered from closest to farthest."""
        if not query or not query.strip():
            return []
        categories = (
            (category,) if category is not None else MEMORY_CATEGORIES
        )
        if category is not None:
            self._validate(category)

        query_vec = embed_text(query)
        query_arr = np.asarray(query_vec, dtype=np.float32)
        scored: list[tuple[float, float, Memory]] = []

        for cat in categories:
            table = self._table(cat)
            try:
                count = int(table.count_rows())
                if count <= 0:
                    continue
                results = table.search(query_vec).limit(k).to_list()
            except Exception as exc:  # pragma: no cover - defensive
                print(f"Memory search in {cat} failed: {exc}")
                continue
            for row in results:
                distance = float(row.get("_distance", 0.0))
                raw_vec = row.get("vector")
                if raw_vec is not None:
                    row_arr = np.asarray(raw_vec, dtype=np.float32)
                    cosine = float(np.dot(query_arr, row_arr))
                else:
                    cosine = max(-1.0, min(1.0, 1.0 - distance / 2.0))
                scored.append((distance, cosine, self._to_memory(row)))

        scored.sort(key=lambda item: item[0])
        cap = k if category is not None else total
        return [(mem, dist, cos) for dist, cos, mem in scored[:cap]]

    def find_duplicates(
        self,
        threshold: float = 0.65,
    ) -> list[tuple[Memory, Memory, float]]:
        """Return pairs of memories whose cosine similarity is at least
        ``threshold``, sorted from most similar to least similar."""
        entries: list[tuple[Memory, np.ndarray]] = []
        for category in MEMORY_CATEGORIES:
            for row in self._rows(self._table(category)):
                vec = row.get("vector")
                if vec is None:
                    vec = embed_text(str(row.get("content", "")))
                entries.append(
                    (
                        self._to_memory(row),
                        np.asarray(vec, dtype=np.float32),
                    )
                )

        if len(entries) < 2:
            return []

        matrix = np.stack([vec for _, vec in entries], axis=0)
        sims = matrix @ matrix.T
        pairs: list[tuple[Memory, Memory, float]] = []
        n = len(entries)
        for i in range(n):
            for j in range(i + 1, n):
                score = float(sims[i, j])
                if score >= threshold:
                    pairs.append((entries[i][0], entries[j][0], score))

        pairs.sort(key=lambda item: item[2], reverse=True)
        return pairs

    # ========================================================
    # IMPORT / EXPORT
    # ========================================================

    def export_json(self, path: str | Path) -> int:
        """Write every memory to a JSON backup file. Returns count written."""
        memories = self.list_all()
        payload = {
            "format": "historia-memory-export-v1",
            "exported_at": _now(),
            "count": len(memories),
            "memories": [
                {
                    "id": m.id,
                    "category": m.category,
                    "content": m.content,
                    "created_at": m.created_at,
                    "updated_at": m.updated_at,
                }
                for m in memories
            ],
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return len(memories)

    def import_json(
        self,
        path: str | Path,
        *,
        mode: str = "merge",
    ) -> dict[str, int]:
        """Load memories from a JSON backup file.

        ``mode="merge"`` keeps existing memories and skips duplicates (same id
        or identical category + lowercased content).
        ``mode="replace"`` clears all categories before restoring.
        """
        if mode not in ("merge", "replace"):
            raise ValueError("mode must be 'merge' or 'replace'.")

        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        items = raw.get("memories", raw) if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            raise ValueError("Backup file does not contain a memories list.")

        if mode == "replace":
            for category in MEMORY_CATEGORIES:
                self.clear_category(category)

        existing = self.list_all()
        existing_ids = {m.id for m in existing}
        existing_keys = {
            (m.category, m.content.strip().lower()) for m in existing
        }

        added = 0
        skipped = 0
        invalid = 0
        by_category: dict[str, list[dict]] = {c: [] for c in MEMORY_CATEGORIES}

        for entry in items:
            if not isinstance(entry, dict):
                invalid += 1
                continue
            category = str(entry.get("category", "")).strip()
            content = str(entry.get("content", "")).strip()
            if category not in MEMORY_CATEGORIES or not content:
                invalid += 1
                continue
            mem_id = str(entry.get("id") or uuid.uuid4().hex).strip()
            dedupe_key = (category, content.lower())
            if mem_id in existing_ids or dedupe_key in existing_keys:
                skipped += 1
                continue

            now = _now()
            memory = Memory(
                id=mem_id,
                content=content,
                category=category,
                created_at=str(entry.get("created_at") or now),
                updated_at=str(entry.get("updated_at") or now),
            )
            by_category[category].append(self._row(memory))
            existing_ids.add(mem_id)
            existing_keys.add(dedupe_key)
            added += 1

        for category, rows in by_category.items():
            if rows:
                self._table(category).add(rows)

        return {"added": added, "skipped": skipped, "invalid": invalid}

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
