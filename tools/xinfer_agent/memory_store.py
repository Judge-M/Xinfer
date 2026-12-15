"""Host-owned Tier 1 lightweight working memory (MEMORY.md + SQLite FTS5)."""

from __future__ import annotations

import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_SCRATCHPAD_CAP_BYTES = 4096

DEFAULT_MEMORY_MD = """# Xinfer Working Memory

- Keep concise user preferences, project conventions, and active task notes here (<= 4 KB).
- Use `save_memory` for detailed facts, decisions, and session takeaways searchable via BM25.
"""

_TOKEN_RE = re.compile(r"[0-9A-Za-z_\-\.]+")


def default_memory_dir() -> Path:
    """Resolve the persistent host-owned Tier 1 memory directory."""
    override = os.environ.get("XINFER_MEMORY_DIR", "").strip()
    if override:
        return Path(override)
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        return Path(local_app) / "Xinfer" / "memory"
    return Path.home() / ".local" / "share" / "Xinfer" / "memory"


def _sanitize_fts_query(raw: str) -> str:
    tokens = _TOKEN_RE.findall(raw or "")
    if not tokens:
        return ""
    # Prefix matching on safe quoted tokens avoids FTS5 syntax errors on symbols.
    return " ".join(f'"{tok}"*' for tok in tokens[:16])


@dataclass
class ScratchpadUpdateResult:
    path: str
    bytes_used: int
    cap_bytes: int
    truncated: bool


class WorkingMemoryStore:
    """Persistent SQLite FTS5 + MEMORY.md store kept on the Windows host."""

    def __init__(
        self,
        memory_dir: Path | str | None = None,
        scratchpad_cap_bytes: int = DEFAULT_SCRATCHPAD_CAP_BYTES,
    ) -> None:
        self.memory_dir = Path(memory_dir) if memory_dir else default_memory_dir()
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.scratchpad_path = self.memory_dir / "MEMORY.md"
        self.db_path = self.memory_dir / "working_memory.db"
        self.scratchpad_cap_bytes = max(512, min(int(scratchpad_cap_bytes), 16384))
        self._lock = threading.Lock()
        self._ensure_initialized()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _ensure_initialized(self) -> None:
        with self._lock:
            if not self.scratchpad_path.exists():
                self.scratchpad_path.write_text(DEFAULT_MEMORY_MD, encoding="utf-8")
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS memories (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        category TEXT NOT NULL DEFAULT 'general',
                        tags TEXT NOT NULL DEFAULT '',
                        content TEXT NOT NULL,
                        source_thread_id TEXT NOT NULL DEFAULT '',
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL
                    );

                    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                        category,
                        tags,
                        content,
                        content='memories',
                        content_rowid='id',
                        tokenize='porter unicode61'
                    );

                    CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
                        INSERT INTO memories_fts(rowid, category, tags, content)
                        VALUES (new.id, new.category, new.tags, new.content);
                    END;

                    CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
                        INSERT INTO memories_fts(memories_fts, rowid, category, tags, content)
                        VALUES ('delete', old.id, old.category, old.tags, old.content);
                    END;

                    CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE ON memories BEGIN
                        INSERT INTO memories_fts(memories_fts, rowid, category, tags, content)
                        VALUES ('delete', old.id, old.category, old.tags, old.content);
                        INSERT INTO memories_fts(rowid, category, tags, content)
                        VALUES (new.id, new.category, new.tags, new.content);
                    END;
                    """
                )

    def read_scratchpad(self) -> str:
        """Read MEMORY.md capped cleanly for system prompt injection."""
        with self._lock:
            if not self.scratchpad_path.exists():
                return ""
            raw = self.scratchpad_path.read_text(encoding="utf-8", errors="replace")
            encoded = raw.encode("utf-8")
            if len(encoded) <= self.scratchpad_cap_bytes:
                return raw
            return encoded[: self.scratchpad_cap_bytes].decode("utf-8", errors="ignore")

    def update_scratchpad(self, content: str, mode: str = "replace") -> ScratchpadUpdateResult:
        """Update MEMORY.md (mode='replace' or 'append'), enforcing byte cap."""
        normalized_mode = (mode or "replace").strip().lower()
        if normalized_mode not in {"replace", "append"}:
            raise ValueError("mode must be 'replace' or 'append'")

        with self._lock:
            if normalized_mode == "append" and self.scratchpad_path.exists():
                existing = self.scratchpad_path.read_text(encoding="utf-8", errors="replace").rstrip()
                addition = (content or "").strip()
                candidate = f"{existing}\n{addition}\n" if existing and addition else (existing or addition)
            else:
                candidate = content or ""

            encoded = candidate.encode("utf-8")
            truncated = False
            if len(encoded) > self.scratchpad_cap_bytes:
                truncated = True
                limit = max(0, self.scratchpad_cap_bytes - 1)
                candidate = encoded[:limit].decode("utf-8", errors="ignore").rstrip()
                if candidate and not candidate.endswith("\n"):
                    candidate += "\n"
                elif not candidate and self.scratchpad_cap_bytes > 0:
                    candidate = "\n"

            self.scratchpad_path.write_text(candidate, encoding="utf-8")
            final_bytes = len(candidate.encode("utf-8"))

        return ScratchpadUpdateResult(
            path=str(self.scratchpad_path),
            bytes_used=final_bytes,
            cap_bytes=self.scratchpad_cap_bytes,
            truncated=truncated,
        )

    def save_memory(
        self,
        content: str,
        category: str = "general",
        tags: list[str] | str | None = None,
        source_thread_id: str = "",
    ) -> dict[str, Any]:
        """Insert a fact/decision into SQLite FTS5 working memory."""
        text = (content or "").strip()
        if not text:
            raise ValueError("content must be non-empty")
        cat = (category or "general").strip() or "general"
        if isinstance(tags, list):
            tags_str = ", ".join(str(t).strip() for t in tags if str(t).strip())
        else:
            tags_str = (tags or "").strip()

        now = time.time()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO memories (category, tags, content, source_thread_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (cat, tags_str, text, source_thread_id or "", now, now),
            )
            row_id = int(cur.lastrowid)

        return {
            "id": row_id,
            "category": cat,
            "tags": tags_str,
            "content": text,
            "created_at": now,
        }

    def recall_memory(
        self,
        query: str,
        limit: int = 8,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        """BM25 keyword recall over saved memories using SQLite FTS5."""
        capped_limit = max(1, min(int(limit), 50))
        fts_query = _sanitize_fts_query(query)
        cat_filter = (category or "").strip()

        with self._lock, self._connect() as conn:
            rows: list[sqlite3.Row] = []
            if fts_query:
                sql = """
                    SELECT m.id, m.category, m.tags, m.content, m.source_thread_id,
                           m.created_at, bm25(memories_fts) AS rank
                    FROM memories_fts
                    JOIN memories m ON memories_fts.rowid = m.id
                    WHERE memories_fts MATCH ?
                """
                params: list[Any] = [fts_query]
                if cat_filter:
                    sql += " AND m.category = ?"
                    params.append(cat_filter)
                sql += " ORDER BY rank ASC, m.updated_at DESC LIMIT ?"
                params.append(capped_limit)
                rows = conn.execute(sql, params).fetchall()
            else:
                sql = """
                    SELECT id, category, tags, content, source_thread_id, created_at, 0.0 AS rank
                    FROM memories
                """
                params = []
                if cat_filter:
                    sql += " WHERE category = ?"
                    params.append(cat_filter)
                sql += " ORDER BY updated_at DESC LIMIT ?"
                params.append(capped_limit)
                rows = conn.execute(sql, params).fetchall()

        return [
            {
                "id": int(r["id"]),
                "category": str(r["category"]),
                "tags": str(r["tags"]),
                "content": str(r["content"]),
                "source_thread_id": str(r["source_thread_id"]),
                "created_at": float(r["created_at"]),
                "score": float(-r["rank"]) if r["rank"] else 0.0,
            }
            for r in rows
        ]

    def list_recent(self, limit: int = 25) -> list[dict[str, Any]]:
        capped = max(1, min(int(limit), 200))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, category, tags, content, source_thread_id, created_at, updated_at
                FROM memories
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (capped,),
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_memory(self, memory_id: int) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM memories WHERE id = ?", (int(memory_id),))
            return cur.rowcount > 0

    def clear_memories(self) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM memories")
            return int(cur.rowcount)

    def stats(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
            cats = [
                {"category": str(r[0]), "count": int(r[1])}
                for r in conn.execute(
                    "SELECT category, COUNT(*) FROM memories GROUP BY category ORDER BY COUNT(*) DESC"
                ).fetchall()
            ]
        scratchpad_bytes = (
            self.scratchpad_path.stat().st_size if self.scratchpad_path.exists() else 0
        )
        db_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "memory_dir": str(self.memory_dir),
            "scratchpad_path": str(self.scratchpad_path),
            "scratchpad_bytes": scratchpad_bytes,
            "scratchpad_cap_bytes": self.scratchpad_cap_bytes,
            "db_path": str(self.db_path),
            "db_bytes": db_bytes,
            "total_facts": total,
            "categories": cats,
        }
