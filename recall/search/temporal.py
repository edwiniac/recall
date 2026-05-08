"""
Temporal Diff — version-aware search across time.
Track document changes and answer "what did this say on March 15?"

Stores version history for all indexed documents.
Enables diff queries: "Show me how the contract changed between Q1 and Q2."
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from recall.core.config import RecallConfig


class TemporalDiff:
    """
    Version-history tracker for document changes.

    Each time a file is re-indexed:
    1. Snapshot the previous version (text + embedding + metadata)
    2. Store diff against the new version
    3. Enable time-travel queries
    """

    def __init__(self, config: RecallConfig):
        self.config = config
        self.db_path = config.index_dir / "temporal.db"
        self._init_db()

    def _init_db(self):
        self._con = sqlite3.connect(str(self.db_path))
        self._con.execute("PRAGMA journal_mode=WAL")
        self._con.execute("PRAGMA synchronous=NORMAL")
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS versions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL,
                file_path TEXT NOT NULL,
                checksum TEXT NOT NULL,
                word_count INTEGER,
                chunk_count INTEGER,
                indexed_at REAL NOT NULL,
                prev_checksum TEXT
            )
        """)
        self._con.execute("""
            CREATE TABLE IF NOT EXISTS version_chunks (
                version_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL,
                embedding BLOB,
                FOREIGN KEY (version_id) REFERENCES versions(id)
            )
        """)
        self._con.execute("CREATE INDEX IF NOT EXISTS idx_versions_doc ON versions(document_id, indexed_at)")
        self._con.execute("CREATE INDEX IF NOT EXISTS idx_versions_path ON versions(file_path)")
        self._con.commit()

    def snapshot(
        self,
        document_id: str,
        file_path: str,
        checksum: str,
        chunks: list[dict],
        embeddings: Optional[list[list[float]]] = None,
    ) -> int:
        """
        Save a version snapshot before re-indexing.
        Returns the new version ID.
        """
        # Get previous version
        prev = self._con.execute(
            "SELECT checksum, id FROM versions WHERE document_id = ? ORDER BY indexed_at DESC LIMIT 1",
            (document_id,),
        ).fetchone()

        prev_checksum = prev[0] if prev else None

        # Skip if unchanged
        if prev_checksum == checksum:
            return -1

        # Insert version
        cursor = self._con.execute(
            """INSERT INTO versions (document_id, file_path, checksum, word_count, chunk_count, indexed_at, prev_checksum)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                document_id,
                file_path,
                checksum,
                sum(len(c["text"].split()) for c in chunks),
                len(chunks),
                time.time(),
                prev_checksum,
            ),
        )
        version_id = cursor.lastrowid

        # Store chunk snapshots
        for i, chunk in enumerate(chunks):
            emb_bytes = None
            if embeddings and i < len(embeddings):
                import struct
                emb_bytes = struct.pack(f"{len(embeddings[i])}f", *embeddings[i])

            self._con.execute(
                "INSERT INTO version_chunks (version_id, chunk_index, text, embedding) VALUES (?, ?, ?, ?)",
                (version_id, i, chunk["text"], emb_bytes),
            )

        self._con.commit()
        return version_id

    def get_history(self, file_path: str, limit: int = 10) -> list[dict]:
        """Get version history for a file."""
        rows = self._con.execute(
            """SELECT v.id, v.checksum, v.word_count, v.chunk_count,
                      datetime(v.indexed_at, 'unixepoch') as indexed_at,
                      v.prev_checksum
               FROM versions v
               WHERE v.file_path = ?
               ORDER BY v.indexed_at DESC
               LIMIT ?""",
            (file_path, limit),
        ).fetchall()

        return [
            {
                "version_id": row[0],
                "checksum": row[1],
                "word_count": row[2],
                "chunk_count": row[3],
                "indexed_at": row[4],
                "prev_checksum": row[5],
                "is_latest": i == 0,
            }
            for i, row in enumerate(rows)
        ]

    def get_version_at_time(self, file_path: str, timestamp: float) -> Optional[dict]:
        """Get the version of a file as it existed at a specific timestamp."""
        row = self._con.execute(
            """SELECT v.id, v.checksum, v.word_count, v.chunk_count,
                      datetime(v.indexed_at, 'unixepoch') as indexed_at
               FROM versions v
               WHERE v.file_path = ? AND v.indexed_at <= ?
               ORDER BY v.indexed_at DESC
               LIMIT 1""",
            (file_path, timestamp),
        ).fetchone()

        if not row:
            return None

        # Get chunks for this version
        chunks = self._con.execute(
            "SELECT chunk_index, text FROM version_chunks WHERE version_id = ? ORDER BY chunk_index",
            (row[0],),
        ).fetchall()

        return {
            "version_id": row[0],
            "checksum": row[1],
            "word_count": row[2],
            "chunk_count": row[3],
            "indexed_at": row[4],
            "chunks": [{"index": c[0], "text": c[1]} for c in chunks],
        }

    def diff_versions(self, version_id_a: int, version_id_b: int) -> dict:
        """Compare two versions and return added/removed/changed sections."""
        chunks_a = {
            c[0]: c[1]
            for c in self._con.execute(
                "SELECT chunk_index, text FROM version_chunks WHERE version_id = ?",
                (version_id_a,),
            ).fetchall()
        }
        chunks_b = {
            c[0]: c[1]
            for c in self._con.execute(
                "SELECT chunk_index, text FROM version_chunks WHERE version_id = ?",
                (version_id_b,),
            ).fetchall()
        }

        added = [i for i in chunks_b if i not in chunks_a]
        removed = [i for i in chunks_a if i not in chunks_b]
        changed = [
            i for i in chunks_a
            if i in chunks_b and chunks_a[i] != chunks_b[i]
        ]

        return {
            "added_chunks": added,
            "removed_chunks": removed,
            "changed_chunks": changed,
            "total_chunks_a": len(chunks_a),
            "total_chunks_b": len(chunks_b),
        }

    def search_across_time(
        self, query: str, file_path: str, timestamp: float
    ) -> Optional[str]:
        """Search within a historical version of a file."""
        version = self.get_version_at_time(file_path, timestamp)
        if not version:
            return None

        # Simple keyword search across historical chunks
        query_lower = query.lower()
        matching_chunks = [
            chunk for chunk in version["chunks"]
            if query_lower in chunk["text"].lower()
        ]

        if not matching_chunks:
            return None

        return "\n\n".join(
            f"[Version from {version['indexed_at']}, Chunk {c['index']}]\n{c['text']}"
            for c in matching_chunks[:5]
        )

    def stats(self) -> dict:
        row = self._con.execute(
            "SELECT COUNT(*), COUNT(DISTINCT file_path), COUNT(DISTINCT document_id) FROM versions"
        ).fetchone()
        return {
            "total_versions": row[0],
            "files_tracked": row[1],
            "documents_tracked": row[2],
            "db_path": str(self.db_path),
        }
