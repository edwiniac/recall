"""
Tantivy BM25 keyword index — Rust-speed full-text search.
Persistent, segmented, mmap'd for speed.
Falls back to SQLite FTS5 when Tantivy is unavailable.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from typing import Optional, TYPE_CHECKING

try:
    import tantivy

    TANTIVY_AVAILABLE = True
except ImportError:
    TANTIVY_AVAILABLE = False

if TYPE_CHECKING:
    from recall.core.config import RecallConfig


class KeywordIndex:
    """BM25 keyword search via Tantivy (Rust) with SQLite FTS5 fallback."""

    def __init__(self, config: RecallConfig):
        self.config = config
        self.index_path = Path(config.tantivy_index_path)
        self.index_path.mkdir(parents=True, exist_ok=True)
        self._schema = None
        self._index = None
        self._writer = None
        self._searcher = None
        self._initialized = False
        self._sqlite_con: Optional[sqlite3.Connection] = None
        self._using_tantivy = TANTIVY_AVAILABLE

    @property
    def _engine_label(self) -> str:
        return "tantivy" if self._using_tantivy else "sqlite-fts5"

    def _init(self):
        """Lazy initialization."""
        if self._initialized:
            return

        if TANTIVY_AVAILABLE:
            self._init_tantivy()
        else:
            self._init_sqlite()

        self._initialized = True

    # ── Tantivy backend ───────────────────────────────────────

    def _init_tantivy(self):
        schema_builder = tantivy.SchemaBuilder()
        schema_builder.add_text_field("chunk_id", stored=True, tokenizer_name="raw")
        schema_builder.add_text_field("document_id", stored=True, tokenizer_name="raw")
        schema_builder.add_text_field("file_path", stored=True, tokenizer_name="raw")
        schema_builder.add_text_field("file_name", stored=True)
        schema_builder.add_integer_field("page_number", stored=True)
        schema_builder.add_integer_field("line_start", stored=True)
        schema_builder.add_integer_field("line_end", stored=True)
        schema_builder.add_integer_field("chunk_index", stored=True)
        schema_builder.add_integer_field("total_chunks", stored=True)
        schema_builder.add_text_field("parent_heading", stored=True)
        schema_builder.add_text_field("format", stored=True)
        schema_builder.add_integer_field("word_count", stored=True)
        schema_builder.add_text_field("text", stored=True, tokenizer_name="en_stem")
        self._schema = schema_builder.build()

        if (self.index_path / "meta.json").exists():
            self._index = tantivy.Index(self._schema, path=str(self.index_path))
        else:
            self._index = tantivy.Index(self._schema, path=str(self.index_path), reuse=False)

        self._writer = self._index.writer()
        self._searcher = self._index.searcher()

    # ── SQLite FTS5 fallback ─────────────────────────────────

    def _init_sqlite(self):
        db_path = self.index_path / "keyword.db"
        self._sqlite_con = sqlite3.connect(str(db_path))
        self._sqlite_con.execute("PRAGMA journal_mode=WAL")
        self._sqlite_con.execute("PRAGMA synchronous=NORMAL")
        self._sqlite_con.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5(
                chunk_id, document_id, file_path, file_name,
                page_number, line_start, line_end,
                chunk_index, total_chunks, parent_heading,
                format, word_count, text,
                content='', contentless_delete=1
            )
        """)
        # Shadow table for metadata not in FTS
        self._sqlite_con.execute("""
            CREATE TABLE IF NOT EXISTS chunk_data (
                chunk_id TEXT PRIMARY KEY,
                document_id TEXT,
                file_path TEXT,
                file_name TEXT,
                page_number INTEGER,
                line_start INTEGER,
                line_end INTEGER,
                chunk_index INTEGER,
                total_chunks INTEGER,
                parent_heading TEXT,
                format TEXT,
                word_count INTEGER,
                text TEXT
            )
        """)
        self._sqlite_con.commit()
        self._using_tantivy = False

    # ── Properties (Tantivy-only) ────────────────────────────

    @property
    def writer(self):
        self._init()
        return self._writer

    @property
    def searcher(self):
        self._init()
        if self._using_tantivy:
            self._searcher = self._index.searcher()
        return self._searcher

    @property
    def index(self):
        self._init()
        return self._index

    # ── Insert ───────────────────────────────────────────────

    def insert(self, chunks: list[dict]) -> int:
        self._init()
        if self._using_tantivy:
            return self._insert_tantivy(chunks)
        return self._insert_sqlite(chunks)

    def _insert_tantivy(self, chunks: list[dict]) -> int:
        count = 0
        for chunk in chunks:
            doc = tantivy.Document()
            doc.add_text("chunk_id", chunk["chunk_id"])
            doc.add_text("document_id", chunk["document_id"])
            doc.add_text("file_path", chunk["file_path"])
            doc.add_text("file_name", chunk["file_name"])
            doc.add_integer("page_number", chunk["page_number"])
            doc.add_integer("line_start", chunk["line_start"])
            doc.add_integer("line_end", chunk["line_end"])
            doc.add_integer("chunk_index", chunk["chunk_index"])
            doc.add_integer("total_chunks", chunk["total_chunks"])
            doc.add_text("parent_heading", chunk.get("parent_heading") or "")
            doc.add_text("format", chunk["format"])
            doc.add_integer("word_count", chunk["word_count"])
            doc.add_text("text", chunk["text"])
            self.writer.add_document(doc)
            count += 1
        self.writer.commit()
        return count

    def _insert_sqlite(self, chunks: list[dict]) -> int:
        count = 0
        for chunk in chunks:
            try:
                self._sqlite_con.execute(
                    "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        chunk["chunk_id"], chunk["document_id"],
                        chunk["file_path"], chunk["file_name"],
                        chunk["page_number"], chunk["line_start"], chunk["line_end"],
                        chunk["chunk_index"], chunk["total_chunks"],
                        chunk.get("parent_heading") or "", chunk["format"],
                        chunk["word_count"], chunk["text"],
                    ),
                )
                self._sqlite_con.execute(
                    "INSERT OR REPLACE INTO chunk_data VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        chunk["chunk_id"], chunk["document_id"],
                        chunk["file_path"], chunk["file_name"],
                        chunk["page_number"], chunk["line_start"], chunk["line_end"],
                        chunk["chunk_index"], chunk["total_chunks"],
                        chunk.get("parent_heading") or "", chunk["format"],
                        chunk["word_count"], chunk["text"],
                    ),
                )
                count += 1
            except Exception:
                continue
        self._sqlite_con.commit()
        return count

    # ── Search ───────────────────────────────────────────────

    def search(self, query: str, top_k: int = 30) -> list[dict]:
        self._init()
        if self._using_tantivy:
            return self._search_tantivy(query, top_k)
        return self._search_sqlite(query, top_k)

    def _search_tantivy(self, query: str, top_k: int) -> list[dict]:
        searcher = self.index.searcher()
        # Sanitize query for Tantivy: remove special chars that break the parser
        cleaned = query.replace("?", " ").replace("'", " ").replace('"', ' ')
        cleaned = cleaned.replace("!", " ").replace("(", " ").replace(")", " ")
        cleaned = cleaned.replace(":", " ").replace(";", " ").replace("/", " ")
        cleaned = ' '.join(cleaned.split())  # collapse whitespace
        
        try:
            parsed_query = self.index.parse_query(cleaned, ["text"])
        except ValueError:
            parsed_query = self.index.parse_query_lenient(cleaned, ["text"])
        if parsed_query is None:
            return []

        start = time.perf_counter()
        results = searcher.search(parsed_query, top_k)

        output = []
        for _, doc_addr in results.hits:
            doc = searcher.doc(doc_addr)
            score = results.get_score(doc_addr) if hasattr(results, "get_score") else 0.0
            output.append(self._row_to_dict(doc, score, "keyword"))
        return output

    def _search_sqlite(self, query: str, top_k: int) -> list[dict]:
        # Sanitize FTS5 query
        safe_query = query.replace('"', "").replace("'", "")
        try:
            rows = self._sqlite_con.execute(
                """SELECT chunk_id, document_id, file_path, file_name,
                   page_number, line_start, line_end, chunk_index, total_chunks,
                   parent_heading, format, word_count, text, rank
                   FROM chunks WHERE text MATCH ? ORDER BY rank LIMIT ?""",
                (safe_query, top_k),
            ).fetchall()
        except sqlite3.OperationalError:
            # Query syntax error in FTS5 — try LIKE fallback
            like_query = f"%{safe_query}%"
            rows = self._sqlite_con.execute(
                """SELECT chunk_id, document_id, file_path, file_name,
                   page_number, line_start, line_end, chunk_index, total_chunks,
                   parent_heading, format, word_count, text, 1.0 as rank
                   FROM chunk_data WHERE text LIKE ? LIMIT ?""",
                (like_query, top_k),
            ).fetchall()

        output = []
        for row in rows:
            output.append({
                "chunk_id": row[0], "document_id": row[1],
                "file_path": row[2], "file_name": row[3],
                "page_number": row[4], "line_start": row[5], "line_end": row[6],
                "chunk_index": row[7], "total_chunks": row[8],
                "parent_heading": row[9], "format": row[10],
                "word_count": row[11], "text": row[12],
                "score": float(row[13]) if row[13] else 0.0,
                "source": "keyword",
            })
        return output

    def _row_to_dict(self, doc, score: float, source: str) -> dict:
        return {
            "chunk_id": doc.get_first("chunk_id"),
            "document_id": doc.get_first("document_id"),
            "file_path": doc.get_first("file_path"),
            "file_name": doc.get_first("file_name"),
            "page_number": int(doc.get_first("page_number") or 1),
            "line_start": int(doc.get_first("line_start") or 0),
            "line_end": int(doc.get_first("line_end") or 0),
            "chunk_index": int(doc.get_first("chunk_index") or 0),
            "total_chunks": int(doc.get_first("total_chunks") or 0),
            "parent_heading": doc.get_first("parent_heading"),
            "format": doc.get_first("format"),
            "word_count": int(doc.get_first("word_count") or 0),
            "text": doc.get_first("text"),
            "score": score,
            "source": source,
        }

    # ── Delete ───────────────────────────────────────────────

    def delete_document(self, document_id: str) -> bool:
        self._init()
        if self._using_tantivy:
            self.writer.delete_documents("document_id", document_id)
            self.writer.commit()
        else:
            self._sqlite_con.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            self._sqlite_con.execute("DELETE FROM chunk_data WHERE document_id = ?", (document_id,))
            self._sqlite_con.commit()
        return True

    # ── Count ────────────────────────────────────────────────

    def count(self) -> int:
        self._init()
        if self._using_tantivy:
            return self.index.searcher().num_docs
        row = self._sqlite_con.execute("SELECT COUNT(*) FROM chunk_data").fetchone()
        return row[0] if row else 0
