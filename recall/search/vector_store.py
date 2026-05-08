"""
LanceDB vector store — embedded, columnar, zero-config.
Stores chunks + embeddings in a local LanceDB database.
"""

from __future__ import annotations

import time
from typing import Optional, TYPE_CHECKING

import lancedb
import pyarrow as pa

if TYPE_CHECKING:
    from recall.core.config import RecallConfig


class VectorStore:
    """Vector search via LanceDB — runs entirely in-process."""

    def __init__(self, config: RecallConfig):
        self.config = config
        self.uri = config.lance_uri
        self._db: Optional[lancedb.DBConnection] = None
        self._table = None
        self._schema = pa.schema([
            pa.field("chunk_id", pa.string()),
            pa.field("document_id", pa.string()),
            pa.field("file_path", pa.string()),
            pa.field("file_name", pa.string()),
            pa.field("page_number", pa.int32()),
            pa.field("line_start", pa.int32()),
            pa.field("line_end", pa.int32()),
            pa.field("chunk_index", pa.int32()),
            pa.field("total_chunks", pa.int32()),
            pa.field("parent_heading", pa.string()),
            pa.field("format", pa.string()),
            pa.field("word_count", pa.int32()),
            pa.field("text", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), list_size=config.embedding_dims)),
        ])

    @property
    def db(self) -> lancedb.DBConnection:
        if self._db is None:
            self._db = lancedb.connect(self.uri)
        return self._db

    def get_table(self) -> Optional[lancedb.table.Table]:
        """Get or create the chunks table."""
        if self._table is None:
            try:
                self._table = self.db.open_table("chunks")
            except Exception:
                self._table = self.db.create_table("chunks", schema=self._schema)
        return self._table

    def insert(self, chunks: list[dict], embeddings: list[list[float]]) -> int:
        """Insert chunk + embedding pairs. Returns count inserted."""
        if not chunks or not embeddings:
            return 0

        table = self.get_table()
        rows = []
        for chunk, vector in zip(chunks, embeddings):
            rows.append({
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "file_path": chunk["file_path"],
                "file_name": chunk["file_name"],
                "page_number": chunk["page_number"],
                "line_start": chunk["line_start"],
                "line_end": chunk["line_end"],
                "chunk_index": chunk["chunk_index"],
                "total_chunks": chunk["total_chunks"],
                "parent_heading": chunk.get("parent_heading"),
                "format": chunk["format"],
                "word_count": chunk["word_count"],
                "text": chunk["text"],
                "vector": vector,
            })

        table.add(rows)
        return len(rows)

    def search(self, query_vector: list[float], top_k: int = 30) -> list[dict]:
        """Vector similarity search. Returns list of result dicts."""
        table = self.get_table()
        if table is None:
            return []

        start = time.perf_counter()
        results = (
            table.search(query_vector)
            .metric("cosine")
            .limit(top_k)
            .to_list()
        )
        elapsed_ms = (time.perf_counter() - start) * 1000

        output = []
        for r in results:
            output.append({
                "chunk_id": r["chunk_id"],
                "document_id": r["document_id"],
                "file_path": r["file_path"],
                "file_name": r["file_name"],
                "page_number": r["page_number"],
                "line_start": r["line_start"],
                "line_end": r["line_end"],
                "chunk_index": r["chunk_index"],
                "total_chunks": r["total_chunks"],
                "parent_heading": r.get("parent_heading"),
                "format": r["format"],
                "word_count": r["word_count"],
                "text": r["text"],
                "score": r.get("_distance", 0.0),
                "source": "vector",
            })

        return output

    def delete_document(self, document_id: str) -> bool:
        """Remove all chunks for a document."""
        table = self.get_table()
        if table is None:
            return False
        table.delete(f"document_id = '{document_id}'")
        return True

    def count(self) -> int:
        """Total chunks in the vector store."""
        table = self.get_table()
        if table is None:
            return 0
        return table.count_rows()

    def stats(self) -> dict:
        return {
            "uri": self.uri,
            "total_chunks": self.count(),
        }
