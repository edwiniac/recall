"""Core data models for Recall — every chunk carries exact provenance."""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Rich metadata extracted from a parsed document."""
    file_path: str
    file_name: str
    file_format: str  # pdf, docx, md, txt, html, csv, json, email, code
    file_size_bytes: int
    date_modified: datetime
    date_indexed: datetime = Field(default_factory=datetime.now)
    title: Optional[str] = None
    author: Optional[str] = None
    language: Optional[str] = None
    total_pages: int = 1
    total_chunks: int = 0
    word_count: int = 0
    checksum: Optional[str] = None  # SHA256 for change detection


class ChunkMetadata(BaseModel):
    """Every chunk knows exactly where it came from."""
    chunk_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str  # file_path + checksum hash
    file_path: str
    file_name: str
    page_number: int = 1
    line_start: int = 0
    line_end: int = 0
    char_start: int = 0
    char_end: int = 0
    chunk_index: int = 0
    total_chunks: int = 0
    parent_heading: Optional[str] = None
    parent_section: Optional[str] = None
    format: str = "unknown"
    word_count: int = 0


class IndexedChunk(BaseModel):
    """A chunk ready for dual-index insertion."""
    chunk: ChunkMetadata
    text: str
    embedding: Optional[list[float]] = None


class RetrievedChunk(BaseModel):
    """A chunk returned from search, with provenance and relevance."""
    chunk: ChunkMetadata
    text: str
    score: float
    source: str  # "vector", "keyword", "hybrid"


class SearchResult(BaseModel):
    """Top-level search result, ready for LLM synthesis."""
    query: str
    results: list[RetrievedChunk]
    total_found: int
    search_time_ms: float
    strategy: str  # "fast" (no rerank) | "deep" (with reranker)


class SynthesizedAnswer(BaseModel):
    """LLM-generated answer with mandatory citations."""
    query: str
    answer: str
    citations: list[Citation]
    search_time_ms: float
    generation_time_ms: float
    model_used: str
    confident: bool  # False if LLM said "I don't know"


class Citation(BaseModel):
    """Clickable citation: points to exact file + page + line."""
    chunk_id: str
    file_path: str
    file_name: str
    page_number: int
    line_start: int
    line_end: int
    excerpt: str  # The specific text fragment cited
    relevance_score: float


class IndexStats(BaseModel):
    """Dashboard-level stats for the index."""
    total_documents: int
    total_chunks: int
    total_words: int
    index_size_bytes: int
    last_indexed: Optional[datetime] = None
    formats: dict[str, int] = {}  # pdf: 42, docx: 15, etc.
    embedding_model: str
    vector_dimensions: int
