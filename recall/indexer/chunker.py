"""
Chunking engine — split parsed documents into retrievable chunks
with exact citation metadata (file + page + line).
"""

from __future__ import annotations

from typing import Optional, TYPE_CHECKING
import re
import uuid

if TYPE_CHECKING:
    from recall.core.config import RecallConfig


class TextChunker:
    """Primary chunker: recursive character split with overlap + citation tracking."""

    def __init__(self, config: RecallConfig):
        self.chunk_size = config.chunk_size_tokens
        self.chunk_overlap = config.chunk_overlap_tokens
        self.semantic_mode = config.semantic_chunking
        self.semantic_threshold = config.semantic_similarity_threshold
        # Approximate: 1 token ≈ 4 characters
        self.chunk_chars = self.chunk_size * 4
        self.overlap_chars = self.chunk_overlap * 4
        self.separators = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]

    def chunk_document(
        self,
        sections: list[dict],
        file_path: str,
        file_name: str,
        file_format: str,
        document_id: str,
    ) -> list[dict]:
        """
        Split parsed sections into chunks with full citation metadata.

        Returns list of {chunk_metadata, text} dicts.
        """
        all_chunks = []

        for section in sections:
            section_text = section.get("text", "")
            if not section_text.strip():
                continue

            chunks = self._recursive_split(section_text)

            for i, chunk_text in enumerate(chunks):
                # Calculate line offsets within the section
                section_start_line = section.get("line_start", 1)
                char_offset = section.get("char_start", 0)

                chunk_lines = chunk_text.split("\n")
                line_start = section_start_line
                line_end = section_start_line + len(chunk_lines) - 1

                chunk_id = str(uuid.uuid4())

                all_chunks.append({
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "file_path": file_path,
                    "file_name": file_name,
                    "page_number": section.get("page_number", 1),
                    "line_start": line_start,
                    "line_end": line_end,
                    "char_start": char_offset,
                    "char_end": char_offset + len(chunk_text),
                    "chunk_index": i,
                    "total_chunks": 0,  # Filled after
                    "parent_heading": section.get("section"),
                    "parent_section": section.get("section"),
                    "format": file_format,
                    "word_count": len(chunk_text.split()),
                    "text": chunk_text,
                })

                section_start_line = line_end + 1

        # Fill total_chunks
        total = len(all_chunks)
        for chunk in all_chunks:
            chunk["total_chunks"] = total

        return all_chunks

    def _recursive_split(self, text: str) -> list[str]:
        """Recursive character splitting with overlap."""
        if len(text) <= self.chunk_chars:
            return [text] if text.strip() else []

        chunks = []
        for separator in self.separators:
            if separator in text:
                parts = self._split_on_separator(text, separator)
                if all(len(p) <= self.chunk_chars for p in parts):
                    return [p for p in parts if p.strip()]
                # Recurse on oversized parts
                for part in parts:
                    if len(part) > self.chunk_chars:
                        chunks.extend(self._recursive_split(part))
                    elif part.strip():
                        chunks.append(part)
                return chunks

        # No separator worked — hard split
        return self._hard_split(text)

    def _split_on_separator(self, text: str, separator: str) -> list[str]:
        """Split text on separator, preserving overlap between chunks."""
        if separator == "":
            return [text]

        parts = text.split(separator)
        merged = []
        current = ""

        for part in parts:
            candidate = current + (separator if current else "") + part
            if len(candidate) <= self.chunk_chars:
                current = candidate
            else:
                if current.strip():
                    merged.append(current)
                # If the part alone is big, it'll be recursed
                current = part

        if current.strip():
            merged.append(current)

        # Add overlap
        if self.overlap_chars and len(merged) > 1:
            overlapped = [merged[0]]
            for i in range(1, len(merged)):
                overlap_text = merged[i - 1][-self.overlap_chars:]
                if overlap_text:
                    # Prepend overlap context to this chunk
                    overlapped.append(overlap_text + "\n\n" + merged[i])
                else:
                    overlapped.append(merged[i])
            return overlapped

        return merged

    def _hard_split(self, text: str) -> list[str]:
        """Force-split into chunk-sized pieces."""
        chunks = []
        for i in range(0, len(text), self.chunk_chars):
            chunk = text[i:i + self.chunk_chars].strip()
            if chunk:
                chunks.append(chunk)
        return chunks


class SemanticChunker(TextChunker):
    """
    Quality-mode chunker: uses embedding similarity to detect
    topic boundaries between sentences.

    Falls back to recursive split if embeddings unavailable.
    """

    def __init__(self, config: RecallConfig):
        super().__init__(config)
        self.semantic_mode = True

    def _recursive_split(self, text: str) -> list[str]:
        """Override: use semantic splitting when embeddings available."""
        try:
            return self._semantic_split(text)
        except Exception:
            return super()._recursive_split(text)

    def _semantic_split(self, text: str) -> list[str]:
        """Split at semantic breakpoints (sentence embedding similarity drops)."""
        from fastembed import TextEmbedding
        import numpy as np

        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if len(sentences) < 3:
            return super()._recursive_split(text)

        # Embed sentences
        model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        embeddings = list(model.embed(sentences))

        # Find breakpoints
        breakpoints = [0]
        from numpy import dot
        from numpy.linalg import norm

        for i in range(1, len(sentences)):
            sim = dot(embeddings[i - 1], embeddings[i]) / (
                norm(embeddings[i - 1]) * norm(embeddings[i])
            )
            if sim < self.semantic_threshold:
                breakpoints.append(i)

        breakpoints.append(len(sentences))

        # Build chunks from breakpoint ranges
        chunks = []
        current = ""
        for start, end in zip(breakpoints[:-1], breakpoints[1:]):
            segment = " ".join(sentences[start:end])
            if len(current) + len(segment) <= self.chunk_chars:
                current += (" " if current else "") + segment
            else:
                if current.strip():
                    chunks.append(current)
                current = segment

        if current.strip():
            chunks.append(current)

        # If semantic split produced too few or too many chunks, fall back
        if len(chunks) < 1 or all(len(c) > self.chunk_chars * 2 for c in chunks):
            return super()._recursive_split(text)

        return chunks
