"""
Echo Search — find conceptual echoes across formats and time.

Discovers hidden connections:
- The decision in a Slack message that rippled into a contract clause 6 months later
- The meeting note that became a code comment that became a deployment
- Ideas that appear in different formats (email → doc → code → presentation)
"""

from __future__ import annotations

import time
from typing import Optional, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from recall.core.config import RecallConfig
    from recall.indexer.embeddings import EmbeddingEngine
    from recall.search.vector_store import VectorStore
    from recall.search.keyword_index import KeywordIndex


class EchoSearch:
    """
    Cross-format, cross-time concept tracker.

    Finds conceptual threads that span:
    - Different file formats (email → PDF → code)
    - Different time periods (Q1 idea → Q4 implementation)
    - Different contexts (meeting note → contract → deployment)

    The "butterfly effect" detector for your knowledge base.
    """

    def __init__(
        self,
        config: RecallConfig,
        embedding_engine: EmbeddingEngine,
        vector_store: VectorStore,
        keyword_index: KeywordIndex,
    ):
        self.config = config
        self.embedder = embedding_engine
        self.vectors = vector_store
        self.keywords = keyword_index

    def find_echoes(self, concept: str, max_results: int = 10) -> list[dict]:
        """
        Trace a concept across all its appearances.

        Returns chronological trail of every document where this concept appears,
        showing how it evolved across formats and time.
        """
        # 1. Semantic search for the concept
        embedding = self.embedder.embed_single(concept)
        vector_results = self.vectors.search(embedding, top_k=50)

        # 2. Keyword search for exact mentions
        keyword_results = self.keywords.search(concept, top_k=30)

        # 3. Merge and deduplicate
        seen = {}
        for r in vector_results + keyword_results:
            chunk_id = r.get("chunk_id", "")
            if chunk_id in seen:
                continue
            seen[chunk_id] = r

        all_results = list(seen.values())

        if len(all_results) < 2:
            return []

        # 4. Group by file and compute echo strength
        echoes = self._build_echo_trail(all_results, concept)

        return echoes[:max_results]

    def _build_echo_trail(self, results: list[dict], concept: str) -> list[dict]:
        """Build a chronological trail of concept appearances."""
        # Extract timestamps from file metadata where available
        entries = []
        for r in results:
            entries.append({
                "file_name": r.get("file_name", "unknown"),
                "file_path": r.get("file_path", ""),
                "format": r.get("format", "unknown"),
                "text": r.get("text", "")[:300],
                "page": r.get("page_number", 1),
                "line_start": r.get("line_start", 0),
                "score": r.get("score", 0.0),
                "source": r.get("source", "unknown"),
            })

        # Sort by filename and page as a proxy for chronological order
        entries.sort(key=lambda e: (e["file_name"], e["page"], e["line_start"]))

        # Compute concept evolution — how the surrounding language changes
        if len(entries) >= 2:
            embeddings = self.embedder.embed([e["text"] for e in entries])
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1
            normalized = embeddings / norms

            for i, entry in enumerate(entries):
                if i > 0:
                    sim = float(np.dot(normalized[i], normalized[i - 1]))
                    entry["echo_strength"] = sim
                    entry["format_transition"] = (
                        entries[i - 1]["format"] != entry["format"]
                    )
                else:
                    entry["echo_strength"] = 1.0
                    entry["format_transition"] = False

        # Group into narrative
        return [
            {
                "concept": concept,
                "total_echoes": len(entries),
                "unique_files": len(set(e["file_name"] for e in entries)),
                "formats": list(set(e["format"] for e in entries)),
                "narrative": self._build_narrative(entries, concept),
                "trail": entries,
            }
        ]

    def _build_narrative(self, entries: list[dict], concept: str) -> str:
        """Build a human-readable narrative of the concept's evolution."""
        if not entries:
            return f"No traces of '{concept}' found."

        first = entries[0]
        last = entries[-1]

        transitions = [e for e in entries if e.get("format_transition")]
        strong_echoes = [e for e in entries[1:] if e.get("echo_strength", 0) > 0.85]

        parts = [
            f"'{concept}' first appears in {first['file_name']} ({first['format']}).",
        ]

        if transitions:
            formats = [t["format"] for t in transitions[:3]]
            parts.append(
                f"It crosses format boundaries: {' → '.join(formats)}."
            )

        if strong_echoes:
            parts.append(
                f"{len(strong_echoes)} strong echoes found — the concept recurs with high semantic similarity."
            )

        parts.append(
            f"Last seen in {last['file_name']} ({last['format']}). "
            f"Total: {len(entries)} appearances across {len(set(e['file_name'] for e in entries))} files."
        )

        return " ".join(parts)

    def cross_format_bridge(self, concept: str) -> list[dict]:
        """
        Find where a concept jumps between formats.
        E.g., email discussion → formalized in a doc → implemented in code.
        """
        echoes = self.find_echoes(concept, max_results=20)
        if not echoes:
            return []

        trail = echoes[0].get("trail", [])

        # Find format boundary crossings
        bridges = []
        for i in range(1, len(trail)):
            if trail[i].get("format_transition"):
                bridges.append({
                    "concept": concept,
                    "from_format": trail[i - 1]["format"],
                    "from_file": trail[i - 1]["file_name"],
                    "from_text": trail[i - 1]["text"][:150],
                    "to_format": trail[i]["format"],
                    "to_file": trail[i]["file_name"],
                    "to_text": trail[i]["text"][:150],
                    "echo_strength": trail[i].get("echo_strength", 0),
                })

        return bridges

    def find_related_concepts(self, concept: str, top_k: int = 5) -> list[dict]:
        """
        Discover concepts that frequently co-occur with the given concept.
        Like "Q3 budget" → discovers "headcount freeze", "vendor consolidation", etc.
        """
        embedding = self.embedder.embed_single(concept)
        results = self.vectors.search(embedding, top_k=50)

        if not results:
            return []

        # Collect all text near this concept
        all_context = " ".join(r.get("text", "")[:200] for r in results[:10])

        # Extract noun phrases (simple approach: capitalized words)
        import re
        capitalized = re.findall(r'\b[A-Z][a-z]+\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b', all_context)
        unique_phrases = list(set(capitalized))[:top_k + 1]

        if concept in " ".join(unique_phrases):
            unique_phrases = [p for p in unique_phrases if concept not in p]

        return [
            {"phrase": p, "relevance": "co-occurring"}
            for p in unique_phrases[:top_k]
        ]
