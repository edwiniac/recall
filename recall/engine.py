"""
Recall Engine — master coordinator tying together all subsystems.
This is the single entry point for the entire pipeline.
"""

from __future__ import annotations

import hashlib
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from recall.core.config import RecallConfig
from recall.core.models import (
    DocumentMetadata,
    SearchResult,
    SynthesizedAnswer,
    Citation,
    IndexStats,
)
from recall.parsers import FormatSniffer, parser_registry
from recall.indexer.chunker import TextChunker, SemanticChunker
from recall.indexer.embeddings import EmbeddingEngine
from recall.search.vector_store import VectorStore
from recall.search.keyword_index import KeywordIndex
from recall.search.hybrid_search import HybridSearchEngine
from recall.search.temporal import TemporalDiff
from recall.search.adversarial import AdversarialSearch
from recall.search.echo import EchoSearch
from recall.governor.resource import ResourceGovernor
from recall.governor.ghost import GhostMode


class RecallEngine:
    """
    The brain. Handles:
    - File watching → parsing → chunking → embedding → dual indexing
    - Hybrid search (vector + BM25 + RRF)
    - LLM synthesis via Ollama
    - Resource-aware background operation
    """

    def __init__(self, config: Optional[RecallConfig] = None):
        self.config = config or RecallConfig()
        self._setup_dirs()

        # Subsystems
        self.sniffer = FormatSniffer()
        self.chunker = SemanticChunker(self.config) if self.config.semantic_chunking else TextChunker(self.config)
        self.embedder = EmbeddingEngine(self.config)
        self.vectors = VectorStore(self.config)
        self.keywords = KeywordIndex(self.config)
        self.search_engine = HybridSearchEngine(
            self.config, self.embedder, self.vectors, self.keywords
        )
        self.temporal = TemporalDiff(self.config)
        self.adversarial = AdversarialSearch(
            self.config, self.embedder, self.vectors
        )
        self.echo = EchoSearch(
            self.config, self.embedder, self.vectors, self.keywords
        )
        self.governor = ResourceGovernor(self.config)

        # State
        self._indexed_files: dict[str, str] = {}  # file_path → checksum
        self._last_sync = 0.0
        self.ghost: Optional[GhostMode] = None

    def _setup_dirs(self):
        self.config.index_dir.mkdir(parents=True, exist_ok=True)
        self.config.config_dir.mkdir(parents=True, exist_ok=True)
        self.config.logs_dir.mkdir(parents=True, exist_ok=True)

    # ─── File Discovery ────────────────────────────────────────

    def discover_files(self, paths: Optional[list[str]] = None) -> list[dict]:
        """
        Walk watch directories and return file_info for all indexable files.
        Skips ignored patterns, oversized files, and already-indexed (unchanged) files.
        """
        watch_paths = paths or self.config.watch_paths
        if not watch_paths:
            return []

        files = []
        for watch_path in watch_paths:
            p = Path(watch_path).expanduser().resolve()
            if not p.exists():
                continue

            if p.is_file():
                entries = [p]
            else:
                entries = []
                for entry in p.rglob("*"):
                    if entry.is_file():
                        entries.append(entry)

            for entry in entries:
                file_str = str(entry)
                if self.sniffer.matches_ignore(file_str, self.config.ignore_patterns):
                    continue

                info = self.sniffer.sniff(file_str)
                if not self.sniffer.should_index(info, self.config.max_file_size_mb):
                    continue

                # Skip if unchanged since last index
                checksum = self._compute_checksum(file_str)
                if file_str in self._indexed_files and self._indexed_files[file_str] == checksum:
                    continue

                info["checksum"] = checksum
                files.append(info)

        return files

    def _compute_checksum(self, file_path: str) -> str:
        sha = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(8192), b""):
                    sha.update(chunk)
        except Exception:
            return ""
        return sha.hexdigest()

    # ─── Indexing Pipeline ─────────────────────────────────────

    def index_file(self, file_path: str) -> bool:
        """
        Full pipeline for a single file:
        Parse → Chunk → Embed → Dual Index (vector + keyword)
        """
        # 1. Sniff format
        file_info = self.sniffer.sniff(file_path)
        if not self.sniffer.should_index(file_info, self.config.max_file_size_mb):
            return False

        # 2. Parse
        parser, sections = parser_registry.parse(file_path, file_info)
        if parser is None or not sections:
            return False

        # 3. Build document metadata
        total_words = sum(len(s["text"].split()) for s in sections)
        checksum = file_info.get("checksum") or self._compute_checksum(file_path)
        doc_id = f"{checksum}_{file_info['file_name']}"

        # 4. Chunk with citation metadata
        chunks = self.chunker.chunk_document(
            sections,
            file_path=file_info["file_path"],
            file_name=file_info["file_name"],
            file_format=file_info["format"],
            document_id=doc_id,
        )

        if not chunks:
            return False

        # 5. Embed all chunks in batch
        texts = [c["text"] for c in chunks]
        embeddings = self.embedder.embed(texts)

        # 5b. Snapshot previous version (Temporal Diff)
        if self.config.features.get("temporal_diff", False):
            self.temporal.snapshot(doc_id, file_path, checksum, chunks, embeddings)

        # 6. Dual-index: vector + keyword
        self.vectors.insert(chunks, embeddings)
        self.keywords.insert(chunks)

        # 7. Track for change detection
        checksum = file_info.get("checksum") or self._compute_checksum(file_path)
        self._indexed_files[file_path] = checksum

        return True

    def index_directory(self, path: str) -> tuple[int, int]:
        """
        Index all indexable files in a directory.
        Returns (files_indexed, files_skipped).
        """
        files = self.discover_files([path])
        indexed = 0
        skipped = 0

        for file_info in files:
            if not self.governor.should_index():
                time.sleep(self.config.indexer_cooldown_seconds)
                if not self.governor.should_index():
                    skipped += 1
                    continue

            try:
                if self.index_file(file_info["file_path"]):
                    indexed += 1
                else:
                    skipped += 1
            except Exception:
                skipped += 1

            # Cooldown between files
            if self.governor.batch_size > 1:
                time.sleep(0.1)  # Small gap between files in same batch

        return indexed, skipped

    def background_index(self):
        """
        Continuous background indexing loop.
        Watches registered directories, indexes new/changed files.
        Respects resource governor.
        """
        while True:
            if self.governor.should_index() or self.governor.is_dream_time():
                files = self.discover_files()
                batch = files[:self.governor.batch_size]

                for file_info in batch:
                    try:
                        self.index_file(file_info["file_path"])
                    except Exception:
                        pass

                if not batch:
                    time.sleep(self.config.indexer_cooldown_seconds)
            else:
                time.sleep(self.config.indexer_cooldown_seconds * 2)

            self._last_sync = time.time()

    def add_watch_path(self, path: str):
        """Register a directory for watching."""
        resolved = str(Path(path).expanduser().resolve())
        if resolved not in self.config.watch_paths:
            self.config.watch_paths.append(resolved)

    # ─── Search ────────────────────────────────────────────────

    def search(self, query: str, strategy: str = "fast") -> SearchResult:
        """Execute a hybrid search. 'fast' or 'deep' (with reranker)."""
        return self.search_engine.search(query, strategy)

    # ─── LLM Synthesis ─────────────────────────────────────────

    def synthesize(self, query: str, strategy: str = "fast") -> SynthesizedAnswer:
        """
        Full RAG pipeline:
        Search → Retrieve → Synthesize with citations via Ollama
        """
        # 1. Search
        search_result = self.search(query, strategy)

        if not search_result.results:
            return SynthesizedAnswer(
                query=query,
                answer="I don't find this in your files.",
                citations=[],
                search_time_ms=search_result.search_time_ms,
                generation_time_ms=0.0,
                model_used=self.config.synthesis_model,
                confident=False,
            )

        # 2. Build grounded prompt with citations
        prompt = self._build_synthesis_prompt(query, search_result.results)

        # 3. Generate via Ollama
        gen_start = time.perf_counter()
        raw_answer = self._ollama_generate(prompt)
        gen_time_ms = (time.perf_counter() - gen_start) * 1000

        # 4. Parse citations from the answer
        answer_text, citations = self._extract_citations(raw_answer, search_result.results)

        # 5. Detect confidence (did the LLM refuse to answer?)
        confident = not self._is_uncertain(answer_text)

        return SynthesizedAnswer(
            query=query,
            answer=answer_text,
            citations=citations,
            search_time_ms=search_result.search_time_ms,
            generation_time_ms=round(gen_time_ms, 1),
            model_used=self.config.synthesis_model,
            confident=confident,
        )

    def _build_synthesis_prompt(self, query: str, results: list) -> str:
        """Build a citation-grounded prompt from search results."""
        chunks_text = []
        for i, r in enumerate(results, 1):
            chunk = r.chunk if hasattr(r, 'chunk') else r
            chunks_text.append(
                f"--- [File: {chunk['file_name']}, Page: {chunk['page_number']}, "
                f"Lines: {chunk['line_start']}-{chunk['line_end']}] ---\n"
                f"{r.text}"
            )

        context = "\n\n".join(chunks_text)

        return f"""System: You are Recall, a 100% offline document search assistant.
Strict rules:
1. ONLY answer using the provided document excerpts below.
2. For every claim, cite the source using [File: filename, Page: X, Lines: Y-Z].
3. If the documents don't contain the answer, say exactly: "I don't find this in your files."
4. Never fabricate, guess, or use outside knowledge.
5. If multiple sources conflict, present all perspectives with their citations.
6. Be concise. Answer the question, then cite your sources.

User query: {query}

Retrieved documents:
{context}

Answer:"""

    def _ollama_generate(self, prompt: str) -> str:
        """Call Ollama's local API. Zero network calls — localhost only."""
        import httpx

        try:
            response = httpx.post(
                f"{self.config.ollama_url}/api/generate",
                json={
                    "model": self.config.synthesis_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": self.config.synthesis_temperature,
                        "num_ctx": self.config.synthesis_ctx_length,
                        "num_predict": self.config.synthesis_max_tokens,
                    },
                },
                timeout=30.0,
            )
            response.raise_for_status()
            return response.json().get("response", "")
        except Exception as e:
            return f"[Synthesis unavailable: Ollama not running? Error: {e}]"

    def _extract_citations(self, raw_answer: str, results: list) -> tuple[str, list[Citation]]:
        """
        Parse citations from the LLM's answer.
        Matches [File: name, Page: X, Lines: Y-Z] patterns.
        """
        import re

        citations = []
        # Find citation patterns in the answer
        pattern = r'\[File:\s*([^,]+),\s*Page:\s*(\d+),\s*Lines?:\s*(\d+)-(\d+)\]'
        matches = re.findall(pattern, raw_answer)

        for match in matches:
            file_name, page, line_start, line_end = match
            # Find the corresponding result chunk
            for r in results:
                chunk = r.chunk if hasattr(r, 'chunk') else r
                if (chunk['file_name'].strip() == file_name.strip()
                    and int(chunk['page_number']) == int(page)
                    and int(chunk['line_start']) <= int(line_start)
                    and int(chunk['line_end']) >= int(line_end)):
                    citations.append(Citation(
                        chunk_id=chunk['chunk_id'],
                        file_path=chunk['file_path'],
                        file_name=chunk['file_name'],
                        page_number=int(page),
                        line_start=int(line_start),
                        line_end=int(line_end),
                        excerpt=r.text[:200] if hasattr(r, 'text') else "",
                        relevance_score=r.score if hasattr(r, 'score') else 0.0,
                    ))
                    break

        # Clean answer (could strip citation markers or keep them — keeping for transparency)
        return raw_answer, citations

    def _is_uncertain(self, answer: str) -> bool:
        """Detect if the LLM refused to answer."""
        uncertainty_markers = [
            "i don't find",
            "i do not find",
            "not found in your files",
            "no information",
            "unable to",
            "couldn't find",
            "could not find",
            "no relevant",
            "doesn't contain",
            "does not contain",
        ]
        lower = answer.lower()
        return any(marker in lower for marker in uncertainty_markers)

    # ─── Stats ─────────────────────────────────────────────────

    @property
    def stats(self) -> IndexStats:
        return IndexStats(
            total_documents=len(self._indexed_files),
            total_chunks=self.vectors.count(),
            total_words=0,  # TODO: track during indexing
            index_size_bytes=sum(
                f.stat().st_size
                for f in self.config.index_dir.rglob("*")
                if f.is_file()
            ),
            last_indexed=datetime.fromtimestamp(self._last_sync) if self._last_sync else None,
            formats={},  # TODO: track during indexing
            embedding_model=self.config.embedding_model,
            vector_dimensions=self.config.embedding_dims,
        )

    # ─── Ghost Mode ───────────────────────────────────────────

    def start_ghost(self):
        """Start Ghost Mode — auto-index active window + clipboard."""
        if self.ghost is not None and self.ghost.is_running:
            return
        self.ghost = GhostMode(self, poll_seconds=5.0)
        self.ghost.start()

    def stop_ghost(self):
        """Stop Ghost Mode."""
        if self.ghost:
            self.ghost.stop()
            self.ghost = None

    # ─── Temporal Diff ────────────────────────────────────────

    def get_file_history(self, file_path: str) -> list[dict]:
        return self.temporal.get_history(file_path)

    def get_version_at_time(self, file_path: str, timestamp: float) -> Optional[dict]:
        return self.temporal.get_version_at_time(file_path, timestamp)

    def diff_versions(self, version_a: int, version_b: int) -> dict:
        return self.temporal.diff_versions(version_a, version_b)

    # ─── Adversarial Search ───────────────────────────────────

    def find_contradictions(self, limit: int = 10) -> list[dict]:
        return self.adversarial.find_contradictions(limit)

    def search_contradictions(self, topic: str) -> list[dict]:
        return self.adversarial.search_specific(topic)

    # ─── Echo Search ──────────────────────────────────────────

    def find_echoes(self, concept: str) -> list[dict]:
        return self.echo.find_echoes(concept)

    def cross_format_bridge(self, concept: str) -> list[dict]:
        return self.echo.cross_format_bridge(concept)

    def find_related_concepts(self, concept: str) -> list[dict]:
        return self.echo.find_related_concepts(concept)
