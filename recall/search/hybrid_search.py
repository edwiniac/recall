"""
Hybrid search engine — combines vector similarity + BM25 keyword
using Reciprocal Rank Fusion. Sub-300ms target retrieval.
"""

from __future__ import annotations

import time
from typing import Optional, TYPE_CHECKING

from recall.core.models import SearchResult, RetrievedChunk

if TYPE_CHECKING:
    from recall.core.config import RecallConfig
    from recall.indexer.embeddings import EmbeddingEngine
    from recall.search.vector_store import VectorStore
    from recall.search.keyword_index import KeywordIndex


class HybridSearchEngine:
    """
    Multi-strategy search with RRF fusion.

    Pipeline:
      1. Parallel: Vector search + BM25 keyword search
      2. RRF merge of both result sets
      3. Optional: Cross-encoder reranker (quality mode)
      4. Return ranked, provenance-tracked results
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
        self.rrf_k = config.rrf_k
        self.use_reranker = config.use_reranker
        self._reranker = None

    def search(self, query: str, strategy: str = "fast") -> SearchResult:
        """
        Execute hybrid search.

        Args:
            query: Natural language search query
            strategy: "fast" (no reranker) or "deep" (with cross-encoder rerank)
        """
        total_start = time.perf_counter()

        # 1. Embed the query
        query_vector = self.embedder.embed_single(query)

        # 2. Parallel search (in production these'd be async)
        vector_results = self.vectors.search(query_vector, top_k=self.config.vector_top_k)
        keyword_results = self.keywords.search(query, top_k=self.config.keyword_top_k)

        # 3. Reciprocal Rank Fusion
        merged = self._reciprocal_rank_fusion(vector_results, keyword_results)

        # 4. Optional reranking
        if strategy == "deep" and self.use_reranker and len(merged) > 1:
            merged = self._rerank(query, merged)

        # 5. Build result objects
        top_k = self.config.hybrid_top_k
        results = []
        for r in merged[:top_k]:
            results.append(RetrievedChunk(
                chunk={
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
                    "parent_section": r.get("parent_heading"),
                    "format": r["format"],
                    "word_count": r["word_count"],
                },
                text=r["text"],
                score=r["rrf_score"],
                source=r["source"],
            ))

        total_time_ms = (time.perf_counter() - total_start) * 1000

        return SearchResult(
            query=query,
            results=results,
            total_found=len(merged),
            search_time_ms=round(total_time_ms, 1),
            strategy=strategy,
        )

    def _reciprocal_rank_fusion(
        self,
        vector_results: list[dict],
        keyword_results: list[dict],
    ) -> list[dict]:
        """
        Merge vector and keyword results using Reciprocal Rank Fusion.

        score(doc) = Σ 1 / (rank_i(doc) + k)

        where k defaults to 60. Higher k = less weight on rank position.
        """
        seen: dict[str, dict] = {}
        k = self.rrf_k

        # Vector results (rank starts at 1)
        for rank, result in enumerate(vector_results, start=1):
            cid = result["chunk_id"]
            score = result.get("score", 0.0)
            if cid not in seen:
                result["rrf_score"] = 1.0 / (rank + k)
                result["vector_score"] = score
                result["keyword_score"] = 0.0
                result["source"] = "vector"
                seen[cid] = result
            else:
                seen[cid]["rrf_score"] += 1.0 / (rank + k)
                seen[cid]["vector_score"] = score

        # Keyword results
        for rank, result in enumerate(keyword_results, start=1):
            cid = result["chunk_id"]
            score = result.get("score", 0.0)
            if cid not in seen:
                result["rrf_score"] = 1.0 / (rank + k)
                result["vector_score"] = 0.0
                result["keyword_score"] = score
                result["source"] = "keyword"
                seen[cid] = result
            else:
                seen[cid]["rrf_score"] += 1.0 / (rank + k)
                seen[cid]["keyword_score"] = score
                seen[cid]["source"] = "hybrid"

        # Sort by RRF score descending
        return sorted(seen.values(), key=lambda x: -x["rrf_score"])

    def _rerank(self, query: str, results: list[dict]) -> list[dict]:
        """Cross-encoder reranking for quality mode."""
        if self._reranker is None:
            try:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder(self.config.reranker_model)
            except ImportError:
                return results

        if len(results) <= 1:
            return results

        pairs = [(query, r["text"]) for r in results]
        scores = self._reranker.predict(pairs)

        for r, score in zip(results, scores):
            r["rrf_score"] = float(score)  # Replace RRF score with rerank score

        return sorted(results, key=lambda x: -x["rrf_score"])

    def fast_lookup(self, file_path: str, page: int, line: int) -> Optional[dict]:
        """Exact citation lookup: retrieve a specific chunk by file+page+line."""
        search_results = self.search(f"file:{file_path} page:{page}", strategy="fast")
        for r in search_results.results:
            if (r.chunk["file_path"] == file_path
                and r.chunk["page_number"] == page
                and r.chunk["line_start"] <= line <= r.chunk["line_end"]):
                return {
                    "chunk": r.chunk,
                    "text": r.text,
                    "score": r.score,
                }
        return None
