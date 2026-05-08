"""
Embedding engine — local model inference via FastEmbed + ONNX.
Zero network calls. Models auto-downloaded on first use.
"""

from __future__ import annotations

import time
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from recall.core.config import RecallConfig


class EmbeddingEngine:
    """Generate embeddings locally using FastEmbed (ONNX backend)."""

    def __init__(self, config: RecallConfig):
        self.model_name = config.embedding_model
        self.dims = config.embedding_dims
        self.batch_size = config.embedding_batch_size
        self.config = config
        self._model = None
        self._total_embeddings = 0
        self._total_time = 0.0

    @property
    def model(self):
        if self._model is None:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self.config.config_dir / "models"),
            )
        return self._model

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts. Returns list of float vectors."""
        if not texts:
            return []

        start = time.perf_counter()
        embeddings = list(self.model.embed(texts, batch_size=self.batch_size))
        elapsed = time.perf_counter() - start

        self._total_embeddings += len(embeddings)
        self._total_time += elapsed

        return [emb.tolist() for emb in embeddings]

    def embed_single(self, text: str) -> list[float]:
        """Embed a single text. Returns a float vector."""
        return self.embed([text])[0]

    @property
    def stats(self) -> dict:
        """Runtime stats for the embedding engine."""
        avg_ms = (self._total_time / self._total_embeddings * 1000) if self._total_embeddings else 0
        return {
            "model": self.model_name,
            "dimensions": self.dims,
            "total_embeddings": self._total_embeddings,
            "total_time_seconds": round(self._total_time, 2),
            "avg_time_ms": round(avg_ms, 2),
        }
