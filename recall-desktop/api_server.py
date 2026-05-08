#!/usr/bin/env python3
"""
Recall API Server — bridges the React frontend to the Recall engine.
Runs on localhost:18791. Zero external network traffic.
"""

from __future__ import annotations

import json
import sys
import os
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

# Add the project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from recall.core.config import RecallConfig
from recall.engine import RecallEngine

# Initialize engine once at startup
engine = RecallEngine(RecallConfig(
    index_dir=Path.home() / ".recall" / "index",
    config_dir=Path.home() / ".recall" / "config",
    logs_dir=Path.home() / ".recall" / "logs",
    chunk_size_tokens=256,
    semantic_chunking=False,
    use_reranker=False,
))


class RecallAPIHandler(BaseHTTPRequestHandler):
    """HTTP handler for Recall API endpoints."""

    def do_OPTIONS(self):
        self.send_response(200)
        self._cors_headers()
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path == "/stats":
            self._json_response(200, {
                "documents": len(engine._indexed_files),
                "chunks": engine.stats.total_chunks,
                "index_size_bytes": engine.stats.index_size_bytes,
                "embedding_model": engine.config.embedding_model,
                "watch_paths": engine.config.watch_paths,
            })
        elif parsed.path == "/governor":
            self._json_response(200, engine.governor.status)
        elif parsed.path == "/health":
            self._json_response(200, {"status": "ok", "version": "0.1.0"})
        else:
            self._json_response(404, {"error": "Not found"})

    def do_POST(self):
        parsed = urlparse(self.path)
        content_length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(content_length) if content_length else b"{}"
        data = json.loads(body)

        if parsed.path == "/search":
            query = data.get("query", "")
            strategy = "deep" if data.get("deep") else "fast"
            result = engine.search(query, strategy)

            self._json_response(200, {
                "query": result.query,
                "results": [
                    {
                        "chunk_id": r.chunk.get("chunk_id") if hasattr(r.chunk, 'get') else getattr(r.chunk, 'chunk_id', ''),
                        "file_name": r.chunk.get("file_name") if hasattr(r.chunk, 'get') else getattr(r.chunk, 'file_name', ''),
                        "file_path": r.chunk.get("file_path") if hasattr(r.chunk, 'get') else getattr(r.chunk, 'file_path', ''),
                        "page": r.chunk.get("page_number") if hasattr(r.chunk, 'get') else getattr(r.chunk, 'page_number', 1),
                        "line_start": r.chunk.get("line_start") if hasattr(r.chunk, 'get') else getattr(r.chunk, 'line_start', 0),
                        "line_end": r.chunk.get("line_end") if hasattr(r.chunk, 'get') else getattr(r.chunk, 'line_end', 0),
                        "score": r.score,
                        "text": r.text,
                        "source": r.source,
                    }
                    for r in result.results
                ],
                "total_found": result.total_found,
                "search_time_ms": result.search_time_ms,
                "strategy": result.strategy,
            })

        elif parsed.path == "/ask":
            query = data.get("query", "")
            strategy = "deep" if data.get("deep") else "fast"
            result = engine.synthesize(query, strategy)

            self._json_response(200, {
                "query": result.query,
                "answer": result.answer,
                "citations": [
                    {
                        "file_name": c.file_name,
                        "file_path": c.file_path,
                        "page": c.page_number,
                        "line_start": c.line_start,
                        "line_end": c.line_end,
                        "excerpt": c.excerpt,
                    }
                    for c in result.citations
                ],
                "search_time_ms": result.search_time_ms,
                "generation_time_ms": result.generation_time_ms,
                "model_used": result.model_used,
                "confident": result.confident,
            })

        elif parsed.path == "/index":
            path = data.get("path", "")
            if not path:
                self._json_response(400, {"error": "path required"})
                return

            indexed, skipped = engine.index_directory(path)
            engine.add_watch_path(path)
            self._json_response(200, {
                "indexed": indexed,
                "skipped": skipped,
                "total_documents": len(engine._indexed_files),
                "total_chunks": engine.stats.total_chunks,
            })

        elif parsed.path == "/watch":
            paths = data.get("paths", [])
            for p in paths:
                engine.add_watch_path(p)
            self._json_response(200, {
                "watching": engine.config.watch_paths,
            })

        else:
            self._json_response(404, {"error": "Not found"})

    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _json_response(self, status: int, data: dict):
        self.send_response(status)
        self._cors_headers()
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def log_message(self, format, *args):
        # Suppress default logging
        pass


def main():
    port = 18791
    server = HTTPServer(("127.0.0.1", port), RecallAPIHandler)
    print(f"🕶️  Recall API server running on http://127.0.0.1:{port}")
    print(f"   Index: {engine.config.index_dir}")
    print(f"   Watched paths: {engine.config.watch_paths or '(none)'}")
    print(f"   Press Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
        server.shutdown()


if __name__ == "__main__":
    main()
