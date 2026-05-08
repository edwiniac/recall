# 🕶️ Recall

**Privacy-absolute, completely offline semantic search engine for your personal file archive.**

Recall transforms your laptop into an instantly queryable, AI-powered brain — without ever touching the cloud. Not a single byte leaves your machine.

---

## Core Pillars

| Pillar | What It Means |
|--------|--------------|
| **Zero-Trust Privacy** | 100% local processing. No telemetry, no network calls — ever. |
| **Conversational Retrieval** | Ask plain-English questions across years of documents. |
| **Provable Truth** | Every answer backed by exact citations: file + page + line. |
| **Lightning Fast** | Sub-300ms hybrid search (vector + BM25 + RRF). |
| **Hardware-Respectful** | Yields to CPU, thermal, and battery constraints automatically. |

---

## Architecture

```
Tauri Desktop UI (React + Tailwind)
          │
    Python Core Engine
          │
    ┌─────┼──────────────┐
    │     │              │
Parsers  Chunker    Embedding (FastEmbed/ONNX)
    │     │              │
    └─────┼──────────────┘
          │
    ┌─────┴──────────┐
    │                │
LanceDB (vector)  Tantivy (BM25)
    │                │
    └─────┬──────────┘
          │
    Reciprocal Rank Fusion
          │
    Optional Reranker
          │
    Ollama (Local LLM Synthesis)
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Desktop | Tauri v2 (Rust) + React 19 + Tailwind v4 |
| Core | Python 3.12+ |
| Embedding | FastEmbed + ONNX (bge-small-en-v1.5) |
| Vector DB | LanceDB (embedded, columnar) |
| Keyword | Tantivy (Rust, BM25) |
| Parsing | PyMuPDF (PDF), python-docx2txt (Word), markdown-it-py |
| LLM | Ollama (Llama 3.2 3B default) |
| Resource | psutil + OS sensors |

---

## Quick Start

```bash
# 1. Install
pip install -e .

# 2. Index your files
recall index ~/Documents ~/Desktop

# 3. Search
recall search "server architecture diagram"

# 4. Ask questions (requires Ollama)
recall ask "What's the cancellation policy in my contracts?"

# 5. Watch for changes
recall watch ~/Documents

# 6. Run the demo
python demo.py

# 7. Stats
recall stats
```

---

## Supported Formats

| Format | Parser | Citations |
|--------|--------|-----------|
| PDF | PyMuPDF | Page + line |
| DOCX | python-docx2txt | Line |
| Markdown | markdown-it-py | Heading + line |
| TXT / Log | Built-in | Line |
| HTML | BeautifulSoup4 | Section |
| Code (20+ langs) | Built-in | Function/class + line |
| CSV / JSON / YAML | Built-in | Line |
| Email (.eml) | stdlib email | Section |

**Phase 2:** OCR (images, scanned PDFs), audio transcription, EPUB
**Phase 3:** Video, spreadsheets with structure preservation

---

## Feature Flags

All features are togglable:

```python
features = {
    "ghost_mode": False,          # Auto-index active window
    "clipboard_watch": True,      # Index clipboard content
    "dream_mode": True,           # Deep indexing while you sleep
    "temporal_diff": False,       # Version-aware search (Phase 2)
    "adversarial_search": False,  # Find contradictions (Phase 2)
    "echo_search": False,         # Cross-document connections (Phase 2)
    "voice_interface": False,     # Wake-word search (Phase 3)
    "ocr": True,
}
```

---

## Configuration

Environment variables override defaults:

```bash
export RECALL_EMBEDDING_MODEL="BAAI/bge-base-en-v1.5"
export RECALL_SYNTHESIS_MODEL="phi4:mini"
export RECALL_MAX_CPU_PERCENT=50
export RECALL_USE_RERANKER=true
```

Or edit `~/.recall/config/config.yaml`.

---

## Development

```bash
pip install -e ".[dev]"
pytest tests/
```

---

## Phase 1 Status

- [x] Core data models + citation metadata
- [x] Format detection (20+ types)
- [x] Document parsers (PDF, DOCX, MD, HTML, code, data, email)
- [x] Recursive chunking with overlap
- [x] Semantic chunking (quality mode)
- [x] Embedding engine (FastEmbed/ONNX)
- [x] LanceDB vector store
- [x] Tantivy BM25 keyword index
- [x] Hybrid search with RRF
- [x] Resource governor (CPU, thermal, battery)
- [x] File watcher with debounce
- [x] CLI interface (index, search, ask, watch, stats)
- [x] Demo script with sample documents
- [x] LLM synthesis via Ollama (citation-grounded)
- [ ] Tauri desktop app (Phase 2)
- [ ] OCR pipeline
- [ ] Ghost Mode
- [ ] Temporal Diff
