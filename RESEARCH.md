# Recall — Comprehensive Research Report
**Generated: 2026-05-08 04:30 IST | Status: Phase 1 Complete**

---

## 1. Architecture Overview

Recall is a **layered local pipeline**:

```
┌─────────────────────────────────────────────────┐
│                  Tauri Desktop UI                 │
│              (React + Tailwind + shadcn)          │
├─────────────────────────────────────────────────┤
│              Python Core Engine                   │
│  ┌──────────┐ ┌──────────┐ ┌──────────────────┐ │
│  │ File     │ │ Document │ │ Chunking Engine   │ │
│  │ Watcher  │ │ Parsers  │ │ (semantic split)  │ │
│  └──────────┘ └──────────┘ └──────────────────┘ │
│  ┌──────────┐ ┌──────────┐ ┌──────────────────┐ │
│  │ Embedding│ │ Hybrid   │ │ Citation Tracker  │ │
│  │ Engine   │ │ Search   │ │ (file+page+line)  │ │
│  └──────────┘ └──────────┘ └──────────────────┘ │
├─────────────────────────────────────────────────┤
│              Storage Layer                        │
│  ┌──────────┐ ┌──────────┐ ┌──────────────────┐ │
│  │ LanceDB  │ │ Tantivy  │ │ SQLite (metadata) │ │
│  │ (vectors)│ │ (BM25)   │ │ (provenance)      │ │
│  └──────────┘ └──────────┘ └──────────────────┘ │
├─────────────────────────────────────────────────┤
│              Resource Governor                    │
│  (psutil + thermal + battery + CPU-aware)         │
└─────────────────────────────────────────────────┘
                                │
                        Ollama (Local LLM)
                        Phi-4 / Llama 3.2 / Mistral
```

---

## 2. Embedding Models — Decision Matrix

| Model | Size | Dims | Speed (sent/s CPU) | MTEB Retrieval | Multilingual |
|-------|------|------|---------------------|----------------|--------------|
| **all-MiniLM-L6-v2** | 80MB | 384 | ~2000 | 56.8 | EN only |
| **bge-small-en-v1.5** | 133MB | 384 | ~1500 | 59.3 | EN only |
| **gte-small** | 130MB | 384 | ~1400 | 60.0 | EN only |
| **e5-small-v2** | 133MB | 384 | ~1600 | 60.2 | EN only |
| **Nomic Embed v2** | 274MB | 768→64 | ~900 | 62.3* | EN + code |
| **EmbeddingGemma-300M** | 600MB | 768 | ~400 | 63.5* | ✅ Strong |
| **Qwen3-Embed-0.6B** | 1.2GB | 1024→32 | ~250 | 64.1* | ✅ 100+ langs |
| **BGE-M3** | 2.2GB | 1024 | ~180 | 64.5 | ✅ 100+ langs |

*Estimated from benchmark reports

### 🏆 Recommendation: Two-tier strategy

**Primary (speed tier): `bge-small-en-v1.5` via ONNX**
- 133MB, 384 dims, extremely fast on CPU
- Good enough for semantic search quality
- ONNX Runtime provides 2-3x speedup over sentence-transformers

**Secondary (quality/multilingual): `Nomic Embed v2` or `Qwen3-Embed-0.6B`**
- Matryoshka dimensions → store at 256d, retrieve at 384d
- Nomic is lighter; Qwen3 handles 100+ languages
- Offer as "Deep Scan" mode for power users

**Fallback: `all-MiniLM-L6-v2`**
- Battle-tested, 80MB, runs on a potato
- If nothing else installs, this always works

### Inference Backend: ONNX Runtime

| Backend | Speed (rel) | Install | Notes |
|---------|------------|---------|-------|
| sentence-transformers | 1x | pip | Easiest, PyTorch overhead |
| **ONNX Runtime** | **2-3x** | pip | Best CPU perf, quantized models |
| FastEmbed | 2x | pip | ONNX under hood, simpler API |
| llama.cpp (embed) | 1.5x | pip | Good for GGUF models |

**Choice: FastEmbed** — wraps ONNX, auto-downloads models, dead simple API. Fall back to raw ONNX for advanced users.

---

## 3. Vector Database

### Comparison

| DB | Type | Lang | Strengths | Weaknesses |
|----|------|------|-----------|------------|
| **LanceDB** | Embedded | Rust+Py | Columnar, multimodal, >RAM datasets, zero-config | Smaller community |
| **ChromaDB** | Embedded | Rust+Py | Easiest API, great RAG integration | Slower on large datasets |
| **Qdrant Edge** | Embedded lib | Rust+Py | Full Qdrant features, edge-optimized | Newer, less battle-tested |
| **FAISS** | Library | C++/Py | Blazing fast ANN, tiny footprint | No persistence built-in |
| **USearch** | Library | C++/Py | Smaller than FAISS, faster HNSW | Single-file only |

### 🏆 Recommendation: LanceDB
- **Zero config** — just a directory on disk, like SQLite
- **Handles datasets larger than RAM** via disk-based indexing
- **Columnar storage (Lance format)** — blazing fast scans
- **Native multimodal** — can store text, metadata, AND embeddings in one table
- **Python & JS** bindings
- Built on Apache Arrow — zero-copy data sharing

**Backup: ChromaDB** for rapid prototyping, simpler mental model.

---

## 4. Keyword Search (BM25)

### 🏆 Recommendation: Tantivy (via `tantivy-py`)
- Rust library, Python bindings via PyO3
- BM25 scoring out of the box
- Segmented architecture → concurrent reads during indexing
- Configurable tokenizers, stemming, stop words
- **Fast** — built by the Quickwit team, same tech as Elasticsearch-level performance
- Index persists to disk, mmap'd for speed

**Alternative: `rank_bm25`** — pure Python, no compilation needed, good for prototype but no persistence.

---

## 5. Hybrid Search Fusion

### Reciprocal Rank Fusion (RRF)
```
score(doc) = Σ 1 / (rank_i(doc) + k)

where k = 60 (standard constant)
```

- Run BM25 query AND vector similarity query in parallel
- RRF merges both result sets
- No score normalization needed
- Works with any number of retrieval methods

### Retrieval Pipeline
```
Query → [BM25 (Tantivy)] ──┐
       → [Vector (LanceDB)] ─┤
                              ├→ RRF → Top-K → Reranker → Results
       → [Optional: Hybrid] ─┘
```

### Re-ranking (optional, quality tier)
- Cross-encoder reranker (e.g., `ms-marco-MiniLM-L-6-v2`) on top-50 results
- Adds ~50ms but dramatically improves precision
- Toggle: "Speed" (no rerank) vs "Deep" (with rerank)

---

## 6. Document Parsing Pipeline

| Format | Primary Library | Fallback | Notes |
|--------|----------------|----------|-------|
| **PDF** | PyMuPDF (fitz) | pdfplumber | Fastest C-based extraction; OCR via Tesseract for scanned |
| **DOCX** | python-docx2txt | Unstructured | Lightweight, extracts headers/footers |
| **Markdown** | markdown-it-py | mistletoe | AST-level parsing for structure |
| **Plaintext** | built-in | — | Code files, .txt, logs |
| **HTML** | BeautifulSoup4 | Unstructured | Strip tags, extract body |
| **Email (.eml)** | Python email module | — | Extract subject, body, attachments |
| **Images (OCR)** | Tesseract + Pillow | EasyOCR | For screenshots, scanned docs |
| **CSV/JSON** | pandas | built-in | Tabular → text representation |

### Unified Pipeline
```
File → Format Detector → Parser → Raw Text → Metadata Extractor
                                              ↓
                              {text, file_path, page, line_start, line_end,
                               format, title, date_modified, word_count}
```

### Metadata Strategy for Citations
Every chunk MUST carry:
```python
{
  "chunk_id": "uuid",
  "file_path": "/absolute/path/to/file.pdf",
  "file_name": "contract_2024.pdf",
  "page_number": 3,        # From PyMuPDF page index
  "line_start": 42,        # Character offset mapped to line
  "line_end": 56,
  "format": "pdf",
  "date_modified": "2024-03-15T10:30:00",
  "chunk_index": 7,        # Position within document
  "total_chunks": 24,
  "parent_heading": "Section 4.2: Termination Clauses"
}
```

---

## 7. Chunking Strategy

### Primary: Recursive Character Split + Overlap
```python
RecursiveCharacterTextSplitter(
    chunk_size=512,       # tokens, not chars
    chunk_overlap=64,     # 12.5% overlap
    separators=["\n\n", "\n", ". ", " ", ""]
)
```

### Enhanced: Semantic Chunking (Quality Mode)
- Split into sentences
- Embed each sentence with same model
- Measure cosine similarity between consecutive sentences
- Cut where similarity drops below threshold (breakpoint detection)
- ~9% recall improvement over fixed-size splitting

### Citation-Optimized: Page-Level Anchoring
- For PDFs: align chunks to page boundaries where possible
- Never split a sentence across chunks
- Store `parent_heading` by walking the document structure tree
- Chunk IDs link back to exact byte offsets in source

---

## 8. Local LLM for Synthesis

### Model Options for RAG (CPU-friendly)

| Model | Size | RAM (Q4) | Quality | Speed (CPU) |
|-------|------|----------|---------|-------------|
| **Llama 3.2 3B** | 2.0GB | ~2.5GB | Good | Fast |
| **Phi-4 Mini** | 3.8GB | ~4GB | Very Good | Moderate |
| **Mistral 7B** | 4.1GB | ~5GB | Excellent | Slow-ish |
| **Gemma 2 2B** | 1.6GB | ~2GB | Good | Very Fast |
| **Qwen2.5 3B** | 2.0GB | ~2.5GB | Very Good | Fast |
| **DeepSeek-R1-Distill 1.5B** | 1.1GB | ~1.5GB | Decent | Very Fast |

### 🏆 Recommendation: Two-tier

**Default: Llama 3.2 3B (Q4_K_M)**
- Best balance of quality, speed, and RAM
- Excellent instruction following for citation-grounded answers
- Runs comfortably on 8GB RAM alongside everything else

**Speed mode: Gemma 2 2B or DeepSeek 1.5B**
- For machines with <8GB RAM
- Still capable of coherent synthesis

**Quality mode: Phi-4 Mini or Mistral 7B**
- For 16GB+ machines
- Better reasoning for complex multi-document synthesis

### Prompt Engineering for Citation Grounding
```
System: You are Recall, a 100% offline document search assistant.
Strict rules:
1. ONLY answer using the provided document excerpts below.
2. For every claim, cite the source using [File: filename, Page: X, Lines: Y-Z].
3. If the documents don't contain the answer, say "I don't find this in your files."
4. Never fabricate, guess, or use outside knowledge.
5. If multiple sources conflict, present all perspectives with their citations.

User query: {query}

Retrieved documents:
--- [File: contract_2024.pdf, Page: 3, Lines: 42-56] ---
{chunk_text_1}
--- [File: meeting_notes.docx, Page: 1, Lines: 12-28] ---
{chunk_text_2}

Answer:
```

### Ollama Integration
```python
import requests  # localhost only, zero network

response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "llama3.2:3b",
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.1,  # low temp for factual answers
            "num_ctx": 4096
        }
    }
)
```

---

## 9. Resource Governor

### Design
```python
class ResourceGovernor:
    def __init__(self):
        self.max_cpu_percent = 30       # Yield if system CPU > 30%
        self.max_temp_celsius = 70       # Pause if CPU temp > 70°C
        self.battery_threshold = 0.20    # Pause if battery < 20% and not charging
        self.indexing_batch_size = 10    # Files per batch
        self.cooldown_seconds = 5        # Pause between batches
    
    def should_index(self) -> bool:
        cpu = psutil.cpu_percent(interval=1)
        battery = psutil.sensors_battery()
        temp = get_cpu_temp()  # OS-specific
        
        if cpu > self.max_cpu_percent:
            return False
        if battery and not battery.power_plugged and battery.percent < 20:
            return False
        if temp and temp > self.max_temp_celsius:
            return False
        return True
    
    def adaptive_throttle(self):
        # Gradually reduce batch size as system load increases
        cpu = psutil.cpu_percent()
        if cpu > 50:
            self.indexing_batch_size = 1
        elif cpu > 30:
            self.indexing_batch_size = 3
        else:
            self.indexing_batch_size = 10
```

### Features
- **CPU-aware**: yields when user is active
- **Thermal-aware**: pauses if laptop gets hot
- **Battery-aware**: stops on low battery (unless plugged in)
- **Time-aware**: slower indexing during work hours, faster at night
- **Idle detection**: ramp up when user is AFK (no mouse/keyboard for 5 min)

---

## 10. File Watcher

### Recommendation: watchdog (Python)
```python
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

class RecallFileHandler(FileSystemEventHandler):
    def on_created(self, event):
        self.queue_index(event.src_path)
    
    def on_modified(self, event):
        self.queue_reindex(event.src_path)
    
    def on_deleted(self, event):
        self.remove_from_index(event.src_path)
```

- Cross-platform (Linux, macOS, Windows)
- Uses inotify/FSEvents/ReadDirectoryChangesW natively
- Debounce rapid changes to avoid re-indexing thrash

### Ignore Rules
```python
IGNORE_PATTERNS = [
    "node_modules/", ".git/", "__pycache__/",
    "*.pyc", ".DS_Store", "Thumbs.db",
    "*.lock", "package-lock.json",
    "*.min.js", "*.min.css",
    "vendor/", "dist/", "build/",
    ".venv/", "venv/", ".env",
    "*.log", "*.tmp"
]
# Plus: read .gitignore files in watched directories
```

---

## 11. Prior Art & Competitive Analysis

| Project | What It Is | What Recall Does Better |
|---------|-----------|------------------------|
| **QAnything** (NetEase) | Local KB Q&A | Lighter, no server, better citations |
| **OpenRAG** (IBM) | Offline RAG stack | Desktop-native, not web-based |
| **BAISS** | Local doc reader | More complete search (hybrid) |
| **Anything LLM** | Local RAG desktop | Recalls citation precision focus |
| **Supermemory** | Browser-based RAG | Offline-first, no cloud dependency |
| **RAGFlow** | Enterprise RAG | Consumer-grade simplicity |
| **Spotlight (Apple)** | System search | Semantic, conversational, LLM-synthesized |
| **Everything (Voidtools)** | Instant filename search | Semantic understanding of content |

### Key Differentiators for Recall
1. **Provable citations** — every answer is traceable to file+page+line
2. **Resource-respectful** — not just "works offline", actively yields to system
3. **No-server architecture** — no Docker, no daemon, just an app
4. **Conversational** — not just keyword matches, synthesized answers
5. **Hybrid search** — BM25 + vector, best of both worlds

---

## 12. Technology Stack — Final Decision

| Layer | Technology | Rationale |
|-------|-----------|-----------|
| **Desktop Shell** | Tauri v2 | 10MB bundle vs 200MB Electron, 40MB RAM vs 300MB |
| **Frontend** | React 19 + Tailwind v4 + shadcn/ui | Modern, component library, dark mode built-in |
| **Core Engine** | Python 3.12+ | Best ML/doc parsing ecosystem |
| **IPC** | FastAPI (localhost only) | Tauri spawns Python sidecar, communicates via HTTP |
| **Embedding** | FastEmbed (bge-small-en-v1.5) + ONNX | SIMD-optimized, auto-download models |
| **Vector DB** | LanceDB | Embedded, columnar, zero-config |
| **Keyword Search** | Tantivy (tantivy-py) | Rust-speed BM25 with persistence |
| **Doc Parsing** | PyMuPDF + python-docx2txt + markdown-it-py | Best-in-class per format |
| **LLM Runtime** | Ollama | Standard local LLM server, huge model library |
| **Synthesis LLM** | Llama 3.2 3B (default) | Best quality/speed/RAM balance for RAG |
| **Resource Gov** | psutil + OS-specific sensors | CPU, thermal, battery monitoring |
| **File Watch** | watchdog | Cross-platform inotify/FSEvents wrapper |
| **Packaging** | PyInstaller (Python sidecar) + Tauri bundler | Single installer, no Python required for user |

---

## 13. Development Phases

### Phase 0: Research & Validation ✅ (Complete)
- [x] Embedding models evaluated
- [x] Vector DB options compared
- [x] Doc parsing strategy defined
- [x] LLM synthesis approach chosen
- [x] Prior art analyzed
- [x] Tech stack finalized

### Phase 1: Core Pipeline Prototype
- [ ] File watcher + format detection
- [ ] Document parser (PDF + DOCX + MD + TXT)
- [ ] Chunking engine with citation metadata
- [ ] LanceDB schema and indexing
- [ ] Tantivy BM25 indexing
- [ ] Embedding pipeline with FastEmbed
- [ ] Hybrid search with RRF
- [ ] CLI interface for testing

### Phase 2: LLM Synthesis
- [ ] Ollama integration for answer generation
- [ ] Citation-grounded prompting
- [ ] Multi-document synthesis
- [ ] "I don't know" detection

### Phase 3: Desktop App
- [ ] Tauri project scaffold
- [ ] React frontend (chat interface)
- [ ] Python sidecar management
- [ ] IPC via localhost FastAPI
- [ ] File browser / source viewer
- [ ] Clickable citations → open file at line

### Phase 4: Polish & Performance
- [ ] Resource governor
- [ ] Background indexing
- [ ] Sub-300ms retrieval optimization
- [ ] Semantic chunking (quality mode)
- [ ] Cross-platform packaging
- [ ] Installer builds (macOS, Windows, Linux)

---

## 14. Open Questions

1. **Search scope**: All files or user-selected directories? (Start with user-selected)
2. **Index storage location**: ~/.recall/ or configurable? (Configurable, default ~/.recall)
3. **Ollama bundling**: Ship with Ollama or require user install? (Detect, offer to install)
4. **Offline model download**: Bundle embedding model or first-run download? (Bundle bge-small, ~133MB acceptable)
5. **Multi-user support**: Single-user focus for v1
6. **Encryption at rest**: Encrypt the LanceDB/Tantivy indices? (v2 feature — v1 relies on disk encryption)
