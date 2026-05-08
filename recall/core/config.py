"""Recall configuration — all paths, models, and tuning knobs."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class RecallConfig:
    """Master configuration. Load from ~/.recall/config.yaml or env vars."""

    # --- Paths ---
    index_dir: Path = Path.home() / ".recall" / "index"
    config_dir: Path = Path.home() / ".recall" / "config"
    logs_dir: Path = Path.home() / ".recall" / "logs"

    # --- Watch targets ---
    watch_paths: list[str] = field(default_factory=list)  # User-selected directories
    auto_watch_home: bool = False  # "Watch everything" mode

    # --- Ignore patterns ---
    ignore_patterns: list[str] = field(default_factory=lambda: [
        "node_modules/", ".git/", "__pycache__/", "*.pyc",
        ".DS_Store", "Thumbs.db", "*.lock", "package-lock.json",
        "*.min.js", "*.min.css", "vendor/", "dist/", "build/",
        ".venv/", "venv/", ".env", ".next/", ".cache/",
        "target/", "*.log", "*.tmp", "*.swp", "*.swo",
        ".idea/", ".vscode/", "*.dll", "*.so", "*.dylib",
        "*.exe", "*.bin", "*.zip", "*.tar", "*.gz",
    ])
    max_file_size_mb: int = 100  # Skip files larger than this

    # --- Embedding ---
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dims: int = 384
    embedding_batch_size: int = 32
    use_onnx: bool = True

    # --- Chunking ---
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 64
    semantic_chunking: bool = False  # Quality mode toggle
    semantic_similarity_threshold: float = 0.65  # Cut point for semantic splits

    # --- Vector DB (LanceDB) ---
    lance_uri: str = ""  # Set in __post_init__

    # --- Keyword Search (Tantivy) ---
    tantivy_index_path: str = ""  # Set in __post_init__

    # --- Hybrid Search ---
    hybrid_top_k: int = 50
    vector_top_k: int = 30
    keyword_top_k: int = 30
    rrf_k: int = 60  # Reciprocal Rank Fusion constant
    use_reranker: bool = False  # Cross-encoder reranker for quality mode
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # --- LLM Synthesis (Ollama) ---
    ollama_url: str = "http://localhost:11434"
    synthesis_model: str = "llama3.2:3b"
    synthesis_temperature: float = 0.1
    synthesis_max_tokens: int = 1024
    synthesis_ctx_length: int = 4096

    # --- Resource Governor ---
    max_cpu_percent: int = 30
    max_temp_celsius: int = 70
    battery_pause_threshold: float = 0.20
    indexer_batch_size: int = 10
    indexer_cooldown_seconds: int = 5
    idle_detection_enabled: bool = True
    idle_detection_seconds: int = 300  # 5 min idle → ramp up

    # --- Ghost Mode ---
    ghost_mode_enabled: bool = False  # Auto-index active window
    ghost_poll_seconds: int = 5

    # --- Clipboard Consciousness ---
    clipboard_watch: bool = True
    clipboard_max_chars: int = 5000

    # --- Dream Mode ---
    dream_mode_enabled: bool = True
    dream_start_hour: int = 1  # 1 AM
    dream_end_hour: int = 6    # 6 AM

    # --- Feature Flags ---
    features: dict[str, bool] = field(default_factory=lambda: {
        "ghost_mode": False,
        "clipboard_watch": True,
        "dream_mode": True,
        "temporal_diff": False,       # Phase 2
        "adversarial_search": False,  # Phase 2
        "echo_search": False,         # Phase 2
        "voice_interface": False,     # Phase 3
        "image_understanding": False, # Phase 3
        "video_indexing": False,      # Phase 3
        "ocr": True,
    })

    def __post_init__(self):
        self.lance_uri = str(self.index_dir / "lancedb")
        self.tantivy_index_path = str(self.index_dir / "tantivy")
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> RecallConfig:
        """Override config from RECALL_* environment variables."""
        config = cls()
        for field_name in cls.__dataclass_fields__:
            env_var = f"RECALL_{field_name.upper()}"
            if env_var in os.environ:
                val = os.environ[env_var]
                field_type = type(getattr(config, field_name))
                if field_type == bool:
                    setattr(config, field_name, val.lower() in ("1", "true", "yes"))
                elif field_type == int:
                    setattr(config, field_name, int(val))
                elif field_type == float:
                    setattr(config, field_name, float(val))
                elif field_type == list:
                    setattr(config, field_name, val.split(":"))
                else:
                    setattr(config, field_name, val)
        return config


DEFAULT_CONFIG = RecallConfig()
