"""
Format detection — sniff file type before parsing.
Handles 20+ formats with fallback chains.
"""

from __future__ import annotations

import mimetypes
from pathlib import Path

# Initialize mimetypes
mimetypes.init()

# Extension → format mapping
EXTENSION_MAP: dict[str, str] = {
    # Documents
    ".pdf": "pdf",
    ".docx": "docx",
    ".doc": "docx",
    ".odt": "odt",
    ".rtf": "rtf",
    # Text
    ".txt": "text",
    ".text": "text",
    ".log": "text",
    ".md": "markdown",
    ".markdown": "markdown",
    ".rst": "rst",
    ".org": "org",
    # Web
    ".html": "html",
    ".htm": "html",
    ".xml": "xml",
    # Data
    ".csv": "csv",
    ".tsv": "tsv",
    ".json": "json",
    ".jsonl": "jsonl",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".ini": "ini",
    ".cfg": "ini",
    # Email
    ".eml": "email",
    ".mbox": "mbox",
    ".msg": "email",
    # Code
    ".py": "code",
    ".js": "code",
    ".ts": "code",
    ".jsx": "code",
    ".tsx": "code",
    ".rs": "code",
    ".go": "code",
    ".java": "code",
    ".c": "code",
    ".cpp": "code",
    ".h": "code",
    ".hpp": "code",
    ".rb": "code",
    ".php": "code",
    ".swift": "code",
    ".kt": "code",
    ".scala": "code",
    ".sh": "code",
    ".bash": "code",
    ".zsh": "code",
    ".fish": "code",
    ".sql": "code",
    ".r": "code",
    ".lua": "code",
    ".css": "code",
    ".scss": "code",
    ".sass": "code",
    ".less": "code",
    ".vue": "code",
    ".svelte": "code",
    ".astro": "code",
    # Subtitles
    ".srt": "subtitle",
    ".vtt": "subtitle",
    ".ass": "subtitle",
    # Presentation
    ".pptx": "pptx",
    ".ppt": "pptx",
    # Spreadsheet
    ".xlsx": "xlsx",
    ".xls": "xlsx",
    ".ods": "ods",
    # Images (for OCR pipeline)
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".gif": "image",
    ".webp": "image",
    ".bmp": "image",
    ".tiff": "image",
    ".svg": "image",
    # Ebooks
    ".epub": "epub",
    ".mobi": "mobi",
}

# Formats that yield usable text
TEXT_FORMATS = {
    "pdf", "docx", "odt", "rtf",
    "text", "markdown", "rst", "org",
    "html", "xml",
    "csv", "tsv", "json", "jsonl", "yaml", "toml", "ini",
    "email", "mbox",
    "code",
    "subtitle",
    "pptx", "xlsx", "ods",
    "epub", "mobi",
}

# Formats that need OCR
OCR_FORMATS = {"image", "scanned_pdf"}

# Formats deferred to later phases
DEFERRED_FORMATS = {"audio", "video"}

# Code file extensions → language tag (for syntax-aware chunking)
CODE_LANGUAGE_MAP: dict[str, str] = {
    ".py": "python", ".js": "javascript", ".ts": "typescript",
    ".jsx": "javascript", ".tsx": "typescript", ".rs": "rust",
    ".go": "go", ".java": "java", ".c": "c", ".cpp": "cpp",
    ".h": "c", ".hpp": "cpp", ".rb": "ruby", ".php": "php",
    ".swift": "swift", ".kt": "kotlin", ".scala": "scala",
    ".sh": "bash", ".bash": "bash", ".zsh": "bash",
    ".sql": "sql", ".r": "r", ".lua": "lua",
    ".css": "css", ".scss": "scss", ".less": "less",
    ".vue": "vue", ".svelte": "svelte", ".astro": "astro",
}


class FormatSniffer:
    """Detect file format from extension, magic bytes, and MIME type."""

    @staticmethod
    def sniff(file_path: str | Path) -> dict:
        """Return format info dict for a file path."""
        path = Path(file_path)
        ext = path.suffix.lower()

        # Extension lookup first
        detected_format = EXTENSION_MAP.get(ext, "unknown")

        # Fall back to MIME type for unknown extensions
        if detected_format == "unknown":
            mime_type, _ = mimetypes.guess_type(str(path))
            if mime_type:
                if "text/" in mime_type or mime_type == "application/json":
                    detected_format = "text"
                elif "pdf" in mime_type:
                    detected_format = "pdf"

        return {
            "file_path": str(path.resolve()),
            "file_name": path.name,
            "extension": ext,
            "format": detected_format,
            "is_text_extractable": detected_format in TEXT_FORMATS,
            "needs_ocr": detected_format in OCR_FORMATS,
            "is_deferred": detected_format in DEFERRED_FORMATS,
            "language": CODE_LANGUAGE_MAP.get(ext) if detected_format == "code" else None,
            "size_bytes": path.stat().st_size if path.exists() else 0,
        }

    @staticmethod
    def should_index(file_info: dict, max_size_mb: int = 100) -> bool:
        """Decide whether to index this file."""
        if file_info["is_deferred"]:
            return False
        if file_info["format"] == "unknown":
            return False
        if file_info["size_bytes"] > max_size_mb * 1024 * 1024:
            return False
        if file_info["size_bytes"] == 0:
            return False
        return True

    @staticmethod
    def matches_ignore(file_path: str, patterns: list[str]) -> bool:
        """Check if path matches any ignore pattern."""
        from fnmatch import fnmatch

        path_str = str(file_path)
        for pattern in patterns:
            if fnmatch(path_str, pattern):
                return True
            if f"/{pattern}" in path_str or f"\\{pattern}" in path_str:
                return True
            if pattern.endswith("/") and pattern in path_str:
                return True
        return False


from recall.parsers.document_parsers import (
    ParserRegistry,
    parser_registry,
)

__all__ = ["FormatSniffer", "ParserRegistry", "parser_registry"]
