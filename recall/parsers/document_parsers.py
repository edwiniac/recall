"""
Document parsers — extract text + metadata from every supported format.
Each parser returns a list of (text, page_number, line_offsets) tuples.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from recall.core.models import DocumentMetadata


class BaseParser:
    """Parser ABC — override extract() for each format."""

    format_name: str = "unknown"

    def can_parse(self, file_info: dict) -> bool:
        return file_info["format"] == self.format_name

    def extract(self, file_path: str) -> list[dict]:
        """Return list of {text, page_number, line_start, line_end, char_start, char_end}."""
        raise NotImplementedError

    def get_metadata(self, file_path: str, total_pages: int, total_chunks: int, word_count: int) -> DocumentMetadata:
        path = Path(file_path)
        stat = path.stat()
        sha = self._compute_sha256(file_path)

        return DocumentMetadata(
            file_path=str(path.resolve()),
            file_name=path.name,
            file_format=self.format_name,
            file_size_bytes=stat.st_size,
            date_modified=datetime.fromtimestamp(stat.st_mtime),
            title=self._extract_title(file_path),
            total_pages=total_pages,
            total_chunks=total_chunks,
            word_count=word_count,
            checksum=sha,
        )

    def _compute_sha256(self, file_path: str) -> str:
        sha = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                sha.update(chunk)
        return sha.hexdigest()

    def _extract_title(self, file_path: str) -> str:
        """Override in subclasses for smarter title extraction."""
        return Path(file_path).stem


class PlainTextParser(BaseParser):
    """Handle .txt, .log, and any plaintext files."""
    format_name = "text"

    def extract(self, file_path: str) -> list[dict]:
        with open(file_path, "r", errors="replace") as f:
            text = f.read()

        lines = text.split("\n")
        return [{
            "text": text,
            "page_number": 1,
            "line_start": 1,
            "line_end": len(lines),
            "char_start": 0,
            "char_end": len(text),
            "section": None,
        }]


class MarkdownParser(BaseParser):
    """Handle .md files — preserve heading structure."""
    format_name = "markdown"

    def extract(self, file_path: str) -> list[dict]:
        from markdown_it import MarkdownIt
        from markdown_it.token import Token

        with open(file_path, "r", errors="replace") as f:
            text = f.read()

        md = MarkdownIt()
        tokens = md.parse(text)

        sections = []
        current_heading = None
        current_lines: list[str] = []
        line_num = 1

        for token in tokens:
            if token.type == "heading_open":
                if current_lines:
                    sections.append(self._make_section(current_lines, current_heading, line_num))
                    current_lines = []
                # Extract heading text from inline content
                current_heading = self._get_heading_text(tokens, token)
            elif token.type in ("paragraph_open", "fence", "bullet_list_open", "ordered_list_open"):
                continue
            elif token.type in ("inline", "fence", "text"):
                if token.content.strip():
                    current_lines.append(token.content)
                    line_num += token.content.count("\n") + 1

        if current_lines:
            sections.append(self._make_section(current_lines, current_heading, line_num))

        if not sections:
            # Fallback: treat entire file as one section
            lines = text.split("\n")
            sections.append({
                "text": text,
                "page_number": 1,
                "line_start": 1,
                "line_end": len(lines),
                "char_start": 0,
                "char_end": len(text),
                "section": None,
            })

        return sections

    def _get_heading_text(self, tokens: list, heading_open_token) -> str:
        idx = tokens.index(heading_open_token)
        inline = tokens[idx + 1] if idx + 1 < len(tokens) else None
        return inline.content if inline and inline.type == "inline" else None

    def _make_section(self, lines: list[str], heading: Optional[str], start_line: int) -> dict:
        text = "\n".join(lines)
        return {
            "text": text,
            "page_number": 1,
            "line_start": start_line,
            "line_end": start_line + len(lines),
            "char_start": 0,
            "char_end": len(text),
            "section": heading,
        }


class PDFParser(BaseParser):
    """Handle PDFs via PyMuPDF — fastest C-based extraction with page precision."""
    format_name = "pdf"

    def extract(self, file_path: str) -> list[dict]:
        import pymupdf

        doc = pymupdf.open(file_path)
        pages = []

        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text")
            if not text.strip():
                continue

            lines = text.split("\n")
            pages.append({
                "text": text,
                "page_number": page_num,
                "line_start": 1,
                "line_end": len(lines),
                "char_start": 0,
                "char_end": len(text),
                "section": None,
            })

        doc.close()
        return pages

    def _extract_title(self, file_path: str) -> str:
        """Try metadata title, fall back to filename."""
        import pymupdf
        doc = pymupdf.open(file_path)
        title = doc.metadata.get("title") if doc.metadata else None
        doc.close()
        return title or Path(file_path).stem


class DOCXParser(BaseParser):
    """Handle .docx files."""
    format_name = "docx"

    def extract(self, file_path: str) -> list[dict]:
        import docx2txt

        text = docx2txt.process(file_path) or ""
        if not text.strip():
            return []

        lines = text.split("\n")
        # Split by double newlines as crude section detection
        sections = re.split(r"\n\n\n+", text)

        output = []
        current_line = 1
        for section_text in sections:
            if not section_text.strip():
                continue
            section_lines = section_text.split("\n")
            output.append({
                "text": section_text,
                "page_number": 1,
                "line_start": current_line,
                "line_end": current_line + len(section_lines),
                "char_start": 0,
                "char_end": len(section_text),
                "section": None,
            })
            current_line += len(section_lines) + 2

        if not output:
            # Fallback
            output.append({
                "text": text,
                "page_number": 1,
                "line_start": 1,
                "line_end": len(lines),
                "char_start": 0,
                "char_end": len(text),
                "section": None,
            })

        return output


class HTMLParser(BaseParser):
    """Handle .html files — extract body text."""
    format_name = "html"

    def extract(self, file_path: str) -> list[dict]:
        from bs4 import BeautifulSoup

        with open(file_path, "r", errors="replace") as f:
            soup = BeautifulSoup(f.read(), "html.parser")

        # Remove script and style
        for tag in soup(["script", "style", "nav", "footer"]):
            tag.decompose()

        text = soup.get_text(separator="\n")
        lines = text.split("\n")

        return [{
            "text": text,
            "page_number": 1,
            "line_start": 1,
            "line_end": len(lines),
            "char_start": 0,
            "char_end": len(text),
            "section": soup.title.string if soup.title else None,
        }]


class CodeParser(BaseParser):
    """Handle source code — preserve file structure."""
    format_name = "code"

    def extract(self, file_path: str) -> list[dict]:
        with open(file_path, "r", errors="replace") as f:
            text = f.read()

        lines = text.split("\n")

        # For code, split by function/class boundaries (crude)
        sections = re.split(r"\n\n(?=def |class |function |const |let |var |public |private |export )", text)

        output = []
        current_line = 1
        for section_text in sections:
            if not section_text.strip():
                continue
            section_lines = section_text.split("\n")
            output.append({
                "text": section_text,
                "page_number": 1,
                "line_start": current_line,
                "line_end": current_line + len(section_lines),
                "char_start": 0,
                "char_end": len(section_text),
                "section": section_lines[0].strip() if section_lines else None,
            })
            current_line += len(section_lines) + 2

        if not output:
            output.append({
                "text": text,
                "page_number": 1,
                "line_start": 1,
                "line_end": len(lines),
                "char_start": 0,
                "char_end": len(text),
                "section": None,
            })

        return output


class DataParser(BaseParser):
    """Handle CSV, JSON, YAML, TOML — convert to readable text."""
    format_name = "data"

    def can_parse(self, file_info: dict) -> bool:
        return file_info["format"] in ("csv", "tsv", "json", "jsonl", "yaml", "toml", "ini")

    def extract(self, file_path: str) -> list[dict]:
        fmt = self._detect_subformat(file_path)

        if fmt == "json":
            text = self._parse_json(file_path)
        elif fmt == "csv":
            text = self._parse_csv(file_path)
        elif fmt == "yaml":
            text = self._parse_yaml(file_path)
        else:
            with open(file_path, "r", errors="replace") as f:
                text = f.read()

        lines = text.split("\n")
        return [{
            "text": text,
            "page_number": 1,
            "line_start": 1,
            "line_end": len(lines),
            "char_start": 0,
            "char_end": len(text),
            "section": None,
        }]

    def _detect_subformat(self, file_path: str) -> str:
        ext = Path(file_path).suffix.lower()
        map = {".json": "json", ".jsonl": "json", ".csv": "csv", ".tsv": "csv",
               ".yaml": "yaml", ".yml": "yaml", ".toml": "toml", ".ini": "ini"}
        return map.get(ext, "text")

    def _parse_json(self, file_path: str) -> str:
        with open(file_path, "r", errors="replace") as f:
            data = json.load(f)
        return json.dumps(data, indent=2, ensure_ascii=False)

    def _parse_csv(self, file_path: str) -> str:
        import csv
        with open(file_path, "r", errors="replace") as f:
            reader = csv.reader(f)
            rows = list(reader)
        if len(rows) > 100:
            rows = rows[:100] + [["...", f"({len(rows) - 100} more rows)"]]
        return "\n".join(" | ".join(row) for row in rows)

    def _parse_yaml(self, file_path: str) -> str:
        try:
            import yaml
            with open(file_path, "r", errors="replace") as f:
                data = yaml.safe_load(f)
            return yaml.dump(data, default_flow_style=False)
        except ImportError:
            with open(file_path, "r", errors="replace") as f:
                return f.read()


class EmailParser(BaseParser):
    """Handle .eml files."""
    format_name = "email"

    def extract(self, file_path: str) -> list[dict]:
        from email import policy
        from email.parser import BytesParser

        with open(file_path, "rb") as f:
            msg = BytesParser(policy=policy.default).parse(f)

        parts = [f"Subject: {msg.get('subject', '(no subject)')}",
                 f"From: {msg.get('from', 'unknown')}",
                 f"To: {msg.get('to', 'unknown')}",
                 f"Date: {msg.get('date', 'unknown')}",
                 ""]

        for part in msg.walk():
            content_type = part.get_content_type()
            if content_type == "text/plain":
                payload = part.get_content()
                if payload:
                    parts.append(payload)

        text = "\n".join(parts)
        lines = text.split("\n")

        return [{
            "text": text,
            "page_number": 1,
            "line_start": 1,
            "line_end": len(lines),
            "char_start": 0,
            "char_end": len(text),
            "section": msg.get("subject"),
        }]


class ParserRegistry:
    """Registry of all parsers — picks the right one for each file."""

    def __init__(self):
        self.parsers: list[BaseParser] = [
            PDFParser(),
            DOCXParser(),
            MarkdownParser(),
            HTMLParser(),
            CodeParser(),
            DataParser(),
            EmailParser(),
            PlainTextParser(),  # Fallback — always last
        ]

    def get_parser(self, file_info: dict) -> Optional[BaseParser]:
        for parser in self.parsers:
            if parser.can_parse(file_info):
                return parser
        return None

    def parse(self, file_path: str, file_info: dict) -> tuple[Optional[BaseParser], list[dict]]:
        """Parse a file. Returns (parser, list of section dicts)."""
        parser = self.get_parser(file_info)
        if parser is None:
            return None, []
        try:
            sections = parser.extract(file_path)
            return parser, sections
        except Exception as e:
            return parser, []  # Parser found but extraction failed


# Singleton
parser_registry = ParserRegistry()
