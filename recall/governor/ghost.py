"""
Ghost Mode — silently indexes whatever you're looking at.
Watches active window title + clipboard. Zero-click ingestion.
"""

from __future__ import annotations

import subprocess
import time
import threading
from pathlib import Path
from typing import Optional, Callable, TYPE_CHECKING

if TYPE_CHECKING:
    from recall.engine import RecallEngine


class GhostMode:
    """
    Background service that:
    1. Polls the active window title — if you're reading a PDF/doc,
       it's already in Recall before you even think about it
    2. Watches clipboard — anything you copy gets auto-indexed
    """

    def __init__(self, engine: RecallEngine, poll_seconds: float = 5.0):
        self.engine = engine
        self.poll_seconds = poll_seconds
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._last_window_file: Optional[str] = None
        self._last_clipboard: Optional[str] = None

        # Extensions we care about for ghost indexing
        self.watch_extensions = {".pdf", ".docx", ".txt", ".md", ".py", ".html",
                                 ".csv", ".json", ".yaml", ".yml", ".log"}

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)

    def _poll_loop(self):
        while self._running:
            try:
                self._check_active_window()
                self._check_clipboard()
            except Exception:
                pass
            time.sleep(self.poll_seconds)

    def _check_active_window(self):
        """Detect the active window and auto-index if it's a file."""
        try:
            title = self._get_active_window_title()
            if not title:
                return

            # Try to extract file path from window title
            # Common patterns: "filename.pdf - Viewer", "~/Documents/file.md — Editor"
            import re

            # Pattern: any path-like string ending in a known extension
            for ext in self.watch_extensions:
                ext_escaped = re.escape(ext)
                matches = re.findall(
                    rf'([^\s\-\—]+{ext_escaped})', title
                )
                for match in matches:
                    # Try to resolve the path
                    path = Path(match).expanduser()
                    if not path.is_absolute():
                        continue

                    if (path.exists()
                        and path.is_file()
                        and path.suffix.lower() in self.watch_extensions):
                        file_str = str(path.resolve())
                        if file_str != self._last_window_file:
                            self._last_window_file = file_str
                            # Auto-index in background
                            try:
                                self.engine.index_file(file_str)
                            except Exception:
                                pass
        except Exception:
            pass

    def _get_active_window_title(self) -> Optional[str]:
        """Get the title of the currently focused window."""
        try:
            # Linux: xdotool
            result = subprocess.run(
                ["xdotool", "getactivewindow", "getwindowname"],
                capture_output=True, text=True, timeout=1
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except Exception:
            pass

        # macOS fallback
        try:
            result = subprocess.run(
                ["osascript", "-e",
                 'tell application "System Events" to get title of front window of first process whose frontmost is true'],
                capture_output=True, text=True, timeout=1
            )
            if result.returncode == 0:
                return result.stdout.strip()
        except Exception:
            pass

        return None

    def _check_clipboard(self):
        """Auto-index clipboard content."""
        if not self.engine.config.features.get("clipboard_watch", True):
            return

        try:
            import subprocess

            # Try multiple clipboard backends
            clipboard_text = self._get_clipboard_text()
            if not clipboard_text or len(clipboard_text) < 10:
                return

            # Skip if unchanged
            if clipboard_text == self._last_clipboard:
                return
            self._last_clipboard = clipboard_text

            # Skip if too large
            max_chars = self.engine.config.clipboard_max_chars or 5000
            if len(clipboard_text) > max_chars:
                return

            # Write to a temp file and index it
            temp_dir = Path(self.engine.config.index_dir) / "clipboard"
            temp_dir.mkdir(parents=True, exist_ok=True)

            import datetime
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            clip_file = temp_dir / f"clipboard_{timestamp}.txt"
            clip_file.write_text(clipboard_text)

            try:
                self.engine.index_file(str(clip_file))
            except Exception:
                pass

        except Exception:
            pass

    def _get_clipboard_text(self) -> Optional[str]:
        """Read clipboard text content."""
        try:
            # Linux: xclip
            result = subprocess.run(
                ["xclip", "-selection", "clipboard", "-o"],
                capture_output=True, text=True, timeout=1
            )
            if result.returncode == 0:
                return result.stdout
        except Exception:
            pass

        # macOS
        try:
            result = subprocess.run(
                ["pbpaste"],
                capture_output=True, text=True, timeout=1
            )
            if result.returncode == 0:
                return result.stdout
        except Exception:
            pass

        return None

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def status(self) -> dict:
        return {
            "running": self._running,
            "last_window_file": self._last_window_file,
            "last_clipboard_length": len(self._last_clipboard) if self._last_clipboard else 0,
            "poll_seconds": self.poll_seconds,
        }
