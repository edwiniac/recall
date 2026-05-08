"""
File watcher — live filesystem monitoring with debounce.
Detects new, modified, and deleted files in real-time.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional, TYPE_CHECKING

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler, FileSystemEvent

if TYPE_CHECKING:
    from recall.core.config import RecallConfig


class RecallFileHandler(FileSystemEventHandler):
    """Watchdog event handler with debounce to avoid index thrashing."""

    def __init__(
        self,
        on_create: Callable[[str], None],
        on_modify: Callable[[str], None],
        on_delete: Callable[[str], None],
        ignore_patterns: list[str],
        debounce_seconds: float = 2.0,
    ):
        super().__init__()
        self.on_create = on_create
        self.on_modify = on_modify
        self.on_delete = on_delete
        self.ignore_patterns = ignore_patterns
        self.debounce_seconds = debounce_seconds
        self._pending: dict[str, float] = {}  # path → last event time
        self._processed: set[str] = set()  # paths we've already queued

    def on_created(self, event: FileSystemEvent):
        if event.is_directory:
            return
        path = event.src_path
        if self._should_ignore(path):
            return
        if self._debounce(path):
            return
        self.on_create(path)

    def on_modified(self, event: FileSystemEvent):
        if event.is_directory:
            return
        path = event.src_path
        if self._should_ignore(path):
            return
        if self._debounce(path):
            return
        self.on_modify(path)

    def on_deleted(self, event: FileSystemEvent):
        if event.is_directory:
            return
        path = event.src_path
        if self._should_ignore(path):
            return
        self.on_delete(path)

    def _should_ignore(self, path: str) -> bool:
        """Check if path matches ignore patterns."""
        from recall.parsers import FormatSniffer
        return FormatSniffer.matches_ignore(path, self.ignore_patterns)

    def _debounce(self, path: str) -> bool:
        """Debounce rapid successive events on the same file."""
        now = time.time()
        last = self._pending.get(path, 0.0)

        if now - last < self.debounce_seconds:
            self._pending[path] = now
            return True  # Suppress this event

        self._pending[path] = now
        return False  # Let it through


class FileWatcher:
    """
    Live filesystem watcher for Recall.
    Wraps watchdog with debounced event handling.
    """

    def __init__(
        self,
        config: RecallConfig,
        on_create: Optional[Callable[[str], None]] = None,
        on_modify: Optional[Callable[[str], None]] = None,
        on_delete: Optional[Callable[[str], None]] = None,
    ):
        self.config = config
        self.observer = Observer()
        self._handler = None
        self._watching = False

        # Default handlers
        self.on_create = on_create or (lambda p: None)
        self.on_modify = on_modify or (lambda p: None)
        self.on_delete = on_delete or (lambda p: None)

    def start(self, paths: Optional[list[str]] = None):
        """Start watching directories."""
        watch_paths = paths or self.config.watch_paths
        if not watch_paths:
            return

        self._handler = RecallFileHandler(
            on_create=self.on_create,
            on_modify=self.on_modify,
            on_delete=self.on_delete,
            ignore_patterns=self.config.ignore_patterns,
        )

        for path in watch_paths:
            p = Path(path).expanduser().resolve()
            if not p.exists():
                continue
            if p.is_dir():
                self.observer.schedule(self._handler, str(p), recursive=True)
            elif p.is_file():
                self.observer.schedule(self._handler, str(p.parent), recursive=False)

        self.observer.start()
        self._watching = True

    def stop(self):
        """Stop watching."""
        self.observer.stop()
        self.observer.join(timeout=5)
        self._watching = False

    @property
    def is_watching(self) -> bool:
        return self._watching

    def add_path(self, path: str):
        """Add a directory to watch dynamically."""
        p = Path(path).expanduser().resolve()
        if not p.exists():
            return
        if self._handler:
            target = str(p) if p.is_dir() else str(p.parent)
            self.observer.schedule(self._handler, target, recursive=True)
