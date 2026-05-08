"""
Recall CLI — the command-line interface for the search engine.
Supports: index, search, ask, watch, stats, and config commands.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.markdown import Markdown
from rich.live import Live
from rich.progress import Progress, SpinnerColumn, TextColumn

console = Console()


def main():
    parser = argparse.ArgumentParser(
        prog="recall",
        description="🕶️ Recall — Offline semantic search for your files",
    )
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # index
    index_parser = subparsers.add_parser("index", help="Index files and directories")
    index_parser.add_argument("paths", nargs="+", help="Files or directories to index")
    index_parser.add_argument("--watch", action="store_true", help="Watch for changes after indexing")

    # search
    search_parser = subparsers.add_parser("search", help="Search indexed files (keyword + semantic)")
    search_parser.add_argument("query", help="Search query")
    search_parser.add_argument("--deep", action="store_true", help="Use deep search with reranker")
    search_parser.add_argument("--limit", type=int, default=10, help="Max results")

    # ask
    ask_parser = subparsers.add_parser("ask", help="Ask a question, get a synthesized answer with citations")
    ask_parser.add_argument("query", help="Question to ask your files")
    ask_parser.add_argument("--deep", action="store_true", help="Use deep search for higher quality retrieval")
    ask_parser.add_argument("--raw", action="store_true", help="Show only the answer (no formatting)")

    # watch
    watch_parser = subparsers.add_parser("watch", help="Watch directories for changes")
    watch_parser.add_argument("paths", nargs="*", help="Directories to watch (uses config if none)")

    # stats
    subparsers.add_parser("stats", help="Show index statistics")

    # contradictions
    contra_parser = subparsers.add_parser("contradictions", help="Find contradictions across your files")
    contra_parser.add_argument("topic", nargs="?", help="Specific topic to check for contradictions")
    contra_parser.add_argument("--limit", type=int, default=10, help="Max findings")

    # echoes
    echo_parser = subparsers.add_parser("echoes", help="Trace a concept across formats and time")
    echo_parser.add_argument("concept", help="Concept to trace")
    echo_parser.add_argument("--bridges", action="store_true", help="Show only format transitions")

    # temporal
    temporal_parser = subparsers.add_parser("history", help="View file version history")
    temporal_parser.add_argument("file_path", help="File to check")
    temporal_parser.add_argument("--diff", nargs=2, type=int, metavar=("V1", "V2"), help="Diff two versions")

    # config
    config_parser = subparsers.add_parser("config", help="Show or set configuration")
    config_parser.add_argument("--add-path", help="Add a directory to watch")
    config_parser.add_argument("--list-paths", action="store_true", help="List watched directories")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    # Lazy import to keep CLI fast
    from recall.engine import RecallEngine
    engine = RecallEngine()

    if args.command == "index":
        cmd_index(engine, args)
    elif args.command == "search":
        cmd_search(engine, args)
    elif args.command == "ask":
        cmd_ask(engine, args)
    elif args.command == "watch":
        cmd_watch(engine, args)
    elif args.command == "stats":
        cmd_stats(engine)
    elif args.command == "config":
        cmd_config(engine, args)
    elif args.command == "contradictions":
        cmd_contradictions(engine, args)
    elif args.command == "echoes":
        cmd_echoes(engine, args)
    elif args.command == "history":
        cmd_history(engine, args)


def cmd_index(engine, args):
    """Index files and directories."""
    console.print(f"\n[bold]🕶️  Recall — Indexing[/bold]\n")

    total_indexed = 0
    total_skipped = 0

    for path in args.paths:
        engine.add_watch_path(path)
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task(f"Indexing {path}...", total=None)
            indexed, skipped = engine.index_directory(path)
            total_indexed += indexed
            total_skipped += skipped
            progress.remove_task(task)

    console.print(f"\n[green]✓[/green] Indexed [bold]{total_indexed}[/bold] files")
    if total_skipped:
        console.print(f"[dim]  Skipped {total_skipped} files (unchanged or unsupported)[/dim]")

    stats = engine.stats
    console.print(f"  Total chunks: [bold]{stats.total_chunks}[/bold]")
    console.print(f"  Index size: [bold]{_format_bytes(stats.index_size_bytes)}[/bold]")

    if args.watch:
        cmd_watch(engine, type('Args', (), {'paths': args.paths})())


def cmd_search(engine, args):
    """Execute a search and display results."""
    console.print(f"\n[bold]🔍 Search:[/bold] {args.query}\n")

    strategy = "deep" if args.deep else "fast"
    result = engine.search(args.query, strategy)

    # Timing indicator
    if result.search_time_ms < 300:
        timing_color = "green"
    elif result.search_time_ms < 600:
        timing_color = "yellow"
    else:
        timing_color = "red"

    console.print(
        f"  Found [bold]{result.total_found}[/bold] results "
        f"in [{timing_color}]{result.search_time_ms:.0f}ms[/{timing_color}] "
        f"[dim]({result.strategy} mode)[/dim]\n"
    )

    for i, r in enumerate(result.results[:args.limit], 1):
        # Source badge
        source_badge = {
            "vector": "[blue]⟐[/blue]",
            "keyword": "[yellow]⚡[/yellow]",
            "hybrid": "[green]✦[/green]",
        }.get(r.source, "")

        # Build a panel for each result
        text_preview = r.text[:300].strip()
        if len(r.text) > 300:
            text_preview += "..."

        header = (
            f"{source_badge} [bold]{r.chunk['file_name']}[/bold] "
            f"[dim]Page {r.chunk['page_number']}, "
            f"Lines {r.chunk['line_start']}-{r.chunk['line_end']}[/dim] "
            f"[dim](score: {r.score:.3f})[/dim]"
        )
        if r.chunk.get('parent_heading'):
            header += f"\n[dim italic]  {r.chunk['parent_heading']}[/dim italic]"

        console.print(Panel(text_preview, title=header, title_align="left"))
        console.print()


def cmd_ask(engine, args):
    """Ask a question, get a synthesized answer."""
    console.print(f"\n[bold]🕶️  Asking:[/bold] {args.query}\n")

    strategy = "deep" if args.deep else "fast"

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Searching and synthesizing...", total=None)
        answer = engine.synthesize(args.query, strategy)
        progress.remove_task(task)

    if args.raw:
        console.print(answer.answer)
        return

    # Answer panel
    confidence_icon = "[green]✓[/green]" if answer.confident else "[yellow]⚠[/yellow]"
    console.print(
        Panel(
            Markdown(answer.answer) if not args.raw else answer.answer,
            title=f"{confidence_icon} Answer",
            title_align="left",
            border_style="green" if answer.confident else "yellow",
        )
    )

    # Timing
    total = answer.search_time_ms + answer.generation_time_ms
    console.print(
        f"[dim]Search: {answer.search_time_ms:.0f}ms | "
        f"Generation: {answer.generation_time_ms:.0f}ms | "
        f"Total: {total:.0f}ms | "
        f"Model: {answer.model_used}[/dim]"
    )

    # Citations
    if answer.citations:
        console.print("\n[bold]📎 Citations[/bold]")
        for i, c in enumerate(answer.citations, 1):
            console.print(
                f"  [{i}] [bold]{c.file_name}[/bold] "
                f"[dim]→ Page {c.page_number}, Lines {c.line_start}-{c.line_end}[/dim]"
            )
            console.print(f"     [dim]{c.file_path}[/dim]")

    console.print()


def cmd_watch(engine, args):
    """Start file watcher."""
    from recall.indexer.watcher import FileWatcher

    watch_paths = args.paths or engine.config.watch_paths
    if not watch_paths:
        console.print("[red]No directories to watch. Use 'recall config --add-path DIR' first.[/red]")
        return

    console.print(f"\n[bold]👁️  Recall — Watching for changes[/bold]\n")
    for p in watch_paths:
        console.print(f"  [dim]{p}[/dim]")

    # Set up callbacks
    def on_new(path):
        console.print(f"  [green]+[/green] {path}")
        engine.index_file(path)

    def on_changed(path):
        console.print(f"  [yellow]~[/yellow] {path}")
        engine.index_file(path)

    def on_deleted(path):
        console.print(f"  [red]-[/red] {path}")
        # TODO: remove from index

    watcher = FileWatcher(engine.config, on_new, on_changed, on_deleted)
    watcher.start(watch_paths)

    console.print("\n[dim]Press Ctrl+C to stop watching...[/dim]\n")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        watcher.stop()
        console.print("\n[dim]Watcher stopped.[/dim]")


def cmd_stats(engine):
    """Display index statistics."""
    stats = engine.stats

    table = Table(title="🕶️  Recall Index Stats")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("Documents indexed", str(stats.total_documents))
    table.add_row("Total chunks", str(stats.total_chunks))
    table.add_row("Index size", _format_bytes(stats.index_size_bytes))
    table.add_row("Embedding model", stats.embedding_model)
    table.add_row("Vector dimensions", str(stats.vector_dimensions))
    if stats.last_indexed:
        table.add_row("Last indexed", stats.last_indexed.strftime("%Y-%m-%d %H:%M:%S"))
    if stats.formats:
        table.add_row("Formats", ", ".join(f"{k}: {v}" for k, v in stats.formats.items()))

    console.print("\n")
    console.print(table)
    console.print()

    # Governor status
    gov = engine.governor.status
    gov_text = f"Paused: {gov['paused']}"
    if gov["pause_reason"]:
        gov_text += f" ({gov['pause_reason']})"
    gov_text += f" | Batch size: {gov['batch_size']}"
    gov_text += f" | Dream time: {gov['is_dream_time']}"
    console.print(f"[dim]Governor: {gov_text}[/dim]")


def cmd_config(engine, args):
    """Manage configuration."""
    if args.add_path:
        engine.add_watch_path(args.add_path)
        console.print(f"[green]✓[/green] Added: {args.add_path}")

    if args.list_paths or not args.add_path:
        console.print("\n[bold]⚙️  Recall Configuration[/bold]\n")
        console.print(f"  Index dir: [dim]{engine.config.index_dir}[/dim]")
        console.print(f"  Embedding model: [dim]{engine.config.embedding_model}[/dim]")
        console.print(f"  LLM model: [dim]{engine.config.synthesis_model}[/dim]")
        console.print(f"  Chunk size: [dim]{engine.config.chunk_size_tokens} tokens[/dim]")
        console.print(f"  Reranker: [dim]{'enabled' if engine.config.use_reranker else 'disabled'}[/dim]")
        console.print(f"\n  [bold]Watched paths:[/bold]")
        if engine.config.watch_paths:
            for p in engine.config.watch_paths:
                console.print(f"    • {p}")
        else:
            console.print(f"    [dim](none configured)[/dim]")

        features = engine.config.features
        console.print(f"\n  [bold]Features:[/bold]")
        for name, enabled in features.items():
            icon = "[green]✓[/green]" if enabled else "[dim]✗[/dim]"
            console.print(f"    {icon} {name}")


def _format_bytes(size: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def cmd_contradictions(engine, args):
    """Find contradictions across files."""
    console.print(f"\n[bold]🔀 Contradiction Hunt[/bold]")
    if args.topic:
        console.print(f"Topic: [italic]{args.topic}[/italic]\n")
        findings = engine.search_contradictions(args.topic)
    else:
        console.print(f"Scanning all files for contradictions...\n")
        findings = engine.find_contradictions(args.limit)

    if not findings:
        console.print("[dim]No contradictions found. Your files are consistent! 🎉[/dim]")
        return

    for i, f in enumerate(findings[:args.limit], 1):
        severity_bar = "🔴" if f.get("severity", 0) > 0.6 else "🟡" if f.get("severity", 0) > 0.4 else "🟢"
        console.print(f"\n{severity_bar} [bold]#{i}[/bold] {f.get('type', 'unknown').replace('_', ' ').title()}")
        console.print(f"   [dim]{f.get('explanation', '')}[/dim]")
        if f.get("conflicting_values"):
            console.print(f"   Values: {', '.join(f['conflicting_values'][:5])}")
        if f.get("conflicting_dates"):
            console.print(f"   Dates: {', '.join(f['conflicting_dates'][:5])}")
        for s in f.get("sources", [])[:3]:
            console.print(f"   📄 [bold]{s['file']}[/bold] p.{s.get('page', 1)} — \"{s['text'][:100]}...\"")

    console.print()


def cmd_echoes(engine, args):
    """Trace a concept across files and formats."""
    console.print(f"\n[bold]🪞 Echo Search:[/bold] {args.concept}\n")

    if args.bridges:
        bridges = engine.cross_format_bridge(args.concept)
        if not bridges:
            console.print("[dim]No format bridges found for this concept.[/dim]")
            return
        console.print(f"[bold]Format Bridges:[/bold]\n")
        for b in bridges:
            console.print(
                f"  {b['from_format'].upper()} → {b['to_format'].upper()}"
            )
            console.print(f"  [dim]{b['from_file']}[/dim] → [dim]{b['to_file']}[/dim]")
            console.print(f"  Echo strength: {b.get('echo_strength', 0):.2f}\n")
        return

    echoes = engine.find_echoes(args.concept)
    if not echoes:
        console.print("[dim]No echoes found. Try a more specific concept.[/dim]")
        return

    for e in echoes:
        console.print(f"[bold]📊 {e['concept']}[/bold] — {e['total_echoes']} echoes across {e['unique_files']} files")
        console.print(f"   Formats: {', '.join(e['formats'])}")
        console.print(f"   [italic]{e['narrative']}[/italic]")
        console.print()
        for t in e.get("trail", [])[:5]:
            fmt_badge = f"[{t['format'].upper()}]"
            if t.get("format_transition"):
                fmt_badge = f"[bold yellow]{fmt_badge} ⚡[/bold yellow]"
            console.print(
                f"   {fmt_badge} [bold]{t['file_name']}[/bold] "
                f"(p.{t['page']}, echo: {t.get('echo_strength', 0):.2f})"
            )
            console.print(f"   [dim]\"{t['text'][:120]}...\"[/dim]")
            console.print()


def cmd_history(engine, args):
    """View file version history."""
    console.print(f"\n[bold]🌀 Version History:[/bold] {args.file_path}\n")

    if args.diff:
        v1, v2 = args.diff
        diff = engine.diff_versions(v1, v2)
        console.print(f"Diffing version {v1} → {v2}:")
        console.print(f"  Added chunks: {diff['added_chunks']}")
        console.print(f"  Removed chunks: {diff['removed_chunks']}")
        console.print(f"  Changed chunks: {diff['changed_chunks']}")
        console.print(f"  Chunks: {diff['total_chunks_a']} → {diff['total_chunks_b']}")
        return

    history = engine.get_file_history(args.file_path)
    if not history:
        console.print("[dim]No version history for this file. Enable temporal_diff feature.[/dim]")
        return

    for v in history:
        badge = "[green]★ latest[/green]" if v["is_latest"] else ""
        console.print(
            f"  v{v['version_id']}  {v['indexed_at']}  {v['word_count']} words  "
            f"{v['chunk_count']} chunks  {v['checksum'][:12]}  {badge}"
        )
    console.print()


if __name__ == "__main__":
    main()
