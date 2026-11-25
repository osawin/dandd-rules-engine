#!/usr/bin/env python3
"""
Interactive D&D Rules Engine CLI.

Usage:
    python main.py                      # interactive REPL
    python main.py "How does Fireball work?"  # single query
"""

import json
import sys
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.text import Text

from src.engine import QueryEngine
from src.rag import VectorStore

CHROMA_DIR = "data/chroma_52"
console = Console()


def run_query(engine: QueryEngine, question: str) -> None:
    console.print(f"\n[bold cyan]Q:[/bold cyan] {question}")

    with console.status("[dim]Thinking…[/dim]"):
        result = engine.query(question)

    if result.tool_calls:
        console.print(Panel(
            "\n".join(
                f"[yellow]{t['tool']}[/yellow]({json.dumps(t['input'])[:80]})"
                for t in result.tool_calls
            ),
            title="[dim]Tools used[/dim]",
            border_style="dim",
        ))

    console.print(Panel(
        Markdown(result.answer),
        title="[bold green]Answer[/bold green]",
        border_style="green",
    ))

    # Cost breakdown
    u = result.usage_breakdown
    cache_read = sum(r.get("cache_read", 0) for r in u)
    cache_pct = int(cache_read / max(sum(r.get("input", 0) + cache_read for r in u), 1) * 100)
    console.print(
        f"[dim]Cost: ${result.total_cost_usd:.4f} · "
        f"{sum(r['input'] for r in u):,} in / "
        f"{sum(r['output'] for r in u):,} out tokens · "
        f"cache hit {cache_pct}% · "
        f"{len(u)} API round(s)[/dim]"
    )


def main() -> None:
    store = VectorStore(persist_dir=CHROMA_DIR)
    if store.count == 0:
        console.print("[red]Vector store is empty.[/red] Run [bold]python scripts/ingest.py[/bold] first.")
        sys.exit(1)

    engine = QueryEngine(store)
    console.print(f"[bold]D&D SRD 5.2 Rules Engine[/bold] — {store.count} chunks indexed")

    if len(sys.argv) > 1:
        run_query(engine, " ".join(sys.argv[1:]))
        return

    console.print("Type a rules question, [bold]reset[/bold] to clear conversation history, or [bold]quit[/bold] to exit.\n")
    while True:
        try:
            turns = len(engine._history) // 2
            prompt = f"[{turns}]>>> " if turns else ">>> "
            q = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            continue
        if q.lower() in ("quit", "exit", "q"):
            break
        if q.lower() == "reset":
            engine.reset_conversation()
            console.print("[dim]Conversation history cleared.[/dim]\n")
            continue
        run_query(engine, q)


if __name__ == "__main__":
    main()
