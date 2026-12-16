#!/usr/bin/env python3
"""
Run the evaluation suite against the D&D rules engine.

Usage:
    python evals/run_eval.py                    # all test cases
    python evals/run_eval.py --category spell_lookup
    python evals/run_eval.py --difficulty easy
    python evals/run_eval.py --fast             # string checks only, no LLM grader
    python evals/run_eval.py --out results.json # save full results
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import anthropic
from rich.console import Console
from rich.table import Table
from rich import box

from src.engine import QueryEngine
from src.rag import VectorStore
from evals.test_cases import TEST_CASES, TestCase
from evals.grader import string_check, llm_grade, verdict

CHROMA_DIR = "data/chroma_52"
console = Console()


def run_case(engine: QueryEngine, grader_client: anthropic.Anthropic, case: TestCase, fast: bool) -> dict:
    engine.reset_conversation()
    t0 = time.time()
    result = engine.query(case.question)
    elapsed = time.time() - t0

    str_pass, not_contains_pass, issues = string_check(
        result.answer, case.must_contain, case.must_not_contain
    )
    string_ok = str_pass and not_contains_pass

    if fast:
        llm_score, llm_reason = (5 if string_ok else 1), "(skipped in fast mode)"
    else:
        llm_score, llm_reason = llm_grade(grader_client, case.question, result.answer, notes=case.notes)

    v = verdict(string_ok, llm_score)

    return {
        "question": case.question,
        "category": case.category,
        "difficulty": case.difficulty,
        "verdict": v,
        "string_ok": string_ok,
        "issues": issues,
        "llm_score": llm_score,
        "llm_reason": llm_reason,
        "tool_calls": [t["tool"] for t in result.tool_calls],
        "cost_usd": result.total_cost_usd,
        "elapsed_s": round(elapsed, 1),
        "answer_preview": result.answer[:300],
    }


def print_report(results: list[dict]) -> None:
    # Summary table by category
    by_cat: dict[str, list[dict]] = {}
    for r in results:
        by_cat.setdefault(r["category"], []).append(r)

    table = Table(box=box.SIMPLE_HEAVY, show_footer=True)
    table.add_column("Category", footer="TOTAL")
    table.add_column("Pass", justify="right", footer=str(sum(r["verdict"] == "PASS" for r in results)))
    table.add_column("Partial", justify="right", footer=str(sum(r["verdict"] == "PARTIAL" for r in results)))
    table.add_column("Fail", justify="right", footer=str(sum(r["verdict"] == "FAIL" for r in results)))
    table.add_column("Avg score", justify="right", footer=f"{sum(r['llm_score'] for r in results)/len(results):.1f}")
    table.add_column("Cost $", justify="right", footer=f"{sum(r['cost_usd'] for r in results):.4f}")

    for cat, cat_results in sorted(by_cat.items()):
        passes = sum(r["verdict"] == "PASS" for r in cat_results)
        partials = sum(r["verdict"] == "PARTIAL" for r in cat_results)
        fails = sum(r["verdict"] == "FAIL" for r in cat_results)
        avg = sum(r["llm_score"] for r in cat_results) / len(cat_results)
        cost = sum(r["cost_usd"] for r in cat_results)
        table.add_row(cat, str(passes), str(partials), str(fails), f"{avg:.1f}", f"${cost:.4f}")

    console.print(table)

    # Individual failures
    failures = [r for r in results if r["verdict"] in ("FAIL", "PARTIAL")]
    if failures:
        console.print(f"\n[bold red]Failures & partials ({len(failures)}):[/bold red]")
        for r in failures:
            color = "red" if r["verdict"] == "FAIL" else "yellow"
            console.print(f"\n  [{color}]{r['verdict']}[/{color}] [{r['difficulty']}] {r['question']}")
            if r["issues"]:
                console.print(f"    String issues: {', '.join(r['issues'])}")
            console.print(f"    LLM ({r['llm_score']}/5): {r['llm_reason']}")
            console.print(f"    Answer: {r['answer_preview'][:200]}…")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", help="Filter to one category")
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard"], help="Filter by difficulty")
    parser.add_argument("--fast", action="store_true", help="Skip LLM grader, string checks only")
    parser.add_argument("--out", help="Save full results to JSON file")
    args = parser.parse_args()

    cases = TEST_CASES
    if args.category:
        cases = [c for c in cases if c.category == args.category]
    if args.difficulty:
        cases = [c for c in cases if c.difficulty == args.difficulty]

    if not cases:
        console.print("[red]No test cases matched the filters.[/red]")
        sys.exit(1)

    store = VectorStore(persist_dir=CHROMA_DIR)
    engine = QueryEngine(store)
    grader_client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    console.print(f"[bold]Running {len(cases)} test cases[/bold] (fast={args.fast})\n")

    results = []
    for i, case in enumerate(cases, 1):
        console.print(f"[dim]{i}/{len(cases)}[/dim] {case.question[:70]}…", end=" ")
        r = run_case(engine, grader_client, case, fast=args.fast)
        color = {"PASS": "green", "PARTIAL": "yellow", "FAIL": "red"}[r["verdict"]]
        console.print(f"[{color}]{r['verdict']}[/{color}] (score {r['llm_score']}/5, ${r['cost_usd']:.4f})")
        results.append(r)

    console.print()
    print_report(results)

    total_cost = sum(r["cost_usd"] for r in results)
    console.print(f"\n[dim]Total cost: ${total_cost:.4f} across {len(results)} queries[/dim]")

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        console.print(f"[dim]Results saved to {args.out}[/dim]")


if __name__ == "__main__":
    main()
