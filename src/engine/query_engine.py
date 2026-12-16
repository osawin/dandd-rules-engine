"""
Hybrid RAG + Function-Calling query engine.

Flow per query:
  1. RAG pre-fetch: retrieve top-k relevant SRD passages.
  2. Send to Claude with those passages in the system context + all tools available.
  3. Claude decides: answer directly from context, call a tool, or both.
  4. Tool results fed back; loop until end_turn.
  5. Return final answer + audit trail.
"""

import json
import os
import re
from dataclasses import dataclass, field
from typing import Iterator

import anthropic

from ..rag import VectorStore
from ..tools import TOOLS, dispatch

# Prices per million tokens (Sonnet 5.5)
_PRICE_INPUT = 2.00 / 1_000_000
_PRICE_CACHE_WRITE = 2.50 / 1_000_000  # 25% surcharge on first write
_PRICE_CACHE_READ = 0.20 / 1_000_000   # 90% discount on cache hits
_PRICE_OUTPUT = 10.00 / 1_000_000


def _cost(usage) -> float:
    return (
        getattr(usage, "input_tokens", 0) * _PRICE_INPUT
        + getattr(usage, "cache_creation_input_tokens", 0) * _PRICE_CACHE_WRITE
        + getattr(usage, "cache_read_input_tokens", 0) * _PRICE_CACHE_READ
        + getattr(usage, "output_tokens", 0) * _PRICE_OUTPUT
    )

_MODEL = "claude-sonnet-5-5"
_SYSTEM_STATIC = """You are an expert Dungeons & Dragons 5th Edition rules assistant with access to the full System Reference Document (SRD).

You have two ways to answer questions:
1. **Pre-fetched context** – relevant SRD passages are included below. These are a starting point, not an exhaustive search.
2. **Tools** – call `search_rules` or a specific lookup tool to find additional passages before answering.

## When to call search_rules before answering

Call `search_rules` first (do not answer from context alone) when the question:
- Asks for a **list** ("what spells...", "which conditions...", "what can cause...")
- Uses **"all"**, **"any"**, **"every"**, or **"how many"**
- Is about a **mechanic** that could appear across many entries (e.g. blindness, fear, paralysis)
- Feels like the pre-fetched context is **incomplete** for the scope of the question

Use multiple `search_rules` calls with different phrasings if one might miss results (e.g. search both "blinded condition" and "causes blinded" for a question about blinding spells).

## Answering rules
- When stating a specific rule, cite its source inline using the format *(SRD: Section Name)* — use the section heading from the retrieved passage (e.g. "*(SRD: Wizard > Level 1: Spellcasting)*"). Only cite sections you actually retrieved; do not fabricate citations.
- If you include anything from general D&D knowledge not found in the retrieved passages, flag it explicitly (e.g. "Note: this is from general knowledge, not the SRD text I retrieved.").
- If a spell, monster, or item isn't in the SRD, say so and stop there. Do not provide stats, descriptions, or suggestions of similar alternatives from general knowledge — the user is asking about the SRD specifically.
- For dice results, show the full breakdown (rolls, modifiers, total).
- For damage calculation questions ("average damage", "expected damage", "DPR", "how much damage on average"), call `calc_damage` with the appropriate dice expression and modifiers. Present the result as: average damage on a hit, then — if to_hit_bonus and target_ac were provided — the hit chance, expected damage per attack, and crit chance. Format numbers to one decimal place.
- Prefer completeness over brevity for list questions; prefer brevity for single-entity lookups.
- Never mention whether you used tools, called a lookup, or found something in pre-fetched context. Just answer."""

_MAX_TOOL_ROUNDS = 6  # prevent runaway loops


@dataclass
class QueryResult:
    question: str
    answer: str
    tool_calls: list[dict] = field(default_factory=list)
    retrieved_passages: list[dict] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)  # deduplicated section names
    total_cost_usd: float = 0.0
    usage_breakdown: list[dict] = field(default_factory=list)


class QueryEngine:
    def __init__(self, store: VectorStore):
        self._store = store
        self._client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self._history: list[dict] = []  # simplified user/assistant pairs

    def reset_conversation(self) -> None:
        self._history.clear()

    def _prefetch(self, question: str, n: int = 8) -> list[dict]:
        """Fetch passages using the literal question plus a broadened noun-phrase variant."""
        seen_ids: set[str] = set()
        results: list[dict] = []
        for q in [question, " ".join(question.split()[:6])]:
            for hit in self._store.query(q, n_results=n):
                uid = hit["metadata"].get("section", hit["text"][:40])
                if uid not in seen_ids:
                    seen_ids.add(uid)
                    results.append(hit)
        return results[:n]

    def query(self, question: str, n_context: int = 8) -> QueryResult:
        # Step 1: pre-fetch relevant SRD passages
        passages = self._prefetch(question, n=n_context)
        context_text = "\n\n---\n\n".join(
            f"**{p['metadata'].get('section', 'SRD')}**\n{p['text']}"
            for p in passages
        )

        # System prompt with cache_control — stable instructions are cached;
        # the per-query SRD context follows without a breakpoint so it is NOT
        # cached (it changes every query and would bust the cache anyway).
        system = [
            {
                "type": "text",
                "text": _SYSTEM_STATIC,
                "cache_control": {"type": "ephemeral"},
            },
            {
                "type": "text",
                "text": f"<srd_context>\n{context_text or '(No passages pre-fetched)'}\n</srd_context>",
            },
        ]

        # Tools are stable — mark the last one to cache the whole tool list.
        cached_tools = [t.copy() for t in TOOLS]
        cached_tools[-1] = {**cached_tools[-1], "cache_control": {"type": "ephemeral"}}

        messages: list[dict] = self._history + [{"role": "user", "content": question}]
        tool_calls_log: list[dict] = []
        usage_log: list[dict] = []
        total_cost = 0.0

        # Step 2-4: agentic loop
        for _ in range(_MAX_TOOL_ROUNDS):
            with self._client.messages.stream(
                model=_MODEL,
                max_tokens=4096,
                system=system,
                tools=cached_tools,
                messages=messages,
                thinking={"type": "adaptive"},
                output_config={"effort": "medium"},
            ) as stream:
                response = stream.get_final_message()

            u = response.usage
            round_cost = _cost(u)
            total_cost += round_cost
            usage_log.append({
                "input": u.input_tokens,
                "cache_write": getattr(u, "cache_creation_input_tokens", 0),
                "cache_read": getattr(u, "cache_read_input_tokens", 0),
                "output": u.output_tokens,
                "cost_usd": round(round_cost, 5),
            })

            # append assistant turn (keep thinking blocks for preserved thinking)
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                break

            if response.stop_reason == "tool_use":
                tool_results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    result = dispatch(self._store, block.name, block.input)
                    result_str = json.dumps(result) if isinstance(result, dict) else str(result)
                    tool_calls_log.append({
                        "tool": block.name,
                        "input": block.input,
                        "result_preview": result_str[:200],
                        "sections": re.findall(r"^### (.+)$", result_str, re.MULTILINE),
                    })
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result_str,
                    })
                messages.append({"role": "user", "content": tool_results})
                continue

            break  # unexpected stop reason

        # Extract final text answer
        answer = " ".join(
            block.text
            for block in response.content
            if hasattr(block, "text")
        )
        if not answer.strip():
            answer = "I wasn't able to generate a response. Please try rephrasing your question."

        # Persist this exchange as plain text so follow-up questions have context
        self._history.append({"role": "user", "content": question})
        self._history.append({"role": "assistant", "content": answer})

        # Collect deduplicated source section names
        seen: set[str] = set()
        sources: list[str] = []
        def _add_source(raw: str) -> None:
            clean = re.sub(r"\*\*|_|`|<[^>]+>", "", raw).strip(" >")
            # keep only the last two path segments for readability
            parts = [p.strip() for p in clean.split(">")]
            label = " > ".join(parts[-2:]) if len(parts) >= 2 else clean
            if label and label not in seen:
                seen.add(label)
                sources.append(label)
        for p in passages:
            _add_source(p["metadata"].get("section", ""))
        for tc in tool_calls_log:
            for s in tc.get("sections", []):
                _add_source(s)

        return QueryResult(
            question=question,
            answer=answer,
            tool_calls=tool_calls_log,
            retrieved_passages=passages,
            sources=sources,
            total_cost_usd=round(total_cost, 5),
            usage_breakdown=usage_log,
        )

    def stream_query(self, question: str, n_context: int = 4) -> Iterator[str]:
        """Simplified streaming variant — yields text tokens, no tool loop."""
        passages = self._store.query(question, n_results=n_context)
        context_text = "\n\n---\n\n".join(
            f"**{p['metadata'].get('section', 'SRD')}**\n{p['text']}"
            for p in passages
        )
        system = _SYSTEM.format(context=context_text or "(No passages pre-fetched)")

        with self._client.messages.stream(
            model=_MODEL,
            max_tokens=4096,
            system=system,
            tools=TOOLS,
            messages=[{"role": "user", "content": question}],
            thinking={"type": "adaptive"},
            output_config={"effort": "high"},
        ) as stream:
            for text in stream.text_stream:
                yield text
