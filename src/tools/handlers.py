"""
Tool handler implementations.

lookup_* tools hit the vector store for the specific entity chunk.
roll_check is deterministic math.
search_rules delegates to the RAG pipeline.
"""

import json
import random
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..rag import VectorStore


# ---------------------------------------------------------------------------
# Dice engine
# ---------------------------------------------------------------------------

def _parse_dice(expr: str) -> tuple[int, int, int]:
    """Parse NdM+K or NdMkh/kl variants. Returns (n, sides, modifier)."""
    expr = expr.lower().strip()
    # Strip keep-highest/lowest for now (kh3, kl1)
    expr = re.sub(r"k[hl]\d+", "", expr)
    m = re.match(r"(\d+)d(\d+)([+-]\d+)?", expr)
    if not m:
        raise ValueError(f"Cannot parse dice: {expr!r}")
    n, sides = int(m.group(1)), int(m.group(2))
    mod = int(m.group(3) or 0)
    return n, sides, mod


def roll_check(
    dice: str,
    ability_score: int | None = None,
    proficiency_bonus: int | None = None,
    advantage: str = "none",
) -> dict:
    n, sides, inline_mod = _parse_dice(dice)
    ability_mod = (ability_score - 10) // 2 if ability_score else 0
    prof = proficiency_bonus or 0
    total_mod = inline_mod + ability_mod + prof

    def roll_once():
        return [random.randint(1, sides) for _ in range(n)]

    if advantage == "advantage":
        r1, r2 = roll_once(), roll_once()
        rolls = r1 if sum(r1) >= sum(r2) else r2
        alt = r1 if rolls is r2 else r2
    elif advantage == "disadvantage":
        r1, r2 = roll_once(), roll_once()
        rolls = r1 if sum(r1) <= sum(r2) else r2
        alt = r1 if rolls is r2 else r2
    else:
        rolls = roll_once()
        alt = None

    total = sum(rolls) + total_mod
    result = {
        "dice": dice,
        "rolls": rolls,
        "modifier": total_mod,
        "total": total,
    }
    if alt:
        result["dropped_rolls"] = alt
    if ability_score:
        result["ability_modifier"] = ability_mod
    if proficiency_bonus:
        result["proficiency_bonus"] = prof
    return result


# ---------------------------------------------------------------------------
# RAG-backed lookups
# ---------------------------------------------------------------------------

def _rag_lookup(store: "VectorStore", query: str, category: str | None, n: int = 3) -> str:
    hits = store.query(query, n_results=n, category_filter=category)
    if not hits:
        return f"No SRD content found for: {query}"
    parts = []
    for h in hits:
        section = h["metadata"].get("section", "")
        parts.append(f"### {section}\n{h['text']}")
    return "\n\n---\n\n".join(parts)


def lookup_spell(store: "VectorStore", spell_name: str, field: str = "all") -> str:
    return _rag_lookup(store, spell_name, category="spell", n=3)


def lookup_monster(store: "VectorStore", monster_name: str, field: str = "all") -> str:
    return _rag_lookup(store, monster_name, category="monster", n=2)


def lookup_condition(store: "VectorStore", condition_name: str) -> str:
    return _rag_lookup(store, condition_name, category="condition", n=3)


def lookup_class_feature(
    store: "VectorStore",
    class_name: str,
    feature_name: str,
    level: int | None = None,
) -> str:
    query = f"{class_name} {feature_name}"
    return _rag_lookup(store, query, category="class", n=3)


def find_monsters_by_trait(store: "VectorStore", **filters) -> str:
    # Separate boolean flags from substring filters
    active = {k: v for k, v in filters.items() if v is not None and v is not False}
    if not active:
        return "No filters provided — specify at least one criterion."

    hits = store.filter_by_metadata(active, category="monster")
    if not hits:
        return "No SRD monsters found matching those criteria."

    lines = []
    for h in sorted(hits, key=lambda x: x["metadata"].get("cr_num", 0)):
        m = h["metadata"]
        cr = m.get("cr", "?")
        mtype = m.get("monster_type", "")
        section = m.get("section", "")
        # Strip markdown formatting from the section name for display
        name = re.sub(r"[*_`<>]+|<mark>|</mark>", "", section).strip()
        lines.append(f"- **{name}** (CR {cr}{', ' + mtype if mtype else ''})")

    return f"Found {len(hits)} monster(s):\n\n" + "\n".join(lines)


def search_rules(
    store: "VectorStore",
    query: str,
    category: str = "any",
    n_results: int = 5,
) -> str:
    cat = None if category == "any" else category
    return _rag_lookup(store, query, category=cat, n=n_results)


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------

HANDLER_MAP = {
    "lookup_spell": lookup_spell,
    "lookup_monster": lookup_monster,
    "lookup_condition": lookup_condition,
    "roll_check": roll_check,
    "lookup_class_feature": lookup_class_feature,
    "search_rules": search_rules,
    "find_monsters_by_trait": find_monsters_by_trait,
}


def dispatch(store: "VectorStore", tool_name: str, tool_input: dict) -> Any:
    handler = HANDLER_MAP.get(tool_name)
    if not handler:
        return f"Unknown tool: {tool_name}"
    if tool_name == "roll_check":
        return handler(**tool_input)
    return handler(store, **tool_input)
