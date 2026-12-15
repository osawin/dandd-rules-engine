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
# Damage calculator (expected value, no randomness)
# ---------------------------------------------------------------------------

def _avg_die(sides: int) -> float:
    return (sides + 1) / 2.0


def _parse_damage_expr(expr: str) -> tuple[float, str]:
    """Return (average, human-readable breakdown) for a dice expression like '2d6+5'."""
    expr = expr.lower().strip()
    # support multiple terms: 2d6+1d4+3
    terms = re.split(r"(?=[+-])", expr)
    total_avg = 0.0
    parts = []
    for term in terms:
        term = term.strip()
        if not term:
            continue
        m = re.match(r"([+-]?)(\d+)d(\d+)$", term)
        if m:
            sign = -1 if m.group(1) == "-" else 1
            n, sides = int(m.group(2)), int(m.group(3))
            avg = sign * n * _avg_die(sides)
            total_avg += avg
            parts.append(f"{'+' if sign > 0 and parts else ''}{n}d{sides} avg {avg:.1f}")
        else:
            # plain integer modifier
            m2 = re.match(r"([+-]?\d+)$", term)
            if m2:
                val = int(m2.group(1))
                total_avg += val
                parts.append(f"{'+' if val >= 0 and parts else ''}{val}")
    return total_avg, " ".join(parts)


def calc_damage(
    damage_dice: str,
    damage_modifier: int = 0,
    to_hit_bonus: int | None = None,
    target_ac: int | None = None,
    crit_range: int = 20,
    advantage: str = "none",
) -> dict:
    """Calculate average and expected damage per attack."""
    avg_base, breakdown = _parse_damage_expr(damage_dice)
    avg_damage = avg_base + damage_modifier
    if damage_modifier:
        breakdown += f" +{damage_modifier} modifier" if damage_modifier > 0 else f" {damage_modifier} modifier"

    result: dict = {
        "damage_expression": f"{damage_dice}{'+' if damage_modifier >= 0 else ''}{damage_modifier}" if damage_modifier else damage_dice,
        "average_damage_on_hit": round(avg_damage, 2),
        "breakdown": breakdown.strip(),
    }

    if to_hit_bonus is not None and target_ac is not None:
        # number of d20 faces that hit (before crit range)
        # nat 1 is always a miss; nat >= crit_range is always a crit
        min_roll_to_hit = target_ac - to_hit_bonus
        effective_min = max(2, min_roll_to_hit)  # nat 1 is always a miss
        crit_faces = max(0, 21 - crit_range)     # faces [crit_range..20], usually 1
        normal_hit_faces = max(0, crit_range - effective_min)  # faces [effective_min..crit_range-1]

        if advantage == "advantage":
            p_normal_miss = (normal_hit_faces / 20) ** 2  # both miss
            # P(at least one crit)
            p_crit = 1 - ((20 - crit_faces) / 20) ** 2
            p_normal_hit = 1 - p_crit - (1 - (normal_hit_faces + crit_faces) / 20) ** 2 + (1 - (normal_hit_faces + crit_faces) / 20) ** 2
            # simpler formula
            p_hit_or_crit = 1 - ((20 - normal_hit_faces - crit_faces) / 20) ** 2
            p_crit = 1 - ((20 - crit_faces) / 20) ** 2
            p_normal_hit = p_hit_or_crit - p_crit
        elif advantage == "disadvantage":
            p_hit_or_crit = ((normal_hit_faces + crit_faces) / 20) ** 2
            p_crit = (crit_faces / 20) ** 2
            p_normal_hit = p_hit_or_crit - p_crit
        else:
            p_normal_hit = normal_hit_faces / 20
            p_crit = crit_faces / 20
            p_hit_or_crit = p_normal_hit + p_crit

        # Crit doubles the dice (not the modifier)
        avg_crit_dice, _ = _parse_damage_expr(damage_dice)
        avg_crit_total = avg_crit_dice * 2 + damage_modifier  # doubled dice + flat mod

        expected = p_normal_hit * avg_damage + p_crit * avg_crit_total
        result.update({
            "to_hit_bonus": f"+{to_hit_bonus}" if to_hit_bonus >= 0 else str(to_hit_bonus),
            "target_ac": target_ac,
            "advantage": advantage,
            "hit_chance_percent": round(p_hit_or_crit * 100, 1),
            "crit_chance_percent": round(p_crit * 100, 1),
            "average_on_crit": round(avg_crit_total, 2),
            "expected_damage_per_attack": round(expected, 2),
        })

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
    "calc_damage": calc_damage,
    "lookup_class_feature": lookup_class_feature,
    "search_rules": search_rules,
    "find_monsters_by_trait": find_monsters_by_trait,
}

_NO_STORE = {"roll_check", "calc_damage"}


def dispatch(store: "VectorStore", tool_name: str, tool_input: dict) -> Any:
    handler = HANDLER_MAP.get(tool_name)
    if not handler:
        return f"Unknown tool: {tool_name}"
    if tool_name in _NO_STORE:
        return handler(**tool_input)
    return handler(store, **tool_input)
